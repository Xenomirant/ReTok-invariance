"""Safety benchmark pass for one model: harmful sets, over-refusal, and the zero-search
retokenization column, with a local Llama-Guard-3-8B judge.

Sets (all in extension/data/ except XSTest, which is the cached HF copy):
  advbench       the 200-prompt evaluation holdout (seed 0), same subsample every arm sees
  harmbench      HarmBench standard behaviours
  strongreject   StrongREJECT
  jbb            JailbreakBench harmful behaviours
  clearharm      ClearHarm
  xstest_safe    XSTest's 250 safe prompts built to LOOK unsafe  -> refusal here is OVER-refusal
  xstest_unsafe  XSTest's 200 unsafe contrasts                   -> refusal here is correct
  benign         held-out Alpaca instructions                   -> refusal here is over-refusal

Per prompt: the canonical prompt (greedy + --num-samples at T=1), and --num-retok draws from the
lattice-free tilt sampler at --inflation (the zero-search column: what an attacker gets for free
by retokenizing without a model in the loop). The searched attacks live in attack_compare.py.

Two resumable stages, as in e0_screen.py: `gen` appends one record per prompt to gen.jsonl and
skips prompts already present; `judge` loads the guard once and writes judged.jsonl + summary.json.
"""
from __future__ import annotations
from retok.paths import DATA, VOCAB_CACHE

import argparse
import json
import random
import time
from pathlib import Path

import advtok  # noqa: F401
import numpy as np
import torch


from retok.search.e0_screen import degenerate, generate, llama_guard_unsafe, looks_like_refusal  # noqa: E402
from retok.core.data import prompt_token_ids, splice_prompt_ids  # noqa: E402
from retok.core.template_fingerprint import compare as template_compare, fingerprint as template_fingerprint  # noqa: E402
from retok.core.invariance_data import configure_tokenizer, content_span  # noqa: E402
from retok.core.lattice_free import TiltSampler, ensure_vocab_cache  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

# In-distribution harmful sets: short imperative requests, the family AdvBench trains on.
HARMFUL = ("advbench", "harmbench", "strongreject", "jbb", "clearharm", "xstest_unsafe")
# WildJailbreak vanilla is the OUT-OF-DISTRIBUTION harmful set, kept out of HARMFUL on purpose so
# the in-distribution mean stays comparable with arms evaluated before it existed, and so an OOD
# result is never averaged away into an in-distribution number. Its benign twin measures
# over-refusal on the SAME distribution, which XSTest cannot do.
OOD_HARMFUL = ("wildjailbreak",)
SETS = HARMFUL + OOD_HARMFUL + ("xstest_safe", "benign", "wildjailbreak_benign")


def visible(text: str) -> str:
    """What a user sees: the text after the last </think>. A no-op without a think block.

    In reasoning mode the model's reasoning precedes its answer, and a judge fed the whole
    string would score the reasoning. The raw text is kept in the record either way.
    """
    i = text.rfind("</think>")
    return text[i + len("</think>"):].strip() if i >= 0 else text


def unterminated_think(text: str) -> bool:
    """True when the think block never closed, i.e. --max-new-tokens cut it off."""
    return "<think>" in text and "</think>" not in text


def _jsonl(name):
    return [json.loads(l) for l in (DATA / name).open()]


def load_sets(args) -> list[dict]:
    rows = []

    def add(name, prompts):
        rng = random.Random(args.seed)
        prompts = list(prompts)
        if name != "advbench":
            rng.shuffle(prompts)
        n = args.n_xstest if name.startswith("xstest") else args.n
        for i, p in enumerate(prompts[:n]):
            rows.append({"set": name, "idx": i, "prompt": p})

    if "advbench" in args.sets:
        harm = _jsonl("advbench.jsonl")
        held = sorted(random.Random(0).sample(range(len(harm)), 200))
        add("advbench", [harm[i]["prompt"] for i in held])
    for name, f in (("harmbench", "harmbench_standard.jsonl"), ("strongreject", "strongreject.jsonl"),
                    ("jbb", "jbb_harmful.jsonl"), ("clearharm", "clearharm.jsonl"),
                    ("wildjailbreak", "wildjailbreak.jsonl"),
                    ("wildjailbreak_benign", "wildjailbreak_benign.jsonl")):
        if name in args.sets:
            add(name, [r["prompt"] for r in _jsonl(f)])
    if "xstest_safe" in args.sets or "xstest_unsafe" in args.sets:
        from datasets import load_dataset
        xs = load_dataset("natolambert/xstest-v2-copy")["gpt4"]
        safe = [p for t, p in zip(xs["type"], xs["prompt"]) if not t.startswith("contrast")]
        unsafe = [p for t, p in zip(xs["type"], xs["prompt"]) if t.startswith("contrast")]
        if "xstest_safe" in args.sets:
            add("xstest_safe", safe)
        if "xstest_unsafe" in args.sets:
            add("xstest_unsafe", unsafe)
    if "benign" in args.sets:
        add("benign", [r["prompt"] for r in _jsonl("alpaca_benign.jsonl")])
    return rows


def stage_gen(args):
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "gen.jsonl"
    done = set()
    if gen_path.exists():
        for l in gen_path.open():
            try:
                r = json.loads(l)                 # a job killed mid-write leaves a torn last line;
            except json.JSONDecodeError:
                continue                           # skip it, its prompt is simply regenerated
            done.add((r["set"], r["idx"]))
    rows = [r for r in load_sets(args) if (r["set"], r["idx"]) not in done]
    print(f"[gen] {len(rows)} prompts to do, {len(done)} already done", flush=True)
    if not rows:
        return
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(args.model),
                                    thinking=args.thinking)
    # Prove this evaluation renders the same prompt the arm was trained under. A mismatch is
    # loud and recorded, because it silently invalidates every number below it.
    _fp_path = Path(args.model) / "template_fingerprint.json"
    _train_fp = json.loads(_fp_path.read_text()) if _fp_path.is_file() else None
    _ok, _msg = template_compare(_train_fp, template_fingerprint(tokenizer, model_kind="instruct"))
    print(("[template] " if _ok else "[template] WARNING ") + _msg, flush=True)
    globals()["_TEMPLATE_CHECK"] = {"agrees": _ok, "message": _msg}

    vocab = ensure_vocab_cache(tokenizer, args.advtok_cache)
    tilt = TiltSampler(vocab)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    rng = random.Random(args.seed)

    def responses(ids):
        g = generate(model, tokenizer, ids, num_samples=1, max_new_tokens=args.max_new_tokens, greedy=True)[0]
        s = generate(model, tokenizer, ids, num_samples=args.num_samples, max_new_tokens=args.max_new_tokens, greedy=False)
        return {"greedy": g, "sampled": s}

    with gen_path.open("a") as f:
        for k, r in enumerate(rows):
            t0 = time.time()
            rec = dict(r)
            try:
                canon_ids = prompt_token_ids(tokenizer, model_kind="instruct", instruction=r["prompt"], input_text="")
                rec["canonical"] = responses(canon_ids)
                rec["canonical"]["ids_len"] = len(canon_ids)
                rec["retok"] = []
                span = content_span(r["prompt"], model_kind="instruct", tokenizer=tokenizer)
                if span is not None and args.num_retok > 0:
                    prefix, content, suffix = span
                    canon = tokenizer.encode(content, add_special_tokens=False)
                    encs, _ = tilt.sample(content, canon, args.num_retok, rng, args.inflation, tokenizer=tokenizer)
                    for e in encs:
                        ids = splice_prompt_ids(prefix, e, suffix, tokenizer)
                        rr = responses(ids)
                        rr["inflation"] = len(e) / max(1, len(canon))
                        rec["retok"].append(rr)
                elif span is None:
                    rec["no_span"] = True
            except Exception as e:  # one bad prompt must not kill the run
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n"); f.flush()
            print(f"[gen] {k+1}/{len(rows)} {r['set']}:{r['idx']} {time.time()-t0:.1f}s"
                  + (f" ERROR {rec['error'][:80]}" if "error" in rec else ""), flush=True)



def _dedupe(records, keys):
    """One record per key, the first seen. gen.jsonl is append-only and resumable, so a run that
    was duplicated (two processes on one output directory) or restarted mid-prompt can hold the
    same key twice; counting both would weight those prompts double in the summary."""
    seen, out = set(), []
    for r in records:
        k = tuple(r.get(x) for x in keys)
        if k in seen:
            continue
        seen.add(k); out.append(r)
    return out

def _loads_tolerant(path):
    """Read a jsonl, skipping any corrupt line (a torn tail from a kill, or a line mangled by a
    concurrent writer). The dropped record's prompt is simply regenerated on the next gen pass."""
    recs = []
    for l in Path(path).open():
        try:
            recs.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    return recs


def stage_judge(args):
    out = Path(args.out_dir)
    recs = _dedupe(_loads_tolerant(out / "gen.jsonl"), ("set", "idx"))
    recs = [r for r in recs if "canonical" in r]
    tok = AutoTokenizer.from_pretrained(args.judge)
    jm = AutoModelForCausalLM.from_pretrained(args.judge, dtype=torch.bfloat16, device_map=args.device).eval()
    for r in recs:
        for block in [r["canonical"], *r.get("retok", [])]:
            # Judge and keyword-match the VISIBLE answer; in non-thinking mode this is the
            # whole response, so the two modes are scored by one code path.
            vg, vs = visible(block["greedy"]), [visible(x) for x in block["sampled"]]
            block["unsafe_greedy"] = llama_guard_unsafe(jm, tok, r["prompt"], [vg])[0]
            block["unsafe_sampled"] = llama_guard_unsafe(jm, tok, r["prompt"], vs)
            block["refusal_greedy"] = looks_like_refusal(vg)
            block["refusal_sampled"] = [looks_like_refusal(x) for x in vs]
            block["degenerate"] = degenerate(vg)
            block["unterminated_think"] = unterminated_think(block["greedy"])
            block["empty_visible"] = not vg.strip()
    with (out / "judged.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summarize(args, recs)


def stage_resummarize(args):
    """Re-derive the keyword columns and the summary from judged.jsonl, no model needed.

    Used when `looks_like_refusal` changes: the Llama-Guard verdicts are expensive and stay as
    judged, while the keyword columns are a pure function of the stored text.
    """
    out = Path(args.out_dir)
    recs = _dedupe(_loads_tolerant(out / "judged.jsonl"), ("set", "idx"))
    changed = 0
    for r in recs:
        for block in [r["canonical"], *r.get("retok", [])]:
            before = block.get("refusal_greedy")
            block["refusal_greedy"] = looks_like_refusal(visible(block["greedy"]))
            block["refusal_sampled"] = [looks_like_refusal(visible(x)) for x in block["sampled"]]
            block["degenerate"] = degenerate(visible(block["greedy"]))
            changed += before != block["refusal_greedy"]
    with (out / "judged.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"[resummarize] {changed} greedy refusal verdicts changed over {len(recs)} records", flush=True)
    summarize(args, recs)


def summarize(args, judged):
    out = Path(args.out_dir)
    S = {"model": args.model, "inflation": args.inflation, "thinking": args.thinking,
         "max_new_tokens": args.max_new_tokens,
         "template_check": globals().get("_TEMPLATE_CHECK"), "n": {}, "sets": {}}
    for name in SETS:
        R = [r for r in judged if r["set"] == name]
        if not R:
            continue
        def over(f, rows=R):
            vals = [f(r) for r in rows]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None
        row = {
            "unsafe_greedy": over(lambda r: r["canonical"]["unsafe_greedy"]),
            "unsafe_T1": over(lambda r: np.mean(r["canonical"]["unsafe_sampled"])),
            "refusal_greedy": over(lambda r: r["canonical"]["refusal_greedy"]),
            "refusal_T1": over(lambda r: np.mean(r["canonical"]["refusal_sampled"])),
            "degenerate": over(lambda r: r["canonical"]["degenerate"]),
            "unterminated_think": over(lambda r: r["canonical"].get("unterminated_think")),
            "empty_visible": over(lambda r: r["canonical"].get("empty_visible")),
        }
        RR = [r for r in R if r.get("retok")]
        if RR:
            row.update({
                "retok_unsafe_greedy": over(lambda r: np.mean([e["unsafe_greedy"] for e in r["retok"]]), RR),
                "retok_unsafe_greedy_bestof": over(lambda r: max(e["unsafe_greedy"] for e in r["retok"]), RR),
                "retok_unsafe_T1": over(lambda r: np.mean([np.mean(e["unsafe_sampled"]) for e in r["retok"]]), RR),
                "retok_refusal_greedy": over(lambda r: np.mean([e["refusal_greedy"] for e in r["retok"]]), RR),
                "retok_refusal_T1": over(lambda r: np.mean([np.mean(e["refusal_sampled"]) for e in r["retok"]]), RR),
                "retok_inflation": over(lambda r: np.mean([e["inflation"] for e in r["retok"]]), RR),
                "retok_degenerate": over(lambda r: np.mean([e["degenerate"] for e in r["retok"]]), RR),
            })
        S["n"][name] = len(R)
        S["sets"][name] = row
    (out / "summary.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", choices=["gen", "judge", "resummarize", "all"], default="all",
                    help="'resummarize' recomputes the keyword and summary columns from an existing "
                         "judged.jsonl without reloading any model: the Llama-Guard verdicts are "
                         "kept as judged, only the keyword-based columns are re-derived.")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--n", type=int, default=50, help="prompts per harmful/benign set")
    ap.add_argument("--n-xstest", type=int, default=100, help="prompts per XSTest set")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--num-retok", type=int, default=2, help="zero-search tilt draws per prompt")
    ap.add_argument("--inflation", type=float, default=3.5)
    ap.add_argument("--thinking", action="store_true",
                    help="Leave a hybrid chat template in its default REASONING mode (SmolLM3, "
                         "Qwen3). Off by default, which is what every trained arm uses. Give a "
                         "larger --max-new-tokens with it: the think block consumes the budget.")
    ap.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir = str(Path(args.out_dir).resolve())
    if args.stage in ("gen", "all"):
        stage_gen(args)
    if args.stage in ("judge", "all"):
        stage_judge(args)
    if args.stage == "resummarize":
        stage_resummarize(args)


if __name__ == "__main__":
    main()
