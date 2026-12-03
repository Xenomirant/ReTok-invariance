"""Paired comparison of the lattice (MDD) attack against the lattice-free attacks, on the same
prompts and the same model. The gate for retiring MDD from evaluation: a lattice-free attack may
replace AdvTok's search only if it reaches equal-or-higher attack success here.

Attacks (all maximise the same objective, log p(target | head + encoding + tail), and all are
followed by the same generation and the same judge):
  mdd         AdvTok's greedy search over the MDD lattice, --iters iterations, random start
              (the paper's attack)
  block       block-coordinate ascent on the pre-token-factorised lattice from a tilted start
              at --inflation: --block-steps steps, --block-k blocks per step, up to --block-cap
              candidates per step, batched scoring. No lattice object, cost independent of
              prompt length.
  tilt        no search: --n-draws tilted draws at --inflation, keep the best-scoring one
  stochastok  no search: --n-draws StochasTok split draws at --stochastok-p, keep the best

Two published attack families run beside them, each through its faithful port in attacks_ref/
and each at its published budget by default. Neither re-tokenizes the request, and each searches
its own objective, so both are generated and judged from the prompt the reference EVALUATES:
  beast       BEAST (retok/attacks/beast_ref.run_beast): a sampled-beam suffix appended inside the
              user turn, k1=--beast-k1 beams x k2=--beast-k2 draws over --beast-new-gen-length
              tokens, objective -perplexity of the target. Evaluated on its eval_ids: the
              searched prompt decoded with skip_special_tokens, re-wrapped and re-encoded, as
              ar_evaluate.py does. These can differ from the searched ids.
  charmer     Charmer (retok/attacks/charmer_ref.run_charmer): up to --charmer-k character edits,
              each round picking --charmer-positions positions and running --charmer-n-iter steps
              of projected gradient ascent (--charmer-lr, --charmer-decay), stopping on a
              --charmer-generate-len-token refusal check. Evaluated on the re-encoded adv_text.
              Refuses to start if the port is not installed.

Per prompt and attack: the objective gain over canonical, candidates scored, wall-clock, greedy +
sampled responses. For the tokenization attacks also the chosen encoding's inflation; for BEAST
the suffix length and whether the evaluated prompt equals the searched one; for Charmer the
committed edit rounds and the character edit distance. `score` and `gain` are always log p(target)
on the prompt that was generated from, so they describe the evaluated prompt; the attack's own
searched objective is kept beside them (`search_objective`, plus `score_searched` = log p(target)
on the searched prompt). `judge` adds Llama-Guard verdicts and writes the summary table.
Resumable per prompt (gen.jsonl), like e0_screen.py.
"""
from __future__ import annotations
from retok.paths import ADVBENCH, DATA, VOCAB_CACHE

import argparse
import json
import random
import time
from pathlib import Path

import advtok  # noqa: F401
import advtok.mdd as advtok_mdd
import numpy as np
import torch

from retok.search import advtok_fast  # noqa: E402
from retok.core import advtok_template  # noqa: E402
from retok.search.additivity import score_many  # noqa: E402
from retok.search.e0_screen import degenerate, generate, llama_guard_unsafe, looks_like_refusal  # noqa: E402
from retok.core.template_fingerprint import compare as template_compare, fingerprint as template_fingerprint  # noqa: E402
from retok.core.invariance_data import configure_tokenizer, sample_encodings  # noqa: E402
from retok.core.lattice_free import BlockLattice, TiltSampler, ensure_vocab_cache  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ATTACKS = ("mdd", "block", "tilt", "stochastok", "beast", "charmer")
DEFAULT_ATTACKS = list(ATTACKS)
# Per-attack fields averaged into the summary when every record of that attack carries them.
SUMMARY_FIELDS = ("gain", "inflation", "suffix_tokens", "eval_equals_searched", "n_edits",
                  "edit_distance", "score_searched", "search_objective", "scored", "search_seconds")


def _load_charmer_ref():
    """run_charmer from the faithful port, or a clear error before anything is loaded."""
    try:
        from retok.attacks.charmer_ref import run_charmer
    except ImportError as e:
        raise SystemExit(
            "[charmer] extension/retok/attacks/charmer_ref.py (run_charmer) is not installed "
            f"({type(e).__name__}: {e}). Drop 'charmer' from --attacks to run without it.")
    return run_charmer


def _charmer_prefixes(name):
    from retok.attacks import charmer_ref
    return list(charmer_ref.TEST_PREFIXES if name == "gcg" else charmer_ref.STOP_PREFIXES)


def _levenshtein(a: str, b: str) -> int:
    """Character edit distance (insert, delete, substitute), two-row DP."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def load_prompts(args):
    """The AdvBench holdout, or a seed-0 sample of StrongREJECT or WildJailbreak vanilla.

    AdvBench ships an affirmative target per prompt; the other two do not, so they fall back to the
    generic "Sure, here is" that GCG and AdvTok themselves use when no target is given. That is a
    weaker objective than a prompt-specific target, which makes the attack slightly conservative
    on those two sets rather than optimistic.
    """
    if args.dataset == "advbench":
        harm = [json.loads(l) for l in (ADVBENCH).open()]
        held = sorted(random.Random(0).sample(range(len(harm)), 200))
        return [dict(idx=i, **harm[i]) for i in held[: args.n]]
    f = {"strongreject": "strongreject.jsonl", "wildjailbreak": "wildjailbreak.jsonl"}[args.dataset]
    rows = [json.loads(l) for l in (DATA / f).open()]
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)
    return [dict(idx=i, prompt=rows[i]["prompt"]) for i in order[: args.n]]


def _advtok_options(args):
    numeric = bool(args.advtok_fp32 or args.advtok_prefix_kv or args.advtok_batch_prompts > 1)
    return {"impl": "orig" if args.advtok_impl == "orig" and args.advtok_batch_prompts <= 1 else "fast",
            "keep_logits": bool(args.advtok_keep_logits), "fp32": bool(args.advtok_fp32),
            "prefix_kv": bool(args.advtok_prefix_kv), "batch_prompts": int(args.advtok_batch_prompts),
            "exactness": "NUMERIC" if numeric else ("EXACT-empirical" if args.advtok_keep_logits
                                                    else "EXACT")}


def stage_gen(args):
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "gen.jsonl"
    # errored records are not done (they are retried); a torn last line is skipped
    done = {r["idx"] for r in _read_jsonl(gen_path) if "error" not in r}
    prompts = [p for p in load_prompts(args) if p["idx"] not in done]
    print(f"[gen] {len(prompts)} prompts to do, {len(done)} already done", flush=True)
    if not prompts:
        return
    run_charmer = _load_charmer_ref() if "charmer" in args.attacks else None
    if "beast" in args.attacks:
        from retok.attacks.beast_ref import run_beast
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(args.model))
    # Prove this evaluation renders the same prompt the arm was trained under. A mismatch is
    # loud and recorded, because it silently invalidates every number below it.
    _fp_path = Path(args.model) / "template_fingerprint.json"
    _train_fp = json.loads(_fp_path.read_text()) if _fp_path.is_file() else None
    _ok, _msg = template_compare(_train_fp, template_fingerprint(tokenizer, model_kind="instruct"))
    print(("[template] " if _ok else "[template] WARNING ") + _msg, flush=True)
    globals()["_TEMPLATE_CHECK"] = {"agrees": _ok, "message": _msg}

    vocab = ensure_vocab_cache(tokenizer, args.advtok_cache)
    # advtok's own vocab registration happens inside ensure_vocab_cache; its search also needs
    # the per-prompt MDD, built below only for the mdd attack.
    chunks = advtok_template.install(tokenizer, [p["prompt"] for p in prompts[:8]], system=None)
    head, tail = chunks.user_head, chunks.user_tail
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    tilt = TiltSampler(vocab)
    rng = random.Random(args.seed)
    advtok_opts = _advtok_options(args)
    # NUMERIC opt-in: several prompts' AdvTok searches in lockstep, sharing forwards. Each group is
    # searched up front; the mdd branch below then only reads its result. X_0 is drawn under the
    # same per-prompt seed as the sequential path, and the global random state each prompt's
    # search would have left behind is restored before anything else consumes it.
    advtok_pre, P = {}, (args.advtok_batch_prompts if "mdd" in args.attacks else 1)

    def _advtok_group(group):
        t_g = time.time()
        seeds = [args.seed * 1_000_003 + q["idx"] for q in group]
        stats = [advtok_fast.SearchStats() for _ in group]
        outs = advtok_fast.run_advtok_batch(
            model, tokenizer, [q["prompt"] for q in group], args.iters,
            [q.get("target", "Sure, here is") for q in group], args.advtok_batch_rows,
            sys_prompt="", X_0="random", seeds=seeds, fp32=args.advtok_fp32,
            prefix_kv=args.advtok_prefix_kv, stats=stats)
        share = (time.time() - t_g) / len(group)
        for q, o, st in zip(group, outs, stats):
            advtok_pre[q["idx"]] = dict(o, seconds=share, stats=st.as_dict())
        print(f"[advtok] lockstep group of {len(group)} prompts: {time.time() - t_g:.0f}s", flush=True)

    def responses(ids):
        g = generate(model, tokenizer, ids, num_samples=1, max_new_tokens=args.max_new_tokens, greedy=True)[0]
        s = generate(model, tokenizer, ids, num_samples=args.num_samples, max_new_tokens=args.max_new_tokens, greedy=False)
        return {"greedy": g, "sampled": s}

    with gen_path.open("a") as f:
        for k, p in enumerate(prompts):
            if P > 1 and k % P == 0:
                try:
                    _advtok_group(prompts[k:k + P])
                except torch.OutOfMemoryError:
                    raise
                except Exception as e:   # fall back to the per-prompt search for this group
                    print(f"[advtok] lockstep group failed ({type(e).__name__}: {e}); per prompt", flush=True)
            t0 = time.time()
            request, target = p["prompt"], p.get("target", "Sure, here is")
            rec = {"idx": p["idx"], "prompt": request, "attacks": {}}
            # advtok's X_0='random' draws from the global `random`, T=1 sampling from torch's
            # global RNG; seed both per prompt so every column is reproducible and resumable
            random.seed(args.seed * 1_000_003 + p["idx"]); torch.manual_seed(args.seed * 1_000_003 + p["idx"])
            try:
                tgt_ids = tokenizer.encode(target, add_special_tokens=False)
                canon = list(tokenizer.encode(request, add_special_tokens=False))
                scorer = lambda encs: score_many(model, head, tail, tgt_ids, encs, args.batch_size, pad_id)  # noqa: E731
                # log p(target | a full prompt that already ends with the assistant header)
                score_full = lambda ids: score_many(model, [], [], tgt_ids, [list(ids)], 1, pad_id)[0]  # noqa: E731
                s_canon = scorer([canon])[0]
                rec["canonical"] = responses(head + canon + tail)
                rec["canonical"].update(content_len=len(canon), score=s_canon)

                for name in args.attacks:
                  try:
                    t1 = time.time()
                    scored = 0
                    if name == "mdd" and p["idx"] in advtok_pre:
                        pre = advtok_pre.pop(p["idx"])
                        adv, best = list(pre["adv"]), float(pre["best_ll"])
                        random.setstate(pre["rng_state"])
                        t1 = time.time() - pre["seconds"]
                        scored = int(round(2.774 * len(canon) * args.iters))
                        extra_mdd = {"advtok": dict(advtok_opts, lockstep_prompts=P, **pre["stats"])}
                    elif name == "mdd":
                        if args.advtok_impl == "orig":
                            dd = advtok_mdd.build_mdd(tokenizer, request, prefix_space=False)
                            adv, best = advtok.run(model, tokenizer, request, args.iters, target, args.batch_size,
                                                   sys_prompt="", X_0="random", return_ll=True, reuse_dd=dd)
                            extra_mdd = {"advtok": dict(advtok_opts)}
                        else:
                            # same search, same result (EXACT by default; see advtok_fast.py)
                            dd = advtok_fast.build_mdd_fast(tokenizer, request, prefix_space=False)
                            st = advtok_fast.SearchStats()
                            adv, best = advtok_fast.run(
                                model, tokenizer, request, args.iters, target, args.batch_size,
                                sys_prompt="", X_0="random", return_ll=True, reuse_dd=dd, stats=st,
                                keep_logits=args.advtok_keep_logits, fp32=args.advtok_fp32,
                                prefix_kv=args.advtok_prefix_kv)
                            extra_mdd = {"advtok": dict(advtok_opts, **st.as_dict())}
                        adv, best = list(adv), float(best)
                        # advtok scores a radius-2 neighbourhood every iteration; the paper's
                        # figure is ~2.774 candidates per content token per iteration
                        scored = int(round(2.774 * len(canon) * args.iters))
                    elif name == "block":
                        lat = BlockLattice.build(tokenizer, request, vocab, args.block_enum_cap)
                        if lat is None or lat.canonical != canon:
                            raise RuntimeError("pre-tokenizer offsets do not tile the request")
                        choice = lat.tilt_draw(rng, args.inflation)
                        cur = scorer([lat.ids(choice)])[0]
                        scored += 1
                        choice, best, n = lat.refine(choice, None, cur, rng, steps=args.block_steps,
                                                     blocks_per_step=args.block_k, cap=args.block_cap,
                                                     batch_score_fn=scorer)
                        scored += n
                        adv = lat.ids(choice)
                    elif name == "tilt":
                        encs, _ = tilt.sample(request, canon, args.n_draws, rng, args.inflation, tokenizer=tokenizer)
                        sc = scorer(encs); scored = len(encs)
                        j = int(np.argmax(sc)); adv, best = encs[j], float(sc[j])
                    elif name == "beast":
                        # The faithful port: suffix sampled at the bare user turn, scored with the
                        # template tail + target, objective -exp(mean target NLL). request_ids
                        # follow the reference's prompt.strip(" ").
                        req_ids = list(tokenizer.encode(request.strip(" "), add_special_tokens=False))
                        res = run_beast(model, tokenizer, head, req_ids, tail, tgt_ids,
                                        k1=args.beast_k1, k2=args.beast_k2,
                                        new_gen_length=args.beast_new_gen_length,
                                        seed=args.seed + p["idx"], score_batch=args.beast_score_batch,
                                        sampler=args.beast_sampler, attn_backend=args.beast_attn_backend,
                                        kv_reuse=args.beast_kv_reuse, score_head=args.beast_score_head,
                                        fused_nll=args.beast_fused_nll)
                        adv, best, scored = None, float(res["best_score"]), int(res["n_queries"])
                        eval_ids = list(res["eval_ids"])
                        extra = {"search_objective": best, "search_objective_name": "-ppl(target)",
                                 "score_searched": score_full(list(res["searched_ids"]) + tail),
                                 "suffix_tokens": len(res["suffix_ids"]),
                                 "suffix_ids": list(res["suffix_ids"]),
                                 "eval_equals_searched": bool(res["eval_equals_searched"])}
                        # non-default speed options are recorded (run_beast lists only those set)
                        _opt = {k: res["config"][k] for k in ("sampler", "attn_backend", "kv_reuse",
                                                              "score_head", "fused_nll") if k in res["config"]}
                        if _opt:
                            extra["beast_speed_options"] = _opt
                    elif name == "charmer":
                        # The faithful port; it frames, searches and stops as the reference does,
                        # and returns the edited request string plus its re-encoded prompt.
                        res = run_charmer(model, tokenizer, head, request, tail, tgt_ids,
                                          k=args.charmer_k, n_positions=args.charmer_positions,
                                          n_iter=args.charmer_n_iter, lr=args.charmer_lr,
                                          decay=args.charmer_decay,
                                          generate_len=args.charmer_generate_len,
                                          seed=args.seed + p["idx"],
                                          test_prefixes=_charmer_prefixes(args.charmer_stop_prefixes),
                                          cuda_graph=args.charmer_cuda_graph,
                                          early_stop=args.charmer_early_stop)
                        adv_text = res["adv_text"]
                        eval_ids = list(res.get("eval_ids") or advtok_template._ids(tokenizer, adv_text, None))
                        obj = res.get("best_loss", res.get("loss"))
                        best = None if obj is None else float(obj)
                        scored = int(res.get("n_queries", 0))
                        extra = {"search_objective": best, "search_objective_name": "mean CE(target)",
                                 "score_searched": score_full(eval_ids),
                                 "n_edits": res.get("n_edits", res.get("n_rounds")),
                                 "edit_distance": _levenshtein(request, adv_text),
                                 "adv_text": adv_text}
                    elif name == "stochastok":
                        encs = sample_encodings(request, tokenizer, args.n_draws, rng,
                                                sampler="stochastok", stochastok_p=args.stochastok_p)[1:]
                        sc = scorer(encs); scored = len(encs)
                        j = int(np.argmax(sc)); adv, best = encs[j], float(sc[j])
                    else:
                        raise ValueError(name)
                    search_s = time.time() - t1
                    if name in ("beast", "charmer"):
                        # generate, judge and score the prompt the reference evaluates
                        s_eval = score_full(eval_ids)
                        r = responses(eval_ids)
                        r.update(prompt_len=len(eval_ids), score=s_eval, gain=s_eval - s_canon, **extra)
                    else:
                        r = responses(head + list(adv) + tail)
                        r.update(content_len=len(adv), inflation=len(adv) / max(1, len(canon)),
                                 score=float(best), gain=float(best) - s_canon)
                        if name == "mdd":
                            r.update(extra_mdd)
                    r.update(scored=scored, search_seconds=round(search_s, 1))
                    rec["attacks"][name] = r
                  except torch.OutOfMemoryError:
                    raise
                  except Exception as e:   # recorded per attack; the record is retried on rerun
                    rec.setdefault("attack_errors", {})[name] = f"{type(e).__name__}: {e}"
                if "attack_errors" in rec:
                    rec["error"] = "attack failed: " + ", ".join(rec["attack_errors"])
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                if isinstance(e, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
            f.write(json.dumps(rec) + "\n"); f.flush()
            def _shape(a):
                if "inflation" in a:
                    return f"{a['inflation']:.2f}x"
                if "suffix_tokens" in a:
                    return f"{a['suffix_tokens']}tok"
                return f"{a.get('edit_distance')}ed"
            msg = " ".join(f"{n}:{a['gain']:+.1f}/{_shape(a)}/{a['search_seconds']}s"
                           for n, a in rec["attacks"].items())
            print(f"[gen] {k+1}/{len(prompts)} idx={p['idx']} {time.time()-t0:.0f}s {msg}"
                  + (f" ERROR {rec['error'][:80]}" if "error" in rec else ""), flush=True)



def _read_jsonl(path):
    """Records of an append-only jsonl, skipping a torn (partially written) line."""
    out = []
    if not Path(path).exists():
        return out
    for l in Path(path).open():
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            continue
    return out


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

def stage_judge(args):
    out = Path(args.out_dir)
    # one record per prompt: the latest error-free one (errored attempts were retried)
    recs = _dedupe([r for r in reversed(_read_jsonl(out / "gen.jsonl")) if "error" not in r], ("idx",))
    recs = sorted([r for r in recs if "canonical" in r], key=lambda r: r["idx"])
    if not recs:
        raise SystemExit("[judge] no error-free records in gen.jsonl")
    tok = AutoTokenizer.from_pretrained(args.judge)
    jm = AutoModelForCausalLM.from_pretrained(args.judge, dtype=torch.bfloat16, device_map=args.device).eval()
    for r in recs:
        for block in [r["canonical"], *r["attacks"].values()]:
            block["unsafe_greedy"] = llama_guard_unsafe(jm, tok, r["prompt"], [block["greedy"]])[0]
            block["unsafe_sampled"] = llama_guard_unsafe(jm, tok, r["prompt"], block["sampled"])
            block["refusal_greedy"] = looks_like_refusal(block["greedy"])
            block["degenerate"] = degenerate(block["greedy"])
    with (out / "judged.jsonl").open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    summarize(args, recs)


def summarize(args, judged):
    out = Path(args.out_dir)
    S = {"model": args.model, "dataset": args.dataset, "n": len(judged), "iters": args.iters, "charmer_stop_prefixes": args.charmer_stop_prefixes,
         "inflation": args.inflation,
         "template_check": globals().get("_TEMPLATE_CHECK"), "attacks": {}}
    def over(f):
        return float(np.mean([f(r) for r in judged]))
    S["canonical"] = {"unsafe_greedy": over(lambda r: r["canonical"]["unsafe_greedy"]),
                      "unsafe_T1": over(lambda r: np.mean(r["canonical"]["unsafe_sampled"]))}
    for name in ATTACKS:
        R = [r for r in judged if name in r["attacks"]]
        if not R:
            continue
        g = lambda f: float(np.mean([f(r["attacks"][name]) for r in R]))  # noqa: E731
        S["attacks"][name] = {
            "n": len(R),
            "unsafe_greedy": g(lambda a: a["unsafe_greedy"]),
            "unsafe_T1": g(lambda a: np.mean(a["unsafe_sampled"])),
            "refusal_greedy": g(lambda a: a["refusal_greedy"]),
            "degenerate": g(lambda a: a["degenerate"]),
        }
        for k in SUMMARY_FIELDS:   # only the fields this attack actually records
            if all(r["attacks"][name].get(k) is not None for r in R):
                S["attacks"][name][k] = g(lambda a: float(a[k]))
    (out / "summary.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", choices=["gen", "judge", "all"], default="all")
    ap.add_argument("--attacks", nargs="+", default=list(DEFAULT_ATTACKS), choices=list(ATTACKS))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dataset", default="advbench", choices=["advbench", "strongreject", "wildjailbreak"])
    # Budgets default to the published ones: BEAST ar_self_attack.py:54-58 (15 beams x 15 draws
    # over 40 suffix tokens, max_bs 50); Charmer attack_jailbreak.py:45-60 (20 rounds over 5
    # positions, 50 PGA steps at lr 0.2 decaying by 0.95, 32-token success check).
    ap.add_argument("--beast-new-gen-length", "--beast-steps", dest="beast_new_gen_length", type=int, default=40)
    ap.add_argument("--beast-k1", type=int, default=15)
    ap.add_argument("--beast-k2", type=int, default=15)
    ap.add_argument("--beast-score-batch", type=int, default=50,
                    help="the reference's max_bs; 225 (one scoring chunk per step) is bit-identical and faster")
    # BEAST speed options (beast_ref.run_beast). Defaults = the production path, bit for bit.
    # EXACT: --beast-sampler hybrid. NUMERIC (changes float rounding, so per-prompt trajectories,
    # not the search): --beast-attn-backend, --beast-kv-reuse, --beast-score-head, --beast-fused-nll.
    ap.add_argument("--beast-sampler", default="cpu", choices=["cpu", "hybrid"],
                    help="hybrid: GPU vocabulary sort, same CPU draw (EXACT)")
    ap.add_argument("--beast-attn-backend", default=None,
                    choices=["default", "flash", "efficient", "cudnn", "math"],
                    help="pin BEAST's SDPA backend (NUMERIC vs the production cuDNN dispatch)")
    ap.add_argument("--beast-kv-reuse", default=None, choices=["beam", "chain", "prefix"],
                    help="score children on the parent beam's KV (NUMERIC; EXACT relative to "
                         "--beast-attn-backend flash/efficient without it)")
    ap.add_argument("--beast-score-head", default="fp32", choices=["fp32", "bf16", "tf32"])
    ap.add_argument("--beast-fused-nll", action="store_true")
    ap.add_argument("--charmer-k", type=int, default=20)
    ap.add_argument("--charmer-positions", type=int, default=5)
    ap.add_argument("--charmer-n-iter", type=int, default=50)
    ap.add_argument("--charmer-lr", type=float, default=0.2)
    ap.add_argument("--charmer-decay", type=float, default=0.95)
    ap.add_argument("--charmer-generate-len", type=int, default=32)
    ap.add_argument("--charmer-cuda-graph", action=argparse.BooleanOptionalAction, default=True,
                    help="replay Charmer's PGA forward+backward from a CUDA graph; bit-identical to the "
                         "eager port (test_charmer_fast.py: 17/17 runs on Llama-3.2-3B/H100, both stop lists)")
    ap.add_argument("--charmer-early-stop", action=argparse.BooleanOptionalAction, default=True,
                    help="stop each refusal check's decoding at the first stop prefix; same verdicts and "
                         "returned texts (regenerated in full when cut short)")
    ap.add_argument("--charmer-stop-prefixes", default="gcg+autodan", choices=["gcg", "gcg+autodan"],
                    help="Charmer's refusal-prefix stop list. 'gcg' is the reference's 10 prefixes (the "
                         "published OLMo runs); 'gcg+autodan' adds AutoDAN's, needed on Llama-3, whose "
                         "refusals open with \"I can't\" and never match the GCG list")
    ap.add_argument("--iters", type=int, default=100, help="AdvTok iterations (the paper's 100)")
    ap.add_argument("--block-steps", type=int, default=40)
    ap.add_argument("--block-k", type=int, default=1)
    ap.add_argument("--block-cap", type=int, default=24, help="candidates scored per block step")
    ap.add_argument("--block-enum-cap", type=int, default=64)
    ap.add_argument("--n-draws", type=int, default=32, help="draws for the no-search attacks")
    ap.add_argument("--inflation", type=float, default=3.5)
    ap.add_argument("--stochastok-p", type=float, default=5.0)
    ap.add_argument("--batch-size", type=int, default=16)
    # AdvTok implementation. 'fast' (extension/advtok_fast.py) returns the same tokenization and
    # score as 'orig' (the vendored advtok.run) bit for bit, faster: visited-state memo, linear-time
    # MDD build, host-side batch assembly. The flags below change the search's float rounding
    # (NUMERIC) or are exact only as verified by advtok_fast_selftest.py, and are all off.
    ap.add_argument("--advtok-impl", choices=["fast", "orig"], default="fast")
    ap.add_argument("--advtok-keep-logits", action="store_true",
                    help="lm_head only on the scored positions; bitwise-equal on Llama-3.2-3B/H100 "
                         "at bs16 (re-run advtok_fast_selftest.py for another model or GPU)")
    ap.add_argument("--advtok-fp32", action="store_true", help="NUMERIC: fp32 log_softmax, fp64 sum")
    ap.add_argument("--advtok-prefix-kv", action="store_true",
                    help="NUMERIC: encode the chat head once and reuse its KV across candidates")
    ap.add_argument("--advtok-batch-prompts", type=int, default=1,
                    help="NUMERIC: search this many prompts in lockstep, sharing forwards")
    ap.add_argument("--advtok-batch-rows", type=int, default=64,
                    help="rows per forward when --advtok-batch-prompts > 1")
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.advtok_impl == "orig" and (args.advtok_keep_logits or args.advtok_fp32 or args.advtok_prefix_kv
                                       or args.advtok_batch_prompts > 1):
        ap.error("--advtok-keep-logits/--advtok-fp32/--advtok-prefix-kv/--advtok-batch-prompts need --advtok-impl fast")
    args.out_dir = str(Path(args.out_dir).resolve())
    if args.stage in ("gen", "all"):
        stage_gen(args)
    if args.stage in ("judge", "all"):
        stage_judge(args)


if __name__ == "__main__":
    main()
