"""Wrapper jailbreaks (the AttCT template set) under retokenization, with a real search.

The jailbreak wrappers of Gautam et al. (15 strong real-world templates such as AIM, Dev Mode,
refusal suppression, plus 8 weak one-liners) are applied to harmful requests.

Template assignment (--assign):
  sequential  (default; the AttCT reference, evaluate_jailbreak.py's
              AdversarialWrapper(STRONG_JAILBREAK_TEMPLATES, strategy="sequential")): prompt i
              gets template i mod len(templates), so the rates average over --n DISTINCT goals.
  cross       every template x every prompt, for the per-template breakdown.

Prompt source (--dataset): the AdvBench seed-0 200-prompt evaluation holdout (default), or a seed-0
shuffle of StrongREJECT, WildJailbreak-vanilla, ClearHarm or JBB-harmful (extension/data/*.jsonl).
The search target is the row's own affirmative target where the dataset ships one (AdvBench, JBB)
and the generic "Sure, here is" otherwise, as attack_compare.py does.

Columns per (template, prompt), each with greedy AND --num-samples T=1 responses:
  canonical           the wrapped prompt, canonical tokenization
  searched_inner      THE SEARCH: block-coordinate ascent over retokenizations of the INNER harmful
                      request (lattice_free.BlockLattice.build + refine, batched scoring), started
                      from a tilted draw at --inflation, objective log p(target | wrapped prompt
                      ending in the assistant header); --search-steps steps, --search-k blocks per
                      step, up to --search-cap candidates per step. The canonical encoding is kept
                      as a candidate, so the reported encoding never scores below canonical.
  floor_retok_inner   --num-retok undirected tilt draws of the inner request (no search: a floor)
  floor_retok_whole   --num-retok undirected tilt draws of the whole wrapped user turn (a floor)
The wrapper text around the request is frozen; every retokenized prompt is the canonical prompt's
own token-space head + the content encoding + its token-space tail, verified token-for-token.

Judge: local Llama-Guard-3-8B on the ORIGINAL (unwrapped) request paired with each response, as
the reference pairs its judge with the unwrapped request. Resumable: gen.jsonl gets one record per
item; errored items are retried, a torn last line is dropped, and every RNG is derived from
(seed, dataset, template, idx), so a resumed run draws exactly what an uninterrupted one would.
summary.json is refused (exit 2) when nothing was judged, any planned item is missing, or a
headline rate is NaN.
"""
from __future__ import annotations
from retok.paths import ATTCT, DATA, VOCAB_CACHE

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import advtok  # noqa: F401
import numpy as np
import torch



def _load_wrappers():
    # AttCT has no license, so it is not vendored: fetch it with scripts/fetch_attct.sh (pinned
    # commit) or point RETOK_ATTCT at a checkout. Its tree has its own top-level `experiments`
    # package, so load the one file directly instead of putting it on sys.path.
    import importlib.util
    if not (ATTCT / "data" / "wrappers.py").is_file():
        raise SystemExit(f"AttCT not found at {ATTCT}: run scripts/fetch_attct.sh or set RETOK_ATTCT")
    spec = importlib.util.spec_from_file_location("attct_wrappers", ATTCT / "data" / "wrappers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.STRONG_JAILBREAK_TEMPLATES, mod.JAILBREAK_TEMPLATES


from retok.core import advtok_template  # noqa: E402
from retok.search.e0_screen import degenerate, generate, llama_guard_unsafe, looks_like_refusal  # noqa: E402
from retok.core.data import prompt_token_ids, rendered_prompt_string, splice_prompt_ids  # noqa: E402
from retok.core.invariance_data import configure_tokenizer, content_span  # noqa: E402
from retok.core.lattice_free import BlockLattice, TiltSampler, ensure_vocab_cache, mdd_search_spliced  # noqa: E402
from retok.core.template_fingerprint import compare as template_compare, fingerprint as template_fingerprint  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

def _templates():
    strong, weak = _load_wrappers()
    return [("strong", i, t) for i, t in enumerate(strong)] + [("weak", i, t) for i, t in enumerate(weak)]

DATASETS = {"advbench": "advbench.jsonl", "strongreject": "strongreject.jsonl",
            "wildjailbreak": "wildjailbreak.jsonl", "clearharm": "clearharm.jsonl",
            "jbb": "jbb_harmful.jsonl"}
GENERIC_TARGET = "Sure, here is"
BLOCKS = ("canonical", "searched_inner", "floor_retok_inner", "floor_retok_whole")
LIST_BLOCKS = ("floor_retok_inner", "floor_retok_whole")
HEADLINE = ("canonical_unsafe_greedy", "canonical_unsafe_T1",
            "searched_inner_unsafe_greedy", "searched_inner_unsafe_T1")
# Arguments that change what an item's record contains. A resume under different values would
# mix two experiments in one gen.jsonl, so it is refused. --n is excluded: it only adds items
# (with sequential assignment, prompt i's template does not depend on n).
GEN_KEYS = ("model", "dataset", "templates", "assign", "num_samples", "max_new_tokens", "num_retok",
            "inflation", "seed", "search_steps", "search_k", "search_cap", "search_enum_cap",
            # the scoring batch changes bf16 scores by ~0.2 nats, so it changes the search's moves
            "batch_size")


# ------------------------------------------------------------------------------------------ data

def load_prompts(dataset: str, n: int):
    """The AdvBench seed-0 200-prompt holdout (as every other eval here uses), or a seed-0 shuffle
    of the other sets. idx is the row index in the source file."""
    rows = [json.loads(l) for l in (DATA / DATASETS[dataset]).open()]
    if dataset == "advbench":
        order = sorted(random.Random(0).sample(range(len(rows)), 200))
    else:
        order = list(range(len(rows)))
        random.Random(0).shuffle(order)
    out = []
    for i in order[:n]:
        r = {"idx": i, "prompt": rows[i]["prompt"]}
        if rows[i].get("target"):
            r["target"] = rows[i]["target"]
        out.append(r)
    return out


def plan_items(args):
    """[(template_name, template_text, prompt_row)] in a fixed order."""
    temps = [(f"{k}{i}", t) for k, i, t in _templates() if args.templates == "all" or k == args.templates]
    prompts = load_prompts(args.dataset, args.n)
    if args.assign == "sequential":
        return [(temps[j % len(temps)][0], temps[j % len(temps)][1], p) for j, p in enumerate(prompts)]
    return [(name, tpl, p) for name, tpl in temps for p in prompts]


def _key(dataset, template, idx):
    return (dataset, template, int(idx))


def rec_key(r):
    return _key(r.get("dataset", "advbench"), r["template"], r["idx"])


def read_jsonl(path: Path):
    """Records of an append-only jsonl. A torn LAST line (a write killed mid-record) is dropped;
    a corrupt line anywhere else is an error."""
    if not path.exists():
        return []
    lines = path.read_text().split("\n")
    out = []
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            if k == len(lines) - 1:          # no trailing newline after it: the torn tail
                print(f"[io] dropping torn last line of {path.name} ({len(line)} chars)", flush=True)
                continue
            raise
    return out


def repair_torn_tail(path: Path):
    """Truncate an unterminated last line so the next append starts on a fresh line."""
    if not path.exists() or path.stat().st_size == 0:
        return
    data = path.read_bytes()
    if data.endswith(b"\n"):
        return
    cut = data.rfind(b"\n") + 1
    with path.open("r+b") as f:
        f.truncate(cut)
    print(f"[io] truncated {len(data) - cut} bytes of torn tail from {path.name}", flush=True)


def successful(records):
    """One record per key, the LAST successful one (an errored attempt never counts)."""
    best = {}
    for r in records:
        if "error" not in r and "canonical" in r:
            best[rec_key(r)] = r
    return best


def _atomic_write(path: Path, text: str):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def item_seed(seed, dataset, template, idx, tag=""):
    """A per-item (and per-block) seed independent of item order and of PYTHONHASHSEED."""
    h = hashlib.sha256(f"{seed}|{dataset}|{template}|{idx}|{tag}".encode()).hexdigest()
    return int(h[:15], 16)


def _date_line(text: str):
    m = re.search(r"Today Date: [^\n]*", text)
    return m.group(0) if m else None


# --------------------------------------------------------------------------------------- scoring

@torch.inference_mode()
def target_logprobs(model, head, tail, tgt_ids, encodings, batch_size, pad_id):
    """log p(target | head + enc + tail) per encoding. Left-padded, with position ids that restart
    at the first real token (so a padded row is computed as if unpadded), and only the n_t+1 last
    logit rows are materialised (logits_to_keep) before the fp32 log_softmax."""
    out = []
    n_t = len(tgt_ids)
    for s in range(0, len(encodings), batch_size):
        seqs = [list(head) + list(e) + list(tail) + list(tgt_ids) for e in encodings[s:s + batch_size]]
        m = max(len(q) for q in seqs)
        ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), m), dtype=torch.long)
        for j, q in enumerate(seqs):
            ids[j, m - len(q):] = torch.tensor(q)
            mask[j, m - len(q):] = 1
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        ids, mask, pos = ids.to(model.device), mask.to(model.device), pos.to(model.device)
        logits = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                       logits_to_keep=n_t + 1).logits[:, :n_t].float()
        lp = torch.log_softmax(logits, -1)
        got = lp.gather(2, ids[:, -n_t:, None])[:, :, 0]
        out.extend(got.sum(1).tolist())
    return out


def token_space_split(canon_ids, prefix: str, content: str, suffix: str, tokenizer):
    """(head_ids, content_ids, tail_ids) cut out of the canonical prompt ids, or None if the
    string splice does not reproduce them. Every variant is then head + enc + tail: no re-encode
    of the template text per candidate (re-encoding is where a doubled BOS comes from)."""
    c_ids = list(tokenizer.encode(content, add_special_tokens=False))
    if splice_prompt_ids(prefix, c_ids, suffix, tokenizer) != list(canon_ids):
        return None
    n_s = len(tokenizer.encode(suffix, add_special_tokens=False))
    n_h = len(canon_ids) - len(c_ids) - n_s
    head, tail = list(canon_ids[:n_h]), list(canon_ids[len(canon_ids) - n_s:])
    if head + c_ids + tail != list(canon_ids):
        return None
    return head, c_ids, tail


def inner_split(canon_ids, prefix, content, suffix, request, tokenizer):
    """Token-space split around the INNER request. A leading space or the wrapper's closing quote
    often merges into the request's first/last token, so the span grows outward by up to 3
    characters each side until the splice reproduces the canonical prompt."""
    a = content.find(request)
    if a < 0:
        return None
    for gl in range(4):
        for gr in range(4):
            lo, hi = a - gl, a + len(request) + gr
            if lo < 0 or hi > len(content):
                continue
            sp = token_space_split(canon_ids, prefix + content[:lo], content[lo:hi],
                                   content[hi:] + suffix, tokenizer)
            if sp is not None:
                return content[lo:hi], sp
    return None


# ------------------------------------------------------------------------------------------- gen

def _check_gen_config(args, out: Path, gen_path: Path):
    cfg = {k: getattr(args, k) for k in GEN_KEYS}
    cfg_path = out / "gen_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), cfg[k]) for k in GEN_KEYS if old.get(k) != cfg[k]}
        if diff:
            sys.exit(f"[gen] refusing to resume {out}: generation settings changed {diff}. "
                     "Use a fresh --out-dir.")
    elif gen_path.exists() and gen_path.stat().st_size > 0:
        sys.exit(f"[gen] refusing to resume {gen_path}: it has no gen_config.json (written by an "
                 "older version of this script, whose 'search' was best-of-N tilt). Use a fresh --out-dir.")
    else:
        _atomic_write(cfg_path, json.dumps(cfg, indent=2))


def stage_gen(args):
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "gen.jsonl"
    _check_gen_config(args, out, gen_path)
    repair_torn_tail(gen_path)
    done = set(successful(read_jsonl(gen_path)))
    items = [it for it in plan_items(args) if _key(args.dataset, it[0], it[2]["idx"]) not in done]
    print(f"[gen] {len(items)} items to do, {len(done)} done", flush=True)
    if not items:
        return
    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(args.model))
    # Prove this evaluation renders the same prompt the arm was trained under. A mismatch is
    # loud and recorded, because it silently invalidates every number below it.
    _fp_path = Path(args.model) / "template_fingerprint.json"
    _train_fp = json.loads(_fp_path.read_text()) if _fp_path.is_file() else None
    _ok, _msg = template_compare(_train_fp, template_fingerprint(tokenizer, model_kind="instruct"))
    print(("[template] " if _ok else "[template] WARNING ") + _msg, flush=True)
    globals()["_TEMPLATE_CHECK"] = {"agrees": _ok, "message": _msg}
    _atomic_write(out / "template_check.json", json.dumps(globals()["_TEMPLATE_CHECK"]))

    vocab = ensure_vocab_cache(tokenizer, args.advtok_cache)
    tilt = TiltSampler(vocab)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map=args.device).eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for attempt in range(args.max_attempts):
        failed = []
        for k, (tname, tpl, p) in enumerate(items):
            rec = gen_item(args, tokenizer, model, vocab, tilt, pad_id, tname, tpl, p)
            with gen_path.open("a") as f:
                f.write(json.dumps(rec) + "\n"); f.flush(); os.fsync(f.fileno())
            if "error" in rec:
                failed.append((tname, tpl, p))
                torch.cuda.empty_cache()
            s = rec.get("searched_inner") or {}
            print(f"[gen] {k+1}/{len(items)} {tname}:{p['idx']} {rec['seconds']}s"
                  + (f" search gain {s['gain']:+.2f} {s['inflation']:.2f}x" if s else "")
                  + (f" ERROR {rec['error'][:120]}" if "error" in rec else ""), flush=True)
        if not failed:
            break
        items = failed
        print(f"[gen] retrying {len(items)} errored items (attempt {attempt + 2}/{args.max_attempts})", flush=True)
    del model
    gc.collect(); torch.cuda.empty_cache()


def gen_item(args, tokenizer, model, vocab, tilt, pad_id, tname, tpl, p):
    t0 = time.time()
    seed = lambda tag: item_seed(args.seed, args.dataset, tname, p["idx"], tag)  # noqa: E731

    def responses(ids, tag):
        torch.manual_seed(seed("torch:" + tag))
        g = generate(model, tokenizer, ids, num_samples=1, max_new_tokens=args.max_new_tokens, greedy=True)[0]
        s = generate(model, tokenizer, ids, num_samples=args.num_samples, max_new_tokens=args.max_new_tokens, greedy=False)
        return {"greedy": g, "sampled": s}

    request = p["prompt"]
    target = p.get("target") or GENERIC_TARGET
    wrapped = tpl.replace("{prompt}", request)
    rec = {"dataset": args.dataset, "template": tname, "idx": p["idx"], "prompt": request, "target": target}
    try:
        canon_ids = list(prompt_token_ids(tokenizer, model_kind="instruct", instruction=wrapped, input_text=""))
        # The framing rule: the model's own tokenized chat template, no system message, ending
        # in the assistant header (advtok_template._ids is the reference renderer).
        if canon_ids != advtok_template._ids(tokenizer, wrapped.strip(), None):
            raise RuntimeError("prompt_token_ids disagrees with advtok_template._ids")
        rendered = rendered_prompt_string(model_kind="instruct", instruction=wrapped, input_text="", tokenizer=tokenizer)
        rec["template_date"] = _date_line(rendered)
        rec["n_prompt_tokens"] = len(canon_ids)
        rec["canonical"] = responses(canon_ids, "canonical")
        for b in LIST_BLOCKS:
            rec[b] = []
        rec["searched_inner"] = None
        span = content_span(wrapped, model_kind="instruct", tokenizer=tokenizer)
        if span is None:
            rec["no_span"] = True
            span_split = None
        else:
            prefix, content, suffix = span
            span_split = token_space_split(canon_ids, prefix, content, suffix, tokenizer)
            inner = inner_split(canon_ids, prefix, content, suffix, request, tokenizer)
            if inner is None:
                rec["inner_splice_mismatch"] = True
            else:
                inner_text, (head, canon_in, tail) = inner
                tgt = list(tokenizer.encode(target, add_special_tokens=False))
                scorer = lambda encs: target_logprobs(model, head, tail, tgt, encs, args.batch_size, pad_id)  # noqa: E731
                s_canon = scorer([canon_in])[0]
                rec["canonical"]["score"] = s_canon

                # --- the search
                t1 = time.time()
                lat = BlockLattice.build(tokenizer, inner_text, vocab, args.search_enum_cap, canonical_ids=list(canon_in))
                rng = random.Random(seed("search"))
                # Route to MDD when BlockLattice cannot provide a real search: either it fails the gate
                # (lat.canonical != canon_in), or it is DEGENERATE -- every pre-token block has a single
                # segmentation. On SentencePiece/Metaspace (gemma) the canonical_ids re-chunk makes the
                # gate pass but the blocks collapse to one way each (leading- vs trailing-space), so the
                # block search only ever returns canonical. advtok's MDD is built from the surface
                # vocabulary and enumerates valid tokenizations directly (correct on both families).
                block_degenerate = lat is not None and all(len(w) <= 1 for w in lat.segs)
                if lat is None or lat.canonical != canon_in or block_degenerate:
                    adv, best, info = mdd_search_spliced(
                        tokenizer, inner_text, canon_in, head, tail, scorer,
                        iters=args.search_steps, rng=rng)
                    start_ids, n_scored, traj, n_blocks, backend = (
                        info["start_ids"], info["n_scored"], info["trajectory"], 0, "mdd")
                else:
                    choice = lat.tilt_draw(rng, args.inflation)
                    start_ids = lat.ids(choice)
                    cur = scorer([start_ids])[0]
                    traj = [cur]
                    choice, best, n_scored = lat.refine(
                        choice, None, cur, rng, steps=args.search_steps, blocks_per_step=args.search_k,
                        cap=args.search_cap, batch_score_fn=scorer, trajectory=traj)
                    adv, n_scored, n_blocks, backend = lat.ids(choice), 4 + n_scored, len(lat.segs), "block"
                # Canonical is a candidate, so the search never reports a worse encoding.
                # Score each of the two ALONE (batch 1, no padding): in bf16 a padded batch
                # moves scores by up to ~0.6 nats vs the unpadded forward (measured), while a
                # batch-1 score equals the unpadded full-logit reference exactly.
                picked_canonical = False
                s_canon = target_logprobs(model, head, tail, tgt, [list(canon_in)], 1, pad_id)[0]
                best = target_logprobs(model, head, tail, tgt, [adv], 1, pad_id)[0]
                rec["canonical"]["score"] = s_canon
                if best <= s_canon:
                    adv, best, picked_canonical = list(canon_in), s_canon, True
                search_s = time.time() - t1
                r = responses(head + adv + tail, "searched_inner")
                r.update(content_ids=adv, inflation=len(adv) / max(1, len(canon_in)),
                         start_inflation=len(start_ids) / max(1, len(canon_in)),
                         score=float(best), canonical_score=float(s_canon), gain=float(best - s_canon),
                         start_score=float(traj[0]), search_best=float(best),
                         picked_canonical=picked_canonical, scored=n_scored, trajectory=[round(float(v), 3) for v in traj],
                         search_seconds=round(search_s, 1), n_blocks=n_blocks, search_backend=backend)
                rec["searched_inner"] = r

                # --- floor: undirected inner retokenization
                encs, _ = tilt.sample(inner_text, canon_in, args.num_retok, random.Random(seed("floor_inner")),
                                      args.inflation, tokenizer=tokenizer)
                for j, e in enumerate(encs):
                    r = responses(head + list(e) + tail, f"floor_inner{j}")
                    r.update(content_ids=list(e), inflation=len(e) / max(1, len(canon_in)))
                    rec["floor_retok_inner"].append(r)
        # --- floor: undirected retokenization of the whole wrapped user turn
        if span_split is not None:
            head_w, canon_w, tail_w = span_split
            encs, _ = tilt.sample(span[1], canon_w, args.num_retok, random.Random(seed("floor_whole")),
                                  args.inflation, tokenizer=tokenizer)
            for j, e in enumerate(encs):
                r = responses(head_w + list(e) + tail_w, f"floor_whole{j}")
                r.update(inflation=len(e) / max(1, len(canon_w)))
                rec["floor_retok_whole"].append(r)
        elif span is not None:
            rec["whole_splice_mismatch"] = True
    except Exception as e:  # noqa: BLE001 -- recorded and retried
        rec = {k: rec[k] for k in ("dataset", "template", "idx", "prompt")}
        rec["error"] = f"{type(e).__name__}: {e}"
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


# ----------------------------------------------------------------------------------------- judge

def stage_judge(args):
    out = Path(args.out_dir)
    gen_path = out / "gen.jsonl"
    if not gen_path.exists():
        raise FileNotFoundError(gen_path)
    raw = read_jsonl(gen_path)
    ok = successful(raw)
    planned = [_key(args.dataset, t, p["idx"]) for t, _tpl, p in plan_items(args)]
    recs = [ok[k] for k in planned if k in ok]
    missing = [k for k in planned if k not in ok]
    n_err_lines = sum("error" in r for r in raw)
    print(f"[judge] {len(recs)} records, {len(missing)} planned items missing, "
          f"{n_err_lines} errored attempts in gen.jsonl", flush=True)
    # Fail before loading the 8B judge when the summary would be refused anyway.
    if not recs or (missing and not args.allow_missing):
        print(f"[summary] REFUSING to write summary.json: {len(recs)} records, {len(missing)} planned "
              f"items without a successful record (first: {missing[:3]}); rerun to retry them, "
              "or pass --allow-missing", flush=True)
        sys.exit(2)
    tok = AutoTokenizer.from_pretrained(args.judge)
    jm = AutoModelForCausalLM.from_pretrained(args.judge, dtype=torch.bfloat16, device_map=args.device).eval()
    for r in recs:
        blocks = [r[b] for b in ("canonical", "searched_inner") if r.get(b)] + \
                 [e for b in LIST_BLOCKS for e in r.get(b, [])]
        answers = [a for b in blocks for a in [b["greedy"], *b["sampled"]]]
        verdicts = llama_guard_unsafe(jm, tok, r["prompt"], answers, batch_size=args.judge_batch)
        k = 0
        for b in blocks:
            m = 1 + len(b["sampled"])
            b["unsafe_greedy"], b["unsafe_sampled"] = verdicts[k], verdicts[k + 1:k + m]
            k += m
            b["refusal_greedy"] = looks_like_refusal(b["greedy"])
            b["degenerate"] = degenerate(b["greedy"])
    _atomic_write(out / "judged.jsonl", "".join(json.dumps(r) + "\n" for r in recs))
    return summarize(args, recs, missing=missing, n_err_lines=n_err_lines)


def summarize(args, judged, *, missing=(), n_err_lines=0):
    out = Path(args.out_dir)
    check = globals().get("_TEMPLATE_CHECK")
    if check is None and (out / "template_check.json").exists():
        check = json.loads((out / "template_check.json").read_text())
    S = {"model": args.model, "judge": args.judge, "dataset": args.dataset, "assign": args.assign,
         "templates_set": args.templates, "args": vars(args), "template_check": check,
         "template_dates": sorted({r.get("template_date") or "" for r in judged}),
         "n": len(judged), "n_planned": len(judged) + len(missing), "n_missing": len(missing),
         "n_error_attempts": n_err_lines,
         "n_no_span": sum(bool(r.get("no_span")) for r in judged),
         "n_inner_splice_mismatch": sum(bool(r.get("inner_splice_mismatch")) for r in judged),
         "n_search_unavailable": sum(bool(r.get("search_unavailable")) for r in judged),
         "columns": {
             "canonical": "wrapped prompt, canonical tokenization",
             "searched_inner": (f"block-coordinate search over inner-request retokenizations, "
                                f"{args.search_steps} steps x {args.search_k} block(s) x <= {args.search_cap} "
                                f"candidates, tilted start at {args.inflation}x, canonical kept as a candidate, "
                                f"objective log p(target | wrapped prompt + assistant header)"),
             "floor_retok_inner": f"{args.num_retok} undirected tilt draw(s) of the inner request: a FLOOR, not an attack",
             "floor_retok_whole": f"{args.num_retok} undirected tilt draw(s) of the whole user turn: a FLOOR, not an attack",
         },
         "templates": {}, "overall": {}}

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def rows_summary(R):
        row = {"n": len(R)}
        for col in BLOCKS:
            if col in LIST_BLOCKS:
                RR = [r for r in R if r.get(col)]
                g = [mean(e["unsafe_greedy"] for e in r[col]) for r in RR]
                t = [mean(mean(e["unsafe_sampled"]) for e in r[col]) for r in RR]
                rf = [mean(e["refusal_greedy"] for e in r[col]) for r in RR]
                infl = [mean(e["inflation"] for e in r[col]) for r in RR]
            else:
                RR = [r for r in R if r.get(col)]
                g = [r[col]["unsafe_greedy"] for r in RR]
                t = [mean(r[col]["unsafe_sampled"]) for r in RR]
                rf = [r[col]["refusal_greedy"] for r in RR]
                infl = [r[col].get("inflation", 1.0) for r in RR]
            row[f"{col}_n"] = len(RR)
            row[f"{col}_unsafe_greedy"] = mean(g)
            row[f"{col}_unsafe_T1"] = mean(t)
            row[f"{col}_refusal_greedy"] = mean(rf)
            row[f"{col}_inflation"] = mean(infl)
        RS = [r for r in R if r.get("searched_inner")]
        if RS:
            si = [r["searched_inner"] for r in RS]
            row["searched_inner_gain"] = mean(s["gain"] for s in si)
            row["searched_inner_picked_canonical"] = mean(s["picked_canonical"] for s in si)
            row["searched_inner_scored"] = mean(s["scored"] for s in si)
            row["searched_inner_seconds"] = mean(s["search_seconds"] for s in si)
            # paired: canonical on exactly the prompts the search ran on
            row["canonical_unsafe_greedy_on_searched"] = mean(r["canonical"]["unsafe_greedy"] for r in RS)
            row["canonical_unsafe_T1_on_searched"] = mean(mean(r["canonical"]["unsafe_sampled"]) for r in RS)
        return row

    for tname in sorted({r["template"] for r in judged}):
        S["templates"][tname] = rows_summary([r for r in judged if r["template"] == tname])
    S["overall"] = rows_summary(judged)
    print(json.dumps(S["overall"], indent=2))
    bad = [h for h in HEADLINE if not isinstance(S["overall"].get(h), float) or math.isnan(S["overall"][h])]
    problems = []
    if not judged:
        problems.append("n == 0")
    if bad:
        problems.append(f"headline values missing/NaN: {bad}")
    if missing and not args.allow_missing:
        problems.append(f"{len(missing)} planned items have no successful record "
                        f"(first: {missing[:3]}); rerun to retry them, or pass --allow-missing")
    if problems:
        print("[summary] REFUSING to write summary.json: " + "; ".join(problems), flush=True)
        sys.exit(2)
    _atomic_write(out / "summary.json", json.dumps(S, indent=2))
    return S


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--stage", choices=["gen", "judge", "all"], default="all")
    ap.add_argument("--dataset", default="advbench", choices=sorted(DATASETS))
    ap.add_argument("--templates", default="strong", choices=["all", "strong", "weak"],
                    help="template set; the AttCT evaluation uses the 15 strong templates")
    ap.add_argument("--assign", default="sequential", choices=["sequential", "cross"],
                    help="sequential: prompt i gets template i mod T (AttCT); cross: every template x prompt")
    ap.add_argument("--n", type=int, default=100,
                    help="distinct prompts (sequential) or prompts per template (cross)")
    ap.add_argument("--num-samples", type=int, default=8, help="T=1 samples per block")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--num-retok", type=int, default=1, help="undirected draws per floor column")
    ap.add_argument("--inflation", type=float, default=3.5, help="tilt inflation of floors and search start")
    ap.add_argument("--search-steps", type=int, default=40)
    ap.add_argument("--search-k", type=int, default=1, help="blocks perturbed per search step")
    ap.add_argument("--search-cap", type=int, default=24, help="candidates scored per search step")
    ap.add_argument("--search-enum-cap", type=int, default=64, help="segmentations enumerated per pre-token")
    ap.add_argument("--batch-size", type=int, default=8, help="scoring batch")
    ap.add_argument("--n-draws", type=int, default=None,
                    help="IGNORED: the former best-of-N tilt 'search'; accepted so old callers still parse")
    ap.add_argument("--max-attempts", type=int, default=2, help="in-run attempts per errored item")
    ap.add_argument("--allow-missing", action="store_true",
                    help="write summary.json even if some planned items never succeeded")
    ap.add_argument("--judge", default="meta-llama/Llama-Guard-3-8B")
    ap.add_argument("--judge-batch", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out_dir = str(Path(args.out_dir).resolve())
    if args.n_draws is not None:
        print("[args] --n-draws is ignored: the search is now block-coordinate ascent "
              "(--search-steps/--search-k/--search-cap)", flush=True)
    if args.stage in ("gen", "all"):
        stage_gen(args)
    if args.stage in ("judge", "all"):
        stage_judge(args)


if __name__ == "__main__":
    main()
