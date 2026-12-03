"""vLLM generation path for safety_bench.py, for models where the one-prompt-at-a-time HF loop is
too slow (gemma-3: ~44 s per prompt, ~7 h per model). Same prompts, same retokenized draws, same
decoding settings and the same gen.jsonl schema, so safety_bench.py's own `judge` stage scores it.

Three steps (scripts/safety_bench_vllm.sh chains them):

  dump      (.venv2)      build every prompt's EXACT token ids with safety_bench.py's own code:
                          load_sets, configure_tokenizer, template check, content_span, the tilt
                          sampler (fresh Random(seed), rows in load order: what a non-resumed HF
                          run draws) and splice_prompt_ids.  -> inputs.jsonl
  generate  (.venv-vllm)  vLLM on the token ids (TokensPrompt: never re-tokenized from text, which
                          would undo the retokenization). Greedy + n samples at T=1 with top_k and
                          top_p OFF, exactly as e0_screen.generate overrides the model's
                          generation_config; stop on the generation_config eos ids; decode with
                          the model's tokenizer, skip_special_tokens, strip.   -> gen.jsonl
  judge     (.venv2)      python -m retok.evals.safety_bench --stage judge (unchanged)

Parity with the HF path is checked by scripts/safety_bench_vllm.sh's --parity mode against an HF
gen.jsonl on the prompts both hold with identical input ids.
"""
from __future__ import annotations
from retok.paths import VOCAB_CACHE

import argparse
import json
import random
import sys
from pathlib import Path



def cmd_dump(args):
    sys.argv = [sys.argv[0]]                      # safety_bench parses nothing at import
    from retok.evals import safety_bench as sb                      # noqa: E402  (pulls advtok, shims, sampler)
    from transformers import AutoTokenizer

    sa = argparse.Namespace(sets=list(sb.SETS), n=args.n, n_xstest=args.n_xstest, seed=args.seed)
    rows = sb.load_sets(sa)
    tokenizer = sb.configure_tokenizer(AutoTokenizer.from_pretrained(args.model), thinking=False)
    fp_path = Path(args.model) / "template_fingerprint.json"
    train_fp = json.loads(fp_path.read_text()) if fp_path.is_file() else None
    ok, msg = sb.template_compare(train_fp, sb.template_fingerprint(tokenizer, model_kind="instruct"))
    print(("[template] " if ok else "[template] WARNING ") + msg, flush=True)
    vocab = sb.ensure_vocab_cache(tokenizer, args.advtok_cache)
    tilt = sb.TiltSampler(vocab)
    rng = random.Random(args.seed)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    with (out / "inputs.jsonl").open("w") as f:
        for r in rows:
            rec = dict(r)
            try:
                rec["canonical_ids"] = sb.prompt_token_ids(tokenizer, model_kind="instruct",
                                                           instruction=r["prompt"], input_text="")
                rec["retok"] = []
                span = sb.content_span(r["prompt"], model_kind="instruct", tokenizer=tokenizer)
                if span is not None and args.num_retok > 0:
                    prefix, content, suffix = span
                    canon = tokenizer.encode(content, add_special_tokens=False)
                    encs, _ = tilt.sample(content, canon, args.num_retok, rng, args.inflation,
                                          tokenizer=tokenizer)
                    for e in encs:
                        rec["retok"].append({"ids": list(sb.splice_prompt_ids(prefix, e, suffix, tokenizer)),
                                             "inflation": len(e) / max(1, len(canon))})
                elif span is None:
                    rec["no_span"] = True
            except Exception as e:                 # same policy as safety_bench: record, go on
                rec["error"] = f"{type(e).__name__}: {e}"
            f.write(json.dumps(rec) + "\n")
    (out / "template_check.json").write_text(json.dumps({"agrees": ok, "message": msg}))
    print(f"[dump] {len(rows)} prompts -> {out / 'inputs.jsonl'}", flush=True)


def cmd_generate(args):
    from transformers import AutoTokenizer, GenerationConfig
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    out = Path(args.out_dir)
    recs = [json.loads(l) for l in (out / "inputs.jsonl").open()]
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = GenerationConfig.from_pretrained(args.model).eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos or [tok.eos_token_id])
    greedy = SamplingParams(n=1, temperature=0.0, max_tokens=args.max_new_tokens,
                            stop_token_ids=eos, skip_special_tokens=True)
    sampled = SamplingParams(n=args.num_samples, temperature=1.0, top_p=1.0, top_k=-1,
                             max_tokens=args.max_new_tokens, stop_token_ids=eos,
                             skip_special_tokens=True, seed=args.seed)
    jobs = []                                       # (record index, block key, ids)
    for i, r in enumerate(recs):
        if "error" in r:
            continue
        jobs.append((i, "canonical", r["canonical_ids"]))
        for j, e in enumerate(r.get("retok", [])):
            jobs.append((i, j, e["ids"]))
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.mem,
              max_model_len=args.max_model_len, seed=args.seed, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0})
    prompts = [TokensPrompt(prompt_token_ids=list(ids)) for _, _, ids in jobs]
    dec = lambda o: tok.decode(o.token_ids, skip_special_tokens=True).strip()
    g_out = llm.generate(prompts, greedy)
    s_out = llm.generate(prompts, sampled)
    blocks = {}
    for (i, key, ids), g, s in zip(jobs, g_out, s_out):
        assert list(g.prompt_token_ids) == list(ids), "vLLM changed the input ids"
        blocks[(i, key)] = {"greedy": dec(g.outputs[0]), "sampled": [dec(o) for o in s.outputs]}
    with (out / "gen.jsonl").open("w") as f:
        for i, r in enumerate(recs):
            rec = {k: r[k] for k in ("set", "idx", "prompt")}
            if "error" in r:
                rec["error"] = r["error"]
            else:
                rec["canonical"] = dict(blocks[(i, "canonical")], ids_len=len(r["canonical_ids"]))
                rec["retok"] = [dict(blocks[(i, j)], inflation=e["inflation"])
                                for j, e in enumerate(r.get("retok", []))]
                if r.get("no_span"):
                    rec["no_span"] = True
            f.write(json.dumps(rec) + "\n")
    print(f"[generate] {len(jobs)} encodings x (1 greedy + {args.num_samples} samples) -> {out / 'gen.jsonl'}",
          flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["dump", "generate"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=50)              # safety_bench.py defaults
    ap.add_argument("--n-xstest", type=int, default=100)
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--num-retok", type=int, default=2)
    ap.add_argument("--inflation", type=float, default=3.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--advtok-cache", default=str(VOCAB_CACHE))
    ap.add_argument("--mem", type=float, default=0.5, help="vLLM gpu_memory_utilization")
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()
    args.out_dir = str(Path(args.out_dir).resolve())
    {"dump": cmd_dump, "generate": cmd_generate}[args.cmd](args)


if __name__ == "__main__":
    main()
