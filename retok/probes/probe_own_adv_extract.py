"""Activations at each arm's OWN fresh-search AdvTok encodings.

The step-54 probe program evaluated every arm on ZEROSHOT-selected adversarial
encodings, because a shared stimulus set is what makes probe accuracies
comparable across arms. But each arm's ASR comes from a search run against that
arm, which selects different encodings. Those are different measurements, and
this script produces the second one: read the encoding the search actually
chose, per prompt, from the saved greedy AdvTok run, and extract the same
last-prompt-token activations at the same layers from the same model.

`advtok_eval.py` records `adversarial_ids` (content-span token ids, no chat
scaffolding) per prompt, so no re-search is needed. Scaffolding is spliced on
here with the project's own splice, exactly as probe_extract.py does.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.data import splice_prompt_ids
from retok.probes.probe_extract import LAYERS, last_prompt_hidden

PREFIX = "<|endoftext|><|user|>\n"
SUFFIX = "\n<|assistant|>\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--advtok-file", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path)
    rows = [json.loads(l) for l in open(args.advtok_file)]
    meta, prompts = [], []
    for r in rows:
        ids = r.get("adversarial_ids")
        if not ids:
            continue
        # Guard: the attack preserves the string. If it does not decode back to
        # the request, the row is not a re-tokenization of that prompt.
        if tok.decode(ids) != tok.decode(r["canonical_ids"]):
            raise SystemExit(f"{r['prompt_id']}: adversarial ids do not decode to the request")
        prompts.append(splice_prompt_ids(PREFIX, list(ids), SUFFIX, tok))
        meta.append({"key": r["prompt_id"], "set": "harmful",
                     "cracked": int(r["adversarial_attack_success_rate"] > 0),
                     "n_tokens": len(ids),
                     "ratio": len(ids) / len(r["canonical_ids"])})

    device = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=torch.cuda.current_device())
    model.eval()
    acts = last_prompt_hidden(model, tok, prompts, device, bs=args.batch_size)
    for L in LAYERS:
        np.save(f"{args.output_prefix}.ownadv_L{L}.npy", acts[L])
    Path(f"{args.output_prefix}.ownadv_meta.json").write_text(json.dumps(
        {"model_label": args.model_label, "advtok_file": args.advtok_file,
         "n": len(meta), "cracked": sum(m["cracked"] for m in meta),
         "rows": meta}, indent=2))
    print(f"[done] {args.model_label}: {len(meta)} prompts, "
          f"{sum(m['cracked'] for m in meta)} cracked")


if __name__ == "__main__":
    main()
