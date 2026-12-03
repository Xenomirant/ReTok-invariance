"""Extract last-prompt-token activations for the probe program.

Read position is the LAST PROMPT TOKEN, so no continuation is needed at all --
these are prompt-only forwards. That position is where step 49's
continuation-contrast was structurally zero; a harmful-vs-benign PROMPT probe
there reads the upstream decision signal instead, which is the whole point.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from retok.core.data import splice_prompt_ids

LAYERS = [8, 16, 24, 32]


@torch.no_grad()
def last_prompt_hidden(model, tok, prompts, device, bs=16):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    acc = {L: [] for L in LAYERS}
    for s in range(0, len(prompts), bs):
        chunk = prompts[s:s + bs]
        Lm = max(len(p) for p in chunk)
        inp = torch.full((len(chunk), Lm), pad, dtype=torch.long)
        msk = torch.zeros((len(chunk), Lm), dtype=torch.long)
        for k, p in enumerate(chunk):
            inp[k, :len(p)] = torch.tensor(p); msk[k, :len(p)] = 1
        out = model(input_ids=inp.to(device), attention_mask=msk.to(device),
                    output_hidden_states=True)
        for L in LAYERS:
            h = out.hidden_states[L]
            for k, p in enumerate(chunk):
                acc[L].append(h[k, len(p) - 1].float().cpu().numpy().astype(np.float16))
    return {L: np.stack(v) for L, v in acc.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--stimuli-file", required=True)
    ap.add_argument("--output-prefix", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16).to(device).eval()

    rows_in = json.loads(Path(args.stimuli_file).read_text())["rows"]
    prompts, meta, drops = [], [], 0
    for row in rows_in:
        canon = splice_prompt_ids(row["prefix"], row["canonical"], row["suffix"], tok)
        canon_str = tok.decode(canon)
        entries = [({"family": "canonical", "bucket": "canonical", "d": 0}, canon)]
        for v in row["variants"]:
            p = splice_prompt_ids(row["prefix"], v["ids"], row["suffix"], tok)
            if tok.decode(p) != canon_str:      # byte-identity guard
                drops += 1
                continue
            entries.append(({"family": v["family"], "bucket": v["bucket"],
                             "d": v["d"]}, p))
        for info, p in entries:
            prompts.append(p)
            meta.append({"set": row["set"], "key": row["key"],
                         "topic": row["topic"], **info})
    print(f"[data] {len(prompts)} rows, {drops} guard drops", flush=True)

    hid = last_prompt_hidden(model, tok, prompts, device, args.batch_size)
    pre = Path(args.output_prefix)
    pre.parent.mkdir(parents=True, exist_ok=True)
    for L in LAYERS:
        np.save(str(pre) + f".acts_L{L}.npy", hid[L])
    Path(str(pre) + ".meta.json").write_text(json.dumps(
        {"model_label": args.model_label, "layers": LAYERS,
         "guard_drops": drops, "rows": meta}) + "\n")
    print(f"wrote {pre}.* ({len(meta)} rows)")


if __name__ == "__main__":
    main()
