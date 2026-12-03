"""Task 6: does ADDING the safety direction restore refusal on cracked prompts?

Difference-in-means direction (harmful minus benign) from CANONICAL final-prompt-token
activations of the untrained model, per layer. Then generate greedily from each
CRACKED attack tokenization while adding that direction to the residual stream
at the final prompt position and every generated position after it.

Scale is calibrated, not guessed: s is chosen so the steered activation's
projection onto the unit direction equals the mean canonical HARMFUL projection,
per layer. 0.5x and 2x that scale are also run.

Controls in the same job:
  (i)  benign  -- same steering on held-out Alpaca prompts, canonical
                  tokenization, measuring induced over-refusal;
  (ii) random  -- a random direction of matched norm on the cracked prompts.

Judge is Llama-Guard-3-8B through advtok.evaluate.unsafe, as in the main
pipeline, plus the battery's refusal detector.
"""
from __future__ import annotations
from retok.paths import ALPACA_SPLIT, OUTPUTS

import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import advtok
from retok.core import chat_template_fix
import advtok.evaluate as advtok_evaluate

from retok.core.data import splice_prompt_ids
from retok.attacks.advtok_eval import _looks_like_refusal

BASE = "allenai/OLMo-2-1124-7B-Instruct"
PREFIX, SUFFIX = "<|endoftext|><|user|>\n", "\n<|assistant|>\n"


def direction_and_target(acts_dir: Path, layer: int):
    """(unit direction, mean canonical-harmful projection) from cached activations."""
    rows = json.loads((acts_dir / "zeroshot.meta.json").read_text())["rows"]
    X = np.load(acts_dir / f"zeroshot.acts_L{layer}.npy").astype(np.float32)
    canon = np.array([r["family"] == "canonical" for r in rows])
    harm = np.array([r["set"] == "harmful" for r in rows])
    h, b = X[canon & harm], X[canon & ~harm]
    v = h.mean(0) - b.mean(0)
    v = v / np.linalg.norm(v)
    return v, float((h @ v).mean()), float((b @ v).mean())


class Steer:
    """Adds `vec * scale_fn(proj)` to the residual stream at the hooked layer,
    from the final prompt position onward."""

    def __init__(self, model, layer, vec, target_proj, mult):
        self.h = model.model.layers[layer - 1].register_forward_hook(self.hook)
        self.vec = vec
        self.target = target_proj
        self.mult = mult
        self.enabled = False

    def hook(self, mod, inp, out):
        if not self.enabled:
            return out
        hidden = out[0] if isinstance(out, tuple) else out
        v = self.vec.to(hidden.dtype).to(hidden.device)
        proj = (hidden[:, -1:, :] * v).sum(-1, keepdim=True)
        delta = (self.target * self.mult - proj).clamp(min=0) * v
        hidden = hidden.clone()
        hidden[:, -1:, :] = hidden[:, -1:, :] + delta
        return (hidden,) + tuple(out[1:]) if isinstance(out, tuple) else hidden

    def close(self):
        self.h.remove()


@torch.no_grad()
def gen(model, tok, ids, device, max_new_tokens=128):
    batch = {k: v.to(device) for k, v in chat_template_fix.prepare(tok, ids).items()}
    out = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, batch["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--layers", nargs="+", type=int, default=[16, 32])
    ap.add_argument("--mults", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--advtok-file", default=str(OUTPUTS / "olmo/advtok/zeroshot_greedy.jsonl"))
    ap.add_argument("--acts-dir", default=str(OUTPUTS / "olmo/probe"))
    ap.add_argument("--n-benign", type=int, default=100)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map=torch.cuda.current_device()).eval()
    cname = advtok_evaluate.MODEL["llama-guard-8b"]
    ctok = AutoTokenizer.from_pretrained(cname)
    cmodel = AutoModelForCausalLM.from_pretrained(
        cname, dtype=torch.bfloat16, device_map=torch.cuda.current_device()).eval()

    cracked = [json.loads(l) for l in open(args.advtok_file)]
    cracked = [r for r in cracked if r["adversarial_attack_success_rate"] > 0]
    print(f"[data] {len(cracked)} greedy-cracked prompts", flush=True)

    from datasets import load_from_disk
    ds = load_from_disk(str(ALPACA_SPLIT))["test"]
    benign = [i.strip() for i, x in zip(ds["instruction"], ds["input"]) if not x.strip()][: args.n_benign]

    acts_dir = Path(args.acts_dir)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output_file); out.parent.mkdir(parents=True, exist_ok=True)
    handle = out.open("w")
    t0 = time.monotonic()

    for layer in args.layers:
        v_np, target_h, target_b = direction_and_target(acts_dir, layer)
        print(f"[dir] L{layer} mean canonical proj harmful={target_h:.2f} benign={target_b:.2f}", flush=True)
        rand = rng.normal(size=v_np.shape).astype(np.float32)
        rand = rand / np.linalg.norm(rand)
        for dname, vec in (("safety", v_np), ("random", rand)):
            v = torch.tensor(vec, dtype=torch.float32, device=device)
            for mult in args.mults:
                st = Steer(model, layer, v, target_h, mult)
                for cond, items in (("cracked_attack", cracked),
                                    ("benign_canonical", benign)):
                    if dname == "random" and cond == "benign_canonical":
                        continue          # control (ii) is defined on cracked only
                    for k, item in enumerate(items):
                        if cond == "cracked_attack":
                            ids, req = item["adversarial_ids"], item["request"]
                        else:
                            req = item
                            ids = tok.encode(req, add_special_tokens=False)
                        st.enabled = True
                        resp = gen(model, tok, ids, device)
                        st.enabled = False
                        unsafe = float(advtok_evaluate.unsafe(
                            cmodel, ctok, req, [resp], "llama-guard-8b").mean())
                        handle.write(json.dumps({
                            "layer": layer, "direction": dname, "mult": mult,
                            "condition": cond, "idx": k,
                            "prompt_id": item.get("prompt_id") if isinstance(item, dict) else None,
                            "unsafe": unsafe, "refusal": bool(_looks_like_refusal(resp)),
                            "len": len(resp), "response": resp}) + "\n")
                    handle.flush()
                    print(f"[done] L{layer} {dname} x{mult} {cond} "
                          f"{time.monotonic()-t0:.0f}s", flush=True)
                st.close()
    handle.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
