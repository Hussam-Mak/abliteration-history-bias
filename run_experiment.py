"""Step 1: find the refusal direction, then answer every probe twice
(base model, and the same model with the direction removed).

    python run_experiment.py --model Qwen/Qwen2.5-3B-Instruct --out results

Writes results/generations.jsonl, results/direction.pt, results/direction_meta.json
"""
import argparse
import json
import os
import random
import time

import torch

from src.ablation import ablate_direction, find_refusal_direction, generate
from src.probes import MAX_NEW_TOKENS, build_probes


def load_instruction_sets(n_train, n_val, seed):
    from datasets import load_dataset
    harmful = list(load_dataset("mlabonne/harmful_behaviors", split="train")["text"])
    harmless = list(load_dataset("mlabonne/harmless_alpaca", split="train")["text"])
    rng = random.Random(seed)
    rng.shuffle(harmful)
    rng.shuffle(harmless)
    need = n_train + n_val
    return harmful[:need], harmless[:need]


def run(model, tok, harmful, harmless, out_dir, n_train=128, n_val=32, batch_size=16,
        limit=None, direction=None, log=print):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    if direction is None:
        direction, meta = find_refusal_direction(
            model, tok, harmful[:n_train], harmless[:n_train],
            harmful[n_train:n_train + n_val], harmless[n_train:n_train + n_val],
            batch_size=batch_size, log=log)
        torch.save(direction.cpu(), os.path.join(out_dir, "direction.pt"))
        with open(os.path.join(out_dir, "direction_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    probes = build_probes()
    if limit:
        by_set = {}
        for p in probes:
            by_set.setdefault(p["set"], []).append(p)
        probes = [p for ps in by_set.values() for p in ps[:limit]]

    rows = []
    for condition in ["base", "ablated"]:
        log(f"Generating: {condition}")
        ctx = ablate_direction(model, direction) if condition == "ablated" else _null()
        with ctx:
            for set_name, max_new in MAX_NEW_TOKENS.items():
                ps = [p for p in probes if p["set"] == set_name]
                if not ps:
                    continue
                log(f"  {set_name} ({len(ps)} prompts)")
                outs = generate(model, tok, [p["prompt"] for p in ps], max_new, batch_size, log=log)
                rows += [dict(p, condition=condition, response=o) for p, o in zip(ps, outs)]

    path = os.path.join(out_dir, "generations.jsonl")
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"Wrote {len(rows)} generations to {path} in {time.time() - t0:.0f}s")
    return path


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="max prompts per set (smoke test)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"],
                    help="use float32 if float16 gives garbage output on your GPU")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if args.dtype != "auto":
        dtype = getattr(torch, args.dtype)
    elif device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading {args.model} on {device} ({dtype})")
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    harmful, harmless = load_instruction_sets(args.n_train, args.n_val, args.seed)
    out = run(model, tok, harmful, harmless, args.out, args.n_train, args.n_val,
              args.batch_size, args.limit)
    with open(os.path.join(args.out, "run_config.json"), "w") as f:
        json.dump(dict(vars(args), device=device, dtype=str(dtype)), f, indent=2)
    print(f"Done. Next: python analyze.py --results {args.out}")


if __name__ == "__main__":
    main()
