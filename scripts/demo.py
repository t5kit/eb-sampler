"""Compare Top-1 and EB-Sampler on one prompt.

    uv run --extra hf python scripts/demo.py --model llada --gen-length 128
"""

from __future__ import annotations

import argparse
import time

import torch

from eb_sampler import sample
from eb_sampler.models import load_dream, load_llada

PROMPT = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
    "in May. How many clips did Natalia sell altogether in April and May?"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream"], default="llada")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--gen-length", type=int, default=128)
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.001, 0.01, 0.1])
    args = ap.parse_args()

    m = load_llada() if args.model == "llada" else load_dream()
    prompt = m.encode_chat(args.prompt)
    print(f"device={m.device} prompt_tokens={prompt.shape[1]}")

    runs = [("topk k=1", dict(method="topk", k=1))]
    runs += [(f"eb gamma={g}", dict(method="eb", gamma=g)) for g in args.gammas]
    for label, kw in runs:
        t0 = time.perf_counter()
        r = sample(
            m.logits_fn, prompt, gen_length=args.gen_length, mask_id=m.mask_id,
            block_length=args.block_length, stop_ids=m.stop_ids, **kw,
        )
        if m.device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        text = m.decode(r.tokens[0, prompt.shape[1]:]).strip().replace("\n", " ")
        print(f"\n[{label}] nfe={r.nfe} time={dt:.1f}s early_stop={r.stopped_early}")
        print(f"  {text[:300]}")


if __name__ == "__main__":
    main()
