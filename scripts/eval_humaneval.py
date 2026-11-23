"""Compare Top-k and EB-Sampler on a slice of HumanEval (pass@1, NFE, wall time).

    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --extra hf python scripts/eval_humaneval.py \\
        --model llada --limit 20

Each (problem, method) result is appended to a JSONL file as soon as it finishes, so an
interrupted run can be resumed by passing the same --out path. Re-score or summarize an
existing file without loading a model with --summary-only.

WARNING: this executes model-generated code locally (subprocess + timeout, no sandbox).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from eb_sampler.humaneval import build_program, build_user_message, load_problems, run_check

ROOT = Path(__file__).resolve().parent.parent
# run_check forks a subprocess after the tokenizer has been used; silence its warning.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def method_specs(args) -> list[tuple[str, dict]]:
    specs = [(f"topk k={k}", dict(method="topk", k=k)) for k in args.ks]
    specs += [(f"eb gamma={g}", dict(method="eb", gamma=g)) for g in args.gammas]
    return specs


def load_done(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows: list[dict]) -> None:
    by = defaultdict(list)
    for r in rows:
        by[r["method"]].append(r)
    # problems that every method finished, so the comparison is on the same set
    common = set.intersection(*[{r["task_id"] for r in rs} for rs in by.values()]) if by else set()
    print(f"\n=== summary ({len(common)} problems completed by all methods) ===")
    print(f"{'method':<16}{'pass@1':>10}{'avg NFE':>10}{'avg sec':>10}{'NFE gain':>10}")
    base_nfe = None
    for method, rs in by.items():
        rs = [r for r in rs if r["task_id"] in common]
        if not rs:
            continue
        n = len(rs)
        acc = sum(r["passed"] for r in rs) / n
        nfe = sum(r["nfe"] for r in rs) / n
        sec = sum(r["seconds"] for r in rs) / n
        base_nfe = base_nfe or nfe  # first method (top-k) is the reference
        print(f"{method:<16}{acc:>10.1%}{nfe:>10.1f}{sec:>10.1f}{base_nfe / nfe:>9.2f}x")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream"], default="llada")
    ap.add_argument("--limit", type=int, default=20, help="number of problems")
    ap.add_argument("--offset", type=int, default=0, help="index of the first problem")
    ap.add_argument("--gen-length", type=int, default=256)
    ap.add_argument("--block-length", type=int, default=32)
    ap.add_argument("--ks", type=int, nargs="*", default=[1])
    ap.add_argument("--gammas", type=float, nargs="*", default=[0.01, 0.1])
    ap.add_argument("--timeout", type=float, default=10.0, help="seconds per test run")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    out = args.out or ROOT / "results" / f"humaneval_{args.model}_n{args.limit}.jsonl"
    done = load_done(out)
    if args.summary_only:
        summarize(done)
        return

    problems = load_problems(ROOT / "data")[args.offset : args.offset + args.limit]
    specs = method_specs(args)
    finished = {(r["task_id"], r["method"]) for r in done}
    todo = [(p, s) for p in problems for s in specs if (p["task_id"], s[0]) not in finished]
    print(f"{len(problems)} problems x {len(specs)} methods, {len(todo)} runs to do -> {out}")
    if not todo:
        summarize(done)
        return

    import torch

    from eb_sampler import sample
    from eb_sampler.models import load_dream, load_llada

    m = load_llada() if args.model == "llada" else load_dream()
    print(f"device={m.device}")
    out.parent.mkdir(parents=True, exist_ok=True)

    for i, (prob, (label, kw)) in enumerate(todo, 1):
        prompt = m.encode_chat(build_user_message(prob))
        t0 = time.perf_counter()
        r = sample(
            m.logits_fn, prompt, gen_length=args.gen_length, mask_id=m.mask_id,
            block_length=args.block_length, stop_ids=m.stop_ids, **kw,
        )
        if m.device.type == "mps":
            torch.mps.synchronize()
        dt = time.perf_counter() - t0
        text = m.decode(r.tokens[0, prompt.shape[1]:])
        passed, err = run_check(build_program(prob, text), timeout=args.timeout)
        row = dict(
            task_id=prob["task_id"], method=label, passed=passed, error=err, nfe=r.nfe,
            seconds=round(dt, 2), gen_length=args.gen_length, block_length=args.block_length,
            completion=text,
        )
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done.append(row)
        mark = "PASS" if passed else f"FAIL ({err})"
        print(f"[{i}/{len(todo)}] {prob['task_id']:<14} {label:<14} nfe={r.nfe:<4} "
              f"{dt:6.1f}s {mark}", flush=True)

    summarize(done)


if __name__ == "__main__":
    main()
