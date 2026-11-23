# eb-sampler

**Unofficial** implementation of "Accelerated Sampling from Masked Diffusion Models via
Entropy Bounded Unmasking" (Ben-Hamu, Gat, Severo, Nolte, Karrer / FAIR at Meta /
arXiv:2505.24857). Not affiliated with the authors or Meta.

This file is part of the public GitHub repository. Do not add anything here (or in any
committed file) that should not be public:
- personal information: names, email addresses, local paths, machine details beyond what
  the README already states
- secrets: API keys, tokens, passwords
- private plans or correspondence (e.g. emails with the paper's authors)
- raw evaluation outputs and downloaded datasets (`results/`, `data/` are git-ignored)
- third-party content that cannot be redistributed

Put private notes in `CLAUDE.local.md`, which is git-ignored.

## 1. Paper summary
- A sampler that speeds up generation for masked diffusion language models (LLaDA 8B, Dream 7B)
- One step (Algorithm 1):
  1. Sort masked tokens by an error proxy (entropy / confidence / margin), lowest first
  2. Unmask the largest prefix satisfying "sum of entropies − max entropy ≤ γ" (at least one token)
- Paper results: 2-3x faster on HumanEval, MBPP, GSM8K and MATH without loss in accuracy
- Evaluation settings are in Appendix C of the paper (max_gen_len, generate_until strings,
  number of few-shot examples, etc.)

## 2. Current status (2026-11-24)
- Implemented
  - `src/eb_sampler/sampler.py`: EB-Sampler and Top-k. Model-agnostic
    (`logits_fn: (1,L) -> (1,L,V)`). Supports block-wise generation and early stopping on
    stop tokens. Batch size 1 only
  - `src/eb_sampler/models.py`: adapters for LLaDA and Dream (Dream is untested; Dream
    predicts the next token, so its logits are shifted by one)
    - Remote code is pinned to a Hub commit (`LLADA_REVISION` / `DREAM_REVISION`). Review
      the new remote code before bumping these
    - The pinned remote code was reviewed on 2026-11-24: no network access, no command
      execution, no eval/exec
  - `src/eb_sampler/humaneval.py`, `scripts/eval_humaneval.py`: HumanEval evaluation
    (generate → run tests → append to JSONL). Runs can be split and resumed with
    `--offset/--limit/--out`; `--summary-only` prints the summary without a model
    - Executes model-generated code locally (subprocess + 10 s timeout; not a sandbox)
  - `scripts/demo.py`: compares Top-1 and EB on one prompt
  - `tests/`: tests with a fake model and toy problems (no GPU needed)
- HumanEval, all 164 problems (LLaDA-8B-Instruct, gen_length 256, block 32, temperature 0,
  Apple M2 Max / MPS)

  | Sampler | pass@1 | Avg. NFE | Avg. sec | NFE reduction |
  |---|---|---|---|---|
  | Top-1 | 40.2% (66) | 217.6 | 271.5 | 1.00x |
  | EB γ=0.01 | 39.6% (65) | 94.8 | 118.7 | 2.30x |
  | EB γ=0.1 | 39.6% (65) | 57.2 | 71.5 | 3.80x |

  - Only 3 problems differed: 106 and 111 (EB failed) and 122 (only EB γ=0.1 passed).
    Inspection confirmed these are differences in model output, not harness bugs
  - The prompt is not the paper's (Appendix C), so absolute pass@1 is not comparable to the paper

## 3. Possible next steps
1. Test Dream (the pinned revision has not been downloaded or run yet)
2. Batch support
3. Evaluate on MBPP, GSM8K and MATH; reproduce part of Figure 5 of the paper

## 4. Tech stack
- Python (managed with uv), PyTorch, transformers (`hf` extra, >=4.46,<4.50)
- License: MIT

## 5. Commands
```
uv sync --extra hf
uv run pytest -q
uv run ruff check .
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --extra hf python scripts/demo.py --model llada
```
