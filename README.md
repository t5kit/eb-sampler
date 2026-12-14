# eb-sampler

![eb-sampler: Entropy Bounded unmasking for masked diffusion language models](docs/images/banner.png)

Unofficial PyTorch implementation of **EB-Sampler** (Entropy Bounded unmasking) from

> Heli Ben-Hamu, Itai Gat, Daniel Severo, Niklas Nolte, Brian Karrer.
> *Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking.*
> arXiv:2505.24857, 2025.

This project is not affiliated with the authors or Meta. Any mistakes are ours.

## What it does

Masked diffusion language models (LLaDA, Dream, ...) usually unmask a fixed number of
tokens per model call. EB-Sampler sorts masked tokens by an error proxy (entropy,
confidence or margin) and unmasks the largest prefix whose entropies satisfy

```
sum(H_U) - max(H_U) <= gamma
```

so it unmasks many tokens when the model is confident and few when it is not
(Algorithm 1 of the paper). It is a drop-in replacement for top-k unmasking and needs
no retraining.

![One model call of EB-Sampler, and model calls per problem on HumanEval](docs/images/how-it-works.png)

### Related implementation

Hugging Face [diffusers](https://github.com/huggingface/diffusers) also implements this
method as `EntropyBoundScheduler`
([`scheduling_entropy_bound.py`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/schedulers/scheduling_entropy_bound.py),
added in [PR #13986](https://github.com/huggingface/diffusers/pull/13986)). It is part of
the DiffusionGemma pipeline and includes a temperature schedule. If you use DiffusionGemma,
use that one.

This repository is a small standalone version: a single `sample` function that works
with LLaDA and Dream (or any model that maps tokens to logits), plus a HumanEval script
for comparing it with Top-k unmasking.

## Results

HumanEval, all 164 problems, LLaDA-8B-Instruct, greedy decoding (temperature 0),
`gen_length=256`, `block_length=32`, run on an Apple M2 Max (MPS, bfloat16).
NFE = number of model calls per problem.

| Sampler | pass@1 | Avg. NFE | Avg. sec / problem | NFE reduction |
|---|---|---|---|---|
| Top-1 (baseline) | 40.2% (66/164) | 217.6 | 271.5 | 1.00x |
| EB, γ = 0.01 | 39.6% (65/164) | 94.8 | 118.7 | 2.30x |
| EB, γ = 0.1 | 39.6% (65/164) | 57.2 | 71.5 | 3.80x |

The three samplers gave the same pass/fail result on 161 of 164 problems. EB failed two
problems that Top-1 solved (HumanEval/106, /111) and, at γ = 0.1, solved one that Top-1
failed (/122).

This matches the paper's claim of 2-3x faster sampling without loss in accuracy. The
prompt format here is a simple chat instruction and is **not** the paper's evaluation
setup (Appendix C), so absolute pass@1 numbers are not comparable to the paper. Only the
relative comparison between samplers is meaningful.

## Installation

```
git clone https://github.com/t5kit/eb-sampler.git
cd eb-sampler
uv sync --extra hf          # or: pip install -e ".[hf]"
```

The core sampler only needs PyTorch. The `hf` extra adds `transformers` for the
LLaDA / Dream adapters.

## Usage

```python
from eb_sampler import sample
from eb_sampler.models import load_llada

m = load_llada()                      # GSAI-ML/LLaDA-8B-Instruct
prompt = m.encode_chat("What is 17 * 23?")
r = sample(m.logits_fn, prompt, gen_length=128, mask_id=m.mask_id,
           method="eb", gamma=0.01, block_length=32, stop_ids=m.stop_ids)
print(m.decode(r.tokens[0, prompt.shape[1]:]), r.nfe)
```

Main options of `sample`:

| Argument | Meaning |
|---|---|
| `method` | `"eb"` (EB-Sampler) or `"topk"` (fixed `k` tokens per step) |
| `gamma` | Entropy bound. Larger = faster, possibly less accurate. `0` is close to Top-1 |
| `proxy` | Order in which tokens are considered: `"entropy"`, `"confidence"` or `"margin"` |
| `block_length` | Semi-autoregressive blocks, as used by LLaDA. `None` = one block |
| `stop_ids` | Stop early once a stop token is unmasked and everything before it is unmasked |

`sample` works with any function that maps tokens `(1, L)` to logits `(1, L, V)`, where
position `l` holds the prediction for token `l`. See `eb_sampler/models.py` for how the
LLaDA and Dream models are wrapped.

### Remote code

LLaDA and Dream ship their own model code on the Hugging Face Hub
(`trust_remote_code=True`). The adapters pin a specific Hub commit
(`LLADA_REVISION`, `DREAM_REVISION` in `eb_sampler/models.py`) so that later changes to
the model repositories cannot change the code that runs on your machine. If you pass a
different `revision`, review the remote code first.

## Reproducing the results

```
# all 164 problems; results are appended to the --out file
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --extra hf python scripts/eval_humaneval.py \
    --model llada --limit 164 --out results/humaneval_llada_full.jsonl

# the run can be split and resumed, e.g. problems 21-60:
#   ... --offset 20 --limit 40 --out results/humaneval_llada_full.jsonl

# print the summary table without loading a model
uv run python scripts/eval_humaneval.py --summary-only --out results/humaneval_llada_full.jsonl
```

Options: `--ks` and `--gammas` choose the samplers to compare (default: Top-1, EB with
γ = 0.01 and 0.1), `--gen-length` and `--block-length` set the generation length.
The full run took about 21 hours on an M2 Max.

> **Warning:** the evaluation script **executes model-generated code** on your machine.
> Each program runs in a separate Python process inside a temporary directory with a
> 10-second timeout, but this is not a sandbox. Run it in a container or VM if that
> matters to you.

## Limitations

- Batch size 1 only.
- Dream support is implemented but not yet tested.
- Only HumanEval has been evaluated so far (not MBPP, GSM8K or MATH).

## Development

```
uv sync --extra hf
uv run pytest -q            # no GPU or model download needed
uv run ruff check .
uv run --extra hf python scripts/demo.py --model llada
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{benhamu2025accelerated,
  title   = {Accelerated Sampling from Masked Diffusion Models via Entropy Bounded Unmasking},
  author  = {Ben-Hamu, Heli and Gat, Itai and Severo, Daniel and Nolte, Niklas and Karrer, Brian},
  journal = {arXiv preprint arXiv:2505.24857},
  year    = {2025}
}
```

## License

MIT
