"""EB-Sampler and Top-k samplers for masked diffusion language models.

Reference: Ben-Hamu et al., "Accelerated Sampling from Masked Diffusion Models via
Entropy Bounded Unmasking", arXiv:2505.24857 (Algorithm 1).

The sampler only needs a function that maps a token sequence ``x`` of shape (1, L)
to logits of shape (1, L, V), where position ``l`` holds the prediction for ``x[l]``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch

LogitsFn = Callable[[torch.Tensor], torch.Tensor]
ErrorProxy = Literal["entropy", "confidence", "margin"]


@dataclass
class SampleResult:
    tokens: torch.Tensor  # (1, L) final sequence, prompt included
    nfe: int  # number of model calls (function evaluations)
    unmasked_per_step: list[int] = field(default_factory=list)
    stopped_early: bool = False


def entropy(probs: torch.Tensor) -> torch.Tensor:
    """Shannon entropy (nats) over the last dimension."""
    return -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1)


def error_proxy(probs: torch.Tensor, kind: ErrorProxy) -> torch.Tensor:
    """Lower value = token is safer to unmask."""
    if kind == "entropy":
        return entropy(probs)
    if kind == "confidence":
        return -probs.max(-1).values
    if kind == "margin":
        top2 = probs.topk(2, dim=-1).values
        return -(top2[..., 0] - top2[..., 1])
    raise ValueError(f"unknown error proxy: {kind}")


def entropy_bounded_count(sorted_entropies: torch.Tensor, gamma: float) -> int:
    """Size of the largest prefix U with sum(H_U) - max(H_U) <= gamma (Eq. 2).

    Always at least 1, because a single token satisfies the bound trivially.
    """
    if sorted_entropies.numel() == 0:
        return 0
    bound = torch.cumsum(sorted_entropies, 0) - torch.cummax(sorted_entropies, 0).values
    ok = bound <= gamma
    # the prefix stops at the first violation (Algorithm 1 breaks out of the loop)
    violations = (~ok).nonzero()
    return int(violations[0]) if violations.numel() else int(ok.numel())


def _draw(probs: torch.Tensor, temperature: float, generator: torch.Generator | None):
    if temperature <= 0:
        return probs.argmax(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


@torch.no_grad()
def sample(
    logits_fn: LogitsFn,
    prompt: torch.Tensor,
    *,
    gen_length: int,
    mask_id: int,
    method: Literal["eb", "topk"] = "eb",
    gamma: float = 0.01,
    k: int = 1,
    proxy: ErrorProxy = "entropy",
    block_length: int | None = None,
    temperature: float = 0.0,
    stop_ids: Sequence[int] = (),
    generator: torch.Generator | None = None,
) -> SampleResult:
    """Generate ``gen_length`` tokens after ``prompt`` by iterative unmasking.

    method="eb":   unmask the largest error-sorted prefix satisfying the entropy bound.
    method="topk": unmask a fixed ``k`` tokens per step (baseline).
    block_length:  semi-autoregressive decoding (as used by LLaDA); None = one block.
    stop_ids:      "generate_until" logic. Once a stop token is unmasked and every
                   position before it is unmasked, generation stops early.
    """
    if prompt.dim() == 1:
        prompt = prompt.unsqueeze(0)
    if prompt.shape[0] != 1:
        raise ValueError("batch size must be 1")
    device = prompt.device
    p_len = prompt.shape[1]
    x = torch.cat(
        [prompt, torch.full((1, gen_length), mask_id, dtype=prompt.dtype, device=device)], dim=1
    )
    block_length = block_length or gen_length
    stop = torch.tensor(list(stop_ids), device=device, dtype=prompt.dtype)

    result = SampleResult(tokens=x, nfe=0)
    for b_start in range(p_len, p_len + gen_length, block_length):
        b_end = min(b_start + block_length, p_len + gen_length)
        while True:
            masked = (x[0, b_start:b_end] == mask_id).nonzero().squeeze(-1) + b_start
            if masked.numel() == 0:
                break
            logits = logits_fn(x)[0, masked].float()
            result.nfe += 1
            if temperature > 0:
                logits = logits / temperature
            probs = torch.softmax(logits, -1)

            order = torch.argsort(error_proxy(probs, proxy), stable=True)
            if method == "eb":
                n = entropy_bounded_count(entropy(probs)[order], gamma)
            elif method == "topk":
                n = min(k, order.numel())
            else:
                raise ValueError(f"unknown method: {method}")

            chosen = order[:n]
            x[0, masked[chosen]] = _draw(probs[chosen], temperature, generator).to(x.dtype)
            result.unmasked_per_step.append(n)

            if stop.numel() and _finished(x[0, p_len:], mask_id, stop):
                result.stopped_early = True
                result.tokens = x
                return result
    result.tokens = x
    return result


def _finished(gen: torch.Tensor, mask_id: int, stop: torch.Tensor) -> bool:
    hits = torch.isin(gen, stop).nonzero()
    if hits.numel() == 0:
        return False
    first = int(hits[0])
    return bool((gen[:first] != mask_id).all())
