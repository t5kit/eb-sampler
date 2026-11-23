import math

import pytest
import torch

from eb_sampler import entropy, entropy_bounded_count, error_proxy, sample

MASK = 0
V = 8


def test_entropy_bounded_count_matches_algorithm():
    h = torch.tensor([0.0, 0.001, 0.002, 0.5, 0.0])
    # prefix sums minus max: [0, 0, 0.001, 0.003, 0.003]
    assert entropy_bounded_count(h, 0.0) == 2
    assert entropy_bounded_count(h, 0.001) == 3
    assert entropy_bounded_count(h, 0.01) == 5
    assert entropy_bounded_count(torch.tensor([3.0, 3.0]), 0.0) == 1  # always >= 1
    assert entropy_bounded_count(torch.tensor([]), 1.0) == 0


def test_error_proxies_rank_confident_first():
    probs = torch.tensor([[0.25, 0.25, 0.25, 0.25], [0.97, 0.01, 0.01, 0.01]])
    for kind in ("entropy", "confidence", "margin"):
        e = error_proxy(probs, kind)
        assert e[1] < e[0], kind
    assert math.isclose(float(entropy(probs[:1])), math.log(4), rel_tol=1e-6)


def fixed_model(target: torch.Tensor, sharp: float):
    """Predicts ``target`` everywhere with confidence controlled by ``sharp``."""

    def logits_fn(x):
        logits = torch.zeros(1, x.shape[1], V)
        logits[0, torch.arange(x.shape[1]), target[: x.shape[1]]] = sharp
        return logits

    return logits_fn


def test_confident_model_unmasks_everything_in_one_step():
    prompt = torch.tensor([[5, 6]])
    target = torch.tensor([5, 6, 1, 2, 3, 4, 1, 2])
    r = sample(fixed_model(target, 50.0), prompt, gen_length=6, mask_id=MASK, gamma=0.01)
    assert r.nfe == 1
    assert r.tokens[0].tolist() == target.tolist()


def test_uncertain_model_falls_back_to_one_token_per_step():
    prompt = torch.tensor([[5]])
    target = torch.tensor([5, 1, 2, 3, 4])
    r = sample(fixed_model(target, 0.5), prompt, gen_length=4, mask_id=MASK, gamma=0.01)
    assert r.nfe == 4
    assert r.unmasked_per_step == [1, 1, 1, 1]
    assert r.tokens[0].tolist() == target.tolist()


def test_topk_unmasks_fixed_count_per_block():
    prompt = torch.tensor([[5]])
    target = torch.tensor([5, 1, 2, 3, 4, 1, 2, 3, 4])
    r = sample(
        fixed_model(target, 0.5), prompt, gen_length=8, mask_id=MASK,
        method="topk", k=3, block_length=4,
    )
    assert r.unmasked_per_step == [3, 1, 3, 1]
    assert r.nfe == 4


def test_generate_until_stops_once_prefix_is_complete():
    prompt = torch.tensor([[5]])
    target = torch.tensor([5, 1, 7, 2, 3, 4, 1])  # 7 = stop token
    r = sample(
        fixed_model(target, 50.0), prompt, gen_length=6, mask_id=MASK,
        method="topk", k=1, proxy="entropy", stop_ids=[7],
    )
    assert r.stopped_early
    assert r.nfe == 2  # positions 1 and 2 are unmasked first (stable left-to-right order)
    assert r.tokens[0, :3].tolist() == [5, 1, 7]


def test_rejects_batches():
    with pytest.raises(ValueError):
        model = fixed_model(torch.zeros(4, dtype=torch.long), 1.0)
        sample(model, torch.ones(2, 2, dtype=torch.long), gen_length=2, mask_id=MASK)
