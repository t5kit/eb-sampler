"""Adapters that turn Hugging Face masked diffusion LMs into ``logits_fn`` callables.

Requires the ``hf`` extra: ``pip install -e ".[hf]"``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .sampler import LogitsFn

# These models ship their own Python code (``trust_remote_code=True``). Pin the Hub commit
# so that a later push to the model repo cannot change the code that runs on your machine.
# Bump these only after reviewing the new remote code.
LLADA_REVISION = "08b83a6feb34df1a6011b80c3c00c7563e963b07"  # GSAI-ML/LLaDA-8B-Instruct
DREAM_REVISION = "05334cb9faaf763692dcf9d8737c642be2b2a6ae"  # Dream-org/Dream-v0-Instruct-7B


@dataclass
class LoadedModel:
    logits_fn: LogitsFn
    tokenizer: object
    mask_id: int
    stop_ids: list[int]
    device: torch.device

    def encode_chat(self, user_message: str) -> torch.Tensor:
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_message}], add_generation_prompt=True, tokenize=False
        )
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        return torch.tensor([ids], device=self.device)

    def decode(self, ids: torch.Tensor) -> str:
        return self.tokenizer.decode(ids.tolist(), skip_special_tokens=True)


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load(name: str, revision: str, device: torch.device | None):
    from transformers import AutoModel, AutoTokenizer

    device = device or default_device()
    tok = AutoTokenizer.from_pretrained(name, revision=revision, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        name, revision=revision, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    return model.to(device).eval(), tok, device


def load_llada(
    name: str = "GSAI-ML/LLaDA-8B-Instruct",
    device: torch.device | None = None,
    revision: str = LLADA_REVISION,
) -> LoadedModel:
    model, tok, device = _load(name, revision, device)

    def logits_fn(x: torch.Tensor) -> torch.Tensor:
        return model(x).logits

    stop_ids = [i for i in (tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")) if i]
    return LoadedModel(logits_fn, tok, 126336, sorted(set(stop_ids)), device)


def load_dream(
    name: str = "Dream-org/Dream-v0-Instruct-7B",
    device: torch.device | None = None,
    revision: str = DREAM_REVISION,
) -> LoadedModel:
    model, tok, device = _load(name, revision, device)

    def logits_fn(x: torch.Tensor) -> torch.Tensor:
        logits = model(x).logits
        # Dream predicts the *next* token at each position; shift to align with x.
        return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)

    return LoadedModel(logits_fn, tok, tok.mask_token_id, [tok.eos_token_id], device)
