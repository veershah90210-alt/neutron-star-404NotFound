"""Reusable Hugging Face model & tokenizer loader with revision pinning and <=500M guard."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_ALLOWED_PARAMETERS = 500_000_000


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    tokenizer: Any
    repo_id: str
    revision: str
    total_params: int
    trainable_params: int
    device: str


def count_parameters(model: Any) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but no CUDA device is available.")
    return requested


def load_model_and_tokenizer(
    repo_id: str,
    revision: str,
    *,
    device: str = "auto",
    dtype: str = "auto",
    enforce_param_limit: bool = True,
    local_files_only: bool = False,
) -> LoadedModel:
    """Load a causal LM and tokenizer at an exact revision, enforcing the 500M limit."""
    if not revision or revision.startswith("TBD"):
        raise ValueError(
            f"Exact commit SHA revision required for '{repo_id}'. "
            "Declare and pin the revision in configs/models.yaml before loading for experiments."
        )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    resolved_device = resolve_device(device)
    if dtype == "auto":
        torch_dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    else:
        torch_dtype = getattr(torch, dtype)

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        revision=revision,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        revision=revision,
        torch_dtype=torch_dtype,
        local_files_only=local_files_only,
    )
    model.to(resolved_device)

    total_params, trainable_params = count_parameters(model)
    if enforce_param_limit and total_params > MAX_ALLOWED_PARAMETERS:
        raise ValueError(
            f"Model '{repo_id}' has {total_params:,} parameters, exceeding the "
            f"{MAX_ALLOWED_PARAMETERS:,} limit."
        )

    return LoadedModel(
        model=model,
        tokenizer=tokenizer,
        repo_id=repo_id,
        revision=revision,
        total_params=total_params,
        trainable_params=trainable_params,
        device=resolved_device,
    )
