"""
Model saving and LoRA adapter merging for deployment.

Provides utilities to save trained adapter weights and optionally merge
them back into the base model for standalone inference.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

from src.utils.helpers import resolve_torch_dtype

logger = logging.getLogger(__name__)


def save_model(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    cfg: dict[str, Any],
) -> Path:
    """Save the trained LoRA adapter weights and tokenizer.

    Only the small adapter weights are written — the base model is not
    duplicated.

    Args:
        model: Trained ``PeftModel``.
        tokenizer: Tokenizer to save alongside the adapter.
        cfg: Workflow configuration dictionary.

    Returns:
        Path to the output directory.
    """
    output_dir = Path(cfg.get("output_dir", "./outputs/qlora-sft"))
    output_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info("Adapter weights saved to %s", output_dir)
    return output_dir


def merge_lora_and_save(
    cfg: dict[str, Any],
    adapter_dir: str | Path | None = None,
) -> Path:
    """Merge LoRA adapters into the base model and save the result.

    This produces a standalone model that can be loaded without PEFT.

    Args:
        cfg: Workflow configuration dictionary.
        adapter_dir: Directory containing the trained adapter.  Defaults to
            ``cfg["output_dir"]``.

    Returns:
        Path to the merged model directory.
    """
    adapter_dir = Path(adapter_dir or cfg["output_dir"])
    merged_dir = adapter_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    model_name = cfg["base_model"]
    compute_dtype = resolve_torch_dtype(cfg.get("bnb_4bit_compute_dtype", "bfloat16"))

    logger.info("Loading base model '%s' for merging (unquantized)...", model_name)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=compute_dtype,
        trust_remote_code=cfg.get("trust_remote_code", False),
    )

    logger.info("Loading adapter from %s ...", adapter_dir)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))

    logger.info("Merging adapter weights into base model...")
    merged_model = model.merge_and_unload(progressbar=True)

    # Cast to target dtype
    try:
        merged_model = merged_model.to(compute_dtype)
    except Exception:
        logger.warning("Could not cast merged model to %s — saving as-is", compute_dtype)

    merged_model.config.do_sample = True
    merged_model.config.use_cache = True

    merged_model.save_pretrained(merged_dir)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(merged_dir)

    logger.info("Merged model saved to %s", merged_dir)
    return merged_dir
