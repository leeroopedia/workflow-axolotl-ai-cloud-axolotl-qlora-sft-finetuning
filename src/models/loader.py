"""
Model loading with 4-bit quantization for QLoRA training.

Handles BitsAndBytes configuration, Flash Attention setup, and model
instantiation from HuggingFace Hub or local checkpoints.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from src.utils.helpers import resolve_torch_dtype

logger = logging.getLogger(__name__)


def _build_quantization_config(cfg: dict[str, Any]) -> BitsAndBytesConfig | None:
    """Create a BitsAndBytesConfig for 4-bit QLoRA quantization.

    Args:
        cfg: Workflow configuration dictionary.

    Returns:
        A ``BitsAndBytesConfig`` if 4-bit loading is enabled, else ``None``.
    """
    if not cfg.get("load_in_4bit", False):
        return None

    compute_dtype = resolve_torch_dtype(cfg.get("bnb_4bit_compute_dtype", "bfloat16"))

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=cfg.get("bnb_4bit_use_double_quant", True),
        bnb_4bit_compute_dtype=compute_dtype,
    )
    logger.info(
        "4-bit quantization: quant_type=%s, double_quant=%s, compute_dtype=%s",
        bnb_config.bnb_4bit_quant_type,
        bnb_config.bnb_4bit_use_double_quant,
        compute_dtype,
    )
    return bnb_config


def _resolve_attn_implementation(cfg: dict[str, Any]) -> str | None:
    """Pick an attention implementation based on config flags.

    Args:
        cfg: Workflow configuration dictionary.

    Returns:
        ``"flash_attention_2"``, ``"sdpa"``, or ``None`` for the default.
    """
    if cfg.get("flash_attention", False):
        return "flash_attention_2"
    return None


def load_tokenizer(cfg: dict[str, Any]) -> PreTrainedTokenizer:
    """Load and configure the tokenizer.

    Args:
        cfg: Workflow configuration dictionary.

    Returns:
        Configured ``PreTrainedTokenizer``.
    """
    model_name = cfg["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=cfg.get("trust_remote_code", False),
        use_fast=True,
    )

    # Ensure a pad token exists (many LLMs lack one)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Set pad_token to eos_token (%s)", tokenizer.eos_token)

    return tokenizer


def load_base_model(cfg: dict[str, Any]) -> PreTrainedModel:
    """Load the base model with quantization and attention config applied.

    The model's weights are frozen (non-trainable).  Adapter layers will be
    injected separately via :func:`src.models.adapter.apply_lora_adapter`.

    Args:
        cfg: Workflow configuration dictionary.

    Returns:
        A quantized ``PreTrainedModel`` ready for adapter injection.
    """
    model_name = cfg["base_model"]
    quant_config = _build_quantization_config(cfg)
    attn_impl = _resolve_attn_implementation(cfg)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": cfg.get("trust_remote_code", False),
        "torch_dtype": resolve_torch_dtype(cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config
    if attn_impl is not None:
        model_kwargs["attn_implementation"] = attn_impl

    logger.info("Loading model '%s' ...", model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    # Gradient checkpointing
    if cfg.get("gradient_checkpointing", False):
        gc_kwargs = cfg.get("gradient_checkpointing_kwargs", {"use_reentrant": False})
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        logger.info("Gradient checkpointing enabled")

    logger.info(
        "Model loaded: %s parameters (%.1f B)",
        f"{model.num_parameters():,}",
        model.num_parameters() / 1e9,
    )
    return model


def load_model_and_tokenizer(
    cfg: dict[str, Any],
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Convenience wrapper that loads both the tokenizer and model.

    Args:
        cfg: Workflow configuration dictionary.

    Returns:
        Tuple of ``(model, tokenizer)``.
    """
    tokenizer = load_tokenizer(cfg)
    model = load_base_model(cfg)
    return model, tokenizer
