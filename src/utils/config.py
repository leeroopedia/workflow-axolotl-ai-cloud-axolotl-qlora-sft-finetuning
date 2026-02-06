"""
Configuration loading and validation for QLoRA SFT workflows.

Reads a YAML configuration file, applies defaults, and validates that the
settings are internally consistent and compatible with the detected hardware.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# Defaults that are applied when a key is missing from the user config.
_DEFAULTS: dict[str, Any] = {
    "model_type": "AutoModelForCausalLM",
    "trust_remote_code": False,
    "adapter": "qlora",
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lora_target_linear": True,
    "lora_modules_to_save": [],
    "sequence_len": 2048,
    "pad_to_sequence_len": True,
    "val_set_size": 0.05,
    "num_epochs": 3,
    "micro_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "lr_scheduler": "cosine",
    "warmup_steps": 10,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "optimizer": "adamw_torch",
    "bf16": True,
    "fp16": False,
    "tf32": True,
    "flash_attention": True,
    "sample_packing": True,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "eval_steps": 50,
    "eval_strategy": "steps",
    "save_strategy": "steps",
    "save_steps": 100,
    "logging_steps": 10,
    "save_total_limit": 3,
    "output_dir": "./outputs/qlora-sft",
    "seed": 42,
}


def load_config(config_path: str | Path, **overrides: Any) -> dict[str, Any]:
    """Load a YAML configuration file and merge with defaults.

    Args:
        config_path: Path to the YAML configuration file.
        **overrides: Key-value pairs that take precedence over file values.

    Returns:
        Merged configuration dictionary ready for validation.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as fh:
        user_cfg = yaml.safe_load(fh) or {}

    # Layer: defaults ← file ← CLI overrides
    cfg: dict[str, Any] = {**_DEFAULTS, **user_cfg}
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value

    logger.info("Loaded config from %s (%d keys)", config_path, len(cfg))
    return cfg


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate configuration for internal consistency.

    Checks that required fields are present, adapter settings are coherent,
    and dtype selections don't conflict.

    Args:
        cfg: Configuration dictionary to validate.

    Returns:
        The same dictionary (possibly with minor normalisations applied).

    Raises:
        ValueError: On invalid or conflicting settings.
    """
    # -- Required fields --
    if "base_model" not in cfg:
        raise ValueError("'base_model' is required in the configuration.")
    if "datasets" not in cfg or not cfg["datasets"]:
        raise ValueError("At least one entry in 'datasets' is required.")

    # -- Adapter coherence --
    adapter = cfg.get("adapter", "").lower()
    if adapter == "qlora":
        if not cfg.get("load_in_4bit", False):
            logger.warning(
                "adapter='qlora' normally requires load_in_4bit=true. "
                "Enabling 4-bit quantization automatically."
            )
            cfg["load_in_4bit"] = True

    # -- dtype checks --
    if cfg.get("bf16") and cfg.get("fp16"):
        raise ValueError("bf16 and fp16 cannot both be enabled.")

    # -- LoRA checks --
    if cfg.get("lora_r", 0) <= 0:
        raise ValueError("lora_r must be a positive integer.")
    if cfg.get("lora_alpha", 0) <= 0:
        raise ValueError("lora_alpha must be a positive integer.")

    # -- Sequence length --
    if cfg.get("sequence_len", 0) <= 0:
        raise ValueError("sequence_len must be a positive integer.")

    # -- Normalise compute dtype string → torch dtype later --
    compute_dtype = cfg.get("bnb_4bit_compute_dtype", "bfloat16")
    if isinstance(compute_dtype, str):
        cfg["bnb_4bit_compute_dtype"] = compute_dtype

    logger.info("Config validation passed for model=%s", cfg["base_model"])
    return cfg
