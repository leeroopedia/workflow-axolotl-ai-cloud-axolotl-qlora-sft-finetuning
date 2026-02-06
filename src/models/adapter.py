"""
LoRA adapter injection for parameter-efficient fine-tuning.

Configures and applies low-rank adapter matrices to the quantized base model
so that only a small fraction of parameters are trainable.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


def _find_target_modules(
    model: PreTrainedModel,
    cfg: dict[str, Any],
) -> list[str]:
    """Determine which modules should receive LoRA adapters.

    When ``lora_target_linear`` is ``True`` the function automatically
    discovers all unique ``torch.nn.Linear`` layer *names* in the model.
    Otherwise it falls back to an explicit ``lora_target_modules`` list.

    Args:
        model: The base model to inspect.
        cfg: Workflow configuration dictionary.

    Returns:
        A list of module name strings.
    """
    explicit = cfg.get("lora_target_modules")
    if explicit:
        logger.info("Using explicit target modules: %s", explicit)
        return list(explicit)

    if cfg.get("lora_target_linear", True):
        target_names: set[str] = set()
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                # Use the final component (e.g. "q_proj") not the full path
                short_name = name.split(".")[-1]
                target_names.add(short_name)
        # Exclude lm_head / output projection to avoid stability issues
        target_names -= {"lm_head"}
        targets = sorted(target_names)
        logger.info("Auto-detected %d linear target modules: %s", len(targets), targets)
        return targets

    raise ValueError(
        "Either 'lora_target_modules' or 'lora_target_linear: true' must be set."
    )


def apply_lora_adapter(
    model: PreTrainedModel,
    cfg: dict[str, Any],
) -> PeftModel:
    """Prepare the model for QLoRA and inject LoRA adapters.

    Steps:
        1. Prepare model for k-bit training (freeze base, cast norms to fp32).
        2. Build a ``LoraConfig`` from the workflow configuration.
        3. Wrap the model with ``get_peft_model``.

    Args:
        model: A quantized base model returned by
            :func:`src.models.loader.load_base_model`.
        cfg: Workflow configuration dictionary.

    Returns:
        A ``PeftModel`` with trainable LoRA parameters.
    """
    # Step 1 — prepare for k-bit training
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg.get("gradient_checkpointing", True),
    )

    # Step 2 — build LoRA config
    target_modules = _find_target_modules(model, cfg)
    modules_to_save = cfg.get("lora_modules_to_save") or None

    lora_config = LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules=target_modules,
        modules_to_save=modules_to_save,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    logger.info(
        "LoRA config: r=%d, alpha=%d, dropout=%.2f, targets=%s",
        lora_config.r,
        lora_config.lora_alpha,
        lora_config.lora_dropout,
        lora_config.target_modules,
    )

    # Step 3 — wrap
    peft_model = get_peft_model(model, lora_config)

    trainable, total = peft_model.get_nb_trainable_parameters()
    logger.info(
        "Trainable parameters: %s / %s (%.2f%%)",
        f"{trainable:,}",
        f"{total:,}",
        100.0 * trainable / total,
    )
    return peft_model
