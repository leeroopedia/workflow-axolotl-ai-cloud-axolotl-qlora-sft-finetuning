"""
Trainer construction and training execution.

Wraps HuggingFace ``Trainer`` with the training arguments derived from the
workflow configuration, then executes the training loop.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from datasets import Dataset
from transformers import (
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
    Trainer,
    TrainingArguments,
)

logger = logging.getLogger(__name__)


def _build_training_args(cfg: dict[str, Any]) -> TrainingArguments:
    """Translate the workflow config into HuggingFace ``TrainingArguments``.

    Args:
        cfg: Validated workflow configuration dictionary.

    Returns:
        A ``TrainingArguments`` instance.
    """
    output_dir = cfg.get("output_dir", "./outputs/qlora-sft")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_epochs", 3),
        per_device_train_batch_size=cfg.get("micro_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 2e-4),
        lr_scheduler_type=cfg.get("lr_scheduler", "cosine"),
        warmup_steps=cfg.get("warmup_steps", 10),
        weight_decay=cfg.get("weight_decay", 0.0),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        optim=cfg.get("optimizer", "adamw_torch"),
        bf16=cfg.get("bf16", True),
        fp16=cfg.get("fp16", False),
        tf32=cfg.get("tf32", True),
        logging_steps=cfg.get("logging_steps", 10),
        eval_strategy=cfg.get("eval_strategy", "steps"),
        eval_steps=cfg.get("eval_steps", 50),
        save_strategy=cfg.get("save_strategy", "steps"),
        save_steps=cfg.get("save_steps", 100),
        save_total_limit=cfg.get("save_total_limit", 3),
        seed=cfg.get("seed", 42),
        report_to=cfg.get("report_to", "none"),
        remove_unused_columns=False,
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs=cfg.get(
            "gradient_checkpointing_kwargs", {"use_reentrant": False}
        ),
    )
    return args


def build_trainer(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    train_dataset: Dataset,
    eval_dataset: Dataset | None,
    cfg: dict[str, Any],
) -> Trainer:
    """Construct a ``Trainer`` from the workflow configuration.

    Args:
        model: The PeftModel (with LoRA adapters) to train.
        tokenizer: Tokenizer for the base model.
        train_dataset: Tokenized training dataset.
        eval_dataset: Tokenized evaluation dataset (may be ``None``).
        cfg: Validated workflow configuration dictionary.

    Returns:
        A configured ``Trainer`` instance.
    """
    training_args = _build_training_args(cfg)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )
    logger.info("Trainer built — output_dir=%s", training_args.output_dir)
    return trainer


def execute_training(
    trainer: Trainer,
    resume_from_checkpoint: str | None = None,
) -> None:
    """Run the training loop.

    Args:
        trainer: Configured ``Trainer`` instance.
        resume_from_checkpoint: Optional path to a checkpoint directory to
            resume from.
    """
    logger.info("Starting training...")
    result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    metrics = result.metrics

    logger.info("Training complete — metrics:")
    for key, value in sorted(metrics.items()):
        logger.info("  %s = %s", key, value)

    trainer.save_metrics("train", metrics)
