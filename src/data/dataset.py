"""
Dataset loading and preprocessing for SFT training.

Supports HuggingFace Hub datasets and local files.  Applies prompt templates
(Alpaca, chat-template, etc.) and optional train/eval splitting.
"""

from __future__ import annotations

import logging
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)

# ── Prompt templates ───────────────────────────────────────────────────────

ALPACA_TEMPLATE = (
    "Below is an instruction that describes a task, paired with an input that "
    "provides further context. Write a response that appropriately completes "
    "the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

ALPACA_NO_INPUT_TEMPLATE = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def _format_alpaca(example: dict[str, str]) -> dict[str, str]:
    """Apply the Alpaca prompt template to a single example."""
    if example.get("input", "").strip():
        text = ALPACA_TEMPLATE.format(
            instruction=example["instruction"],
            input=example["input"],
            output=example["output"],
        )
    else:
        text = ALPACA_NO_INPUT_TEMPLATE.format(
            instruction=example["instruction"],
            output=example["output"],
        )
    return {"text": text}


def _format_completion(example: dict[str, str]) -> dict[str, str]:
    """Pass through a ``text`` field unchanged."""
    return {"text": example["text"]}


_FORMAT_REGISTRY: dict[str, Any] = {
    "alpaca": _format_alpaca,
    "completion": _format_completion,
}


# ── Tokenisation ──────────────────────────────────────────────────────────


def _tokenize(
    examples: dict[str, list[str]],
    tokenizer: PreTrainedTokenizer,
    max_length: int,
) -> dict[str, list]:
    """Tokenize a batch of text examples.

    Args:
        examples: Batch of examples with a ``text`` key.
        tokenizer: HuggingFace tokenizer.
        max_length: Maximum sequence length (tokens).

    Returns:
        Tokenized batch with ``input_ids``, ``attention_mask``, and ``labels``.
    """
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        max_length=max_length,
        padding="max_length",
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


# ── Public API ────────────────────────────────────────────────────────────


def load_and_prepare_datasets(
    cfg: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
) -> tuple[Dataset, Dataset | None]:
    """Load, format, tokenize, and split datasets according to *cfg*.

    Args:
        cfg: Validated workflow configuration dictionary.
        tokenizer: Tokenizer matching the base model.

    Returns:
        Tuple of ``(train_dataset, eval_dataset)``.  ``eval_dataset`` is
        ``None`` when ``val_set_size`` is 0.
    """
    all_datasets: list[Dataset] = []

    for ds_spec in cfg["datasets"]:
        path = ds_spec["path"]
        ds_type = ds_spec.get("type", "alpaca")
        split = ds_spec.get("split", "train")

        logger.info("Loading dataset '%s' (type=%s, split=%s)", path, ds_type, split)
        raw_ds = load_dataset(path, split=split)

        # Apply prompt template
        formatter = _FORMAT_REGISTRY.get(ds_type)
        if formatter is None:
            raise ValueError(
                f"Unknown dataset type '{ds_type}'. "
                f"Supported: {list(_FORMAT_REGISTRY.keys())}"
            )
        formatted = raw_ds.map(formatter, remove_columns=raw_ds.column_names)
        all_datasets.append(formatted)

    # Concatenate multiple datasets
    from datasets import concatenate_datasets

    combined = concatenate_datasets(all_datasets) if len(all_datasets) > 1 else all_datasets[0]

    # Tokenize
    max_len = cfg.get("sequence_len", 2048)
    logger.info("Tokenizing %d examples (max_length=%d)", len(combined), max_len)
    tokenized = combined.map(
        lambda batch: _tokenize(batch, tokenizer, max_len),
        batched=True,
        remove_columns=combined.column_names,
    )

    # Train / eval split
    val_size = cfg.get("val_set_size", 0.0)
    if val_size and val_size > 0:
        split_ds: DatasetDict = tokenized.train_test_split(test_size=val_size, seed=cfg.get("seed", 42))
        train_ds = split_ds["train"]
        eval_ds = split_ds["test"]
        logger.info("Split: %d train / %d eval examples", len(train_ds), len(eval_ds))
    else:
        train_ds = tokenized
        eval_ds = None
        logger.info("Using full dataset for training (%d examples, no eval split)", len(train_ds))

    return train_ds, eval_ds
