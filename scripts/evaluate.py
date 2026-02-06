#!/usr/bin/env python3
"""
Evaluate a trained QLoRA model on a held-out dataset.

Loads the adapter (or merged model) and computes eval loss / perplexity.

Usage:
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --config config/default.yaml --model_dir ./outputs/qlora-sft
    python scripts/evaluate.py --help
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import load_and_prepare_datasets
from src.models.loader import load_tokenizer
from src.utils.config import load_config, validate_config
from src.utils.helpers import set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Directory containing trained adapter or merged model (defaults to output_dir)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = validate_config(cfg)
    set_seed(cfg.get("seed", 42))

    model_dir = Path(args.model_dir or cfg["output_dir"])

    tokenizer = load_tokenizer(cfg)
    _, eval_dataset = load_and_prepare_datasets(cfg, tokenizer)

    if eval_dataset is None:
        logger.error("No eval split — set val_set_size > 0 in the config.")
        sys.exit(1)

    # Try loading as adapter first, fall back to standalone model
    merged_path = model_dir / "merged"
    if merged_path.exists():
        logger.info("Loading merged model from %s", merged_path)
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(merged_path), torch_dtype="auto")
    else:
        logger.info("Loading base model + adapter from %s", model_dir)
        from transformers import AutoModelForCausalLM

        from src.utils.helpers import resolve_torch_dtype

        base_model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            torch_dtype=resolve_torch_dtype(cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        )
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_model, str(model_dir))

    from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

    eval_args = TrainingArguments(
        output_dir=str(model_dir / "eval_results"),
        per_device_eval_batch_size=cfg.get("micro_batch_size", 2),
        bf16=cfg.get("bf16", True),
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=eval_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        tokenizer=tokenizer,
    )

    metrics = trainer.evaluate()
    perplexity = math.exp(metrics["eval_loss"]) if "eval_loss" in metrics else None

    logger.info("Evaluation results:")
    for key, value in sorted(metrics.items()):
        logger.info("  %s = %s", key, value)
    if perplexity is not None:
        logger.info("  perplexity = %.2f", perplexity)


if __name__ == "__main__":
    main()
