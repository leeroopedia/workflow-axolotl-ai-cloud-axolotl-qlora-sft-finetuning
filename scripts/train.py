#!/usr/bin/env python3
"""
QLoRA SFT fine-tuning — main training entry point.

Usage:
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/experiments/llama3_alpaca.yaml
    python scripts/train.py --config config/default.yaml --base_model mistralai/Mistral-7B-v0.1
    python scripts/train.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is on sys.path so ``src`` is importable.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.data.dataset import load_and_prepare_datasets
from src.models.adapter import apply_lora_adapter
from src.models.loader import load_model_and_tokenizer
from src.training.export import save_model
from src.training.trainer import build_trainer, execute_training
from src.utils.config import load_config, validate_config
from src.utils.helpers import get_device_info, set_seed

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
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Override base model identifier",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--lora_r",
        type=int,
        default=None,
        help="Override LoRA rank",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to a checkpoint directory to resume training from",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Step 1: Configuration ─────────────────────────────────────────
    logger.info("Step 1/7: Loading configuration")
    cfg = load_config(
        args.config,
        base_model=args.base_model,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
    )

    # ── Step 2: Validation ────────────────────────────────────────────
    logger.info("Step 2/7: Validating configuration")
    cfg = validate_config(cfg)

    device_info = get_device_info()
    logger.info("Device: %s (%s), bf16=%s", device_info["device"], device_info["device_name"], device_info["bf16_capable"])

    set_seed(cfg.get("seed", 42))

    # ── Step 3: Dataset preparation ───────────────────────────────────
    logger.info("Step 3/7: Preparing datasets")
    model, tokenizer = load_model_and_tokenizer(cfg)

    train_dataset, eval_dataset = load_and_prepare_datasets(cfg, tokenizer)

    # ── Step 4: Model loading (already done above for tokenizer) ──────
    logger.info("Step 4/7: Model loaded with quantization")

    # ── Step 5: LoRA adapter injection ────────────────────────────────
    logger.info("Step 5/7: Injecting LoRA adapters")
    peft_model = apply_lora_adapter(model, cfg)

    # ── Step 6: Training ──────────────────────────────────────────────
    logger.info("Step 6/7: Starting training")
    trainer = build_trainer(peft_model, tokenizer, train_dataset, eval_dataset, cfg)
    execute_training(trainer, resume_from_checkpoint=args.resume_from_checkpoint)

    # ── Step 7: Save ──────────────────────────────────────────────────
    logger.info("Step 7/7: Saving model")
    output_path = save_model(peft_model, tokenizer, cfg)
    logger.info("Training complete! Adapter saved to %s", output_path)
    logger.info("To merge adapter into base model, run: python scripts/merge.py --config %s", args.config)


if __name__ == "__main__":
    main()
