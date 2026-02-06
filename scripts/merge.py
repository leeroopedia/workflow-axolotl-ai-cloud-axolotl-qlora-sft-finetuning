#!/usr/bin/env python3
"""
Merge trained LoRA adapters into the base model.

Produces a standalone model that can be loaded without the PEFT library.

Usage:
    python scripts/merge.py --config config/default.yaml
    python scripts/merge.py --config config/default.yaml --adapter_dir ./outputs/qlora-sft
    python scripts/merge.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.training.export import merge_lora_and_save
from src.utils.config import load_config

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
        help="Path to the YAML configuration file used during training",
    )
    parser.add_argument(
        "--adapter_dir",
        type=str,
        default=None,
        help="Directory containing trained adapter weights (defaults to output_dir from config)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    merged_path = merge_lora_and_save(cfg, adapter_dir=args.adapter_dir)
    logger.info("Merged model saved to %s", merged_path)


if __name__ == "__main__":
    main()
