"""
Shared helpers for device detection, seeding, and dtype resolution.
"""

from __future__ import annotations

import logging
import random
from typing import Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def get_device_info() -> dict[str, Any]:
    """Return a summary of the available accelerator.

    Returns:
        Dictionary with keys ``device``, ``device_name``, ``bf16_capable``,
        ``gpu_count``, and ``total_memory_gb`` (per-device).
    """
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "device": "cuda",
            "device_name": props.name,
            "bf16_capable": props.major >= 8,  # Ampere+
            "gpu_count": torch.cuda.device_count(),
            "total_memory_gb": round(props.total_mem / 1024**3, 1),
        }
    return {
        "device": "cpu",
        "device_name": "cpu",
        "bf16_capable": False,
        "gpu_count": 0,
        "total_memory_gb": 0,
    }


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info("Random seed set to %d", seed)


def resolve_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert a string dtype name to a ``torch.dtype``.

    Args:
        dtype_str: One of ``"float16"``, ``"bfloat16"``, ``"float32"``.

    Returns:
        Corresponding ``torch.dtype``.

    Raises:
        ValueError: If the string is not recognised.
    """
    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_str not in mapping:
        raise ValueError(
            f"Unknown dtype '{dtype_str}'. Choose from {list(mapping.keys())}."
        )
    return mapping[dtype_str]
