"""Tests for configuration loading and validation."""

import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import load_config, validate_config


@pytest.fixture
def tmp_config(tmp_path: Path) -> Path:
    """Create a minimal valid YAML config in a temp file."""
    cfg = {
        "base_model": "meta-llama/Llama-3.2-1B",
        "datasets": [{"path": "mhenrichsen/alpaca_2k_test", "type": "alpaca"}],
        "output_dir": str(tmp_path / "output"),
    }
    config_file = tmp_path / "test_config.yaml"
    config_file.write_text(yaml.dump(cfg))
    return config_file


def test_load_config_applies_defaults(tmp_config: Path):
    cfg = load_config(tmp_config)
    assert cfg["lora_r"] == 16
    assert cfg["lora_alpha"] == 32
    assert cfg["adapter"] == "qlora"


def test_load_config_overrides(tmp_config: Path):
    cfg = load_config(tmp_config, lora_r=64)
    assert cfg["lora_r"] == 64


def test_validate_config_passes(tmp_config: Path):
    cfg = load_config(tmp_config)
    validated = validate_config(cfg)
    assert validated["base_model"] == "meta-llama/Llama-3.2-1B"


def test_validate_config_missing_model():
    with pytest.raises(ValueError, match="base_model"):
        validate_config({"datasets": [{"path": "x"}]})


def test_validate_config_missing_datasets():
    with pytest.raises(ValueError, match="datasets"):
        validate_config({"base_model": "x"})


def test_validate_config_conflicting_dtypes(tmp_config: Path):
    cfg = load_config(tmp_config)
    cfg["bf16"] = True
    cfg["fp16"] = True
    with pytest.raises(ValueError, match="bf16 and fp16"):
        validate_config(cfg)


def test_validate_config_auto_enables_4bit(tmp_config: Path):
    cfg = load_config(tmp_config)
    cfg["load_in_4bit"] = False
    cfg["adapter"] = "qlora"
    validated = validate_config(cfg)
    assert validated["load_in_4bit"] is True
