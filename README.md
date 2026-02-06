# QLoRA SFT Fine-Tuning Workflow

> Parameter-efficient supervised fine-tuning of large language models using QLoRA — train on a single GPU with minimal memory.

## Overview

### What is this?

This project implements an end-to-end workflow for fine-tuning large language models (LLMs) using QLoRA (Quantized Low-Rank Adapters). The base model is loaded in 4-bit precision to save GPU memory, and small trainable adapter matrices are injected into the model. Only these adapters are trained, which dramatically reduces the hardware requirements while preserving model quality.

### Why use this?

Fine-tuning a 7B+ parameter model normally requires multiple high-end GPUs. QLoRA makes it possible to fine-tune the same model on a single consumer GPU (16-24 GB VRAM) by quantizing the base weights to 4-bit and training only the tiny LoRA adapter layers — typically less than 1% of total parameters. This workflow handles configuration, dataset preparation, quantized model loading, adapter injection, training, and export.

### When to use this?

Use this workflow when you have a labeled instruction-following, chat, or completion dataset and want to adapt a pre-trained LLM to your domain or style under GPU memory constraints.

**Example use cases:**

- Fine-tuning Llama 3 on domain-specific instructions (legal, medical, coding)
- Teaching a base model a particular response style or format
- Creating a specialised chatbot from a foundation model on a single GPU
- Rapid prototyping of fine-tuned models before committing to full fine-tuning

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with 16 GB+ VRAM (Ampere or newer recommended for bf16)
- CUDA 12.1+

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-axolotl-ai-cloud-axolotl-qlora-sft-finetuning.git
cd workflow-axolotl-ai-cloud-axolotl-qlora-sft-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run training with the default config (Llama-3.2-1B on Alpaca)
python scripts/train.py --config config/default.yaml

# Override parameters from the command line
python scripts/train.py --config config/default.yaml \
    --base_model meta-llama/Llama-3.2-3B \
    --lora_r 32 \
    --num_epochs 5

# Merge the adapter into the base model for deployment
python scripts/merge.py --config config/default.yaml

# Evaluate the trained model
python scripts/evaluate.py --config config/default.yaml
```

---

## Project Structure

```
workflow-axolotl-ai-cloud-axolotl-qlora-sft-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # Default training configuration
│   └── experiments/
│       └── llama3_alpaca.yaml    # Example experiment config
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading, formatting, tokenization
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loader.py             # Base model + tokenizer loading with quantization
│   │   └── adapter.py            # LoRA adapter configuration and injection
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py            # Trainer construction and training loop
│   │   └── export.py             # Model saving and LoRA merging
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and validation
│       └── helpers.py            # Device detection, seeding, dtype resolution
├── scripts/
│   ├── train.py                  # Main training entry point
│   ├── merge.py                  # LoRA adapter → base model merge
│   └── evaluate.py               # Evaluation script
└── tests/
    ├── __init__.py
    └── test_config.py            # Configuration unit tests
```

**Why this structure?** The workflow follows ML training conventions: `config/` holds YAML-driven hyperparameters, `src/` separates data, model, and training concerns, and `scripts/` provides CLI entry points. This mirrors the Axolotl source architecture while remaining self-contained.

---

## Configuration

All training parameters live in a single YAML file. The default config (`config/default.yaml`) is fully commented and ready to run.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_model` | HuggingFace model ID or local path | `meta-llama/Llama-3.2-1B` |
| `adapter` | Adapter type (`qlora` or `lora`) | `qlora` |
| `load_in_4bit` | Enable 4-bit quantization | `true` |
| `lora_r` | LoRA rank — controls adapter capacity | `16` |
| `lora_alpha` | LoRA scaling factor | `32` |
| `lora_dropout` | Dropout on adapter layers | `0.05` |
| `lora_target_linear` | Auto-target all linear layers | `true` |
| `sequence_len` | Maximum token sequence length | `2048` |
| `num_epochs` | Number of training epochs | `3` |
| `micro_batch_size` | Per-device batch size | `2` |
| `gradient_accumulation_steps` | Gradient accumulation steps | `4` |
| `learning_rate` | Peak learning rate | `2e-4` |
| `lr_scheduler` | Learning rate schedule | `cosine` |
| `flash_attention` | Use Flash Attention 2 | `true` |
| `sample_packing` | Pack short sequences together | `true` |
| `gradient_checkpointing` | Trade compute for memory | `true` |
| `val_set_size` | Fraction of data for evaluation | `0.05` |

### Dataset Configuration

Datasets are defined as a list in the YAML config:

```yaml
datasets:
  - path: "mhenrichsen/alpaca_2k_test"   # HuggingFace Hub path or local file
    type: "alpaca"                         # Prompt template format
    split: "train"                         # Dataset split to use
```

Supported `type` values:
- `alpaca` — Instruction / Input / Output format
- `completion` — Raw text with a `text` column

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows seven steps, each mapped to a module in `src/`:

1. **Configuration** (`src/utils/config.py`) — Load YAML, apply defaults, merge CLI overrides
2. **Validation** (`src/utils/config.py`) — Check for conflicting settings and missing fields
3. **Dataset Preparation** (`src/data/dataset.py`) — Load from Hub, apply prompt template, tokenize, split
4. **Model Loading** (`src/models/loader.py`) — Load base model with 4-bit BitsAndBytes quantization
5. **LoRA Injection** (`src/models/adapter.py`) — Prepare for k-bit training, create LoRA config, wrap model
6. **Training** (`src/training/trainer.py`) — Build HuggingFace Trainer, execute training loop
7. **Saving & Export** (`src/training/export.py`) — Save adapter weights; optionally merge into base model

### Resuming Training

If training is interrupted, resume from the last checkpoint:

```bash
python scripts/train.py --config config/default.yaml \
    --resume_from_checkpoint ./outputs/qlora-sft/checkpoint-100
```

### Merging the Adapter

After training, merge the LoRA adapter into the base model for standalone deployment:

```bash
python scripts/merge.py --config config/default.yaml
# Output: ./outputs/qlora-sft/merged/
```

The merged model can be loaded directly with `transformers` without PEFT.

### Experiment Tracking

Enable Weights & Biases by uncommenting the relevant lines in your config:

```yaml
wandb_project: "qlora-sft"
wandb_run_name: "llama3-alpaca-run1"
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/utils/config.py
python -m py_compile src/data/dataset.py
python -m py_compile src/models/loader.py
python -m py_compile src/models/adapter.py
python -m py_compile src/training/trainer.py
python -m py_compile src/training/export.py
python -m py_compile scripts/train.py
```

---

## References

- [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) — The reference training framework this workflow is based on
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — Dettmers et al., "QLoRA: Efficient Finetuning of Quantized Language Models"
- [PEFT Library](https://github.com/huggingface/peft) — HuggingFace Parameter-Efficient Fine-Tuning
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — Quantization library for 4-bit/8-bit training
- [Axolotl Configuration Reference](https://docs.axolotl.ai/docs/config-reference.html)

---

## License

This project is released under the Apache 2.0 License, consistent with the upstream Axolotl project.
