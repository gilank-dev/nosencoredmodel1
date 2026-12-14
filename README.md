# Full-GPU 32B Uncensored LLM Inference (Kaggle T4 x2)

Run 32B-parameter language models across dual NVIDIA T4 GPUs (2x 16 GB = 32 GB total VRAM) on Kaggle using 4-bit NF4 quantization (`bitsandbytes`) with `device_map="auto"` and zero CPU offloading.

## Overview

- **Target Hardware:** Kaggle `GPU T4 x2` (32 GB total VRAM, capped at `14GiB` per GPU)
- **Quantization:** 4-bit NF4 (`bitsandbytes`)
- **Default Model:** `ibyteohdear/qwen3_32b_bnb_nf4-Thinking-abliterated-v1`

## Repository Contents

- `run_uncensored_32b_t4x2.py` - Main inference runner with automatic CUDA multi-GPU detection and memory allocation
- `kaggle_kernel/` - Kaggle kernel configuration and notebook assets

## Usage

1. Enable **GPU T4 x2** in your Kaggle Notebook settings.
2. Run the inference script:

```bash
python run_uncensored_32b_t4x2.py
```