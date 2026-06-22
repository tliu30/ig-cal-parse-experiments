#!/usr/bin/env bash

TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "google/gemma-3-270m-it" -d ./data/posts-bundled/messages.jsonl --out "fine-tuned/gemma-3-270m-it"
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "HuggingFaceTB/SmolVLM-256M-Instruct" -d ./data/posts-bundled/messages.jsonl --out "fine-tuned/SmolVLM-256M-Instruct"
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "HuggingFaceTB/SmolVLM-500M-Instruct" -d ./data/posts-bundled/messages.jsonl --out "fine-tuned/SmolVLM-500M-Instruct"
TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "google/gemma-3-270m-it" -d ./data/posts-bundled/multimodal.jsonl --out "fine-tuned/gemma-3-270m-it-MM"
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "HuggingFaceTB/SmolVLM-256M-Instruct" -d ./data/posts-bundled/multimodal.jsonl --out "fine-tuned/SmolVLM-256M-Instruct-MM"
# TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 uv run pretraining.py -m "HuggingFaceTB/SmolVLM-500M-Instruct" -d ./data/posts-bundled/multimodal.jsonl --out "fine-tuned/SmolVLM-500M-Instruct-MM"
