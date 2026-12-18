#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/data/namethatllm/hf_cache
export HF_HUB_CACHE=/data/namethatllm/hf_cache/hub
export PYTHONUNBUFFERED=1
PY=/data/namethatllm/venv/bin/python

echo "=== Wave 2A: ModernBERT-base (pool_dev10_clean_plus_t1 -> 5-fold train) ==="
$PY -m ntl.train_encoder \
  --exp_name enc_modernbert_dev10_clean \
  --model_name answerdotai/ModernBERT-base \
  --pool_path /data/namethatllm/processed/pool_dev10_clean_plus_t1.parquet \
  --stage1_epochs 2 \
  --stage2_epochs 5 \
  --stage1_lr 4e-5 \
  --stage2_lr 2e-5 \
  --batch_size 16 \
  --grad_accum 2 \
  --max_len 384

echo "=== Wave 2B: DeBERTa-v3-base (pool_dev10_clean_plus_t1 -> 5-fold train) ==="
$PY -m ntl.train_encoder \
  --exp_name enc_deberta_dev10_clean \
  --model_name microsoft/deberta-v3-base \
  --pool_path /data/namethatllm/processed/pool_dev10_clean_plus_t1.parquet \
  --stage1_epochs 2 \
  --stage2_epochs 5 \
  --stage1_lr 3e-5 \
  --stage2_lr 1.5e-5 \
  --batch_size 8 \
  --grad_accum 4 \
  --max_len 384
