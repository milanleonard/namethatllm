#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/data/namethatllm/hf_cache
export HF_HUB_CACHE=/data/namethatllm/hf_cache/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
PY=/data/namethatllm/venv/bin/python
POOL=/data/namethatllm/processed/pool_dev10_clean_plus_t1.parquet

# Controlled 4-way Fold-0 ablation on 9,000 balanced curated pool rows (500/class) -> Fold 0 train
# Tests: (1) letter readout vs cls head, (2) causal vs bidirectional attention, (3) plain text vs stylometric prefix

echo "=== Ablation 1/4: Qwen3-1.7B causal + letter readout ==="
$PY -m ntl.train_llm \
  --exp_name abl_qwen3_17b_causal_letter \
  --model_name Qwen/Qwen3-1.7B \
  --pool_path "$POOL" \
  --max_pool_rows 9000 \
  --quant bf16 \
  --readout letter \
  --attention causal \
  --stage1_epochs 1 \
  --stage2_epochs 3 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_len 320 \
  --folds 0

echo "=== Ablation 2/4: Qwen3-1.7B causal + cls_last head ==="
$PY -m ntl.train_llm \
  --exp_name abl_qwen3_17b_causal_cls \
  --model_name Qwen/Qwen3-1.7B \
  --pool_path "$POOL" \
  --max_pool_rows 9000 \
  --quant bf16 \
  --readout cls_last \
  --attention causal \
  --stage1_epochs 1 \
  --stage2_epochs 3 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_len 320 \
  --folds 0

echo "=== Ablation 3/4: Qwen3-1.7B bidirectional + letter readout ==="
$PY -m ntl.train_llm \
  --exp_name abl_qwen3_17b_bidir_letter \
  --model_name Qwen/Qwen3-1.7B \
  --pool_path "$POOL" \
  --max_pool_rows 9000 \
  --quant bf16 \
  --readout letter \
  --attention bidirectional \
  --stage1_epochs 1 \
  --stage2_epochs 3 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_len 320 \
  --folds 0

echo "=== Ablation 4/4: Qwen3-1.7B causal + letter readout + stylometric stats prefix ==="
$PY -m ntl.train_llm \
  --exp_name abl_qwen3_17b_causal_letter_prefix \
  --model_name Qwen/Qwen3-1.7B \
  --pool_path "$POOL" \
  --max_pool_rows 9000 \
  --quant 4bit \
  --readout letter \
  --attention causal \
  --use_stats_prefix \
  --stage1_epochs 1 \
  --stage2_epochs 3 \
  --batch_size 4 \
  --grad_accum 8 \
  --max_len 352 \
  --folds 0
