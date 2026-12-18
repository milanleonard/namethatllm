#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=/data/namethatllm/hf_cache
export HF_HUB_CACHE=/data/namethatllm/hf_cache/hub
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

PY=/data/namethatllm/venv/bin/python
POOL=/data/namethatllm/processed/pool_full_clean_t1t2.parquet

OOF_DIR=/data/namethatllm/oof

if [ ! -f "$OOF_DIR/enc_modernbert_full307k/oof_probs.npy" ]; then
  echo "=== 1/4: ModernBERT-base on FULL 307,283 rows (2 ep S1 + 5-fold S2, ~58 min) ==="
  $PY -m ntl.train_encoder \
    --exp_name enc_modernbert_full307k \
    --model_name answerdotai/ModernBERT-base \
    --pool_path "$POOL" \
    --stage1_epochs 2 --stage2_epochs 5 \
    --stage1_lr 4e-5 --stage2_lr 2e-5 \
    --max_tokens 5120 --eval_max_tokens 8192 --target_eff_bs 32 \
    --max_len 384
else
  echo "=== 1/4: enc_modernbert_full307k already complete — skipping ==="
fi

if [ ! -f "$OOF_DIR/llm_llama32_1b_full307k/oof_probs.npy" ]; then
  echo "=== 2/4: Llama-3.2-1B-Instruct BF16 LoRA + NO-GC on FULL 307,283 rows (~1.95 h total) ==="
  $PY -m ntl.train_llm \
    --exp_name llm_llama32_1b_full307k \
    --model_name unsloth/Llama-3.2-1B-Instruct \
    --pool_path "$POOL" \
    --quant bf16 --readout cls_last --attention causal \
    --gc_stride 0 --max_tokens 1792 --eval_max_tokens 3584 --target_eff_bs 32 \
    --stage1_epochs 1 --stage2_epochs 3 --stage1_lr 2e-4 --stage2_lr 1e-4 \
    --max_len 320
else
  echo "=== 2/4: llm_llama32_1b_full307k already complete — skipping ==="
fi

if [ ! -f "$OOF_DIR/llm_gemma3_1b_full307k/oof_probs.npy" ]; then
  echo "=== 3/4: Gemma-3-1B-IT BF16 LoRA + NO-GC + stylo prefix on FULL 307,283 rows (~1.95 h total) ==="
  $PY -m ntl.train_llm \
    --exp_name llm_gemma3_1b_full307k \
    --model_name unsloth/gemma-3-1b-it \
    --pool_path "$POOL" \
    --quant bf16 --readout cls_last --attention causal --use_stats_prefix \
    --gc_stride 0 --max_tokens 1536 --eval_max_tokens 3584 --target_eff_bs 32 \
    --stage1_epochs 1 --stage2_epochs 3 --stage1_lr 2e-4 --stage2_lr 1e-4 \
    --max_len 352
else
  echo "=== 3/4: llm_gemma3_1b_full307k already complete — skipping ==="
fi

if [ ! -f "$OOF_DIR/llm_qwen3_17b_full307k/oof_probs.npy" ]; then
  echo "=== 4/4: Qwen3-1.7B BF16 LoRA + Liger + NO-GC + stylo prefix on FULL 307,283 rows (~3.2 h) ==="
  $PY -m ntl.train_llm \
    --exp_name llm_qwen3_17b_full307k \
    --model_name Qwen/Qwen3-1.7B \
    --pool_path "$POOL" \
    --quant bf16 --readout cls_last --attention causal --use_stats_prefix \
    --liger --gc_stride 0 --max_tokens 1024 --eval_max_tokens 3072 --target_eff_bs 32 \
    --stage1_epochs 1 --stage2_epochs 3 --stage1_lr 2e-4 --stage2_lr 1e-4 \
    --max_len 352
else
  echo "=== 4/4: llm_qwen3_17b_full307k already complete — skipping ==="
fi
