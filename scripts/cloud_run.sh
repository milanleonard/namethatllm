#!/usr/bin/env bash
# Turnkey 80-96 GB Cloud GPU (RTX PRO 6000 Blackwell / H100 SXM) Stage-1 Training Presets.
# Runs Stage 1 on the full 438k combined pool, evaluates Host (2,699) + Panel-Val (5,400) zero-shot,
# checkpoints every 200 optimizer steps (resumable!), and saves only the compact LoRA adapter + OOFs.
#
# Usage:
#   NTL_DATA_ROOT=/workspace/ntl_data bash scripts/cloud_run.sh <preset>
# Presets:
#   qwen3_8b | elephant_9b | gemma3_12b | qwen3_14b | mistral_24b | gemma3_27b | qwen3_32b | ladder_10pct
set -euo pipefail

PRESET="${1:-}"
if [ -z "$PRESET" ]; then
  echo "Usage: bash scripts/cloud_run.sh {qwen3_8b|elephant_9b|gemma3_12b|qwen3_14b|mistral_24b|gemma3_27b|qwen3_32b|ladder_10pct}"
  exit 1
fi

export NTL_DATA_ROOT="${NTL_DATA_ROOT:-/workspace/ntl_data}"
export HF_HOME="$NTL_DATA_ROOT/hf_cache"
export HF_HUB_CACHE="$NTL_DATA_ROOT/hf_cache/hub"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1

POOL="$NTL_DATA_ROOT/processed/pool_combined_noval.parquet"
LOG_DIR="$NTL_DATA_ROOT/logs"
mkdir -p "$LOG_DIR"

COMMON_ARGS=(
  --pool_path "$POOL"
  --quant bf16
  --readout cls_last
  --attention causal
  --attn_impl auto
  --use_stats_prefix
  --max_len 352
  --target_eff_bs 64
  --lora_dropout 0.0
  --beta2 0.95
  --head_lr_mult 5.0
  --stage1_epochs 1
  --skip_stage2
  --eval_panel_val
  --ckpt_every 200
  --log_every 100
)

run_job() {
  local exp="$1"; shift
  echo "=== Launching $exp (log: $LOG_DIR/$exp.log) ==="
  python3 -u -m ntl.train_llm --exp_name "$exp" "${COMMON_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG_DIR/$exp.log"
}

case "$PRESET" in
  qwen3_8b)
    run_job llm_qwen3_8b_comb --model_name Qwen/Qwen3-8B \
      --liger --gc_stride 0 --max_tokens 12288 --eval_max_tokens 16384 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 8e-5
    ;;
  elephant_9b)
    # baselabs/elephant-1: 9B bidirectional hybrid Gated DeltaNet encoder (mean readout!)
    run_job llm_elephant_9b_comb --model_name baselabs/elephant-1 \
      --readout cls_mean --gc_stride 0 --max_tokens 10240 --eval_max_tokens 16384 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 8e-5
    ;;
  gemma3_12b)
    run_job llm_gemma3_12b_comb --model_name unsloth/gemma-3-12b-it \
      --liger --gc_stride 0 --max_tokens 10240 --eval_max_tokens 16384 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 7e-5
    ;;
  qwen3_14b)
    run_job llm_qwen3_14b_comb --model_name Qwen/Qwen3-14B \
      --liger --gc_stride 0 --max_tokens 10240 --eval_max_tokens 16384 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 6e-5
    ;;
  mistral_24b)
    run_job llm_mistral_24b_comb --model_name unsloth/Mistral-Small-24B-Instruct-2501 \
      --liger --gc_stride 1 --max_tokens 8192 --eval_max_tokens 12288 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 5e-5
    ;;
  gemma3_27b)
    run_job llm_gemma3_27b_comb --model_name unsloth/gemma-3-27b-it \
      --liger --gc_stride 1 --max_tokens 6144 --eval_max_tokens 12288 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 4e-5
    ;;
  qwen3_32b)
    run_job llm_qwen3_32b_comb --model_name Qwen/Qwen3-32B \
      --liger --gc_stride 1 --max_tokens 6144 --eval_max_tokens 12288 \
      --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 4e-5
    ;;
  ladder_10pct)
    # Fast ~$4 Scale Ladder on 44k balanced rows: 8B -> elephant 9B -> 14B -> 27B!
    run_job ladder10_qwen3_8b   --max_pool_rows 43200 --model_name Qwen/Qwen3-8B                  --liger --gc_stride 0 --max_tokens 12288 --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 8e-5
    run_job ladder10_elephant9b --max_pool_rows 43200 --model_name baselabs/elephant-1            --readout cls_mean --gc_stride 0 --max_tokens 10240 --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 8e-5
    run_job ladder10_qwen3_14b  --max_pool_rows 43200 --model_name Qwen/Qwen3-14B                 --liger --gc_stride 0 --max_tokens 10240 --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 6e-5
    run_job ladder10_gemma3_27b --max_pool_rows 43200 --model_name unsloth/gemma-3-27b-it         --liger --gc_stride 1 --max_tokens 6144  --lora_r 32 --lora_alpha 64 --use_rslora --stage1_lr 4e-5
    ;;
  *)
    echo "Unknown preset: $PRESET"
    exit 1
    ;;
esac

echo "=== DONE $PRESET ==="
echo "Pull adapter + Stage-1 OOFs back to P920:"
echo "  scp -r -P <PORT> root@<HOST>:$NTL_DATA_ROOT/models/<EXP>/{stage1,run_meta.json,s1_*.npy,s1_metrics.json} /data/namethatllm/models/<EXP>/"
