#!/usr/bin/env bash
# Turnkey 1-command environment setup on any Vast.ai or RunPod Community PyTorch pod.
# Usage (from /workspace/namethatllm):
#   bash scripts/cloud_setup.sh
set -euo pipefail

export NTL_DATA_ROOT="${NTL_DATA_ROOT:-/workspace/ntl_data}"
mkdir -p "$NTL_DATA_ROOT"/{processed,models,oof,hf_cache/hub,logs}

echo "=== GPU & System Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'BF16:', torch.cuda.is_bf16_supported())"

echo "=== Installing / Upgrading Required Packages ==="
pip install -q --upgrade \
  "transformers>=5.20.0" \
  "peft>=0.18.0" \
  "accelerate>=1.10.0" \
  "safetensors>=0.6.0" \
  "liger-kernel>=0.6.0" \
  "bitsandbytes>=0.46.0" \
  "scikit-learn" "scipy" "pandas" "pyarrow" "zstandard"

echo "=== Installing local ntl package (editable, no deps) ==="
pip install -q --no-deps -e .

python3 - <<'PY'
import torch, transformers, peft
print("transformers:", transformers.__version__, "peft:", peft.__version__)
try:
    import liger_kernel
    print("liger-kernel: OK")
except Exception as e:
    print("liger-kernel: MISSING", e)
try:
    import flash_attn
    print("flash-attn:", getattr(flash_attn, "__version__", "OK"))
except Exception:
    print("flash-attn: not installed (SDPA cuDNN FlashAttention will be used automatically)")
import ntl.train_llm, ntl.fast_batch
print("ntl package: OK")
PY

cat <<EOF

=== SETUP COMPLETE ===
Next steps:
  1. Upload data parquets from P920 (only ~180 MB compressed!):
       scp -P <PORT> /data/namethatllm/processed/{folds.parquet,panel_val.parquet,pool_combined_noval.parquet} root@<HOST>:$NTL_DATA_ROOT/processed/
  2. Run the 60-second GPU auto-tuner to lock max_tokens & liger for your exact GPU:
       NTL_DATA_ROOT=$NTL_DATA_ROOT python3 scripts/bench_cloud_gpu.py --model_name Qwen/Qwen3-14B
  3. Launch training (resumable every 200 steps, Stage-1-only + Host/Panel-Val eval):
       NTL_DATA_ROOT=$NTL_DATA_ROOT bash scripts/cloud_run.sh qwen3_14b
EOF
