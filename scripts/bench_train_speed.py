"""Training speed and peak GPU memory of one train_llm configuration on real pool rows (a process per configuration:
bitsandbytes and the CUDA caching allocator do not give memory back cleanly).

  python -m scripts.bench_train_speed --model_name Qwen/Qwen3-8B --quant 4bit --gc_stride 1 --max_tokens 2048 --rows 600
Prints one JSON line: rows/s over the timed rows (after 64 warm-up rows) and peak allocated / reserved GB.
"""
from __future__ import annotations

import argparse
import json
import time

from ntl.config import NUM_CLASSES, PROCESSED_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from ntl.fast_batch import TokenBudgetBatcher, pretokenize_texts
from ntl.train_llm import _format_texts, build_base_and_lora, train_loop

ap = argparse.ArgumentParser()
ap.add_argument("--model_name", required=True)
ap.add_argument("--quant", choices=["4bit", "bf16"], default="bf16")
ap.add_argument("--gc_stride", type=int, default=0)
ap.add_argument("--max_tokens", type=int, default=1024)
ap.add_argument("--rows", type=int, default=600)
ap.add_argument("--max_len", type=int, default=352)
a = ap.parse_args()

df = pd.read_parquet(PROCESSED_DIR / "pool_combined_noval.parquet").head(a.rows + 64)
tok = AutoTokenizer.from_pretrained(a.model_name)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
ids = pretokenize_texts(_format_texts(df["text"].tolist(), True, "cls_last"), tok, a.max_len)
labels = df["label"].to_numpy(np.int64)
amp = torch.bfloat16
t_load = time.time()
clf = build_base_and_lora(a.model_name, a.quant, 16, 32, 0.05, adapter_dir=None, readout="cls_last",
                          attention_mode="causal", letter_ids=list(range(NUM_CLASSES)), amp_dtype=amp, gc_stride=a.gc_stride)
t_load = time.time() - t_load
kw = dict(clf=clf, val_batcher=None, val_labels=None, amp_dtype=amp, epochs=1, lr=1e-4, target_eff_bs=32,
          loss_type="ce_brier", label_smoothing=0.03, tag="bench")
train_loop(train_batcher=TokenBudgetBatcher(ids[:64], labels[:64], None, pad_id=tok.pad_token_id, max_tokens=a.max_tokens, shuffle=True), **kw)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
t0 = time.time()
train_loop(train_batcher=TokenBudgetBatcher(ids[64:], labels[64:], None, pad_id=tok.pad_token_id, max_tokens=a.max_tokens, shuffle=True), **kw)
torch.cuda.synchronize()
dt = time.time() - t0
print("BENCH " + json.dumps({**vars(a), "rows_per_s": round(a.rows / dt, 2), "load_s": round(t_load, 1),
      "peak_alloc_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
      "mean_tokens": float(np.mean([len(x) for x in ids]))}), flush=True)
