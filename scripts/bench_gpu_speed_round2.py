"""Round-2 GPU speed micro-benchmark: safe VRAM headroom + higher max_tokens + static-bucket compile."""
from __future__ import annotations

import gc
import time

from ntl.config import setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from scripts.bench_gpu_speed import bench_llm, check_liger, pretokenize


def main() -> None:
    ligers = check_liger()
    df = pd.read_parquet("/data/namethatllm/processed/pool_dev10_clean_plus_t1.parquet").head(1200)
    texts = df["text"].tolist()
    labels = df["label"].to_numpy(dtype=np.int64)

    # 1. Qwen3-1.7B safe VRAM sweet spots (check gc=0/3/4 and no-Liger vs Liger)
    print("\n=== Qwen3-1.7B Sweet Spot Sweep ===", flush=True)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    ids_q = pretokenize(texts, tok_q, max_len=352)
    pad_q = tok_q.pad_token_id if tok_q.pad_token_id is not None else tok_q.eos_token_id
    liger_q = ligers.get("apply_liger_kernel_to_qwen3")

    bench_llm("Qwen3-1.7B NO-liger NO-gc (bucket 1536)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_liger=False, gc_stride=0, max_tokens=1536)
    bench_llm("Qwen3-1.7B Liger gc=4 (bucket 2048)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_liger=True, liger_fn=liger_q, gc_stride=4, max_tokens=2048)
    bench_llm("Qwen3-1.7B Liger gc=3 (bucket 2560)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_liger=True, liger_fn=liger_q, gc_stride=3, max_tokens=2560)
    bench_llm("Qwen3-1.7B Liger NO-gc (bucket 1280)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_liger=True, liger_fn=liger_q, gc_stride=0, max_tokens=1280)

    # 2. Llama-3.2-1B & Gemma-3-1B push max_tokens higher with NO gc!
    print("\n=== Llama-3.2-1B & Gemma-3-1B Higher Token Budgets ===", flush=True)
    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct")
    ids_l = pretokenize(texts, tok_l, max_len=320)
    pad_l = tok_l.pad_token_id if tok_l.pad_token_id is not None else tok_l.eos_token_id
    liger_l = ligers.get("apply_liger_kernel_to_llama")
    bench_llm("Llama3.2-1B Liger NO-gc (bucket 3072)", "unsloth/Llama-3.2-1B-Instruct", ids_l, labels, pad_l, use_liger=True, liger_fn=liger_l, gc_stride=0, max_tokens=3072)
    bench_llm("Llama3.2-1B NO-liger NO-gc (bucket 2560)", "unsloth/Llama-3.2-1B-Instruct", ids_l, labels, pad_l, use_liger=False, gc_stride=0, max_tokens=2560)

    tok_g = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
    ids_g = pretokenize(texts, tok_g, max_len=352)
    pad_g = tok_g.pad_token_id if tok_g.pad_token_id is not None else tok_g.eos_token_id
    liger_g = ligers.get("apply_liger_kernel_to_gemma3_text") or ligers.get("apply_liger_kernel_to_gemma3")
    bench_llm("Gemma3-1B Liger NO-gc (bucket 2560)", "unsloth/gemma-3-1b-it", ids_g, labels, pad_g, use_liger=True, liger_fn=liger_g, gc_stride=0, max_tokens=2560)
    bench_llm("Gemma3-1B NO-liger NO-gc (bucket 2048)", "unsloth/gemma-3-1b-it", ids_g, labels, pad_g, use_liger=False, gc_stride=0, max_tokens=2048)


if __name__ == "__main__":
    main()
