"""Builds a train_llm run's tokenized pool (MODELS_DIR/EXP/pool_tokens.npz) on this machine, for a run on a machine
with little RAM (milan-pc): train_llm then reads only the pool's labels and weights. The same formatting and
tokenization as train_llm (stats prefix, max_len); valid only with --max_pool_rows 0 (the whole pool, in file order).

  python -m scripts.build_token_cache --exp_name E --model_name Qwen/Qwen3-4B --pool_path P [--use_stats_prefix] [--max_len 352]
"""
import argparse
import os

from ntl.config import MODELS_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from ntl.fast_batch import pretokenize_texts
from ntl.train_llm import _format_texts

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--pool_path", required=True)
    ap.add_argument("--use_stats_prefix", action="store_true")
    ap.add_argument("--readout", default="cls_last")
    ap.add_argument("--max_len", type=int, default=352)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_name)
    texts = pd.read_parquet(a.pool_path, columns=["text"])["text"].tolist()
    ids = pretokenize_texts(_format_texts(texts, a.use_stats_prefix, a.readout), tok, a.max_len)
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in ids])]).astype(np.int64)
    out = MODELS_DIR / a.exp_name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "pool_tokens.tmp.npz", flat=np.concatenate(ids).astype(np.int32), offsets=offsets, n=len(ids))
    os.replace(out / "pool_tokens.tmp.npz", out / "pool_tokens.npz")
    print(f"{out / 'pool_tokens.npz'}: {len(ids)} rows, {offsets[-1]} tokens, mean {offsets[-1] / len(ids):.1f}")
