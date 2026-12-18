"""Extract frozen cross-family token-surprise (perplexity) features for train and open pool.

Usage:
  # 1. Verify numerical accuracy & benchmark throughput on 200 rows:
  pt-q -t 6 -m 16 -n ppl_bench -- /data/namethatllm/venv/bin/python scripts/extract_perplexity.py --mode benchmark --verify

  # 2. Extract on all 2,699 train.csv rows -> /data/namethatllm/processed/ppl_train.parquet:
  pt-q -t 6 -m 16 -n ppl_train -- /data/namethatllm/venv/bin/python scripts/extract_perplexity.py --mode train

  # 3. Extract on pool -> /data/namethatllm/processed/ppl_pool.parquet:
  pt-q -t 6 -m 16 -n ppl_pool -- /data/namethatllm/venv/bin/python scripts/extract_perplexity.py --mode pool --pool_rows 14400
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ntl.config import MODEL_TO_IDX, MODELS, NUM_CLASSES, OPENPOOL_DIR, PROCESSED_DIR, setup_hf_env
from ntl.features_perplexity import (
    DEFAULT_MODELS,
    extract_all_models,
    text_hash,
    verify_exact_match,
)
from ntl.folds import load_folds


def _load_or_sample_pool(pool_rows: int, seed: int) -> tuple[pd.DataFrame, str]:
    """Load pool_dev10.parquet if present, else clean stratified sample from ntl_open_pool.parquet."""
    folds_df = load_folds()
    train_hashes = set(folds_df["text"].map(text_hash))

    dev10_path = PROCESSED_DIR / "pool_dev10.parquet"
    if dev10_path.exists():
        print(f"Found {dev10_path}; loading...", flush=True)
        pool = pd.read_parquet(dev10_path)
        source_desc = str(dev10_path)
        if "label" not in pool.columns:
            pool["label"] = pool["model"].map(MODEL_TO_IDX).astype(np.int64)
        if "text_hash" not in pool.columns:
            pool["text_hash"] = pool["text"].map(text_hash)
        # Ensure strict dedup against train.csv and within pool
        before = len(pool)
        pool = pool[~pool["text_hash"].isin(train_hashes)].drop_duplicates(subset=["text_hash"]).reset_index(drop=True)
        if len(pool) != before:
            print(f"  Deduplicated {before - len(pool)} rows against train/self -> {len(pool)}", flush=True)
        if pool_rows > 0 and len(pool) > pool_rows:
            per_cls = max(1, pool_rows // NUM_CLASSES)
            pool = (
                pool.groupby("label", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_cls), random_state=seed))
                .reset_index(drop=True)
            )
            print(f"  Stratified balanced subsample -> {len(pool)} rows ({per_cls}/class max)", flush=True)
        return pool, source_desc

    raw_pool_path = OPENPOOL_DIR / "ntl_open_pool.parquet"
    print(f"pool_dev10.parquet not found; sampling cleanly from {raw_pool_path}...", flush=True)
    raw = pd.read_parquet(
        raw_pool_path,
        columns=["id", "text", "model", "n_words", "max_cos_train", "style_score", "match_weight", "flag_kb_proxy_after_ruling"],
    )
    mask = raw["model"].isin(MODELS) & (~raw["flag_kb_proxy_after_ruling"]) & (raw["max_cos_train"] < 0.85)
    pool = raw.loc[mask].copy()
    pool["label"] = pool["model"].map(MODEL_TO_IDX).astype(np.int64)
    pool["text_hash"] = pool["text"].map(text_hash)
    pool = pool[~pool["text_hash"].isin(train_hashes)].drop_duplicates(subset=["text_hash"]).reset_index(drop=True)

    per_cls = max(1, (pool_rows if pool_rows > 0 else 14400) // NUM_CLASSES)
    rng = np.random.default_rng(seed)
    parts = []
    for c in range(NUM_CLASSES):
        g = pool[pool["label"] == c]
        if len(g) <= per_cls:
            parts.append(g)
        else:
            # Weighted sampling favoring passages with higher match_weight (closer to competition distribution)
            w = np.clip(g["match_weight"].to_numpy(dtype=np.float64), 0.1, 5.0)
            w = w / w.sum()
            chosen = rng.choice(len(g), size=per_cls, replace=False, p=w)
            parts.append(g.iloc[chosen])
    pool_sub = pd.concat(parts, ignore_index=True)
    # Shuffle deterministically
    pool_sub = pool_sub.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"  Sampled {len(pool_sub)} clean rows ({per_cls}/class) from {len(pool)} clean candidates.", flush=True)
    return pool_sub, f"{raw_pool_path} (filtered+weighted_stratified_{per_cls}x18)"


def main() -> None:
    setup_hf_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["benchmark", "train", "pool"], required=True)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--bench_rows", type=int, default=200)
    ap.add_argument("--pool_rows", type=int, default=14400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify", action="store_true", help="Check numerical exactness vs full logits on 4 rows")
    args = ap.parse_args()

    folds_df = load_folds()

    if args.mode == "benchmark":
        sample_texts = folds_df["text"].sample(args.bench_rows, random_state=args.seed).tolist()
        if args.verify:
            print("=== Numerical Verification (chunked lm_head vs full logits) ===", flush=True)
            for spec in DEFAULT_MODELS:
                errs = verify_exact_match(spec, sample_texts[:4], max_len=128)
                print(f"  {spec.alias:14s}: {errs}", flush=True)
                assert errs["max_err_nll"] < 5e-3, f"NLL mismatch for {spec.alias}: {errs}"
                assert errs["max_err_ent"] < 5e-3, f"ENT mismatch for {spec.alias}: {errs}"

        print(f"\n=== Throughput Benchmark on {len(sample_texts)} train rows (max_len={args.max_len}) ===", flush=True)
        t0 = time.perf_counter()
        feat_df, timings = extract_all_models(sample_texts, models=DEFAULT_MODELS, max_len=args.max_len, verbose=True)
        total_sec = time.perf_counter() - t0
        infer_sum = sum(t["infer_sec"] for t in timings)
        print(f"\nFeature shape: {feat_df.shape} | NaNs: {int(feat_df.isna().sum().sum())} | Infs: {int(np.isinf(feat_df.to_numpy()).sum())}")
        print(f"Total wall time (incl. model loads): {total_sec:.1f}s | Pure inference sum: {infer_sum:.1f}s")
        for t in timings:
            print(f"  {t['alias']:14s}: {t['rows_per_sec']:6.1f} rows/s | {t['tokens_per_sec']:8.0f} tok/s | peakVRAM={t['peak_vram_gb']:.2f} GB | load={t['load_sec']:.1f}s")
        # Extrapolate to train (2699) and pool sizes (14400, 18000, 21600)
        eff_rps = len(sample_texts) / max(infer_sum, 1e-6)
        print(f"\nCombined 4-model throughput: {eff_rps:.2f} rows/s")
        for n_est in [2699, 10800, 14400, 18000, 21600]:
            est_min = (n_est / eff_rps) / 60.0
            print(f"  Estimated 4-model inference time for {n_est:6d} rows: {est_min:5.1f} min")
        return

    if args.mode == "train":
        texts = folds_df["text"].tolist()
        t0 = time.perf_counter()
        feat_df, timings = extract_all_models(texts, models=DEFAULT_MODELS, max_len=args.max_len, verbose=True)
        total_sec = time.perf_counter() - t0

        meta_cols = pd.DataFrame({
            "id": folds_df["id"].to_numpy(),
            "prompt_id": folds_df["prompt_id"].to_numpy(),
            "model": folds_df["model"].to_numpy(),
            "label": folds_df["label"].to_numpy(dtype=np.int64),
            "fold": folds_df["fold"].to_numpy(dtype=np.int32),
            "words": folds_df["words"].to_numpy(dtype=np.int32),
            "text_hash": folds_df["text"].map(text_hash).to_numpy(),
        })
        out_df = pd.concat([meta_cols, feat_df.reset_index(drop=True)], axis=1)
        out_path = PROCESSED_DIR / "ppl_train.parquet"
        out_df.to_parquet(out_path, index=False)

        meta_json = {
            "split": "train",
            "n_rows": len(out_df),
            "n_features": feat_df.shape[1],
            "feature_cols": list(feat_df.columns),
            "max_len": args.max_len,
            "total_wall_sec": round(total_sec, 2),
            "models": timings,
        }
        (PROCESSED_DIR / "ppl_train_meta.json").write_text(json.dumps(meta_json, indent=2))
        print(f"\nSaved {out_path} shape={out_df.shape} in {total_sec:.1f}s (NaNs={int(feat_df.isna().sum().sum())})", flush=True)
        return

    if args.mode == "pool":
        pool_df, source_desc = _load_or_sample_pool(pool_rows=args.pool_rows, seed=args.seed)
        texts = pool_df["text"].tolist()
        t0 = time.perf_counter()
        feat_df, timings = extract_all_models(texts, models=DEFAULT_MODELS, max_len=args.max_len, verbose=True)
        total_sec = time.perf_counter() - t0

        meta_dict = {
            "id": pool_df["id"].to_numpy() if "id" in pool_df.columns else np.arange(len(pool_df)),
            "model": pool_df["model"].to_numpy(),
            "label": pool_df["label"].to_numpy(dtype=np.int64),
            "text_hash": pool_df["text_hash"].to_numpy(),
            "words": (
                pool_df["n_words"].to_numpy(dtype=np.int32)
                if "n_words" in pool_df.columns
                else pool_df["text"].str.split().str.len().to_numpy(dtype=np.int32)
            ),
        }
        for opt_col in ["match_weight", "style_score", "host_sim"]:
            if opt_col in pool_df.columns:
                meta_dict[opt_col] = pool_df[opt_col].to_numpy(dtype=np.float32)

        meta_cols = pd.DataFrame(meta_dict)
        out_df = pd.concat([meta_cols, feat_df.reset_index(drop=True)], axis=1)
        out_path = PROCESSED_DIR / "ppl_pool.parquet"
        out_df.to_parquet(out_path, index=False)

        meta_json = {
            "split": "pool",
            "source": source_desc,
            "n_rows": len(out_df),
            "n_features": feat_df.shape[1],
            "feature_cols": list(feat_df.columns),
            "max_len": args.max_len,
            "total_wall_sec": round(total_sec, 2),
            "models": timings,
        }
        (PROCESSED_DIR / "ppl_pool_meta.json").write_text(json.dumps(meta_json, indent=2))
        print(f"\nSaved {out_path} shape={out_df.shape} in {total_sec:.1f}s (NaNs={int(feat_df.isna().sum().sum())})", flush=True)


if __name__ == "__main__":
    main()
