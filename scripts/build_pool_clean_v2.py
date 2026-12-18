"""Build Phase-A-audited Clean Pool v2 (full, noval, and balanced dev10 for Scale Ladder).

Applies empirically verified Phase A (A4 + D2) hygiene fixes:
  1. Drops blatantly corrupted / wrong-mode sources:
     - kilupy/ntl-18-model-corpus (worst pool SMD 0.521, 1.4-2.1% GLM OOF accuracy)
     - adisak/kimi-k3-reasoning-passages:low (wrong kimi-k3 reasoning mode from extra_clean)
     - elliotthankinson/ntl-tells-v4 (w_SMD 0.305, severe GLM/Kimi->Claude flips)
     - prvsiyan/prvsiyans-extended-name-that-llm-dataset (16.9% gemini-3.7-flash OOF acc)
  2. Downweights CLI harness sources (openai_codex_gen, claude_code_gen) to 0.25x inside
     each class before per-class inverse-frequency normalization (best in A4 LSO).
  3. Writes:
     - /data/namethatllm/processed/pool_clean_v2.parquet       (full clean pool)
     - /data/namethatllm/processed/pool_clean_v2_noval.parquet (excludes all 300 Panel-Val prompts)
     - /data/namethatllm/processed/pool_clean_v2_dev10.parquet (21,600 balanced rows from noval)
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from ntl.config import MODELS, NUM_CLASSES, PROCESSED_DIR
from ntl.eval_pa import PANEL_VAL_HASHES_PATH, POOL_NOVAL_PATH, text_sha1

DROP_SOURCES = {
    "kilupy/ntl-18-model-corpus",
    "adisak/kimi-k3-reasoning-passages:low",
    "elliotthankinson/ntl-tells-v4",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
}
DOWNWEIGHT_SOURCES = {
    "ystsuji/ntl-stage1-pool-union-meta:openai_codex_gen": 0.25,
    "ystsuji/ntl-stage1-pool-union-meta:claude_code_gen": 0.25,
}


def compute_balanced_source_weights(df: pd.DataFrame) -> np.ndarray:
    """Per-class balanced weights preserving relative source multipliers inside each class."""
    y = df["label"].to_numpy(dtype=np.int64)
    src = df["source"].astype(str).to_numpy()
    mult = np.array([DOWNWEIGHT_SOURCES.get(s, 1.0) for s in src], dtype=np.float64)
    w = np.zeros(len(df), dtype=np.float64)
    for c in range(NUM_CLASSES):
        m = y == c
        s = mult[m].sum()
        if s > 0:
            w[m] = mult[m] / s
    w = w * (len(w) / max(w.sum(), 1e-12))
    return w.astype(np.float32)


def clean_frame(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    out = df[~df["source"].isin(DROP_SOURCES)].copy().reset_index(drop=True)
    out["sample_weight"] = compute_balanced_source_weights(out)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return out


def main() -> None:
    full_raw = pd.read_parquet(PROCESSED_DIR / "pool_full_clean_t1t2.parquet")
    noval_raw = pd.read_parquet(POOL_NOVAL_PATH)

    full_v2 = clean_frame(full_raw, seed=42)
    noval_v2 = clean_frame(noval_raw, seed=42)

    # Balanced 21,600-row Scale-Ladder dev10 (1,200/class) sampled proportionally to source weights (downweighting CLI)
    rng = np.random.default_rng(42)
    chunks = []
    for c in range(NUM_CLASSES):
        sub = noval_v2[noval_v2["label"] == c]
        p = sub["sample_weight"].to_numpy(dtype=np.float64)
        p /= p.sum()
        n_take = min(1200, len(sub))
        idx = rng.choice(len(sub), size=n_take, replace=False, p=p)
        chunks.append(sub.iloc[idx])
    dev10_v2 = pd.concat(chunks, ignore_index=True)
    dev10_v2["sample_weight"] = np.ones(len(dev10_v2), dtype=np.float32)
    dev10_v2 = dev10_v2.sample(frac=1.0, random_state=42).reset_index(drop=True)

    p_full = PROCESSED_DIR / "pool_clean_v2.parquet"
    p_noval = PROCESSED_DIR / "pool_clean_v2_noval.parquet"
    p_dev10 = PROCESSED_DIR / "pool_clean_v2_dev10.parquet"
    full_v2.to_parquet(p_full, index=False)
    noval_v2.to_parquet(p_noval, index=False)
    dev10_v2.to_parquet(p_dev10, index=False)

    # Verify zero overlap between noval_v2 and Panel-Val hashes
    pv_hashes = set(np.load(PANEL_VAL_HASHES_PATH).tolist())
    n_leak = sum(text_sha1(t) in pv_hashes for t in noval_v2["text"].astype(str))
    assert n_leak == 0, f"Found {n_leak} leaked Panel-Val hashes in noval_v2!"

    summary = {
        "full_v2_rows": int(len(full_v2)),
        "full_v2_dropped": int(len(full_raw) - len(full_v2)),
        "noval_v2_rows": int(len(noval_v2)),
        "noval_v2_dropped": int(len(noval_raw) - len(noval_v2)),
        "dev10_v2_rows": int(len(dev10_v2)),
        "min_class_count_noval": int(noval_v2["label"].value_counts().min()),
        "max_class_count_noval": int(noval_v2["label"].value_counts().max()),
        "panel_val_hash_overlap": int(n_leak),
        "dropped_sources": sorted(DROP_SOURCES),
        "downweighted_sources": DOWNWEIGHT_SOURCES,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
