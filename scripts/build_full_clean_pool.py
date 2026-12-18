"""Build 100% leak-free full clean+T1+T2 pools for scaled Phase 2.5 / Phase 3 neural training.

Outputs under /data/namethatllm/processed/:
  - pool_full_clean_t1t2.parquet  (~307,283 rows: clean Open Pool v18 + all harvested Tier-1 & Tier-2, with balanced class_weight column)
  - pool_108k_clean_t1t2.parquet  (balanced up to 6,000/class = ~107,500 rows, ideal fast mid-scale stepping stone)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ntl.config import MODELS, NUM_CLASSES, PROCESSED_DIR

OUT_FULL = PROCESSED_DIR / "pool_full_clean_t1t2.parquet"
OUT_108K = PROCESSED_DIR / "pool_108k_clean_t1t2.parquet"


def main() -> None:
    scored = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    mask = pd.Series(True, index=scored.index)
    for bad_col in ["flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen"]:
        if bad_col in scored.columns:
            mask &= ~scored[bad_col].fillna(False).astype(bool)
    if "max_cos_train" in scored.columns:
        mask &= scored["max_cos_train"].fillna(0.0) < 0.25
    if "max_sim_train_prompt" in scored.columns:
        mask &= scored["max_sim_train_prompt"].fillna(0.0) < 0.35
    if "gen_reasoning" in scored.columns:
        is_kimi = scored["model"] == "kimi-k3"
        bad_r = is_kimi & scored["gen_reasoning"].astype(str).str.lower().isin(["low", "none", "off", "minimal"])
        mask &= ~bad_r

    clean_op = scored.loc[mask, ["text", "model", "label", "source", "words"]].copy()
    extra = pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet")[["text", "model", "label", "source", "words"]].copy()

    full = pd.concat([clean_op, extra], ignore_index=True)
    # Inverse-frequency class weight normalized to mean=1.0 so imbalanced full-pool training optimizes balanced accuracy!
    counts = full["label"].value_counts().to_dict()
    inv_w = full["label"].map(lambda c: (len(full) / NUM_CLASSES) / counts[c]).astype("float32")
    full["sample_weight"] = inv_w / inv_w.mean()
    full = full.sample(frac=1.0, random_state=42).reset_index(drop=True)
    full.to_parquet(OUT_FULL, index=False)
    print(f"Saved {OUT_FULL}: {len(full)} rows")
    print("Per-class counts (min/med/max):", min(counts.values()), int(np.median(list(counts.values()))), max(counts.values()))

    # Also build balanced ~108k subset (up to 6,000/class)
    rng = np.random.default_rng(42)
    chunks = []
    for c in range(NUM_CLASSES):
        sub = full[full["label"] == c]
        if len(sub) > 6000:
            sub = sub.sample(n=6000, random_state=42 + c)
        chunks.append(sub)
    bal = pd.concat(chunks, ignore_index=True)
    bcounts = bal["label"].value_counts().to_dict()
    bw = bal["label"].map(lambda c: (len(bal) / NUM_CLASSES) / bcounts[c]).astype("float32")
    bal["sample_weight"] = bw / bw.mean()
    bal = bal.iloc[rng.permutation(len(bal))].reset_index(drop=True)
    bal.to_parquet(OUT_108K, index=False)
    print(f"Saved {OUT_108K}: {len(bal)} rows (min={min(bcounts.values())}, max={max(bcounts.values())})")


if __name__ == "__main__":
    main()
