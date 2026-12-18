"""Build 100% LEAK-FREE curated balanced dev10 pool (zero per-row train.csv selection).

Uses ONLY source/route/reasoning/metadata rules (never per-row adversarial scores fit
on validation folds), plus optional Tier-1 verified rows from extra_clean.parquet.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from ntl.config import EXTRA_DIR, MODELS, MODEL_TO_IDX, OPENPOOL_DIR, PROCESSED_DIR

OUT_CLEAN_DEV10 = PROCESSED_DIR / "pool_dev10_clean.parquet"
OUT_CLEAN_PLUS_EXTRA_DEV10 = PROCESSED_DIR / "pool_dev10_clean_plus_t1.parquet"
TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}


def sample_balanced_clean(df: pd.DataFrame, per_class: int = 1200, max_source_share: float = 0.35, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    chunks = []
    for m in MODELS:
        sub = df[df["model"] == m].copy()
        # Shuffle uniformly (zero train-text ranking!)
        sub = sub.iloc[rng.permutation(len(sub))].reset_index(drop=True)
        # Prefer unique prompts first
        if "prompt_canon" in sub.columns:
            has_p = sub["prompt_canon"].notna() & (sub["prompt_canon"].astype(str) != "")
            sub_p = sub[has_p].drop_duplicates(subset=["prompt_canon"], keep="first")
            sub_np = sub[~has_p]
            sub = pd.concat([sub_p, sub_np], ignore_index=True)
            sub = sub.iloc[rng.permutation(len(sub))].reset_index(drop=True)

        # Cap any single source at max_source_share * per_class
        cap = max(1, int(round(per_class * max_source_share)))
        picked_idx = []
        src_counts: dict[str, int] = {}
        leftover_idx = []
        for idx, src in zip(sub.index.to_numpy(), sub["source"].astype(str).to_numpy()):
            if len(picked_idx) >= per_class:
                break
            c = src_counts.get(src, 0)
            if c < cap:
                picked_idx.append(idx)
                src_counts[src] = c + 1
            else:
                leftover_idx.append(idx)
        if len(picked_idx) < per_class and leftover_idx:
            need = per_class - len(picked_idx)
            picked_idx.extend(leftover_idx[:need])
        chunks.append(sub.loc[picked_idx])

    out = pd.concat(chunks, ignore_index=True)
    out = out.iloc[rng.permutation(len(out))].reset_index(drop=True)
    return out


def main() -> None:
    scored = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    print(f"Loaded pool_scored: {len(scored)} rows")

    # Strict metadata-only filtering (ZERO train-text selection!)
    mask = pd.Series(True, index=scored.index)
    for bad_col in ["flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen"]:
        if bad_col in scored.columns:
            mask &= ~scored[bad_col].fillna(False).astype(bool)
    if "max_cos_train" in scored.columns:
        mask &= scored["max_cos_train"].fillna(0.0) < 0.25
    if "max_sim_train_prompt" in scored.columns:
        mask &= scored["max_sim_train_prompt"].fillna(0.0) < 0.35

    # Prefer non-low reasoning for kimi-k3 (documented Open Pool metadata rule)
    if "gen_reasoning" in scored.columns:
        is_kimi = scored["model"] == "kimi-k3"
        bad_kimi_r = is_kimi & scored["gen_reasoning"].astype(str).str.lower().isin(["low", "none", "off", "minimal"])
        mask &= ~bad_kimi_r

    clean_op = scored[mask].copy()
    print(f"Metadata-clean Open Pool: {len(clean_op)} rows (per class min={clean_op['model'].value_counts().min()})")

    # Keep only clean columns (explicitly drop leaky host_sim so no trainer can use it!)
    keep_cols = ["text", "model", "label", "source", "words"]
    if "prompt_canon" in clean_op.columns:
        keep_cols.append("prompt_canon")

    dev10_clean = sample_balanced_clean(clean_op[keep_cols], per_class=1200, seed=42)
    dev10_clean.to_parquet(OUT_CLEAN_DEV10, index=False)
    print(f"Saved leak-free {OUT_CLEAN_DEV10}: {len(dev10_clean)} rows")

    # Also build Open Pool clean + Tier-1 harvested extra rows (especially boosts scarce models!)
    extra_path = PROCESSED_DIR / "extra_clean.parquet"
    if extra_path.exists():
        extra = pd.read_parquet(extra_path)
        t1 = extra[extra["source"].isin(TIER1_SOURCES)].copy()
        t1["prompt_canon"] = ""
        combined = pd.concat([clean_op[keep_cols], t1[keep_cols]], ignore_index=True)
        dev10_t1 = sample_balanced_clean(combined, per_class=1200, seed=42)
        dev10_t1.to_parquet(OUT_CLEAN_PLUS_EXTRA_DEV10, index=False)
        print(f"Saved leak-free {OUT_CLEAN_PLUS_EXTRA_DEV10}: {len(dev10_t1)} rows (added {len(t1)} Tier-1 extra candidates)")

        # Quick check of Tier-1 share per model in dev10_t1
        t1_share = dev10_t1.groupby("model")["source"].apply(lambda s: s.isin(TIER1_SOURCES).mean()).round(3)
        print("Tier-1 share in dev10_clean_plus_t1 (nonzero):")
        print(t1_share[t1_share > 0].to_string())


if __name__ == "__main__":
    main()
