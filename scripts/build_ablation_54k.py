"""Build a clean, panel-rich ~54k ablation pool strictly disjoint from Host train & Panel-Val.

Preserves `prompt_canon` so Pillar 2a (Within-Prompt Contrastive / Mean-Subtracted C1) and
Pillar 1 / 2b / 3 / 5 all train on the EXACT same rows for apples-to-apples 10-min ModernBERT ablations.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from ntl.config import NUM_CLASSES, PROCESSED_DIR
from ntl.eval_pa import PANEL_VAL_HASHES_PATH, PANEL_VAL_PROMPTS_PATH, text_sha1

DROP_SOURCES = {
    "kilupy/ntl-18-model-corpus",
    "adisak/kimi-k3-reasoning-passages:low",
    "elliotthankinson/ntl-tells-v4",
    "prvsiyan/prvsiyans-extended-name-that-llm-dataset",
}
OUT_PATH = PROCESSED_DIR / "pool_ablation_54k.parquet"


def main() -> None:
    scored = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    with open(PANEL_VAL_PROMPTS_PATH) as f:
        pv_prompts = set(json.load(f)["excluded_prompts"])
    pv_hashes = set(np.load(PANEL_VAL_HASHES_PATH).tolist())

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
        mask &= ~(is_kimi & scored["gen_reasoning"].astype(str).str.lower().isin(["low", "none", "off", "minimal"]))
    mask &= ~scored["source"].isin(DROP_SOURCES)
    mask &= ~scored["prompt_canon"].isin(pv_prompts)

    clean = scored.loc[mask, ["text", "model", "label", "source", "words", "prompt_canon"]].copy()
    # Keep 1 random clean passage per (prompt_canon, label)
    rng = np.random.default_rng(42)
    clean["_tie"] = rng.random(len(clean))
    clean = clean.sort_values(["prompt_canon", "label", "_tie"]).drop_duplicates(["prompt_canon", "label"], keep="first")
    clean = clean.drop(columns=["_tie"])

    # Keep prompts with >= 10 distinct models (ideal for both standard per-passage and C1 panel-batching!)
    p_cnt = clean.groupby("prompt_canon")["label"].nunique()
    good_prompts = p_cnt[p_cnt >= 10].index.to_numpy()
    rng.shuffle(good_prompts)

    # Select ~3,600 prompts (~54,000 rows)
    chosen = []
    tot = 0
    for p in good_prompts:
        chosen.append(p)
        tot += int(p_cnt[p])
        if tot >= 54000:
            break
    sub = clean[clean["prompt_canon"].isin(set(chosen))].copy().reset_index(drop=True)
    # Verify zero Panel-Val hash overlap
    leaks = sum(text_sha1(t) in pv_hashes for t in sub["text"].astype(str))
    assert leaks == 0, f"Leaked {leaks} Panel-Val hashes!"

    counts = sub["label"].value_counts().to_dict()
    w = sub["label"].map(lambda c: (len(sub) / NUM_CLASSES) / counts[c]).astype("float32")
    sub["sample_weight"] = w / w.mean()
    sub = sub.sample(frac=1.0, random_state=42).reset_index(drop=True)
    sub.to_parquet(OUT_PATH, index=False)

    print(json.dumps({
        "path": str(OUT_PATH),
        "rows": int(len(sub)),
        "n_prompts": int(sub["prompt_canon"].nunique()),
        "mean_models_per_prompt": round(float(len(sub) / sub["prompt_canon"].nunique()), 2),
        "min_class": int(min(counts.values())),
        "max_class": int(max(counts.values())),
        "panel_val_overlap": int(leaks),
    }, indent=2))


if __name__ == "__main__":
    main()
