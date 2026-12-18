"""Frozen 5-fold StratifiedGroupKFold split on competition train.csv."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import COMP_DIR, MODEL_TO_IDX, PROCESSED_DIR

FOLDS_PATH = PROCESSED_DIR / "folds.parquet"
N_SPLITS = 5
SEED = 42


def build_folds(force: bool = False) -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if FOLDS_PATH.exists() and not force:
        return pd.read_parquet(FOLDS_PATH)

    df = pd.read_csv(COMP_DIR / "train.csv")
    df["label"] = df["model"].map(MODEL_TO_IDX).astype("int64")
    df["words"] = df["text"].str.split().str.len().astype("int32")
    df["fold"] = -1

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(cv.split(df, df["label"], groups=df["prompt_id"])):
        df.loc[val_idx, "fold"] = fold

    assert (df["fold"] >= 0).all(), "Unassigned fold rows"
    # Verify zero prompt leakage across folds
    prompt_folds = df.groupby("prompt_id")["fold"].nunique()
    assert (prompt_folds == 1).all(), "Prompt leaked across folds!"

    df.to_parquet(FOLDS_PATH, index=False)
    return df


def load_folds() -> pd.DataFrame:
    if not FOLDS_PATH.exists():
        return build_folds()
    return pd.read_parquet(FOLDS_PATH)


if __name__ == "__main__":
    df = build_folds()
    print(f"Saved frozen folds to {FOLDS_PATH}: shape={df.shape}")
    print(df.groupby("fold").agg(rows=("id", "size"), prompts=("prompt_id", "nunique"), classes=("label", "nunique")))
