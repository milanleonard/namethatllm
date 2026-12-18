"""CPU full-pool A/B ablation measuring exact leak-free CV gain of harvested Tier-1 and Tier-2 extra data."""
from __future__ import annotations

import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "14")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "14")
os.environ.setdefault("MKL_NUM_THREADS", "14")

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier

from ntl.config import NUM_CLASSES, PROCESSED_DIR
from ntl.eval import save_oof
from ntl.folds import load_folds

TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}


def load_clean_openpool() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    mask = pd.Series(True, index=df.index)
    for c in ["flag_kb_proxy_after_ruling", "flag_gemini37_routing_risk", "flag_near_train_prompt", "flag_train_prompt_regen"]:
        if c in df.columns:
            mask &= ~df[c].fillna(False).astype(bool)
    if "max_cos_train" in df.columns:
        mask &= df["max_cos_train"].fillna(0.0) < 0.25
    if "max_sim_train_prompt" in df.columns:
        mask &= df["max_sim_train_prompt"].fillna(0.0) < 0.35
    if "gen_reasoning" in df.columns:
        is_kimi = df["model"] == "kimi-k3"
        bad_r = is_kimi & df["gen_reasoning"].astype(str).str.lower().isin(["low", "none", "off", "minimal"])
        mask &= ~bad_r
    return df.loc[mask, ["text", "label", "source"]].reset_index(drop=True)


def run_4view_sgd(exp_name: str, pool_df: pd.DataFrame, folds_df: pd.DataFrame, train_share: float = 0.35) -> dict:
    t0 = time.time()
    print(f"\n=== {exp_name}: pool={len(pool_df)} rows ===", flush=True)
    p_texts = pool_df["text"].astype(str).tolist()
    p_y = pool_df["label"].to_numpy(dtype=np.int64)
    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()

    # Fit 4-view TF-IDF ONCE strictly on disjoint pool texts (zero train leakage, fast!)
    v_char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=3, dtype=np.float32)
    v_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32)
    v_wlc = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=150_000, sublinear_tf=True, lowercase=True, min_df=3, dtype=np.float32)
    v_punc = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=None, preprocessor=lambda s: "".join(ch if not ch.isalnum() else " " for ch in s), dtype=np.float32)

    X_pool = hstack([v_char.fit_transform(p_texts), v_word.fit_transform(p_texts), v_wlc.fit_transform(p_texts), v_punc.fit_transform(p_texts)]).tocsr()
    X_train = hstack([v_char.transform(t_texts), v_word.transform(t_texts), v_wlc.transform(t_texts), v_punc.transform(t_texts)]).tocsr()
    print(f"  Vectorized in {time.time() - t0:.1f}s: X_pool={X_pool.shape}", flush=True)

    # Balanced per-class pool weights (equal total mass per class)
    cls_counts = np.bincount(p_y, minlength=NUM_CLASSES).astype(np.float64)
    p_w_base = (len(p_y) / NUM_CLASSES) / np.maximum(cls_counts[p_y], 1.0)
    p_w_base *= (1.0 - train_share) / p_w_base.sum()

    oof = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    from scipy.sparse import vstack

    for f in range(5):
        trn = np.where(folds != f)[0]
        val = np.where(folds == f)[0]
        X_f = vstack([X_pool, X_train[trn]]).tocsr()
        y_f = np.concatenate([p_y, t_y[trn]])

        t_counts = np.bincount(t_y[trn], minlength=NUM_CLASSES).astype(np.float64)
        t_w = (len(trn) / NUM_CLASSES) / np.maximum(t_counts[t_y[trn]], 1.0)
        t_w *= train_share / t_w.sum()

        w_f = np.concatenate([p_w_base, t_w])
        w_f = w_f * (len(w_f) / w_f.sum())

        # Average 3 seeds of calibrated log-loss SGD for stability
        fold_p = np.zeros((len(val), NUM_CLASSES), dtype=np.float64)
        for seed in (42, 1337, 2027):
            clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-6, max_iter=60, tol=1e-4, n_jobs=14, random_state=seed)
            clf.fit(X_f, y_f, sample_weight=w_f)
            fold_p += clf.predict_proba(X_train[val]) / 3.0
        oof[val] = fold_p

    m = save_oof(exp_name, oof, meta={"pool_rows": int(len(pool_df)), "train_share": train_share})
    print(
        f"  DONE {exp_name} in {time.time() - t0:.1f}s -> "
        f"bacc={m['balanced_accuracy']:.5f} ll={m['log_loss']:.4f} cal_ll={m['calibrated_log_loss']:.4f} "
        f"fam={m['family_balanced_accuracy']:.4f} gpt56={m['sibling_recall']['gpt56']:.4f} "
        f"gem_fl={m['sibling_recall']['gemini_flash']:.4f} glm={m['sibling_recall']['glm']:.4f}",
        flush=True,
    )
    return m


def main() -> None:
    folds_df = load_folds()
    clean_op = load_clean_openpool()
    extra = pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet")[["text", "label", "source"]]
    extra_t1 = extra[extra["source"].isin(TIER1_SOURCES)].reset_index(drop=True)

    # 1. Clean Open Pool + Tier-1 harvested rows (~244.6k rows)
    pool_t1 = pd.concat([clean_op, extra_t1], ignore_index=True)
    run_4view_sgd("cls_tfidf_sgd_fullpool_t1", pool_t1, folds_df)

    # 2. Clean Open Pool + ALL Tier-1 & Tier-2 harvested rows (~307.3k rows)
    pool_all = pd.concat([clean_op, extra], ignore_index=True)
    run_4view_sgd("cls_tfidf_sgd_fullpool_t1t2", pool_all, folds_df)


if __name__ == "__main__":
    main()
