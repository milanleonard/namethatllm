"""TF-IDF + LR 5-fold CV ablation comparing pool_dev10_random + train vs pool_dev10 + train.

Saves OOF predictions via ntl.eval.save_oof:
  - pool_ablation_dev10_random
  - pool_ablation_dev10_curated
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from ntl.config import MODELS, NUM_CLASSES
from ntl.eval import save_oof
from ntl.folds import load_folds
from ntl.pool import POOL_DEV10_PATH, POOL_DEV10_RANDOM_PATH


def _fit_one_fold(args: tuple[Any, ...]) -> tuple[int, np.ndarray, np.ndarray, float, tuple[int, int], int]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    (
        fold_id,
        trn_texts,
        trn_y,
        trn_w,
        val_idx,
        val_texts,
        C,
        char_max_features,
        word_max_features,
    ) = args

    t0 = time.time()
    v_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 5),
        max_features=char_max_features,
        sublinear_tf=True,
        lowercase=False,
        min_df=2,
        dtype=np.float64,
    )
    v_word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=word_max_features,
        sublinear_tf=True,
        lowercase=False,
        min_df=2,
        token_pattern=r"(?u)\b\w+\b|[^\w\s]",
        dtype=np.float64,
    )
    X_trn = hstack([v_char.fit_transform(trn_texts), v_word.fit_transform(trn_texts)]).tocsr()
    X_val = hstack([v_char.transform(val_texts), v_word.transform(val_texts)]).tocsr()

    clf = LogisticRegression(
        C=C,
        max_iter=300,
        tol=1e-4,
        solver="lbfgs",
    )
    clf.fit(X_trn, trn_y, sample_weight=trn_w)
    n_iter = int(np.max(clf.n_iter_))
    assert n_iter > 3, f"Fold {fold_id} L-BFGS failed to converge (n_iter={n_iter})"
    probs = clf.predict_proba(X_val)
    return fold_id, val_idx, probs, time.time() - t0, X_trn.shape, n_iter


def run_cv_with_pool(
    folds_df: pd.DataFrame,
    pool_df: pd.DataFrame,
    *,
    train_weight: float = 5.0,
    use_host_sim_weights: bool = False,
    C: float = 2.0,
    char_max_features: int = 200_000,
    word_max_features: int = 120_000,
    n_jobs: int = 5,
) -> np.ndarray:
    """5-fold CV on frozen folds_df augmented with pool_df."""
    oof_probs = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)

    pool_texts = pool_df["text"].astype(str).tolist()
    pool_y = pool_df["label"].to_numpy(dtype=np.int64)
    if use_host_sim_weights and "host_sim" in pool_df.columns:
        pw = np.clip(pool_df["host_sim"].to_numpy(dtype=np.float64), 0.25, 4.0)
        pw = pw / np.mean(pw)
    else:
        pw = np.ones(len(pool_df), dtype=np.float64)

    host_texts = folds_df["text"].astype(str).tolist()
    host_y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()

    tasks = []
    for f in sorted(folds_df["fold"].unique()):
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        trn_texts = [host_texts[i] for i in trn_idx] + pool_texts
        trn_y = np.concatenate([host_y[trn_idx], pool_y])
        trn_w = np.concatenate([np.full(len(trn_idx), train_weight, dtype=np.float64), pw])
        val_texts = [host_texts[i] for i in val_idx]
        tasks.append((int(f), trn_texts, trn_y, trn_w, val_idx, val_texts, C, char_max_features, word_max_features))

    n_workers = max(1, min(n_jobs, len(tasks)))
    if n_workers == 1:
        results = [_fit_one_fold(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_fit_one_fold, tasks))

    for fold_id, val_idx, probs, dt, shape, n_iter in results:
        oof_probs[val_idx] = probs
        print(f"  fold {fold_id} done in {dt:.1f}s (X_trn={shape}, n_iter={n_iter})", flush=True)

    return oof_probs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Validate curated vs random dev10 pool via TF-IDF + LR CV.")
    ap.add_argument("--train_weight", type=float, default=5.0)
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--n_jobs", type=int, default=5)
    ap.add_argument("--use_host_sim_weights", action="store_true", help="Also weight curated pool rows by host_sim.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    folds_df = load_folds()
    rand_df = pd.read_parquet(POOL_DEV10_RANDOM_PATH)
    cur_df = pd.read_parquet(POOL_DEV10_PATH)

    print(
        f"=== Running pool_ablation_dev10_random (rows={len(rand_df)}, train_w={args.train_weight}, C={args.C}) ===",
        flush=True,
    )
    t0 = time.time()
    oof_rand = run_cv_with_pool(
        folds_df,
        rand_df,
        train_weight=args.train_weight,
        use_host_sim_weights=False,
        C=args.C,
        n_jobs=args.n_jobs,
    )
    m_rand = save_oof(
        "pool_ablation_dev10_random",
        oof_rand,
        meta={
            "pool_path": str(POOL_DEV10_RANDOM_PATH),
            "pool_rows": len(rand_df),
            "train_weight": args.train_weight,
            "use_host_sim_weights": False,
            "C": args.C,
            "features": "char(1-5,200k)+word(1-2,120k)",
        },
        df=folds_df,
    )
    print(
        f"Random dev10 done in {time.time() - t0:.1f}s: bacc={m_rand['balanced_accuracy']:.5f}, "
        f"LL={m_rand['log_loss']:.5f}, cal_LL={m_rand['calibrated_log_loss']:.5f}, "
        f"fam={m_rand['family_balanced_accuracy']:.5f}",
        flush=True,
    )

    print(
        f"\n=== Running pool_ablation_dev10_curated (rows={len(cur_df)}, train_w={args.train_weight}, "
        f"C={args.C}, sim_w={args.use_host_sim_weights}) ===",
        flush=True,
    )
    t1 = time.time()
    oof_cur = run_cv_with_pool(
        folds_df,
        cur_df,
        train_weight=args.train_weight,
        use_host_sim_weights=args.use_host_sim_weights,
        C=args.C,
        n_jobs=args.n_jobs,
    )
    m_cur = save_oof(
        "pool_ablation_dev10_curated",
        oof_cur,
        meta={
            "pool_path": str(POOL_DEV10_PATH),
            "pool_rows": len(cur_df),
            "train_weight": args.train_weight,
            "use_host_sim_weights": args.use_host_sim_weights,
            "C": args.C,
            "features": "char(1-5,200k)+word(1-2,120k)",
        },
        df=folds_df,
    )
    print(
        f"Curated dev10 done in {time.time() - t1:.1f}s: bacc={m_cur['balanced_accuracy']:.5f}, "
        f"LL={m_cur['log_loss']:.5f}, cal_LL={m_cur['calibrated_log_loss']:.5f}, "
        f"fam={m_cur['family_balanced_accuracy']:.5f}",
        flush=True,
    )

    print("\n=== ABLATION COMPARISON (Curated vs Random dev10) ===")
    print(
        f"Balanced Accuracy: {m_rand['balanced_accuracy']:.5f} -> {m_cur['balanced_accuracy']:.5f} "
        f"({m_cur['balanced_accuracy'] - m_rand['balanced_accuracy']:+.5f})"
    )
    print(
        f"Log Loss:          {m_rand['log_loss']:.5f} -> {m_cur['log_loss']:.5f} "
        f"({m_cur['log_loss'] - m_rand['log_loss']:+.5f})"
    )
    print(
        f"Calibrated LL:     {m_rand['calibrated_log_loss']:.5f} -> {m_cur['calibrated_log_loss']:.5f} "
        f"({m_cur['calibrated_log_loss'] - m_rand['calibrated_log_loss']:+.5f})"
    )
    print(
        f"Family Bal Acc:    {m_rand['family_balanced_accuracy']:.5f} -> {m_cur['family_balanced_accuracy']:.5f} "
        f"({m_cur['family_balanced_accuracy'] - m_rand['family_balanced_accuracy']:+.5f})"
    )
    print(f"Fold std:          {m_rand['fold_std']:.5f} -> {m_cur['fold_std']:.5f}")
    print("\nSibling recall comparison:")
    for k in m_rand["sibling_recall"]:
        r0, r1 = m_rand["sibling_recall"][k], m_cur["sibling_recall"][k]
        print(f"  {k:15s}: {r0:.4f} -> {r1:.4f} ({r1 - r0:+.4f})")
    print("\nPer-class recall deltas (sorted):")
    deltas = []
    for m in MODELS:
        r0 = m_rand["per_class_recall"][m]
        r1 = m_cur["per_class_recall"][m]
        deltas.append((r1 - r0, m, r0, r1))
    for d, m, r0, r1 in sorted(deltas, reverse=True):
        print(f"  {m:24s}: {r0:.4f} -> {r1:.4f} ({d:+.4f})")


if __name__ == "__main__":
    main()
