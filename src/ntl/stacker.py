"""Meta-stacking & balanced-accuracy post-processing evaluated strictly out-of-fold."""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from ntl.config import NUM_CLASSES
from ntl.eval import evaluate_oof, fit_nested_blend, load_all_oofs, save_oof, summarize_oofs
from ntl.folds import load_folds


def _temp_scale_fit(probs: np.ndarray, y: np.ndarray) -> float:
    lp = np.log(np.clip(probs, 1e-12, 1.0))
    res = minimize(
        lambda t: log_loss(y, softmax(lp / np.exp(t[0]), axis=1), labels=list(range(NUM_CLASSES))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    return float(np.exp(res.x[0]))


def _temp_scale_apply(probs: np.ndarray, temp: float) -> np.ndarray:
    lp = np.log(np.clip(probs, 1e-12, 1.0))
    return softmax(lp / temp, axis=1)


def fit_meta_logistic(names: list[str], C: float = 0.25, include_length: bool = True) -> tuple[np.ndarray, dict]:
    """Nested 5-fold LogisticRegression meta-stacker on calibrated log-probs + entropy + passage length."""
    df = load_folds()
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    words = np.log1p(df["words"].to_numpy(dtype=np.float64))[:, None]
    all_oofs = load_all_oofs()
    raw_list = [np.clip(all_oofs[n][0].astype(np.float64), 1e-12, 1.0) for n in names]

    oof_meta = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    for f in sorted(df["fold"].unique()):
        trn = folds != f
        val = folds == f

        feats_trn, feats_val = [], []
        for p in raw_list:
            temp = _temp_scale_fit(p[trn], y[trn])
            pt = _temp_scale_apply(p[trn], temp)
            pv = _temp_scale_apply(p[val], temp)
            lpt = np.log(np.clip(pt, 1e-12, 1.0))
            lpv = np.log(np.clip(pv, 1e-12, 1.0))
            ent_t = -(pt * lpt).sum(axis=1, keepdims=True)
            ent_v = -(pv * lpv).sum(axis=1, keepdims=True)
            feats_trn.extend([lpt, ent_t])
            feats_val.extend([lpv, ent_v])

        if include_length:
            feats_trn.append(words[trn])
            feats_val.append(words[val])

        Xtr = np.hstack(feats_trn)
        Xva = np.hstack(feats_val)
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xtr)
        Xva = sc.transform(Xva)

        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(Xtr, y[trn])
        oof_meta[val] = clf.predict_proba(Xva)

    return oof_meta, evaluate_oof(oof_meta, df=df)


def run_stacking_report(save_best: bool = False) -> None:
    tbl = summarize_oofs()
    if tbl.empty:
        print("No OOFs found.")
        return
    print("=== INDIVIDUAL OOF LEADERBOARD ===")
    print(tbl.to_string(index=False))

    # Exclude previously saved stackers/blends so we never stack a stacker recursively
    base_names = [n for n in tbl["name"].tolist() if not n.startswith("ens_")]
    if len(base_names) < 2:
        print("Need >= 2 base models to ensemble.")
        return

    p_log, w_log, m_log = fit_nested_blend(base_names, mode="log")
    p_prob, w_prob, m_prob = fit_nested_blend(base_names, mode="prob")
    p_meta, m_meta = fit_meta_logistic(base_names, C=0.1, include_length=True)

    print("\n=== NESTED ENSEMBLE RESULTS ===")
    print(f"1. Nested Log-Odds Blend : bacc={m_log['balanced_accuracy']:.5f} (std={m_log['fold_std']:.4f}) LL={m_log['log_loss']:.4f} fam={m_log['family_balanced_accuracy']:.4f} short={m_log['short_acc_le60']:.4f}")
    print("   Weights (>0.01):", {k: v for k, v in sorted(w_log.items(), key=lambda kv: -kv[1]) if v >= 0.01})
    print(f"2. Nested Prob Blend     : bacc={m_prob['balanced_accuracy']:.5f} (std={m_prob['fold_std']:.4f}) LL={m_prob['log_loss']:.4f} fam={m_prob['family_balanced_accuracy']:.4f} short={m_prob['short_acc_le60']:.4f}")
    print("   Weights (>0.01):", {k: v for k, v in sorted(w_prob.items(), key=lambda kv: -kv[1]) if v >= 0.01})
    print(f"3. Meta Logistic (C=0.1) : bacc={m_meta['balanced_accuracy']:.5f} (std={m_meta['fold_std']:.4f}) LL={m_meta['log_loss']:.4f} fam={m_meta['family_balanced_accuracy']:.4f} short={m_meta['short_acc_le60']:.4f}")

    if save_best:
        best_name, best_p, best_m = max(
            [("ens_nested_log_blend", p_log, m_log), ("ens_nested_prob_blend", p_prob, m_prob), ("ens_meta_lr", p_meta, m_meta)],
            key=lambda x: x[2]["balanced_accuracy"],
        )
        save_oof(best_name, best_p, meta={"base_models": base_names, "log_weights": w_log})
        print(f"\nSaved best ensemble -> {best_name} (bacc={best_m['balanced_accuracy']:.5f})")


if __name__ == "__main__":
    run_stacking_report(save_best=("--save" in sys.argv))
