"""Unified OOF evaluation, saving, leaderboard summary, and blending utilities."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss

from .config import FAMILY_MAP, MODELS, NUM_CLASSES, OOF_DIR, SIBLING_GROUPS
from .folds import load_folds

FAMILIES = sorted(set(FAMILY_MAP.values()))
MODEL_IDX_TO_FAM_IDX = np.array([FAMILIES.index(FAMILY_MAP[m]) for m in MODELS], dtype=np.int64)


def _normalize_probs(probs: np.ndarray) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    assert p.ndim == 2 and p.shape[1] == NUM_CLASSES, f"Expected (N, {NUM_CLASSES}), got {p.shape}"
    p = np.clip(p, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return p


def evaluate_oof(probs: np.ndarray, df: pd.DataFrame | None = None) -> dict[str, Any]:
    if df is None:
        df = load_folds()
    p = _normalize_probs(probs)
    assert len(p) == len(df), f"Row mismatch: probs={len(p)} vs folds={len(df)}"

    y_true = df["label"].to_numpy(dtype=np.int64)
    y_pred = p.argmax(axis=1)
    words = df["words"].to_numpy()

    bacc = float(balanced_accuracy_score(y_true, y_pred))
    ll = float(log_loss(y_true, p, labels=list(range(NUM_CLASSES))))

    # Per-fold balanced accuracy
    fold_baccs = []
    for f in sorted(df["fold"].unique()):
        m = df["fold"].to_numpy() == f
        fold_baccs.append(float(balanced_accuracy_score(y_true[m], y_pred[m])))

    # Family-level balanced accuracy (sum probs within family)
    fam_probs = np.zeros((len(df), len(FAMILIES)), dtype=np.float64)
    for c in range(NUM_CLASSES):
        fam_probs[:, MODEL_IDX_TO_FAM_IDX[c]] += p[:, c]
    fam_true = MODEL_IDX_TO_FAM_IDX[y_true]
    fam_pred = fam_probs.argmax(axis=1)
    fam_bacc = float(balanced_accuracy_score(fam_true, fam_pred))

    # Length buckets (raw accuracy since class counts per bucket vary)
    short_mask = words <= 60
    mid_mask = (words > 60) & (words <= 150)
    long_mask = words > 150
    short_acc = float((y_pred[short_mask] == y_true[short_mask]).mean())
    mid_acc = float((y_pred[mid_mask] == y_true[mid_mask]).mean())
    long_acc = float((y_pred[long_mask] == y_true[long_mask]).mean())

    # Per-class recall & top confusions
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    recalls = {MODELS[i]: round(float(cm[i, i] / max(cm[i].sum(), 1)), 4) for i in range(NUM_CLASSES)}

    sibling_scores = {}
    for gname, gmodels in SIBLING_GROUPS.items():
        idxs = [MODELS.index(m) for m in gmodels]
        sibling_scores[gname] = round(float(np.mean([recalls[MODELS[i]] for i in idxs])), 4)

    # Top confusions
    conf_pairs = []
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                conf_pairs.append((int(cm[i, j]), MODELS[i], MODELS[j]))
    conf_pairs.sort(reverse=True)
    top_conf = [{"true": t, "pred": pr, "count": c} for c, t, pr in conf_pairs[:10]]

    # Optimal temperature scaling (fit on log-loss)
    logits = np.log(p)
    res = minimize(
        lambda t: log_loss(y_true, softmax(logits / np.exp(t[0]), axis=1), labels=list(range(NUM_CLASSES))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    opt_temp = float(np.exp(res.x[0]))
    cal_ll = float(log_loss(y_true, softmax(logits / opt_temp, axis=1), labels=list(range(NUM_CLASSES))))

    return {
        "balanced_accuracy": round(bacc, 5),
        "fold_balanced_accuracy": [round(x, 5) for x in fold_baccs],
        "fold_std": round(float(np.std(fold_baccs)), 5),
        "log_loss": round(ll, 5),
        "calibrated_log_loss": round(cal_ll, 5),
        "opt_temp": round(opt_temp, 4),
        "family_balanced_accuracy": round(fam_bacc, 5),
        "short_acc_le60": round(short_acc, 4),
        "mid_acc_61_150": round(mid_acc, 4),
        "long_acc_gt150": round(long_acc, 4),
        "sibling_recall": sibling_scores,
        "per_class_recall": recalls,
        "top_confusions": top_conf,
    }


def save_oof(
    name: str,
    probs: np.ndarray,
    meta: dict[str, Any] | None = None,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    out_dir = OOF_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    p = _normalize_probs(probs)
    np.save(out_dir / "oof_probs.npy", p.astype(np.float32))

    metrics = evaluate_oof(p, df=df)
    metrics["name"] = name
    metrics["timestamp"] = datetime.now(timezone.utc).isoformat()
    if meta:
        metrics["meta"] = meta

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def load_all_oofs() -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    oofs = {}
    if not OOF_DIR.exists():
        return oofs
    for d in sorted(OOF_DIR.iterdir()):
        pfile = d / "oof_probs.npy"
        mfile = d / "metrics.json"
        if pfile.exists() and mfile.exists():
            oofs[d.name] = (np.load(pfile), json.loads(mfile.read_text()))
    return oofs


def summarize_oofs() -> pd.DataFrame:
    rows = []
    for name, (_, m) in load_all_oofs().items():
        sib = m.get("sibling_recall", {})
        rows.append(
            {
                "name": name,
                "bacc": m["balanced_accuracy"],
                "std": m["fold_std"],
                "ll": m["log_loss"],
                "cal_ll": m["calibrated_log_loss"],
                "fam": m["family_balanced_accuracy"],
                "short": m["short_acc_le60"],
                "long": m["long_acc_gt150"],
                "gpt56": sib.get("gpt56", np.nan),
                "gem_fl": sib.get("gemini_flash", np.nan),
                "claude": sib.get("claude", np.nan),
                "glm": sib.get("glm", np.nan),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("bacc", ascending=False).reset_index(drop=True)


def fit_nested_blend(names: list[str] | None = None, mode: str = "log") -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    """Leak-free out-of-fold weighted blend optimized on log-loss per training fold."""
    df = load_folds()
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    all_oofs = load_all_oofs()
    if names is None:
        names = list(all_oofs.keys())
    assert names, "No OOFs found"

    # Temperature-calibrate each model inside each fold before blending
    raw_list = [_normalize_probs(all_oofs[n][0]) for n in names]
    n_models = len(raw_list)
    oof_blend = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    fold_weights = []

    for f in sorted(df["fold"].unique()):
        trn = folds != f
        val = folds == f

        # Calibrate temperature on trn
        cal_trn, cal_val = [], []
        for p in raw_list:
            lp = np.log(p)
            res = minimize(
                lambda t: log_loss(y[trn], softmax(lp[trn] / np.exp(t[0]), axis=1), labels=list(range(NUM_CLASSES))),
                x0=[0.0],
                method="Nelder-Mead",
            )
            temp = float(np.exp(res.x[0]))
            cal_trn.append(softmax(lp[trn] / temp, axis=1))
            cal_val.append(softmax(lp[val] / temp, axis=1))

        if mode == "log":
            stack_trn = np.stack([np.log(np.clip(x, 1e-12, 1.0)) for x in cal_trn], axis=0)
            stack_val = np.stack([np.log(np.clip(x, 1e-12, 1.0)) for x in cal_val], axis=0)

            def loss_fn(w_raw: np.ndarray) -> float:
                w = softmax(w_raw)
                comb = np.tensordot(w, stack_trn, axes=([0], [0]))
                return float(log_loss(y[trn], softmax(comb, axis=1), labels=list(range(NUM_CLASSES))))

            res_w = minimize(loss_fn, x0=np.zeros(n_models), method="BFGS")
            w = softmax(res_w.x)
            oof_blend[val] = softmax(np.tensordot(w, stack_val, axes=([0], [0])), axis=1)
        else:
            stack_trn = np.stack(cal_trn, axis=0)
            stack_val = np.stack(cal_val, axis=0)

            def loss_fn(w_raw: np.ndarray) -> float:
                w = softmax(w_raw)
                comb = np.tensordot(w, stack_trn, axes=([0], [0]))
                return float(log_loss(y[trn], np.clip(comb, 1e-12, 1.0), labels=list(range(NUM_CLASSES))))

            res_w = minimize(loss_fn, x0=np.zeros(n_models), method="BFGS")
            w = softmax(res_w.x)
            oof_blend[val] = np.tensordot(w, stack_val, axes=([0], [0]))

        fold_weights.append(w)

    mean_w = np.mean(fold_weights, axis=0)
    weight_dict = {n: round(float(w), 4) for n, w in zip(names, mean_w)}
    metrics = evaluate_oof(oof_blend, df=df)
    return oof_blend, weight_dict, metrics


if __name__ == "__main__":
    tbl = summarize_oofs()
    if tbl.empty:
        print("No OOFs saved yet.")
        sys.exit(0)
    print(tbl.to_string(index=False))
    if len(tbl) >= 2:
        _, w, m = fit_nested_blend(mode="log")
        print("\nNested log-odds blend:", m["balanced_accuracy"], "LL:", m["log_loss"], "weights:", w)
        _, w2, m2 = fit_nested_blend(mode="prob")
        print("Nested prob blend:    ", m2["balanced_accuracy"], "LL:", m2["log_loss"], "weights:", w2)
