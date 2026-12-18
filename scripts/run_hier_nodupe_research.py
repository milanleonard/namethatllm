"""Hierarchical, No-Duplicate, Soft-Slack Matching & Within-Cluster Relative Feature Research.

Strictly leak-free nested 5-fold CV on top of ``ens_plus_specialists`` (0.58568) using
unsupervised ``tfidf_snn2`` clustering per held-out fold (ZERO ``prompt_id`` leakage):

  1. Baseline: pre-cluster + ``B_sinkhorn_1side`` (0.73904) + exact duplicate rates.
  2. Exact No-Duplicate Hungarian (raw calibrated ``-log P`` vs ``B_sinkhorn_1side``).
  3. Soft-Slack Duplicate-Penalty Min-Cost Matching (full sweep + nested CV) &
     Bounded-Dual Soft-Slack Sinkhorn.
  4. 2-Stage Hierarchical Super-Family Partition -> Within-SF No-Duplicate / Soft-Slack
     Matching (3-way, 4-way, 6-way, dedicated 3-way SF classifier, specialist re-fusion).
  5. Within-Cluster Relative Stylometric & Perplexity Features -> Nested 5-Fold Residual
     Models (Residual Multinomial Logit, Residual LGBM, Residual MLP, Blend) -> Matchers.
  6. Mandatory 3-Regime Imbalanced Stress Test (30% drop 6 cls, 50% drop 9 cls,
     35% drop 4 cls + 35% duplicate 4 cls).

Usage:
    CUDA_VISIBLE_DEVICES="" pt-q -t 24 -m 32 -n hier-nodupe-research -- \
        /data/namethatllm/venv/bin/python scripts/run_hier_nodupe_research.py --save
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Strictly CPU-only (never touch the 3060 Ti GPU!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss

from ntl.cluster_matching import (
    SUPERFAMILIES_3WAY,
    SUPERFAMILIES_4WAY,
    SUPERFAMILIES_6WAY,
    ResidualLGBMEnsemble,
    ResidualMultinomialLogit,
    ResidualRelativeMLP,
    WithinClusterRelativeTransformer,
    aggregate_superfamily_probs,
    apply_bounded_dual_sinkhorn,
    apply_hierarchical_cluster_matching,
    apply_matching_prob_calibration,
    apply_soft_slack_matching,
    compute_fold_cluster_duplicate_stats,
    fit_matching_prob_calibration,
    fuse_specialist_into_probs,
    load_raw_stylo_ppl_features,
    reweight_probs_by_superfamily,
    superfamily_spec,
)
from ntl.config import NUM_CLASSES, OOF_DIR, PROCESSED_DIR
from ntl.eval import _normalize_probs, evaluate_oof, save_oof
from ntl.folds import load_folds
from ntl.meta_stacker import load_specialist_oofs
from ntl.postprocess import (
    _fit_temperature,
    _precompute_fold_similarities,
    apply_damped_sinkhorn,
    build_content_similarity,
    cluster_passages_unsupervised,
    evaluate_clustering_diagnostics,
    nested_cv_damped_sinkhorn,
)

REPORT_PATH = PROCESSED_DIR / "hier_nodupe_report.json"


# ---------------------------------------------------------------------------
# Formatting & Helpers
# ---------------------------------------------------------------------------

def _fmt_row(
    label: str,
    m: dict[str, Any],
    ref_bacc: float,
    dup_stats: dict[str, float] | None = None,
) -> str:
    delta = m["balanced_accuracy"] - ref_bacc
    sib = m.get("sibling_recall", {})
    dup_str = ""
    if dup_stats is not None:
        dup_str = f" | dup={dup_stats['dup_row_rate']*100:5.2f}% (cl={dup_stats['dup_cluster_rate']*100:5.1f}%)"
    return (
        f"{label:<46s} | bacc={m['balanced_accuracy']:.5f} ({delta:+.5f}) "
        f"std={m['fold_std']:.4f} | LL={m['log_loss']:.4f} | fam={m['family_balanced_accuracy']:.4f} "
        f"| g56={sib.get('gpt56', 0):.3f} gf={sib.get('gemini_flash', 0):.3f} cl={sib.get('claude', 0):.3f} glm={sib.get('glm', 0):.3f}"
        f"{dup_str}"
    )


def _calibrate_probs_nested(
    probs: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, list[float]]:
    """Leak-free fold-wise temperature calibration."""
    p = _normalize_probs(probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    out = np.zeros_like(p)
    temps: list[float] = []
    for f in unique_folds:
        trn = folds != f
        val = folds == f
        t = _fit_temperature(p[trn], y[trn])
        temps.append(t)
        out[val] = _normalize_probs(softmax(np.log(p[val]) / t, axis=1))
    return out, temps


def _precompute_clusters(
    df: pd.DataFrame,
    sim_by_fold: dict[int, np.ndarray],
    dthresh_list: list[float],
    sim_mode: str = "tfidf_snn2",
) -> dict[float, dict[int, np.ndarray]]:
    folds = df["fold"].to_numpy()
    texts = df["text"].astype(str).tolist()
    unique_folds = sorted(np.unique(folds))
    out: dict[float, dict[int, np.ndarray]] = {}
    for dt in dthresh_list:
        out[dt] = {}
        for f in unique_folds:
            idx = np.flatnonzero(folds == f)
            ftexts = [texts[i] for i in idx]
            cl, _ = cluster_passages_unsupervised(
                ftexts, distance_threshold=dt, sim_mode=sim_mode, sim_matrix=sim_by_fold[int(f)]
            )
            out[dt][int(f)] = cl
    return out


def _oracle_clusters_by_fold(df: pd.DataFrame) -> dict[int, np.ndarray]:
    folds = df["fold"].to_numpy()
    pids = df["prompt_id"].to_numpy()
    out: dict[int, np.ndarray] = {}
    for f in sorted(np.unique(folds)):
        idx = np.flatnonzero(folds == f)
        _, inv = np.unique(pids[idx], return_inverse=True)
        out[int(f)] = inv.astype(np.int64)
    return out


def _nested_calibrate_matched_probs(
    ref_probs: np.ndarray,
    matched_preds: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Strictly nested calibration converting discrete matched predictions into calibrated probs."""
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    out = np.zeros_like(ref_probs)
    params: list[tuple[float, float]] = []
    for f in unique_folds:
        trn = folds != f
        val = folds == f
        t, b = fit_matching_prob_calibration(ref_probs[trn], matched_preds[trn], y[trn])
        params.append((t, b))
        out[val] = apply_matching_prob_calibration(
            ref_probs[val], matched_preds[val], temp=t, boost=b, enforce_argmax=True
        )
    return out, params


def _nested_log_blend(
    probs_list: list[np.ndarray],
    df: pd.DataFrame,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Leak-free nested 5-fold simplex log-odds blend of K probability matrices."""
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    M = len(probs_list)
    oof = np.zeros_like(probs_list[0])
    fold_weights: list[np.ndarray] = []

    for f in unique_folds:
        trn = folds != f
        val = folds == f
        L_tr, L_va = [], []
        for p in probs_list:
            t = _fit_temperature(p[trn], y[trn])
            lt = np.log(_normalize_probs(softmax(np.log(_normalize_probs(p[trn])) / t, axis=1)))
            lv = np.log(_normalize_probs(softmax(np.log(_normalize_probs(p[val])) / t, axis=1)))
            L_tr.append(lt - lt.mean(axis=1, keepdims=True))
            L_va.append(lv - lv.mean(axis=1, keepdims=True))
        S_tr = np.stack(L_tr, axis=0)
        S_va = np.stack(L_va, axis=0)
        rows = np.arange(int(trn.sum()))
        yt = y[trn]

        def loss_fn(theta: np.ndarray) -> float:
            w = softmax(theta)
            comb = np.tensordot(w, S_tr, axes=([0], [0]))
            lsm = log_softmax(comb, axis=1)
            return -float(lsm[rows, yt].mean())

        res = minimize(loss_fn, x0=np.zeros(M), method="BFGS")
        w = softmax(res.x)
        fold_weights.append(w)
        oof[val] = _normalize_probs(softmax(np.tensordot(w, S_va, axes=([0], [0])), axis=1))
    return oof, fold_weights


# ---------------------------------------------------------------------------
# Stage 2 & 3: Exact Hungarian, Soft-Slack Matching & Bounded-Dual Sinkhorn
# ---------------------------------------------------------------------------

def run_soft_slack_sweep_and_nested(
    probs: np.ndarray,
    df: pd.DataFrame,
    clusters_by_dt: dict[float, dict[int, np.ndarray]],
    penalties: list[float],
    pre_sinkhorn_1side: bool = False,
    pre_sinkhorn_tau: float = 0.75,
    dthresh_for_sweep: float = 0.78,
) -> dict[str, Any]:
    """Run full dup_penalty sweep + strictly nested 5-fold selection of (dt, dup_penalty)."""
    p_cal, cal_temps = _calibrate_probs_nested(probs, df)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}
    dts = sorted(clusters_by_dt.keys())

    # Precompute fold predictions & smooth refs for every (dt, penalty)
    cfg_list: list[dict[str, Any]] = []
    fold_preds: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    fold_refs: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}

    for dt in dts:
        for pen in penalties:
            cfg_list.append({"distance_threshold": dt, "dup_penalty": pen})
            for f in unique_folds:
                idx = fold_idx[int(f)]
                cl = clusters_by_dt[dt][int(f)]
                p_in = p_cal[idx]
                if pre_sinkhorn_1side:
                    p_in = apply_damped_sinkhorn(
                        p_in, cl, alpha=1.0, tau=pre_sinkhorn_tau, slack=1.0, one_sided=True
                    )
                pred_f = apply_soft_slack_matching(p_in, cl, dup_penalty=pen, tau=1.0)
                ref_f = apply_bounded_dual_sinkhorn(p_in, cl, dup_penalty=pen, tau=0.85, alpha=1.0)
                fold_preds[int(f)].append(pred_f)
                fold_refs[int(f)].append(ref_f)

    # 1. Fixed-penalty sweep table at dthresh_for_sweep
    sweep_rows: list[dict[str, Any]] = []
    fixed_oofs: dict[str, np.ndarray] = {}
    fixed_cal_params: dict[str, list[tuple[float, float]]] = {}
    for ci, cfg in enumerate(cfg_list):
        if abs(cfg["distance_threshold"] - dthresh_for_sweep) > 1e-9:
            continue
        preds_all = np.empty(len(df), dtype=np.int64)
        refs_all = np.empty_like(p_cal)
        for f in unique_folds:
            idx = fold_idx[int(f)]
            preds_all[idx] = fold_preds[int(f)][ci]
            refs_all[idx] = fold_refs[int(f)][ci]
        p_out, cal_p = _nested_calibrate_matched_probs(refs_all, preds_all, df)
        m = evaluate_oof(p_out, df=df)
        dstats = compute_fold_cluster_duplicate_stats(preds_all, df, clusters_by_dt[dthresh_for_sweep])
        pen_key = "inf" if np.isinf(cfg["dup_penalty"]) else f"{cfg['dup_penalty']:.1f}"
        sweep_rows.append(
            {
                "dup_penalty": pen_key,
                "distance_threshold": dthresh_for_sweep,
                "balanced_accuracy": m["balanced_accuracy"],
                "fold_std": m["fold_std"],
                "log_loss": m["log_loss"],
                "family_bacc": m["family_balanced_accuracy"],
                "dup_stats": dstats,
                "metrics": m,
            }
        )
        fixed_oofs[pen_key] = p_out
        fixed_cal_params[pen_key] = cal_p

    # 2. Strictly nested 5-fold selection across (dt, dup_penalty)
    nested_preds = np.empty(len(df), dtype=np.int64)
    nested_refs = np.empty_like(p_cal)
    chosen_cfgs: list[dict[str, Any]] = []
    chosen_cl_by_fold: dict[int, np.ndarray] = {}
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        y_trn = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        best_sc = -1e9
        best_ci = 0
        for ci in range(len(cfg_list)):
            pr_trn = np.concatenate([fold_preds[ff][ci] for ff in trn_folds])
            rf_trn = np.vstack([fold_refs[ff][ci] for ff in trn_folds])
            bacc = float(balanced_accuracy_score(y_trn, pr_trn))
            ll = float(log_loss(y_trn, rf_trn, labels=list(range(NUM_CLASSES))))
            sc = bacc - 0.002 * ll
            if sc > best_sc:
                best_sc = sc
                best_ci = ci
        cfg_best = cfg_list[best_ci]
        chosen_cfgs.append(
            {
                "distance_threshold": cfg_best["distance_threshold"],
                "dup_penalty": "inf" if np.isinf(cfg_best["dup_penalty"]) else float(cfg_best["dup_penalty"]),
            }
        )
        idx = fold_idx[int(f)]
        nested_preds[idx] = fold_preds[int(f)][best_ci]
        nested_refs[idx] = fold_refs[int(f)][best_ci]
        chosen_cl_by_fold[int(f)] = clusters_by_dt[cfg_best["distance_threshold"]][int(f)]

    nested_oof, nested_cal_params = _nested_calibrate_matched_probs(nested_refs, nested_preds, df)
    nested_metrics = evaluate_oof(nested_oof, df=df)
    nested_dups = compute_fold_cluster_duplicate_stats(nested_preds, df, chosen_cl_by_fold)

    return {
        "cal_temps": cal_temps,
        "sweep": sweep_rows,
        "fixed_oofs": fixed_oofs,
        "fixed_cal_params": fixed_cal_params,
        "nested_oof": nested_oof,
        "nested_cal_params": nested_cal_params,
        "nested_metrics": nested_metrics,
        "nested_dups": nested_dups,
        "chosen_cfgs_per_fold": chosen_cfgs,
    }


def run_bounded_dual_sinkhorn_nested(
    probs: np.ndarray,
    df: pd.DataFrame,
    clusters_by_dt: dict[float, dict[int, np.ndarray]],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly nested 5-fold CV for Bounded-Dual Soft-Slack Sinkhorn."""
    p_cal, cal_temps = _calibrate_probs_nested(probs, df)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    dts = sorted(clusters_by_dt.keys())
    pen_grid = [1.5, 2.5, 3.5, 5.0, 8.0, float("inf")]
    tau_grid = [0.60, 0.80, 1.0]

    cfg_list: list[dict[str, Any]] = []
    fold_oofs: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    for dt in dts:
        for pen in pen_grid:
            for tau in tau_grid:
                cfg_list.append({"distance_threshold": dt, "dup_penalty": pen, "tau": tau})
                for f in unique_folds:
                    idx = fold_idx[int(f)]
                    cl = clusters_by_dt[dt][int(f)]
                    p_tr = apply_bounded_dual_sinkhorn(p_cal[idx], cl, dup_penalty=pen, tau=tau, alpha=1.0)
                    fold_oofs[int(f)].append(p_tr)

    oof = np.zeros_like(p_cal)
    chosen_cfgs: list[dict[str, Any]] = []
    chosen_cl_by_fold: dict[int, np.ndarray] = {}
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        y_trn = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        best_sc = -1e9
        best_ci = 0
        for ci in range(len(cfg_list)):
            p_trn = np.vstack([fold_oofs[ff][ci] for ff in trn_folds])
            bacc = float(balanced_accuracy_score(y_trn, p_trn.argmax(1)))
            ll = float(log_loss(y_trn, p_trn, labels=list(range(NUM_CLASSES))))
            sc = bacc - 0.002 * ll
            if sc > best_sc:
                best_sc = sc
                best_ci = ci
        c = cfg_list[best_ci]
        chosen_cfgs.append(
            {
                "distance_threshold": c["distance_threshold"],
                "dup_penalty": "inf" if np.isinf(c["dup_penalty"]) else float(c["dup_penalty"]),
                "tau": c["tau"],
            }
        )
        oof[fold_idx[int(f)]] = fold_oofs[int(f)][best_ci]
        chosen_cl_by_fold[int(f)] = clusters_by_dt[c["distance_threshold"]][int(f)]

    m = evaluate_oof(oof, df=df)
    dups = compute_fold_cluster_duplicate_stats(oof.argmax(1), df, chosen_cl_by_fold)
    return oof, {
        "cal_temps": cal_temps,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "metrics": m,
        "dup_stats": dups,
    }


# ---------------------------------------------------------------------------
# Stage 4: Dedicated 3-Way Super-Family Classifier & 2-Stage Hierarchical
# ---------------------------------------------------------------------------

def train_dedicated_superfamily_classifier(
    probs: np.ndarray,
    X_raw: np.ndarray,
    df: pd.DataFrame,
    clusters_by_fold: dict[int, np.ndarray],
    sf_groups: dict[str, list[str]] = SUPERFAMILIES_3WAY,
) -> tuple[np.ndarray, list[tuple[WithinClusterRelativeTransformer, ResidualMultinomialLogit, float]], dict[str, Any]]:
    """Train leak-free nested 5-fold 3-way Super-Family residual classifier.

    Combines calibrated 3-way aggregated log-probs + raw stylo/ppl + within-cluster
    relative stylo/ppl features.
    """
    _, sf_indices, cls_to_sf = superfamily_spec(sf_groups)
    y_sf = cls_to_sf[df["label"].to_numpy(dtype=np.int64)]
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    p_sf_base = aggregate_superfamily_probs(probs, sf_indices)
    oof_sf = np.zeros_like(p_sf_base)
    fitted_folds: list[tuple[WithinClusterRelativeTransformer, ResidualMultinomialLogit, float]] = []
    chosen_cfgs: list[dict[str, Any]] = []

    l2_grid = [10.0, 40.0, 150.0, 500.0]
    topk_grid = [60, 140]

    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        best_ll = float("inf")
        best_cfg = (140, 150.0)

        for topk in topk_grid:
            for l2 in l2_grid:
                inner_p, inner_y = [], []
                for vf in trn_folds:
                    itf = [ff for ff in trn_folds if ff != vf]
                    tr = WithinClusterRelativeTransformer(
                        top_k=topk, include_diff=True, include_rank=False, include_raw=True
                    )
                    X_it = tr.fit_transform_by_folds(
                        [X_raw[fold_idx[ff]] for ff in itf],
                        [clusters_by_fold[ff] for ff in itf],
                        [y_sf[fold_idx[ff]] for ff in itf],
                    )
                    X_iv = tr.transform(X_raw[fold_idx[vf]], clusters_by_fold[vf])
                    p_it = np.vstack([p_sf_base[fold_idx[ff]] for ff in itf])
                    y_it = np.concatenate([y_sf[fold_idx[ff]] for ff in itf])
                    # Fit 3-way base temp
                    L_it = np.log(p_it)
                    mdl = ResidualMultinomialLogit(l2=l2, fit_alpha=True).fit(X_it, L_it, y_it)
                    inner_p.append(mdl.predict_proba(X_iv, np.log(p_sf_base[fold_idx[vf]])))
                    inner_y.append(y_sf[fold_idx[vf]])
                ll = float(log_loss(np.concatenate(inner_y), np.vstack(inner_p), labels=list(range(len(sf_indices)))))
                if ll < best_ll:
                    best_ll = ll
                    best_cfg = (topk, l2)

        topk, l2 = best_cfg
        tr_f = WithinClusterRelativeTransformer(
            top_k=topk, include_diff=True, include_rank=False, include_raw=True
        )
        X_tr = tr_f.fit_transform_by_folds(
            [X_raw[fold_idx[ff]] for ff in trn_folds],
            [clusters_by_fold[ff] for ff in trn_folds],
            [y_sf[fold_idx[ff]] for ff in trn_folds],
        )
        X_va = tr_f.transform(X_raw[fold_idx[int(f)]], clusters_by_fold[int(f)])
        p_tr = np.vstack([p_sf_base[fold_idx[ff]] for ff in trn_folds])
        y_tr = np.concatenate([y_sf[fold_idx[ff]] for ff in trn_folds])
        mdl_f = ResidualMultinomialLogit(l2=l2, fit_alpha=True).fit(X_tr, np.log(p_tr), y_tr)
        oof_sf[fold_idx[int(f)]] = mdl_f.predict_proba(X_va, np.log(p_sf_base[fold_idx[int(f)]]))
        fitted_folds.append((tr_f, mdl_f, 1.0))
        chosen_cfgs.append({"top_k": topk, "l2": l2, "alpha": round(mdl_f.alpha_, 4)})

    info = {
        "base_sf_acc": round(float(accuracy_score(y_sf, p_sf_base.argmax(1))), 5),
        "base_sf_bacc": round(float(balanced_accuracy_score(y_sf, p_sf_base.argmax(1))), 5),
        "base_sf_ll": round(float(log_loss(y_sf, p_sf_base, labels=list(range(len(sf_indices))))), 5),
        "ded_sf_acc": round(float(accuracy_score(y_sf, oof_sf.argmax(1))), 5),
        "ded_sf_bacc": round(float(balanced_accuracy_score(y_sf, oof_sf.argmax(1))), 5),
        "ded_sf_ll": round(float(log_loss(y_sf, oof_sf, labels=list(range(len(sf_indices))))), 5),
        "chosen_cfgs_per_fold": chosen_cfgs,
    }
    return oof_sf, fitted_folds, info


def run_hierarchical_experiment(
    probs: np.ndarray,
    df: pd.DataFrame,
    clusters_by_fold: dict[int, np.ndarray],
    sf_groups: dict[str, list[str]] = SUPERFAMILIES_3WAY,
    sf_probs: np.ndarray | None = None,
    specialists: dict[str, dict[str, Any]] | None = None,
    tune_specialist_refusion: bool = False,
    soft_slack_grid: bool = False,
) -> dict[str, Any]:
    """Run strictly nested 5-fold 2-Stage Hierarchical Super-Family -> Within-SF Matching."""
    p_cal, cal_temps = _calibrate_probs_nested(probs, df)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}
    _, sf_indices, cls_to_sf = superfamily_spec(sf_groups)
    y_sf = cls_to_sf[y]

    # Optional nested specialist re-fusion inside each sibling group
    spec_alphas_per_fold: list[dict[str, float]] = []
    p_work = p_cal.copy()
    if tune_specialist_refusion and specialists is not None:
        alpha_grid = [0.0, 0.15, 0.30, 0.50]
        p_work = np.zeros_like(p_cal)
        for f in unique_folds:
            trn = folds != f
            val = folds == f
            best_alphas: dict[str, float] = {}
            for sname, sdict in specialists.items():
                gids = sdict["global_ids"]
                m_trn = trn & np.isin(y, gids)
                y_sub = np.array([gids.index(int(c)) for c in y[m_trn]], dtype=np.int64)
                p_sub_base = p_cal[m_trn][:, gids]
                p_sub_base = np.clip(p_sub_base / np.maximum(p_sub_base.sum(1, keepdims=True), 1e-12), 1e-12, 1.0)
                p_sp = sdict["oof"][m_trn]
                best_a, best_ll = 0.0, float("inf")
                for a in alpha_grid:
                    pc = softmax((1.0 - a) * np.log(p_sub_base) + a * np.log(p_sp), axis=1)
                    ll = float(log_loss(y_sub, pc, labels=list(range(len(gids)))))
                    if ll < best_ll:
                        best_ll = ll
                        best_a = a
                best_alphas[sname] = best_a
            spec_alphas_per_fold.append(best_alphas)
            p_work[val] = fuse_specialist_into_probs(p_cal[val], {k: {**v, "oof": v["oof"][val]} for k, v in specialists.items()}, best_alphas)

    if soft_slack_grid:
        pen_pairs = [
            (sfp, wp)
            for sfp in [2.0, 3.5, 6.0, float("inf")]
            for wp in [1.5, 2.5, 4.0, 6.0, float("inf")]
        ]
    else:
        pen_pairs = [(float("inf"), float("inf"))]

    fold_preds: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    fold_sf_preds: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    fold_refs: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}

    for sfp, wp in pen_pairs:
        for f in unique_folds:
            idx = fold_idx[int(f)]
            cl = clusters_by_fold[int(f)]
            p_sf_f = None if sf_probs is None else sf_probs[idx]
            pr, sf_pr = apply_hierarchical_cluster_matching(
                p_work[idx],
                cl,
                sf_groups=sf_groups,
                sf_probs=p_sf_f,
                sf_penalty=sfp,
                within_dup_penalty=wp,
            )
            p_for_ref = (
                p_work[idx]
                if p_sf_f is None
                else reweight_probs_by_superfamily(p_work[idx], p_sf_f, sf_groups=sf_groups, alpha=1.0)
            )
            ref_f = apply_bounded_dual_sinkhorn(p_for_ref, cl, dup_penalty=wp, tau=0.85, alpha=1.0)
            fold_preds[int(f)].append(pr)
            fold_sf_preds[int(f)].append(sf_pr)
            fold_refs[int(f)].append(ref_f)

    preds_all = np.empty(len(df), dtype=np.int64)
    sf_preds_all = np.empty(len(df), dtype=np.int64)
    refs_all = np.empty_like(p_work)
    chosen_cfgs: list[dict[str, Any]] = []

    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        y_trn = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        best_sc = -1e9
        best_ci = 0
        for ci in range(len(pen_pairs)):
            pr_trn = np.concatenate([fold_preds[ff][ci] for ff in trn_folds])
            rf_trn = np.vstack([fold_refs[ff][ci] for ff in trn_folds])
            sc = float(balanced_accuracy_score(y_trn, pr_trn)) - 0.002 * float(
                log_loss(y_trn, rf_trn, labels=list(range(NUM_CLASSES)))
            )
            if sc > best_sc:
                best_sc = sc
                best_ci = ci
        sfp, wp = pen_pairs[best_ci]
        chosen_cfgs.append(
            {
                "sf_penalty": "inf" if np.isinf(sfp) else float(sfp),
                "within_dup_penalty": "inf" if np.isinf(wp) else float(wp),
            }
        )
        idx = fold_idx[int(f)]
        preds_all[idx] = fold_preds[int(f)][best_ci]
        sf_preds_all[idx] = fold_sf_preds[int(f)][best_ci]
        refs_all[idx] = fold_refs[int(f)][best_ci]

    oof_probs, cal_params = _nested_calibrate_matched_probs(refs_all, preds_all, df)
    m = evaluate_oof(oof_probs, df=df)
    dups = compute_fold_cluster_duplicate_stats(preds_all, df, clusters_by_fold)
    return {
        "oof": oof_probs,
        "cal_temps": cal_temps,
        "cal_params": cal_params,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "spec_alphas_per_fold": spec_alphas_per_fold,
        "sf_acc_after_stage1": round(float(accuracy_score(y_sf, sf_preds_all)), 5),
        "sf_bacc_after_stage1": round(float(balanced_accuracy_score(y_sf, sf_preds_all)), 5),
        "metrics": m,
        "dup_stats": dups,
    }


# ---------------------------------------------------------------------------
# Stage 5: Within-Cluster Relative Features -> Residual Classifiers
# ---------------------------------------------------------------------------

def train_nested_relative_feature_models(
    base_probs: np.ndarray,
    X_raw: np.ndarray,
    is_stylo: np.ndarray,
    df: pd.DataFrame,
    clusters_by_fold: dict[int, np.ndarray],
    n_jobs: int = 16,
) -> dict[str, Any]:
    """Train leak-free nested 5-fold residual models on within-cluster relative stylo+ppl features."""
    p_base = _normalize_probs(base_probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    results: dict[str, Any] = {}

    # 5a. Residual Multinomial Logistic Regression (full stylo+ppl, plus stylo-only and ppl-only ablations)
    for tag, col_mask, topk_grid, l2_grid in [
        ("rel_logit_stylo_only", is_stylo, [60, 120], [30.0, 100.0, 300.0, 800.0]),
        ("rel_logit_ppl_only", ~is_stylo, [80, 160], [30.0, 100.0, 300.0, 800.0]),
        ("rel_logit_all", np.ones(X_raw.shape[1], dtype=bool), [80, 150, 250], [50.0, 150.0, 400.0, 1000.0]),
    ]:
        X_sub = X_raw[:, col_mask]
        oof = np.zeros_like(p_base)
        fold_artifacts: list[tuple[WithinClusterRelativeTransformer, ResidualMultinomialLogit, float]] = []
        chosen_cfgs: list[dict[str, Any]] = []

        for f in unique_folds:
            trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
            # Precompute transformed inner splits for each topk
            best_ll = float("inf")
            best_cfg = (topk_grid[0], l2_grid[1])
            for topk in topk_grid:
                inner_cache = []
                for vf in trn_folds:
                    itf = [ff for ff in trn_folds if ff != vf]
                    tr = WithinClusterRelativeTransformer(
                        top_k=min(topk, X_sub.shape[1]),
                        include_diff=True,
                        include_rank=True,
                        include_raw=False,
                    )
                    X_it = tr.fit_transform_by_folds(
                        [X_sub[fold_idx[ff]] for ff in itf],
                        [clusters_by_fold[ff] for ff in itf],
                        [y[fold_idx[ff]] for ff in itf],
                    )
                    X_iv = tr.transform(X_sub[fold_idx[vf]], clusters_by_fold[vf])
                    p_it = np.vstack([p_base[fold_idx[ff]] for ff in itf])
                    y_it = np.concatenate([y[fold_idx[ff]] for ff in itf])
                    t_it = _fit_temperature(p_it, y_it)
                    L_it = np.log(p_it) / t_it
                    L_iv = np.log(p_base[fold_idx[vf]]) / t_it
                    inner_cache.append((X_it, L_it, y_it, X_iv, L_iv, y[fold_idx[vf]]))

                for l2 in l2_grid:
                    ip, iy = [], []
                    for X_it, L_it, y_it, X_iv, L_iv, y_iv in inner_cache:
                        mdl = ResidualMultinomialLogit(l2=l2, fit_alpha=True).fit(X_it, L_it, y_it)
                        ip.append(mdl.predict_proba(X_iv, L_iv))
                        iy.append(y_iv)
                    ll = float(log_loss(np.concatenate(iy), np.vstack(ip), labels=list(range(NUM_CLASSES))))
                    if ll < best_ll:
                        best_ll = ll
                        best_cfg = (topk, l2)

            topk, l2 = best_cfg
            tr_f = WithinClusterRelativeTransformer(
                top_k=min(topk, X_sub.shape[1]),
                include_diff=True,
                include_rank=True,
                include_raw=False,
            )
            X_tr = tr_f.fit_transform_by_folds(
                [X_sub[fold_idx[ff]] for ff in trn_folds],
                [clusters_by_fold[ff] for ff in trn_folds],
                [y[fold_idx[ff]] for ff in trn_folds],
            )
            X_va = tr_f.transform(X_sub[fold_idx[int(f)]], clusters_by_fold[int(f)])
            p_tr = np.vstack([p_base[fold_idx[ff]] for ff in trn_folds])
            y_tr = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
            t_f = _fit_temperature(p_tr, y_tr)
            mdl_f = ResidualMultinomialLogit(l2=l2, fit_alpha=True).fit(X_tr, np.log(p_tr) / t_f, y_tr)
            oof[fold_idx[int(f)]] = mdl_f.predict_proba(X_va, np.log(p_base[fold_idx[int(f)]]) / t_f)
            fold_artifacts.append((tr_f, mdl_f, t_f))
            chosen_cfgs.append({"top_k": topk, "l2": l2, "alpha": round(mdl_f.alpha_, 4), "cal_temp": round(t_f, 4)})

        results[tag] = {
            "oof": oof,
            "artifacts": fold_artifacts,
            "col_mask": col_mask,
            "chosen_cfgs": chosen_cfgs,
            "metrics": evaluate_oof(oof, df=df),
        }

    # 5b. Residual LightGBM (init_score = calibrated log P_base) on top-120 relative stylo+ppl features
    oof_lgb = np.zeros_like(p_base)
    lgb_artifacts: list[tuple[WithinClusterRelativeTransformer, ResidualLGBMEnsemble]] = []
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        tr_f = WithinClusterRelativeTransformer(
            top_k=120, include_diff=True, include_rank=True, include_raw=False
        )
        # Fit transformer on training folds (strictly within each training fold's clusters)
        _ = tr_f.fit_transform_by_folds(
            [X_raw[fold_idx[ff]] for ff in trn_folds],
            [clusters_by_fold[ff] for ff in trn_folds],
            [y[fold_idx[ff]] for ff in trn_folds],
        )
        X_by_fold_tr = {ff: tr_f.transform(X_raw[fold_idx[ff]], clusters_by_fold[ff]) for ff in trn_folds}
        p_by_fold_tr = {ff: p_base[fold_idx[ff]] for ff in trn_folds}
        y_by_fold_tr = {ff: y[fold_idx[ff]] for ff in trn_folds}
        ens_lgb = ResidualLGBMEnsemble(
            num_leaves=7,
            max_depth=3,
            min_child_samples=35,
            learning_rate=0.03,
            reg_lambda=25.0,
            reg_alpha=1.0,
            colsample_bytree=0.40,
            subsample=0.80,
            max_rounds=350,
            n_jobs=n_jobs,
        ).fit_inner_cv(X_by_fold_tr, p_by_fold_tr, y_by_fold_tr, trn_folds)
        X_va = tr_f.transform(X_raw[fold_idx[int(f)]], clusters_by_fold[int(f)])
        oof_lgb[fold_idx[int(f)]] = ens_lgb.predict_proba(X_va, p_base[fold_idx[int(f)]])
        lgb_artifacts.append((tr_f, ens_lgb))

    results["rel_lgbm_all"] = {
        "oof": oof_lgb,
        "artifacts": lgb_artifacts,
        "metrics": evaluate_oof(oof_lgb, df=df),
    }

    # 5c. Residual 1-Hidden-Layer MLP on top-120 relative stylo+ppl features
    oof_mlp = np.zeros_like(p_base)
    mlp_artifacts: list[tuple[WithinClusterRelativeTransformer, ResidualRelativeMLP, float]] = []
    mlp_cfgs: list[dict[str, Any]] = []
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        tr_f = WithinClusterRelativeTransformer(
            top_k=120, include_diff=True, include_rank=True, include_raw=False
        )
        X_tr = tr_f.fit_transform_by_folds(
            [X_raw[fold_idx[ff]] for ff in trn_folds],
            [clusters_by_fold[ff] for ff in trn_folds],
            [y[fold_idx[ff]] for ff in trn_folds],
        )
        X_tr_by_f = {ff: tr_f.transform(X_raw[fold_idx[ff]], clusters_by_fold[ff]) for ff in trn_folds}
        # Quick inner CV over L2 for MLP (1 seed in inner CV, 3 seeds for outer model)
        best_l2, best_ll = 200.0, float("inf")
        for l2 in [100.0, 250.0, 600.0]:
            ip, iy = [], []
            for vf in trn_folds:
                itf = [ff for ff in trn_folds if ff != vf]
                X_it = np.vstack([X_tr_by_f[ff] for ff in itf])
                X_iv = X_tr_by_f[vf]
                p_it = np.vstack([p_base[fold_idx[ff]] for ff in itf])
                y_it = np.concatenate([y[fold_idx[ff]] for ff in itf])
                t_it = _fit_temperature(p_it, y_it)
                m_it = ResidualRelativeMLP(hidden=16, l2=l2, seeds=(42,)).fit(X_it, np.log(p_it) / t_it, y_it)
                ip.append(m_it.predict_proba(X_iv, np.log(p_base[fold_idx[vf]]) / t_it))
                iy.append(y[fold_idx[vf]])
            ll = float(log_loss(np.concatenate(iy), np.vstack(ip), labels=list(range(NUM_CLASSES))))
            if ll < best_ll:
                best_ll = ll
                best_l2 = l2

        p_tr = np.vstack([p_base[fold_idx[ff]] for ff in trn_folds])
        y_tr = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        t_f = _fit_temperature(p_tr, y_tr)
        mdl_f = ResidualRelativeMLP(hidden=16, l2=best_l2, seeds=(42, 43, 44)).fit(X_tr, np.log(p_tr) / t_f, y_tr)
        X_va = tr_f.transform(X_raw[fold_idx[int(f)]], clusters_by_fold[int(f)])
        oof_mlp[fold_idx[int(f)]] = mdl_f.predict_proba(X_va, np.log(p_base[fold_idx[int(f)]]) / t_f)
        mlp_artifacts.append((tr_f, mdl_f, t_f))
        mlp_cfgs.append({"l2": best_l2, "cal_temp": round(t_f, 4)})

    results["rel_mlp_all"] = {
        "oof": oof_mlp,
        "artifacts": mlp_artifacts,
        "chosen_cfgs": mlp_cfgs,
        "metrics": evaluate_oof(oof_mlp, df=df),
    }

    # 5d. Nested Log-Odds Blend of (Residual Logit PPL + Residual Logit All + Residual LGBM + Residual MLP)
    oof_blend, blend_w = _nested_log_blend(
        [
            results["rel_logit_ppl_only"]["oof"],
            results["rel_logit_all"]["oof"],
            oof_lgb,
            oof_mlp,
        ],
        df,
    )
    results["rel_blend_all"] = {
        "oof": oof_blend,
        "fold_weights": blend_w,
        "mean_weights": {
            "rel_logit_ppl_only": round(float(np.mean([w[0] for w in blend_w])), 4),
            "rel_logit_all": round(float(np.mean([w[1] for w in blend_w])), 4),
            "rel_lgbm_all": round(float(np.mean([w[2] for w in blend_w])), 4),
            "rel_mlp_all": round(float(np.mean([w[3] for w in blend_w])), 4),
        },
        "metrics": evaluate_oof(oof_blend, df=df),
    }
    return results


# ---------------------------------------------------------------------------
# Stage 6: Mandatory 3-Regime Imbalanced Stress Test
# ---------------------------------------------------------------------------

def run_three_regime_stress_tests(
    base_probs: np.ndarray,
    X_raw: np.ndarray,
    is_stylo: np.ndarray,
    df: pd.DataFrame,
    b1_cfgs: list[dict[str, Any]],
    beq_cfgs: list[dict[str, Any]],
    ss_base_res: dict[str, Any],
    bds_base_info: dict[str, Any],
    hier_soft_res: dict[str, Any],
    rel_models: dict[str, Any],
    rel_b1_cfgs: list[dict[str, Any]],
    ss_rel_res: dict[str, Any],
    bds_rel_info: dict[str, Any],
    hier_rel_soft_res: dict[str, Any],
    sim_mode: str = "tfidf_snn2",
    default_dt: float = 0.78,
    n_seeds: int = 10,
) -> dict[str, Any]:
    """Run all 3 imbalanced stress-test regimes identically to ``ntl.postprocess``."""
    p_base = _normalize_probs(base_probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    texts = df["text"].astype(str).tolist()
    pids = df["prompt_id"].to_numpy()
    unique_folds = sorted(np.unique(folds))

    method_names = [
        "base",
        "B_sinkhorn_1side",
        "B_sinkhorn_equality",
        "Exact_Hungarian",
        "B1_then_Exact_Hungarian",
        "SoftSlack_Nested",
        "SoftSlack_pen2.0",
        "SoftSlack_pen3.0",
        "BoundedDual_Sinkhorn",
        "Hier_3way_Strict",
        "Hier_3way_SoftSlack",
        "RelFeat_only",
        "RelFeat_B_sinkhorn_1side",
        "RelFeat_Exact_Hungarian",
        "RelFeat_SoftSlack_Nested",
        "RelFeat_SoftSlack_pen2.0",
        "RelFeat_SoftSlack_pen3.0",
        "RelFeat_SoftSlack_pen4.0",
        "RelFeat_BoundedDual_Sinkhorn",
        "RelFeat_Hier_3way_SoftSlack",
    ]

    regimes = [
        ("drop30_6cls", {"kind": "drop", "seed_base": 1000, "n_drop": 6, "drop_frac": 0.30}),
        ("drop50_9cls", {"kind": "drop", "seed_base": 1000, "n_drop": 9, "drop_frac": 0.50}),
        ("mixed_drop_dup", {"kind": "mixed", "seed_base": 5000, "n_drop": 4, "n_dup": 4, "frac": 0.35}),
    ]

    ppl_arts = rel_models["rel_logit_ppl_only"]["artifacts"]
    logit_arts = rel_models["rel_logit_all"]["artifacts"]
    lgb_arts = rel_models["rel_lgbm_all"]["artifacts"]
    mlp_arts = rel_models["rel_mlp_all"]["artifacts"]
    blend_ws = rel_models["rel_blend_all"]["fold_weights"]

    # Fit per-fold component calibration temps for rel_blend_all strictly on training folds
    comp_oofs = [
        rel_models["rel_logit_ppl_only"]["oof"],
        rel_models["rel_logit_all"]["oof"],
        rel_models["rel_lgbm_all"]["oof"],
        rel_models["rel_mlp_all"]["oof"],
    ]
    comp_temps_by_fold: list[list[float]] = []
    for f in unique_folds:
        trn = folds != f
        comp_temps_by_fold.append([_fit_temperature(cp[trn], y[trn]) for cp in comp_oofs])

    all_reports: dict[str, Any] = {}

    for rname, rcfg in regimes:
        bacc_scores: dict[str, list[float]] = {m: [] for m in method_names}
        ll_scores: dict[str, list[float]] = {m: [] for m in method_names}
        dup_rates: dict[str, list[float]] = {m: [] for m in method_names}
        aris: list[float] = []
        mean_szs: list[float] = []

        for seed in range(n_seeds):
            rng = np.random.default_rng(rcfg["seed_base"] + seed)
            seed_y: list[np.ndarray] = []
            seed_probs: dict[str, list[np.ndarray]] = {m: [] for m in method_names}
            seed_dups: dict[str, list[float]] = {m: [] for m in method_names}

            for fi, f in enumerate(unique_folds):
                val_idx = np.flatnonzero(folds == f)
                if rcfg["kind"] == "drop":
                    drop_classes = set(rng.choice(NUM_CLASSES, size=rcfg["n_drop"], replace=False).tolist())
                    keep_mask = np.ones(len(val_idx), dtype=bool)
                    for c in drop_classes:
                        c_pos = np.flatnonzero(y[val_idx] == c)
                        n_drop = int(round(len(c_pos) * rcfg["drop_frac"]))
                        if 0 < n_drop < len(c_pos):
                            keep_mask[rng.choice(c_pos, size=n_drop, replace=False)] = False
                    sub_idx = val_idx[keep_mask]
                else:
                    perm_c = rng.permutation(NUM_CLASSES)
                    drop_cls = set(perm_c[: rcfg["n_drop"]].tolist())
                    dup_cls = set(perm_c[rcfg["n_drop"] : rcfg["n_drop"] + rcfg["n_dup"]].tolist())
                    sel_list: list[int] = []
                    for idx_i in val_idx:
                        c = int(y[idx_i])
                        if c in drop_cls and rng.random() < rcfg["frac"]:
                            continue
                        sel_list.append(int(idx_i))
                        if c in dup_cls and rng.random() < rcfg["frac"]:
                            sel_list.append(int(idx_i))
                    sub_idx = np.array(sel_list, dtype=np.int64)

                sub_texts = [texts[i] for i in sub_idx]
                sub_p = p_base[sub_idx]
                sub_X = X_raw[sub_idx]
                sub_y = y[sub_idx]
                seed_y.append(sub_y)

                # Unsupervised clustering strictly on this imbalanced sub-fold!
                S = build_content_similarity(sub_texts, mode=sim_mode)
                cl_cache: dict[float, np.ndarray] = {}

                def get_cl(dt_val: float) -> np.ndarray:
                    key = round(float(dt_val), 4)
                    if key not in cl_cache:
                        cl_cache[key], _ = cluster_passages_unsupervised(
                            sub_texts, distance_threshold=key, sim_mode=sim_mode, sim_matrix=S
                        )
                    return cl_cache[key]

                cl_def = get_cl(default_dt)
                diag = evaluate_clustering_diagnostics(cl_def, pids[sub_idx])
                aris.append(diag["ari"])
                mean_szs.append(diag["mean_size"])

                def _record(name: str, p_mat: np.ndarray, cl_used: np.ndarray) -> None:
                    seed_probs[name].append(p_mat)
                    # Duplicate rate on this sub-fold
                    pr = p_mat.argmax(1)
                    d_rows = 0
                    for cid in np.unique(cl_used):
                        s_pr = pr[cl_used == cid]
                        d_rows += len(s_pr) - len(np.unique(s_pr))
                    seed_dups[name].append(d_rows / max(len(pr), 1))

                # 1. Base
                _record("base", sub_p, cl_def)

                # 2. B_sinkhorn_1side (baseline)
                b1 = b1_cfgs[fi]
                cl_b1 = get_cl(b1["distance_threshold"])
                p_b1 = apply_damped_sinkhorn(
                    sub_p, cl_b1, alpha=b1["alpha"], tau=b1["tau"], slack=b1["slack"], one_sided=True
                )
                _record("B_sinkhorn_1side", p_b1, cl_b1)

                # 3. B_sinkhorn_equality
                beq = beq_cfgs[fi]
                cl_beq = get_cl(beq["distance_threshold"])
                p_beq = apply_damped_sinkhorn(
                    sub_p, cl_beq, alpha=beq["alpha"], tau=beq["tau"], slack=beq["slack"], one_sided=False
                )
                _record("B_sinkhorn_equality", p_beq, cl_beq)

                # Calibrated base probs using fold training temp
                p_cal = _normalize_probs(softmax(np.log(sub_p) / ss_base_res["cal_temps"][fi], axis=1))

                # 4. Exact Hungarian (raw calibrated -log P)
                pr_hung = apply_soft_slack_matching(p_cal, cl_def, dup_penalty=float("inf"))
                ref_hung = apply_bounded_dual_sinkhorn(p_cal, cl_def, dup_penalty=float("inf"), tau=0.85)
                t_c, b_c = ss_base_res["fixed_cal_params"]["inf"][fi]
                _record("Exact_Hungarian", apply_matching_prob_calibration(ref_hung, pr_hung, t_c, b_c), cl_def)

                # 5. B1 -> Exact Hungarian
                pr_b1h = apply_soft_slack_matching(p_b1, cl_b1, dup_penalty=float("inf"))
                _record("B1_then_Exact_Hungarian", apply_matching_prob_calibration(p_b1, pr_b1h, t_c, b_c), cl_b1)

                # 6. SoftSlack Nested
                ss_cfg = ss_base_res["chosen_cfgs_per_fold"][fi]
                pen_n = float("inf") if ss_cfg["dup_penalty"] == "inf" else float(ss_cfg["dup_penalty"])
                cl_ssn = get_cl(ss_cfg["distance_threshold"])
                pr_ssn = apply_soft_slack_matching(p_cal, cl_ssn, dup_penalty=pen_n)
                ref_ssn = apply_bounded_dual_sinkhorn(p_cal, cl_ssn, dup_penalty=pen_n, tau=0.85)
                t_n, b_n = ss_base_res["nested_cal_params"][fi]
                _record("SoftSlack_Nested", apply_matching_prob_calibration(ref_ssn, pr_ssn, t_n, b_n), cl_ssn)

                # 7-8. Fixed moderate soft-slack penalties (2.0, 3.0)
                for pkey, pval in [("SoftSlack_pen2.0", 2.0), ("SoftSlack_pen3.0", 3.0)]:
                    pr_k = apply_soft_slack_matching(p_cal, cl_def, dup_penalty=pval)
                    ref_k = apply_bounded_dual_sinkhorn(p_cal, cl_def, dup_penalty=pval, tau=0.85)
                    tk, bk = ss_base_res["fixed_cal_params"][f"{pval:.1f}"][fi]
                    _record(pkey, apply_matching_prob_calibration(ref_k, pr_k, tk, bk), cl_def)

                # 9. BoundedDual Sinkhorn (base)
                bds_c = bds_base_info["chosen_cfgs_per_fold"][fi]
                bds_pen = float("inf") if bds_c["dup_penalty"] == "inf" else float(bds_c["dup_penalty"])
                cl_bds = get_cl(bds_c["distance_threshold"])
                p_bds = apply_bounded_dual_sinkhorn(p_cal, cl_bds, dup_penalty=bds_pen, tau=bds_c["tau"])
                _record("BoundedDual_Sinkhorn", p_bds, cl_bds)

                # 10. Hier 3-way Strict
                pr_hs, _ = apply_hierarchical_cluster_matching(
                    p_cal, cl_def, sf_groups=SUPERFAMILIES_3WAY, sf_penalty=float("inf"), within_dup_penalty=float("inf")
                )
                _record("Hier_3way_Strict", apply_matching_prob_calibration(ref_hung, pr_hs, t_c, b_c), cl_def)

                # 11. Hier 3-way Soft-Slack
                hc = hier_soft_res["chosen_cfgs_per_fold"][fi]
                sfp_h = float("inf") if hc["sf_penalty"] == "inf" else float(hc["sf_penalty"])
                wp_h = float("inf") if hc["within_dup_penalty"] == "inf" else float(hc["within_dup_penalty"])
                pr_hss, _ = apply_hierarchical_cluster_matching(
                    p_cal, cl_def, sf_groups=SUPERFAMILIES_3WAY, sf_penalty=sfp_h, within_dup_penalty=wp_h
                )
                ref_hss = apply_bounded_dual_sinkhorn(p_cal, cl_def, dup_penalty=wp_h, tau=0.85)
                th, bh = hier_soft_res["cal_params"][fi]
                _record("Hier_3way_SoftSlack", apply_matching_prob_calibration(ref_hss, pr_hss, th, bh), cl_def)

                # 12. Within-Cluster Relative Features -> Residual Blend (strictly on sub-fold clusters!)
                tr_p, mdl_p, t_p = ppl_arts[fi]
                p_rp = mdl_p.predict_proba(tr_p.transform(sub_X[:, ~is_stylo], cl_def), np.log(sub_p) / t_p)

                tr_l, mdl_l, t_l = logit_arts[fi]
                p_rl = mdl_l.predict_proba(tr_l.transform(sub_X, cl_def), np.log(sub_p) / t_l)

                tr_g, mdl_g = lgb_arts[fi]
                p_rg = mdl_g.predict_proba(tr_g.transform(sub_X, cl_def), sub_p)

                tr_m, mdl_m, t_m = mlp_arts[fi]
                p_rm = mdl_m.predict_proba(tr_m.transform(sub_X, cl_def), np.log(sub_p) / t_m)

                w_b = blend_ws[fi]
                ct_f = comp_temps_by_fold[fi]
                comb_l = np.zeros_like(sub_p)
                for wi, pi_comp, ti_comp in zip(w_b, [p_rp, p_rl, p_rg, p_rm], ct_f):
                    lc = np.log(_normalize_probs(softmax(np.log(_normalize_probs(pi_comp)) / ti_comp, axis=1)))
                    comb_l += wi * (lc - lc.mean(axis=1, keepdims=True))
                p_rel = _normalize_probs(softmax(comb_l, axis=1))
                _record("RelFeat_only", p_rel, cl_def)

                # 13. RelFeat + B_sinkhorn_1side
                rb1 = rel_b1_cfgs[fi]
                cl_rb1 = get_cl(rb1["distance_threshold"])
                p_rb1 = apply_damped_sinkhorn(
                    p_rel, cl_rb1, alpha=rb1["alpha"], tau=rb1["tau"], slack=rb1["slack"], one_sided=True
                )
                _record("RelFeat_B_sinkhorn_1side", p_rb1, cl_rb1)

                # Calibrated RelFeat probs
                p_rel_cal = _normalize_probs(softmax(np.log(p_rel) / ss_rel_res["cal_temps"][fi], axis=1))

                # 14. RelFeat + Exact Hungarian
                pr_rh = apply_soft_slack_matching(p_rel_cal, cl_def, dup_penalty=float("inf"))
                ref_rh = apply_bounded_dual_sinkhorn(p_rel_cal, cl_def, dup_penalty=float("inf"), tau=0.85)
                trh, brh = ss_rel_res["fixed_cal_params"]["inf"][fi]
                _record("RelFeat_Exact_Hungarian", apply_matching_prob_calibration(ref_rh, pr_rh, trh, brh), cl_def)

                # 15. RelFeat + SoftSlack Nested
                rss_c = ss_rel_res["chosen_cfgs_per_fold"][fi]
                rpen_n = float("inf") if rss_c["dup_penalty"] == "inf" else float(rss_c["dup_penalty"])
                cl_rss = get_cl(rss_c["distance_threshold"])
                pr_rss = apply_soft_slack_matching(p_rel_cal, cl_rss, dup_penalty=rpen_n)
                ref_rss = apply_bounded_dual_sinkhorn(p_rel_cal, cl_rss, dup_penalty=rpen_n, tau=0.85)
                trn_c, brn_c = ss_rel_res["nested_cal_params"][fi]
                _record("RelFeat_SoftSlack_Nested", apply_matching_prob_calibration(ref_rss, pr_rss, trn_c, brn_c), cl_rss)

                # 16-18. RelFeat + Fixed moderate soft-slack penalties (2.0, 3.0, 4.0)
                for pkey, pval in [
                    ("RelFeat_SoftSlack_pen2.0", 2.0),
                    ("RelFeat_SoftSlack_pen3.0", 3.0),
                    ("RelFeat_SoftSlack_pen4.0", 4.0),
                ]:
                    pr_k = apply_soft_slack_matching(p_rel_cal, cl_def, dup_penalty=pval)
                    ref_k = apply_bounded_dual_sinkhorn(p_rel_cal, cl_def, dup_penalty=pval, tau=0.85)
                    tk, bk = ss_rel_res["fixed_cal_params"][f"{pval:.1f}"][fi]
                    _record(pkey, apply_matching_prob_calibration(ref_k, pr_k, tk, bk), cl_def)

                # 19. RelFeat + BoundedDual Sinkhorn
                rbds_c = bds_rel_info["chosen_cfgs_per_fold"][fi]
                rbds_pen = float("inf") if rbds_c["dup_penalty"] == "inf" else float(rbds_c["dup_penalty"])
                cl_rbds = get_cl(rbds_c["distance_threshold"])
                p_rbds = apply_bounded_dual_sinkhorn(p_rel_cal, cl_rbds, dup_penalty=rbds_pen, tau=rbds_c["tau"])
                _record("RelFeat_BoundedDual_Sinkhorn", p_rbds, cl_rbds)

                # 20. RelFeat + Hier 3-way Soft-Slack
                rhc = hier_rel_soft_res["chosen_cfgs_per_fold"][fi]
                rsfp = float("inf") if rhc["sf_penalty"] == "inf" else float(rhc["sf_penalty"])
                rwp = float("inf") if rhc["within_dup_penalty"] == "inf" else float(rhc["within_dup_penalty"])
                pr_rhss, _ = apply_hierarchical_cluster_matching(
                    p_rel_cal, cl_def, sf_groups=SUPERFAMILIES_3WAY, sf_penalty=rsfp, within_dup_penalty=rwp
                )
                ref_rhss = apply_bounded_dual_sinkhorn(p_rel_cal, cl_def, dup_penalty=rwp, tau=0.85)
                trhs, brhs = hier_rel_soft_res["cal_params"][fi]
                _record("RelFeat_Hier_3way_SoftSlack", apply_matching_prob_calibration(ref_rhss, pr_rhss, trhs, brhs), cl_def)

            y_all = np.concatenate(seed_y)
            for m in method_names:
                p_all = np.vstack(seed_probs[m])
                bacc_scores[m].append(float(balanced_accuracy_score(y_all, p_all.argmax(1))))
                ll_scores[m].append(float(log_loss(y_all, p_all, labels=list(range(NUM_CLASSES)))))
                dup_rates[m].append(float(np.mean(seed_dups[m])))

        base_b = np.array(bacc_scores["base"])
        b1_b = np.array(bacc_scores["B_sinkhorn_1side"])
        summary: dict[str, Any] = {
            "n_seeds": n_seeds,
            "config": rcfg,
            "clustering_ari_mean": round(float(np.mean(aris)), 4),
            "cluster_size_mean": round(float(np.mean(mean_szs)), 2),
            "methods": {},
        }
        for m in method_names:
            arr = np.array(bacc_scores[m])
            d_base = arr - base_b
            d_b1 = arr - b1_b
            summary["methods"][m] = {
                "bacc_mean": round(float(arr.mean()), 5),
                "bacc_std": round(float(arr.std()), 5),
                "delta_vs_base": round(float(d_base.mean()), 5),
                "delta_vs_B1": round(float(d_b1.mean()), 5),
                "win_vs_base": round(float((d_base > 0).mean()), 3),
                "win_vs_B1": round(float((d_b1 > 0).mean()), 3),
                "ll_mean": round(float(np.mean(ll_scores[m])), 5),
                "dup_row_rate_mean": round(float(np.mean(dup_rates[m])), 5),
            }
        all_reports[rname] = summary

    return all_reports


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Hierarchical & No-Duplicate Cluster Matching Research")
    parser.add_argument("--save", action="store_true", help="Save winning OOF as ens_hier_nodupe_cluster if > 0.73904")
    parser.add_argument("--n-jobs", type=int, default=16, help="CPU threads for LightGBM")
    parser.add_argument("--stress-seeds", type=int, default=10, help="Seeds per stress-test regime")
    args = parser.parse_args()

    t0 = time.time()
    df = load_folds()
    p_base = _normalize_probs(np.load(OOF_DIR / "ens_plus_specialists" / "oof_probs.npy"))
    specialists = load_specialist_oofs()
    X_raw, feat_names, is_stylo = load_raw_stylo_ppl_features()
    print(f"Loaded folds={len(df)}, base OOF={p_base.shape}, stylo+ppl={X_raw.shape} (stylo={int(is_stylo.sum())}, ppl={int((~is_stylo).sum())})", flush=True)

    # Precompute strictly per-fold unsupervised tfidf_snn2 similarity & clusters
    sim_by_fold = _precompute_fold_similarities(df, sim_mode="tfidf_snn2")
    dthresh_grid = [0.70, 0.75, 0.78, 0.80]
    clusters_by_dt = _precompute_clusters(df, sim_by_fold, dthresh_grid, sim_mode="tfidf_snn2")
    cl_078 = clusters_by_dt[0.78]
    oracle_cl = _oracle_clusters_by_fold(df)

    report: dict[str, Any] = {
        "n_rows": len(df),
        "n_raw_features": int(X_raw.shape[1]),
        "stages": {},
    }

    # =========================================================================
    # STAGE 1: BASELINES
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print("STAGE 1: BASELINES & DUPLICATE RATE DIAGNOSTICS (STRICTLY UNSUPERVISED PER-FOLD tfidf_snn2)", flush=True)
    print("=" * 126, flush=True)

    m_base = evaluate_oof(p_base, df=df)
    dups_base = compute_fold_cluster_duplicate_stats(p_base.argmax(1), df, cl_078)
    ref_bacc = m_base["balanced_accuracy"]

    p_b1, info_b1 = nested_cv_damped_sinkhorn(p_base, df, one_sided=True, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold)
    b1_cl_by_fold = {
        f: clusters_by_dt[info_b1["chosen_cfgs_per_fold"][fi]["distance_threshold"]][f]
        for fi, f in enumerate(sorted(sim_by_fold.keys()))
    }
    dups_b1 = compute_fold_cluster_duplicate_stats(p_b1.argmax(1), df, b1_cl_by_fold)
    b1_bacc = info_b1["metrics"]["balanced_accuracy"]

    p_beq, info_beq = nested_cv_damped_sinkhorn(p_base, df, one_sided=False, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold)
    beq_cl_by_fold = {
        f: clusters_by_dt[info_beq["chosen_cfgs_per_fold"][fi]["distance_threshold"]][f]
        for fi, f in enumerate(sorted(sim_by_fold.keys()))
    }
    dups_beq = compute_fold_cluster_duplicate_stats(p_beq.argmax(1), df, beq_cl_by_fold)

    print(_fmt_row("1a. Pre-Cluster (ens_plus_specialists)", m_base, ref_bacc, dups_base), flush=True)
    print(_fmt_row("1b. Baseline: B_sinkhorn_1side + argmax", info_b1["metrics"], b1_bacc, dups_b1), flush=True)
    print(_fmt_row("1c. Reference: B_sinkhorn_equality + argmax", info_beq["metrics"], b1_bacc, dups_beq), flush=True)
    report["stages"]["1_baselines"] = {
        "pre_cluster": {"metrics": m_base, "dup_stats": dups_base},
        "B_sinkhorn_1side": {"metrics": info_b1["metrics"], "dup_stats": dups_b1, "cfgs": info_b1["chosen_cfgs_per_fold"]},
        "B_sinkhorn_equality": {"metrics": info_beq["metrics"], "dup_stats": dups_beq, "cfgs": info_beq["chosen_cfgs_per_fold"]},
    }

    # =========================================================================
    # STAGE 2 & 3: EXACT HUNGARIAN & SOFT-SLACK DUPLICATE-PENALTY MATCHING
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print("STAGE 2 & 3: EXACT NO-DUPLICATE HUNGARIAN & SOFT-SLACK DUPLICATE-PENALTY MATCHING (deltas vs B_sinkhorn_1side)", flush=True)
    print("=" * 126, flush=True)

    penalties = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 8.0, 12.0, float("inf")]
    ss_raw = run_soft_slack_sweep_and_nested(
        p_base, df, clusters_by_dt, penalties=penalties, pre_sinkhorn_1side=False, dthresh_for_sweep=0.78
    )
    ss_after_b1 = run_soft_slack_sweep_and_nested(
        p_base, df, clusters_by_dt, penalties=[1.0, 2.0, 3.0, 5.0, 8.0, float("inf")], pre_sinkhorn_1side=True, dthresh_for_sweep=0.78
    )
    p_bds_base, info_bds_base = run_bounded_dual_sinkhorn_nested(p_base, df, clusters_by_dt)

    # Diagnostic oracle Hungarian on true prompt_id (NEVER saved)
    p_cal_diag, _ = _calibrate_probs_nested(p_base, df)
    oracle_preds = np.empty(len(df), dtype=np.int64)
    oracle_refs = np.empty_like(p_cal_diag)
    for f in sorted(oracle_cl.keys()):
        idx = np.flatnonzero(df["fold"].to_numpy() == f)
        oracle_preds[idx] = apply_soft_slack_matching(p_cal_diag[idx], oracle_cl[f], dup_penalty=float("inf"))
        oracle_refs[idx] = apply_bounded_dual_sinkhorn(p_cal_diag[idx], oracle_cl[f], dup_penalty=float("inf"), tau=0.85)
    p_oracle_hung, _ = _nested_calibrate_matched_probs(oracle_refs, oracle_preds, df)
    m_oracle_hung = evaluate_oof(p_oracle_hung, df=df)

    print("--- Soft-Slack dup_penalty Sweep on Raw Calibrated -log P (dt=0.78) ---", flush=True)
    for row in ss_raw["sweep"]:
        print(_fmt_row(f"  SoftSlack raw (dup_penalty={row['dup_penalty']:>4s})", row["metrics"], b1_bacc, row["dup_stats"]), flush=True)
    print(_fmt_row("2a. Exact Hungarian (raw cal -log P, dt=0.78)", ss_raw["sweep"][-1]["metrics"], b1_bacc, ss_raw["sweep"][-1]["dup_stats"]), flush=True)
    print(_fmt_row("2b. Exact Hungarian (after B_sinkhorn_1side)", ss_after_b1["sweep"][-1]["metrics"], b1_bacc, ss_after_b1["sweep"][-1]["dup_stats"]), flush=True)
    print(_fmt_row("3a. Soft-Slack Nested CV (raw cal -log P)", ss_raw["nested_metrics"], b1_bacc, ss_raw["nested_dups"]), flush=True)
    print(f"    chosen_cfgs={ss_raw['chosen_cfgs_per_fold']}", flush=True)
    print(_fmt_row("3b. Soft-Slack Nested CV (after B1)", ss_after_b1["nested_metrics"], b1_bacc, ss_after_b1["nested_dups"]), flush=True)
    print(f"    chosen_cfgs={ss_after_b1['chosen_cfgs_per_fold']}", flush=True)
    print(_fmt_row("3c. Bounded-Dual Soft-Slack Sinkhorn (Nested)", info_bds_base["metrics"], b1_bacc, info_bds_base["dup_stats"]), flush=True)
    print(f"    chosen_cfgs={info_bds_base['chosen_cfgs_per_fold']}", flush=True)
    print(_fmt_row("[ORACLE DIAG] True Prompts + Exact Hungarian", m_oracle_hung, b1_bacc), flush=True)

    report["stages"]["2_3_matching"] = {
        "raw_sweep": [
            {k: v for k, v in r.items() if k != "metrics"} for r in ss_raw["sweep"]
        ],
        "after_b1_sweep": [
            {k: v for k, v in r.items() if k != "metrics"} for r in ss_after_b1["sweep"]
        ],
        "exact_hungarian_raw": {"metrics": ss_raw["sweep"][-1]["metrics"], "dup_stats": ss_raw["sweep"][-1]["dup_stats"]},
        "exact_hungarian_after_b1": {"metrics": ss_after_b1["sweep"][-1]["metrics"], "dup_stats": ss_after_b1["sweep"][-1]["dup_stats"]},
        "soft_slack_nested_raw": {
            "metrics": ss_raw["nested_metrics"],
            "dup_stats": ss_raw["nested_dups"],
            "cfgs": ss_raw["chosen_cfgs_per_fold"],
        },
        "soft_slack_nested_after_b1": {
            "metrics": ss_after_b1["nested_metrics"],
            "dup_stats": ss_after_b1["nested_dups"],
            "cfgs": ss_after_b1["chosen_cfgs_per_fold"],
        },
        "bounded_dual_sinkhorn": info_bds_base,
        "oracle_exact_hungarian": m_oracle_hung,
    }

    # =========================================================================
    # STAGE 4: 2-STAGE HIERARCHICAL SUPER-FAMILY -> SUB-CLASSIFICATION
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print("STAGE 4: 2-STAGE HIERARCHICAL SUPER-FAMILY PARTITION -> WITHIN-SF MATCHING (deltas vs B_sinkhorn_1side)", flush=True)
    print("=" * 126, flush=True)

    # 4a. 3-way Strict & Soft-Slack using aggregated base probs
    h3_strict = run_hierarchical_experiment(p_base, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, soft_slack_grid=False)
    h3_soft = run_hierarchical_experiment(p_base, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, soft_slack_grid=True)
    h3_spec = run_hierarchical_experiment(
        p_base, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, specialists=specialists, tune_specialist_refusion=True, soft_slack_grid=False
    )

    # 4b. Dedicated 3-way Super-Family Classifier
    oof_sf_ded, sf_ded_models, sf_ded_info = train_dedicated_superfamily_classifier(
        p_base, X_raw, df, cl_078, sf_groups=SUPERFAMILIES_3WAY
    )
    print(
        f"  Dedicated 3-way SF Classifier: acc {sf_ded_info['base_sf_acc']:.5f} -> {sf_ded_info['ded_sf_acc']:.5f} "
        f"| bacc {sf_ded_info['base_sf_bacc']:.5f} -> {sf_ded_info['ded_sf_bacc']:.5f} "
        f"| LL {sf_ded_info['base_sf_ll']:.5f} -> {sf_ded_info['ded_sf_ll']:.5f}",
        flush=True,
    )
    h3_ded_strict = run_hierarchical_experiment(
        p_base, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, sf_probs=oof_sf_ded, soft_slack_grid=False
    )
    # Also test Joint 18-way Exact Hungarian after re-weighting probs by Dedicated 3-way SF Classifier
    p_reweighted_sf = reweight_probs_by_superfamily(p_base, oof_sf_ded, sf_groups=SUPERFAMILIES_3WAY, alpha=1.0)
    ss_reweight_sf = run_soft_slack_sweep_and_nested(
        p_reweighted_sf, df, {0.78: cl_078}, penalties=[2.0, 3.0, 5.0, float("inf")], dthresh_for_sweep=0.78
    )

    # 4c. Alternative groupings (4-way and 6-way)
    h4_strict = run_hierarchical_experiment(p_base, df, cl_078, sf_groups=SUPERFAMILIES_4WAY, soft_slack_grid=False)
    h6_strict = run_hierarchical_experiment(p_base, df, cl_078, sf_groups=SUPERFAMILIES_6WAY, soft_slack_grid=False)

    print(_fmt_row("4a. Hier 3-way Strict (sumP, cap 4/7/7)", h3_strict["metrics"], b1_bacc, h3_strict["dup_stats"]), flush=True)
    print(f"    Stage-1 3-way SF acc={h3_strict['sf_acc_after_stage1']:.5f} bacc={h3_strict['sf_bacc_after_stage1']:.5f}", flush=True)
    print(_fmt_row("4b. Hier 3-way Soft-Slack (Nested)", h3_soft["metrics"], b1_bacc, h3_soft["dup_stats"]), flush=True)
    print(f"    chosen_cfgs={h3_soft['chosen_cfgs_per_fold']}", flush=True)
    print(_fmt_row("4c. Hier 3-way + Specialist Re-Fusion", h3_spec["metrics"], b1_bacc, h3_spec["dup_stats"]), flush=True)
    print(f"    spec_alphas={h3_spec['spec_alphas_per_fold']}", flush=True)
    print(_fmt_row("4d. Hier 3-way + Dedicated 3-way SF Clf", h3_ded_strict["metrics"], b1_bacc, h3_ded_strict["dup_stats"]), flush=True)
    print(f"    Stage-1 3-way SF acc={h3_ded_strict['sf_acc_after_stage1']:.5f} bacc={h3_ded_strict['sf_bacc_after_stage1']:.5f}", flush=True)
    print(_fmt_row("4e. Joint 18-way Hung + Dedicated SF Rewt", ss_reweight_sf["sweep"][-1]["metrics"], b1_bacc, ss_reweight_sf["sweep"][-1]["dup_stats"]), flush=True)
    print(_fmt_row("4f. Hier 4-way Strict (4/5/2/7)", h4_strict["metrics"], b1_bacc, h4_strict["dup_stats"]), flush=True)
    print(_fmt_row("4g. Hier 6-way Strict (5/4/2/5/1/1)", h6_strict["metrics"], b1_bacc, h6_strict["dup_stats"]), flush=True)

    report["stages"]["4_hierarchical"] = {
        "dedicated_sf_classifier": sf_ded_info,
        "hier_3way_strict": {k: v for k, v in h3_strict.items() if k not in ("oof", "cal_temps", "cal_params")},
        "hier_3way_soft_slack": {k: v for k, v in h3_soft.items() if k not in ("oof", "cal_temps", "cal_params")},
        "hier_3way_spec_refuse": {k: v for k, v in h3_spec.items() if k not in ("oof", "cal_temps", "cal_params")},
        "hier_3way_ded_sf": {k: v for k, v in h3_ded_strict.items() if k not in ("oof", "cal_temps", "cal_params")},
        "joint_18way_ded_sf_reweight": {
            "metrics": ss_reweight_sf["sweep"][-1]["metrics"],
            "dup_stats": ss_reweight_sf["sweep"][-1]["dup_stats"],
        },
        "hier_4way_strict": {k: v for k, v in h4_strict.items() if k not in ("oof", "cal_temps", "cal_params")},
        "hier_6way_strict": {k: v for k, v in h6_strict.items() if k not in ("oof", "cal_temps", "cal_params")},
    }

    # =========================================================================
    # STAGE 5: WITHIN-CLUSTER RELATIVE FEATURES (STYLO + PPL) -> MATCHERS
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print("STAGE 5: WITHIN-CLUSTER RELATIVE FEATURES (STYLO + PPL) -> RESIDUAL CLASSIFIERS -> MATCHERS", flush=True)
    print("=" * 126, flush=True)

    t5 = time.time()
    rel_models = train_nested_relative_feature_models(p_base, X_raw, is_stylo, df, cl_078, n_jobs=args.n_jobs)
    print(f"--- Pre-Matching Residual Classifiers (deltas vs Pre-Cluster 0.58568) [{time.time() - t5:.1f}s] ---", flush=True)
    for k in ["rel_logit_stylo_only", "rel_logit_ppl_only", "rel_logit_all", "rel_lgbm_all", "rel_mlp_all", "rel_blend_all"]:
        dups_k = compute_fold_cluster_duplicate_stats(rel_models[k]["oof"].argmax(1), df, cl_078)
        print(_fmt_row(f"5a. {k}", rel_models[k]["metrics"], ref_bacc, dups_k), flush=True)
    print(f"    RelBlend weights: {rel_models['rel_blend_all']['mean_weights']}", flush=True)

    p_rel_best = rel_models["rel_blend_all"]["oof"]

    print("\n--- Post-Matching on Within-Cluster Relative-Feature Probs (deltas vs B_sinkhorn_1side 0.73904) ---", flush=True)
    p_rel_b1, info_rel_b1 = nested_cv_damped_sinkhorn(
        p_rel_best, df, one_sided=True, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold
    )
    rel_b1_cl = {
        f: clusters_by_dt[info_rel_b1["chosen_cfgs_per_fold"][fi]["distance_threshold"]][f]
        for fi, f in enumerate(sorted(sim_by_fold.keys()))
    }
    dups_rel_b1 = compute_fold_cluster_duplicate_stats(p_rel_b1.argmax(1), df, rel_b1_cl)
    print(_fmt_row("5b. RelFeat + B_sinkhorn_1side", info_rel_b1["metrics"], b1_bacc, dups_rel_b1), flush=True)

    ss_rel = run_soft_slack_sweep_and_nested(
        p_rel_best, df, clusters_by_dt, penalties=penalties, pre_sinkhorn_1side=False, dthresh_for_sweep=0.78
    )
    for row in ss_rel["sweep"]:
        print(_fmt_row(f"  RelFeat + SoftSlack (pen={row['dup_penalty']:>4s})", row["metrics"], b1_bacc, row["dup_stats"]), flush=True)
    print(_fmt_row("5c. RelFeat + Exact Hungarian (dt=0.78)", ss_rel["sweep"][-1]["metrics"], b1_bacc, ss_rel["sweep"][-1]["dup_stats"]), flush=True)
    print(_fmt_row("5d. RelFeat + Soft-Slack Nested CV", ss_rel["nested_metrics"], b1_bacc, ss_rel["nested_dups"]), flush=True)
    print(f"    chosen_cfgs={ss_rel['chosen_cfgs_per_fold']}", flush=True)

    p_rel_bds, info_rel_bds = run_bounded_dual_sinkhorn_nested(p_rel_best, df, clusters_by_dt)
    print(_fmt_row("5e. RelFeat + Bounded-Dual Sinkhorn (Nested)", info_rel_bds["metrics"], b1_bacc, info_rel_bds["dup_stats"]), flush=True)

    h3_rel_strict = run_hierarchical_experiment(p_rel_best, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, soft_slack_grid=False)
    h3_rel_soft = run_hierarchical_experiment(p_rel_best, df, cl_078, sf_groups=SUPERFAMILIES_3WAY, soft_slack_grid=True)
    print(_fmt_row("5f. RelFeat + Hier 3-way Strict", h3_rel_strict["metrics"], b1_bacc, h3_rel_strict["dup_stats"]), flush=True)
    print(_fmt_row("5g. RelFeat + Hier 3-way Soft-Slack (Nested)", h3_rel_soft["metrics"], b1_bacc, h3_rel_soft["dup_stats"]), flush=True)

    # Diagnostic Oracle Exact Hungarian on RelFeat (true prompt_id, NEVER saved)
    p_rel_cal_diag, _ = _calibrate_probs_nested(p_rel_best, df)
    or_rel_preds = np.empty(len(df), dtype=np.int64)
    or_rel_refs = np.empty_like(p_rel_cal_diag)
    for f in sorted(oracle_cl.keys()):
        idx = np.flatnonzero(df["fold"].to_numpy() == f)
        or_rel_preds[idx] = apply_soft_slack_matching(p_rel_cal_diag[idx], oracle_cl[f], dup_penalty=float("inf"))
        or_rel_refs[idx] = apply_bounded_dual_sinkhorn(p_rel_cal_diag[idx], oracle_cl[f], dup_penalty=float("inf"), tau=0.85)
    p_or_rel, _ = _nested_calibrate_matched_probs(or_rel_refs, or_rel_preds, df)
    m_or_rel = evaluate_oof(p_or_rel, df=df)
    print(_fmt_row("[ORACLE DIAG] RelFeat + True Prompts Hung", m_or_rel, b1_bacc), flush=True)

    report["stages"]["5_relative_features"] = {
        "pre_matching": {
            k: {
                "metrics": rel_models[k]["metrics"],
                **({"chosen_cfgs": rel_models[k]["chosen_cfgs"]} if "chosen_cfgs" in rel_models[k] else {}),
                **({"mean_weights": rel_models[k]["mean_weights"]} if "mean_weights" in rel_models[k] else {}),
            }
            for k in ["rel_logit_stylo_only", "rel_logit_ppl_only", "rel_logit_all", "rel_lgbm_all", "rel_mlp_all", "rel_blend_all"]
        },
        "rel_plus_B1": {"metrics": info_rel_b1["metrics"], "dup_stats": dups_rel_b1, "cfgs": info_rel_b1["chosen_cfgs_per_fold"]},
        "rel_soft_slack_sweep": [{k: v for k, v in r.items() if k != "metrics"} for r in ss_rel["sweep"]],
        "rel_exact_hungarian": {"metrics": ss_rel["sweep"][-1]["metrics"], "dup_stats": ss_rel["sweep"][-1]["dup_stats"]},
        "rel_soft_slack_nested": {
            "metrics": ss_rel["nested_metrics"],
            "dup_stats": ss_rel["nested_dups"],
            "cfgs": ss_rel["chosen_cfgs_per_fold"],
        },
        "rel_bounded_dual_sinkhorn": info_rel_bds,
        "rel_hier_3way_strict": {k: v for k, v in h3_rel_strict.items() if k not in ("oof", "cal_temps", "cal_params")},
        "rel_hier_3way_soft_slack": {k: v for k, v in h3_rel_soft.items() if k not in ("oof", "cal_temps", "cal_params")},
        "oracle_rel_exact_hungarian": m_or_rel,
    }

    # =========================================================================
    # STAGE 6: MANDATORY 3-REGIME IMBALANCED STRESS TEST
    # =========================================================================
    print("\n" + "=" * 126, flush=True)
    print(f"STAGE 6: MANDATORY 3-REGIME IMBALANCED STRESS TEST ({args.stress_seeds} SEEDS/REGIME, RE-CLUSTERING + RE-SCORING)", flush=True)
    print("=" * 126, flush=True)
    t6 = time.time()
    stress = run_three_regime_stress_tests(
        base_probs=p_base,
        X_raw=X_raw,
        is_stylo=is_stylo,
        df=df,
        b1_cfgs=info_b1["chosen_cfgs_per_fold"],
        beq_cfgs=info_beq["chosen_cfgs_per_fold"],
        ss_base_res=ss_raw,
        bds_base_info=info_bds_base,
        hier_soft_res=h3_soft,
        rel_models=rel_models,
        rel_b1_cfgs=info_rel_b1["chosen_cfgs_per_fold"],
        ss_rel_res=ss_rel,
        bds_rel_info=info_rel_bds,
        hier_rel_soft_res=h3_rel_soft,
        sim_mode="tfidf_snn2",
        default_dt=0.78,
        n_seeds=args.stress_seeds,
    )
    print(f"(Stress tests finished in {time.time() - t6:.1f}s)", flush=True)
    for rname, rval in stress.items():
        print(
            f"\n--- Regime: {rname} (ARI={rval['clustering_ari_mean']:.4f}, mean_sz={rval['cluster_size_mean']:.1f}) ---",
            flush=True,
        )
        for mname, mv in rval["methods"].items():
            print(
                f"  {mname:<30s} | bacc={mv['bacc_mean']:.5f} +/- {mv['bacc_std']:.5f} "
                f"| vsBase={mv['delta_vs_base']:+.5f} | vsB1={mv['delta_vs_B1']:+.5f} (winB1={mv['win_vs_B1']*100:5.1f}%) "
                f"| LL={mv['ll_mean']:.4f} | dup={mv['dup_row_rate_mean']*100:5.2f}%",
                flush=True,
            )
    report["stress_tests"] = stress

    # =========================================================================
    # SELECT WINNER (Clean CV + Robust across ALL 3 Stress Regimes!)
    # =========================================================================
    candidates: list[tuple[str, np.ndarray, dict[str, Any], str]] = [
        ("Exact_Hungarian", ss_raw["fixed_oofs"]["inf"], ss_raw["sweep"][-1]["metrics"], "Exact_Hungarian"),
        ("SoftSlack_Nested", ss_raw["nested_oof"], ss_raw["nested_metrics"], "SoftSlack_Nested"),
        ("SoftSlack_pen3.0", ss_raw["fixed_oofs"]["3.0"], [r for r in ss_raw["sweep"] if r["dup_penalty"] == "3.0"][0]["metrics"], "SoftSlack_pen3.0"),
        ("BoundedDual_Sinkhorn", p_bds_base, info_bds_base["metrics"], "BoundedDual_Sinkhorn"),
        ("Hier_3way_SoftSlack", h3_soft["oof"], h3_soft["metrics"], "Hier_3way_SoftSlack"),
        ("RelFeat_B_sinkhorn_1side", p_rel_b1, info_rel_b1["metrics"], "RelFeat_B_sinkhorn_1side"),
        ("RelFeat_Exact_Hungarian", ss_rel["fixed_oofs"]["inf"], ss_rel["sweep"][-1]["metrics"], "RelFeat_Exact_Hungarian"),
        ("RelFeat_SoftSlack_Nested", ss_rel["nested_oof"], ss_rel["nested_metrics"], "RelFeat_SoftSlack_Nested"),
        ("RelFeat_SoftSlack_pen2.0", ss_rel["fixed_oofs"]["2.0"], [r for r in ss_rel["sweep"] if r["dup_penalty"] == "2.0"][0]["metrics"], "RelFeat_SoftSlack_pen2.0"),
        ("RelFeat_SoftSlack_pen3.0", ss_rel["fixed_oofs"]["3.0"], [r for r in ss_rel["sweep"] if r["dup_penalty"] == "3.0"][0]["metrics"], "RelFeat_SoftSlack_pen3.0"),
        ("RelFeat_SoftSlack_pen4.0", ss_rel["fixed_oofs"]["4.0"], [r for r in ss_rel["sweep"] if r["dup_penalty"] == "4.0"][0]["metrics"], "RelFeat_SoftSlack_pen4.0"),
        ("RelFeat_BoundedDual_Sinkhorn", p_rel_bds, info_rel_bds["metrics"], "RelFeat_BoundedDual_Sinkhorn"),
        ("RelFeat_Hier_3way_SoftSlack", h3_rel_soft["oof"], h3_rel_soft["metrics"], "RelFeat_Hier_3way_SoftSlack"),
    ]

    # Composite robustness score: 0.40 * Clean_CV + 0.20 * R1_drop30 + 0.20 * R2_drop50 + 0.20 * R3_mixed_dup
    def _robust_score(cand: tuple[str, np.ndarray, dict[str, Any], str]) -> float:
        _, _, m, skey = cand
        r1 = stress["drop30_6cls"]["methods"][skey]["bacc_mean"]
        r2 = stress["drop50_9cls"]["methods"][skey]["bacc_mean"]
        r3 = stress["mixed_drop_dup"]["methods"][skey]["bacc_mean"]
        return 0.40 * m["balanced_accuracy"] + 0.20 * r1 + 0.20 * r2 + 0.20 * r3

    ranked = sorted(candidates, key=_robust_score, reverse=True)
    print("\n" + "=" * 126, flush=True)
    print("CANDIDATE LEADERBOARD (Composite = 0.40*CV + 0.20*R1_drop30 + 0.20*R2_drop50 + 0.20*R3_drop_dup)", flush=True)
    print("=" * 126, flush=True)
    b1_comp = (
        0.40 * b1_bacc
        + 0.20 * stress["drop30_6cls"]["methods"]["B_sinkhorn_1side"]["bacc_mean"]
        + 0.20 * stress["drop50_9cls"]["methods"]["B_sinkhorn_1side"]["bacc_mean"]
        + 0.20 * stress["mixed_drop_dup"]["methods"]["B_sinkhorn_1side"]["bacc_mean"]
    )
    print(
        f"  {'[BASELINE] B_sinkhorn_1side':<30s} | Comp={b1_comp:.5f} | CV={b1_bacc:.5f} "
        f"| R1={stress['drop30_6cls']['methods']['B_sinkhorn_1side']['bacc_mean']:.5f} "
        f"| R2={stress['drop50_9cls']['methods']['B_sinkhorn_1side']['bacc_mean']:.5f} "
        f"| R3={stress['mixed_drop_dup']['methods']['B_sinkhorn_1side']['bacc_mean']:.5f} "
        f"| LL={info_b1['metrics']['log_loss']:.4f}",
        flush=True,
    )
    leaderboard = []
    for cname, _, cm, skey in ranked:
        sc = _robust_score((cname, _, cm, skey))
        r1 = stress["drop30_6cls"]["methods"][skey]["bacc_mean"]
        r2 = stress["drop50_9cls"]["methods"][skey]["bacc_mean"]
        r3 = stress["mixed_drop_dup"]["methods"][skey]["bacc_mean"]
        print(
            f"  {cname:<30s} | Comp={sc:.5f} ({sc - b1_comp:+.5f}) | CV={cm['balanced_accuracy']:.5f} "
            f"| R1={r1:.5f} | R2={r2:.5f} | R3={r3:.5f} | LL={cm['log_loss']:.4f}",
            flush=True,
        )
        leaderboard.append(
            {
                "name": cname,
                "composite_score": round(sc, 5),
                "cv_bacc": cm["balanced_accuracy"],
                "cv_ll": cm["log_loss"],
                "r1_drop30_bacc": r1,
                "r2_drop50_bacc": r2,
                "r3_mixed_dup_bacc": r3,
            }
        )

    best_name, best_oof, best_metrics, best_skey = ranked[0]
    best_comp = _robust_score(ranked[0])
    report["leaderboard"] = leaderboard
    report["selected_winner"] = {
        "name": best_name,
        "composite_score": round(best_comp, 5),
        "baseline_b1_composite": round(b1_comp, 5),
        "metrics": best_metrics,
        "r1_drop30": stress["drop30_6cls"]["methods"][best_skey],
        "r2_drop50": stress["drop50_9cls"]["methods"][best_skey],
        "r3_mixed_dup": stress["mixed_drop_dup"]["methods"][best_skey],
    }

    if args.save and best_metrics["balanced_accuracy"] > 0.73904 and best_comp > b1_comp:
        saved_m = save_oof(
            "ens_hier_nodupe_cluster",
            best_oof,
            meta={
                "winner_method": best_name,
                "base_oof": "ens_plus_specialists",
                "composite_score": round(best_comp, 5),
                "baseline_b1_bacc": b1_bacc,
                "r1_drop30_bacc": stress["drop30_6cls"]["methods"][best_skey]["bacc_mean"],
                "r2_drop50_bacc": stress["drop50_9cls"]["methods"][best_skey]["bacc_mean"],
                "r3_mixed_dup_bacc": stress["mixed_drop_dup"]["methods"][best_skey]["bacc_mean"],
            },
            df=df,
        )
        print(
            f"\n>>> SAVED OOF `ens_hier_nodupe_cluster` ({best_name}): "
            f"bacc={saved_m['balanced_accuracy']:.5f} (delta={saved_m['balanced_accuracy'] - b1_bacc:+.5f}), "
            f"LL={saved_m['log_loss']:.4f}",
            flush=True,
        )
        report["saved_oof"] = "ens_hier_nodupe_cluster"
    else:
        print(
            f"\n>>> Not saving OOF (save={args.save}, best_bacc={best_metrics['balanced_accuracy']:.5f}, best_comp={best_comp:.5f}).",
            flush=True,
        )
        report["saved_oof"] = None

    report["elapsed_sec"] = round(time.time() - t0, 1)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"Saved report to {REPORT_PATH} in {report['elapsed_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
