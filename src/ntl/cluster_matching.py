"""Hierarchical, No-Duplicate, Soft-Slack Cluster Matching & Within-Cluster Relative Feature Models.

100% leak-free and backwards-compatible companion to ``ntl.postprocess``:
- Unsupervised prompt clustering (``tfidf_snn2``) fits strictly per held-out fold
  (or test batch); ground-truth ``prompt_id`` is NEVER used outside diagnostic helpers.
- All temperatures, duplicate penalties, feature scalers, feature selectors, and
  residual models are fitted strictly inside training folds (nested 5-fold CV).
- Provides test-time reusable solvers for:
  1. Exact No-Duplicate Hungarian matching (``dup_penalty=inf``).
  2. Soft-Slack Duplicate-Penalty Min-Cost matching via expanded-slot
     ``scipy.optimize.linear_sum_assignment``.
  3. Bounded-Dual Soft-Slack Sinkhorn (exact entropic relaxation of soft-slack matching).
  4. 2-Stage Hierarchical Super-Family Partition -> Within-Superfamily No-Duplicate /
     Soft-Slack Sub-Classification (with optional dedicated super-family classifier
     and sibling specialist fusion).
  5. Within-Cluster Relative Stylometric & Perplexity Feature Extractor + Nested
     Residual Classifiers (Multinomial Logit, Residual MLP, Residual LightGBM).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from .config import MODEL_TO_IDX, MODELS, NUM_CLASSES
from .eval import _normalize_probs, evaluate_oof
from .postprocess import (
    _fit_temperature,
    _precompute_fold_similarities,
    apply_damped_sinkhorn,
    cluster_passages_unsupervised,
)

# ---------------------------------------------------------------------------
# 1. Super-Family Partitions & Cluster Duplicate Diagnostics
# ---------------------------------------------------------------------------

SUPERFAMILIES_3WAY: dict[str, list[str]] = {
    "gemini": [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
    ],
    "claude_glm": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "glm-5.3",
        "glm-5.3-flash",
    ],
    "gpt_kimi_qwen": [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
        "kimi-k3",
        "qwen3.8-max",
    ],
}

SUPERFAMILIES_4WAY: dict[str, list[str]] = {
    "gemini": SUPERFAMILIES_3WAY["gemini"],
    "claude": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ],
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "gpt_kimi_qwen": SUPERFAMILIES_3WAY["gpt_kimi_qwen"],
}

SUPERFAMILIES_6WAY: dict[str, list[str]] = {
    "claude": SUPERFAMILIES_4WAY["claude"],
    "gemini": SUPERFAMILIES_3WAY["gemini"],
    "glm": SUPERFAMILIES_4WAY["glm"],
    "gpt": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "kimi": ["kimi-k3"],
    "qwen": ["qwen3.8-max"],
}


def superfamily_spec(
    groups_dict: dict[str, list[str]] = SUPERFAMILIES_3WAY,
) -> tuple[list[str], list[list[int]], np.ndarray]:
    """Return ``(sf_names, sf_class_indices, cls_to_sf_idx)``."""
    sf_names = list(groups_dict.keys())
    sf_indices = [[MODEL_TO_IDX[m] for m in groups_dict[name]] for name in sf_names]
    cls_to_sf = np.full(NUM_CLASSES, -1, dtype=np.int64)
    for gi, idxs in enumerate(sf_indices):
        for c in idxs:
            cls_to_sf[c] = gi
    assert (cls_to_sf >= 0).all(), "Superfamily partition must cover all 18 models"
    return sf_names, sf_indices, cls_to_sf


def aggregate_superfamily_probs(
    probs: np.ndarray,
    sf_indices: list[list[int]],
) -> np.ndarray:
    """Sum class probabilities inside each super-family."""
    p = _normalize_probs(probs)
    sf_p = np.column_stack([p[:, idxs].sum(axis=1) for idxs in sf_indices])
    sf_p = np.clip(sf_p, 1e-12, 1.0)
    return sf_p / sf_p.sum(axis=1, keepdims=True)


def compute_cluster_duplicate_stats(
    preds: np.ndarray,
    cluster_ids: np.ndarray,
) -> dict[str, float]:
    """Compute exact within-cluster duplicate statistics for predicted labels."""
    y_pred = np.asarray(preds, dtype=np.int64)
    cl = np.asarray(cluster_ids)
    n = len(y_pred)
    if n == 0:
        return {
            "dup_row_rate": 0.0,
            "dup_cluster_rate": 0.0,
            "mean_dups_per_cluster": 0.0,
            "mean_unique_ratio": 1.0,
            "total_dup_rows": 0,
            "n_clusters": 0,
        }
    total_dup = 0
    dup_clusters = 0
    unique_ratios: list[float] = []
    u_cids = np.unique(cl)
    for cid in u_cids:
        sub = y_pred[cl == cid]
        k = len(sub)
        n_uniq = int(len(np.unique(sub)))
        dups = k - n_uniq
        total_dup += dups
        if dups > 0:
            dup_clusters += 1
        unique_ratios.append(n_uniq / float(min(k, NUM_CLASSES)))
    n_cl = len(u_cids)
    return {
        "dup_row_rate": round(float(total_dup / max(n, 1)), 5),
        "dup_cluster_rate": round(float(dup_clusters / max(n_cl, 1)), 5),
        "mean_dups_per_cluster": round(float(total_dup / max(n_cl, 1)), 4),
        "mean_unique_ratio": round(float(np.mean(unique_ratios)), 5),
        "total_dup_rows": int(total_dup),
        "n_clusters": int(n_cl),
    }


def compute_fold_cluster_duplicate_stats(
    preds: np.ndarray,
    df: pd.DataFrame,
    clusters_by_fold: dict[int, np.ndarray],
) -> dict[str, float]:
    """Compute duplicate stats aggregated cleanly across all folds' clusters."""
    folds = df["fold"].to_numpy()
    global_cids = np.empty(len(df), dtype=np.int64)
    offset = 0
    for f in sorted(clusters_by_fold.keys()):
        idx = np.flatnonzero(folds == f)
        cl = np.asarray(clusters_by_fold[int(f)], dtype=np.int64)
        _, inv = np.unique(cl, return_inverse=True)
        global_cids[idx] = inv + offset
        offset += int(inv.max()) + 1 if len(inv) > 0 else 0
    return compute_cluster_duplicate_stats(preds, global_cids)


# ---------------------------------------------------------------------------
# 2. Exact No-Duplicate & Soft-Slack Duplicate-Penalty Min-Cost Matching
# ---------------------------------------------------------------------------

def solve_cluster_soft_slack_matching(
    log_probs_cluster: np.ndarray,
    dup_penalty: float = np.inf,
    tau: float = 1.0,
    max_slots: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Global minimum-cost assignment for one cluster with piecewise-linear duplicate penalty.

    Cost of assigning row ``i`` to the ``(s+1)``-th copy of class ``c`` in the cluster:
        ``cost(i, c, s) = -log_probs_cluster[i, c] / tau + s * dup_penalty``
    where ``s = 0`` is the 1st copy, ``s = 1`` is the 2nd (1st duplicate), etc.

    - ``dup_penalty = 0.0`` -> reduces to independent argmax.
    - ``dup_penalty = np.inf`` -> exact no-duplicate Hungarian matching (gracefully spills
      only if ``K > C``, e.g., when two prompts merge into one cluster).
    - Finite ``dup_penalty > 0`` -> allows a duplicate ONLY if log-likelihood evidence
      exceeds ``dup_penalty`` nats (scaled by ``tau``).

    Returns ``(assigned_classes, assigned_slot_indices)`` each of shape ``(K,)``.
    """
    L = np.asarray(log_probs_cluster, dtype=np.float64)
    K, C = L.shape
    if K == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if K == 1 or dup_penalty <= 0.0:
        preds = L.argmax(axis=1).astype(np.int64)
        return preds, np.zeros(K, dtype=np.int64)

    min_needed = int(np.ceil(K / float(C)))
    if np.isinf(dup_penalty):
        # Only need enough slots to cover K rows (1 slot if K <= C, 2 if C < K <= 2C, etc.)
        n_slots = min_needed
        eff_pen = 1e6
    else:
        default_slots = max(3, min_needed + 2)
        n_slots = min(K, default_slots if max_slots is None else max(max_slots, min_needed))
        eff_pen = float(dup_penalty)

    base_cost = -(L / max(tau, 1e-4))
    # Build (K, C * n_slots) cost matrix cleanly
    blocks = [base_cost + s * eff_pen for s in range(n_slots)]
    cost = np.concatenate(blocks, axis=1)
    row_ind, col_ind = linear_sum_assignment(cost)

    assigned = np.empty(K, dtype=np.int64)
    slots = np.empty(K, dtype=np.int64)
    assigned[row_ind] = col_ind % C
    slots[row_ind] = col_ind // C
    return assigned, slots


def apply_soft_slack_matching(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    dup_penalty: float = np.inf,
    tau: float = 1.0,
    min_cluster_size: int = 2,
) -> np.ndarray:
    """Apply exact or soft-slack duplicate-penalty matching to every cluster in a batch.

    Returns integer predicted class array of shape ``(N,)``.
    """
    p = _normalize_probs(probs)
    lp = np.log(p)
    cl = np.asarray(cluster_ids)
    preds = lp.argmax(axis=1).astype(np.int64)

    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        if len(idx) < min_cluster_size:
            continue
        sub_pred, _ = solve_cluster_soft_slack_matching(
            lp[idx], dup_penalty=dup_penalty, tau=tau
        )
        preds[idx] = sub_pred
    return preds


def apply_bounded_dual_sinkhorn(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    dup_penalty: float = 3.0,
    tau: float = 1.0,
    alpha: float = 1.0,
    n_iters: int = 40,
    min_cluster_size: int = 2,
    scale_cap_for_oversize: bool = True,
) -> np.ndarray:
    """Exact entropic relaxation of Soft-Slack Duplicate-Penalty Matching (Bounded-Dual Sinkhorn).

    Minimizes over row-stochastic Q:
        sum_{i,c} Q_{i,c} (-log P_{i,c}) + dup_penalty * sum_c max(0, sum_i Q_{i,c} - cap)
        + tau * sum_{i,c} Q_{i,c} log Q_{i,c}

    Dual column penalty satisfies ``0 <= v_c <= dup_penalty``:
    - ``v_c >= 0`` (one-sided): NEVER inflates probability mass onto absent classes!
    - ``v_c <= dup_penalty`` (soft-slack cap): allows a duplicate class whenever
      evidence exceeds ``dup_penalty`` nats!
    """
    p0 = _normalize_probs(probs)
    lp0 = np.log(p0)
    out = p0.copy()
    cl = np.asarray(cluster_ids)
    inv_tau = 1.0 / max(tau, 1e-4)
    v_max = 1e6 if np.isinf(dup_penalty) else float(max(dup_penalty, 0.0))

    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        K = len(idx)
        if K < min_cluster_size or v_max <= 0.0:
            continue
        cap = max(1.0, K / float(NUM_CLASSES)) if scale_cap_for_oversize else 1.0
        v = np.zeros(NUM_CLASSES, dtype=np.float64)
        base_logits = lp0[idx] * inv_tau

        for _ in range(n_iters):
            Q = softmax(base_logits - v[None, :] * inv_tau, axis=1)
            col_sum = Q.sum(axis=0) + 1e-12
            # Multiplicative Sinkhorn step in log-dual space: v_new = v + tau * log(col_sum / cap)
            v = np.clip(v + tau * np.log(col_sum / cap), 0.0, v_max)

        Q = softmax(base_logits - v[None, :] * inv_tau, axis=1)
        Q = np.clip(Q, 1e-12, 1.0)
        if alpha < 1.0:
            comb = (1.0 - alpha) * lp0[idx] + alpha * np.log(Q)
            out[idx] = softmax(comb, axis=1)
        else:
            out[idx] = Q

    return _normalize_probs(out)


def fit_matching_prob_calibration(
    ref_probs: np.ndarray,
    matched_preds: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float]:
    """Fit ``(temp, boost)`` on training folds so calibrated matching probs minimize log-loss."""
    lp = np.log(_normalize_probs(ref_probs))
    y = np.asarray(y_true, dtype=np.int64)
    m = np.asarray(matched_preds, dtype=np.int64)
    n = len(y)
    rows = np.arange(n)

    def obj(params: np.ndarray) -> float:
        inv_t = float(np.exp(-params[0]))
        boost = float(params[1])
        logits = lp * inv_t
        logits[rows, m] += boost
        lsm = log_softmax(logits, axis=1)
        return -float(lsm[rows, y].mean())

    res = minimize(
        obj,
        x0=np.array([0.0, 0.5]),
        method="Nelder-Mead",
        options={"maxiter": 200},
    )
    temp = float(np.clip(np.exp(res.x[0]), 0.15, 5.0))
    boost = float(np.clip(res.x[1], 0.0, 6.0))
    return temp, boost


def apply_matching_prob_calibration(
    ref_probs: np.ndarray,
    matched_preds: np.ndarray,
    temp: float,
    boost: float,
    enforce_argmax: bool = True,
) -> np.ndarray:
    """Convert discrete matched predictions + smooth reference probs into calibrated probs.

    When ``enforce_argmax=True``, guarantees ``out.argmax(1) == matched_preds`` on every row
    while preserving smooth, well-calibrated probabilities for log-loss.
    """
    lp = np.log(_normalize_probs(ref_probs))
    m = np.asarray(matched_preds, dtype=np.int64)
    n, C = lp.shape
    rows = np.arange(n)
    logits = lp / max(temp, 1e-4)
    logits[rows, m] += boost

    if enforce_argmax:
        # Minimally nudge any row whose argmax still disagrees with matched_preds
        cur_max = logits.max(axis=1)
        cur_chosen = logits[rows, m]
        need = cur_chosen <= cur_max
        # Check strictly where argmax != m
        disagree = logits.argmax(axis=1) != m
        if np.any(disagree):
            d_rows = np.flatnonzero(disagree)
            logits[d_rows, m[d_rows]] = cur_max[d_rows] + 1e-3

    return _normalize_probs(softmax(logits, axis=1))


# ---------------------------------------------------------------------------
# 3. 2-Stage Hierarchical Super-Family Partition -> Within-SF Matching
# ---------------------------------------------------------------------------

def solve_cluster_superfamily_partition(
    sf_log_probs_cluster: np.ndarray,
    sf_caps: Sequence[int],
    sf_penalty: float = np.inf,
    tau: float = 1.0,
) -> np.ndarray:
    """Stage 1: Partition K passages in a cluster into super-families with soft/hard caps.

    Each super-family ``g`` has nominal capacity ``sf_caps[g]`` (e.g., 4, 7, 7) at slot level 0
    (cost ``-L_sf[i, g] / tau``), plus overflow blocks of size ``sf_caps[g]`` at level ``s >= 1``
    with cost ``-L_sf[i, g] / tau + s * sf_penalty``.
    """
    L_sf = np.asarray(sf_log_probs_cluster, dtype=np.float64)
    K, G = L_sf.shape
    if K == 0:
        return np.zeros(0, dtype=np.int64)
    if K == 1 or sf_penalty <= 0.0:
        return L_sf.argmax(axis=1).astype(np.int64)

    total_cap = int(sum(sf_caps))
    min_blocks = int(np.ceil(K / float(max(total_cap, 1))))
    if np.isinf(sf_penalty):
        n_blocks = min_blocks
        eff_pen = 1e6
    else:
        n_blocks = max(3, min_blocks + 1)
        eff_pen = float(sf_penalty)

    base = -(L_sf / max(tau, 1e-4))
    col_blocks: list[np.ndarray] = []
    col_to_sf: list[int] = []
    for s in range(n_blocks):
        for g, cap_g in enumerate(sf_caps):
            # Cap block width at K for speed when K is small
            width = min(int(cap_g), K)
            col_blocks.append(np.repeat(base[:, g : g + 1] + s * eff_pen, width, axis=1))
            col_to_sf.extend([g] * width)

    cost = np.concatenate(col_blocks, axis=1)
    col_to_sf_arr = np.array(col_to_sf, dtype=np.int64)
    row_ind, col_ind = linear_sum_assignment(cost)
    assigned_sf = np.empty(K, dtype=np.int64)
    assigned_sf[row_ind] = col_to_sf_arr[col_ind]
    return assigned_sf


def fuse_specialist_into_probs(
    probs: np.ndarray,
    specialists: dict[str, dict[str, Any]],
    alphas: dict[str, float],
) -> np.ndarray:
    """Re-fuse sibling specialists into an 18-class probability matrix preserving subset mass."""
    p = _normalize_probs(probs).copy()
    for sname, alpha in alphas.items():
        if alpha <= 0.0 or sname not in specialists:
            continue
        gids = specialists[sname]["global_ids"]
        sp = specialists[sname]["oof"]
        sub_mass = p[:, gids].sum(axis=1, keepdims=True)
        sub_base = np.clip(p[:, gids] / np.maximum(sub_mass, 1e-12), 1e-12, 1.0)
        comb = softmax((1.0 - alpha) * np.log(sub_base) + alpha * np.log(sp), axis=1)
        p[:, gids] = sub_mass * comb
    return _normalize_probs(p)


def apply_hierarchical_cluster_matching(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    sf_groups: dict[str, list[str]] = SUPERFAMILIES_3WAY,
    sf_probs: np.ndarray | None = None,
    sf_penalty: float = np.inf,
    within_dup_penalty: float = np.inf,
    tau_sf: float = 1.0,
    tau_within: float = 1.0,
    min_cluster_size: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """2-Stage Hierarchical Matching:
    1. Assign each passage in a cluster to a super-family respecting soft/hard capacities.
    2. Within each assigned super-family bucket, solve exact or soft-slack matching over
       only that super-family's models.

    Returns ``(pred_classes_18, pred_superfamilies)``.
    """
    p = _normalize_probs(probs)
    _, sf_indices, cls_to_sf = superfamily_spec(sf_groups)
    sf_caps = [len(idxs) for idxs in sf_indices]
    p_sf = aggregate_superfamily_probs(p, sf_indices) if sf_probs is None else np.clip(sf_probs, 1e-12, 1.0)
    p_sf = p_sf / p_sf.sum(axis=1, keepdims=True)
    lp_sf = np.log(p_sf)

    cl = np.asarray(cluster_ids)
    pred_sf = lp_sf.argmax(axis=1).astype(np.int64)
    pred_cls = p.argmax(axis=1).astype(np.int64)

    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        if len(idx) < min_cluster_size:
            # Even for singleton, make class prediction consistent with assigned sf
            for i in idx:
                g = int(pred_sf[i])
                gids = sf_indices[g]
                pred_cls[i] = gids[int(np.argmax(p[i, gids]))]
            continue

        # Stage 1: Super-family partition
        sf_assign = solve_cluster_superfamily_partition(
            lp_sf[idx], sf_caps=sf_caps, sf_penalty=sf_penalty, tau=tau_sf
        )
        pred_sf[idx] = sf_assign

        # Stage 2: Within-superfamily no-duplicate / soft-slack matching
        for g, gids in enumerate(sf_indices):
            local_pos = np.flatnonzero(sf_assign == g)
            if len(local_pos) == 0:
                continue
            rows_g = idx[local_pos]
            sub_p = p[rows_g][:, gids]
            sub_p = np.clip(sub_p, 1e-12, 1.0)
            sub_p = sub_p / sub_p.sum(axis=1, keepdims=True)
            if len(gids) == 1:
                pred_cls[rows_g] = gids[0]
            else:
                local_cls, _ = solve_cluster_soft_slack_matching(
                    np.log(sub_p), dup_penalty=within_dup_penalty, tau=tau_within
                )
                gids_arr = np.array(gids, dtype=np.int64)
                pred_cls[rows_g] = gids_arr[local_cls]

    return pred_cls, pred_sf


def reweight_probs_by_superfamily(
    probs: np.ndarray,
    sf_probs_new: np.ndarray,
    sf_groups: dict[str, list[str]] = SUPERFAMILIES_3WAY,
    alpha: float = 1.0,
) -> np.ndarray:
    """Replace or blend super-family mass in 18-class probs while preserving within-SF ratios."""
    p = _normalize_probs(probs)
    _, sf_indices, _ = superfamily_spec(sf_groups)
    p_sf_old = aggregate_superfamily_probs(p, sf_indices)
    p_sf_new = np.clip(sf_probs_new, 1e-12, 1.0)
    p_sf_new = p_sf_new / p_sf_new.sum(axis=1, keepdims=True)

    p_sf_comb = softmax((1.0 - alpha) * np.log(p_sf_old) + alpha * np.log(p_sf_new), axis=1)
    out = p.copy()
    for gi, gids in enumerate(sf_indices):
        ratio = p_sf_comb[:, gi : gi + 1] / np.maximum(p_sf_old[:, gi : gi + 1], 1e-12)
        out[:, gids] = p[:, gids] * ratio
    return _normalize_probs(out)


# ---------------------------------------------------------------------------
# 4. Within-Cluster Relative Stylometric & Perplexity Feature Extractor
# ---------------------------------------------------------------------------

def load_raw_stylo_ppl_features(
    stylo_path: str = "/data/namethatllm/processed/stylo_train.parquet",
    ppl_path: str = "/data/namethatllm/processed/ppl_train.parquet",
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Load aligned (N, D) float64 raw stylo + ppl matrix, feature names, and source mask."""
    stylo = pd.read_parquet(stylo_path)
    ppl = pd.read_parquet(ppl_path)
    s_cols = [c for c in stylo.columns if c != "id"]
    p_drop = {"id", "prompt_id", "model", "label", "fold", "words", "text_hash"}
    p_cols = [c for c in ppl.columns if c not in p_drop]

    X_s = stylo[s_cols].to_numpy(dtype=np.float64)
    X_p = ppl[p_cols].to_numpy(dtype=np.float64)
    X = np.concatenate([X_s, X_p], axis=1)
    names = [f"stylo::{c}" for c in s_cols] + [f"ppl::{c}" for c in p_cols]
    is_stylo = np.array([True] * len(s_cols) + [False] * len(p_cols), dtype=bool)
    return X, names, is_stylo


@dataclass
class WithinClusterRelativeTransformer:
    """Leak-free within-cluster relative feature builder (z-score + centered diff + rank).

    Fits ONLY global median/std (and optional ANOVA F-score top-K selection) on training
    folds. At transform time, computes cluster-relative statistics strictly within the
    unsupervised ``cluster_ids`` of the target batch.
    """

    top_k: int | None = None
    include_diff: bool = True
    include_rank: bool = True
    include_raw: bool = False
    sd_floor_frac: float = 0.25
    shrink_k: float = 5.0

    med_: np.ndarray | None = None
    std_: np.ndarray | None = None
    selected_idx_: np.ndarray | None = None

    def _clean(self, X_raw: np.ndarray, med: np.ndarray) -> np.ndarray:
        X = np.asarray(X_raw, dtype=np.float64).copy()
        bad = ~np.isfinite(X)
        if np.any(bad):
            r, c = np.where(bad)
            X[r, c] = med[c]
        return X

    def _compute_cluster_blocks(
        self,
        X_clean: np.ndarray,
        cluster_ids: np.ndarray,
        std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n, d = X_clean.shape
        X_z = np.zeros((n, d), dtype=np.float64)
        X_diff = np.zeros((n, d), dtype=np.float64)
        X_rank = np.zeros((n, d), dtype=np.float64)
        cl = np.asarray(cluster_ids)
        sd_floor_sq = (self.sd_floor_frac * std) ** 2

        for cid in np.unique(cl):
            idx = np.flatnonzero(cl == cid)
            K = len(idx)
            if K <= 1:
                continue
            shrink = min(1.0, (K - 1.0) / self.shrink_k)
            sub = X_clean[idx]  # (K, d)
            mu_cl = sub.mean(axis=0)
            sd_cl = sub.std(axis=0)
            diff = sub - mu_cl[None, :]
            X_z[idx] = np.clip(shrink * diff / np.sqrt(sd_cl[None, :] ** 2 + sd_floor_sq[None, :]), -4.5, 4.5)
            X_diff[idx] = np.clip(shrink * diff / std[None, :], -4.5, 4.5)
            if self.include_rank:
                order = np.argsort(sub, axis=0, kind="mergesort")
                ranks = np.empty_like(sub)
                ranks[order, np.arange(d)[None, :]] = np.linspace(-0.5, 0.5, K)[:, None]
                X_rank[idx] = shrink * ranks
        return X_z, X_diff, X_rank

    def _anova_f_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fast vectorized multiclass ANOVA F-statistic for leak-free feature ranking."""
        n, d = X.shape
        mu_all = X.mean(axis=0)
        ss_between = np.zeros(d, dtype=np.float64)
        ss_within = np.zeros(d, dtype=np.float64)
        classes = np.unique(y)
        for c in classes:
            sub = X[y == c]
            nc = len(sub)
            if nc == 0:
                continue
            mc = sub.mean(axis=0)
            ss_between += nc * (mc - mu_all) ** 2
            ss_within += ((sub - mc[None, :]) ** 2).sum(axis=0)
        return ss_between / np.maximum(ss_within, 1e-12)

    def fit(
        self,
        X_raw: np.ndarray,
        cluster_ids: np.ndarray,
        y: np.ndarray,
    ) -> "WithinClusterRelativeTransformer":
        X_arr = np.asarray(X_raw, dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(X_arr), X_arr, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_clean = self._clean(X_arr, med)
        std = np.maximum(X_clean.std(axis=0), 1e-6)
        self.med_ = med
        self.std_ = std

        if self.top_k is not None and self.top_k < X_clean.shape[1]:
            X_z, _, _ = self._compute_cluster_blocks(X_clean, cluster_ids, std)
            f_scores = self._anova_f_scores(X_z, np.asarray(y, dtype=np.int64))
            self.selected_idx_ = np.argsort(-f_scores)[: self.top_k].astype(np.int64)
        else:
            self.selected_idx_ = np.arange(X_clean.shape[1], dtype=np.int64)
        return self

    def transform(self, X_raw: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
        assert self.med_ is not None and self.std_ is not None and self.selected_idx_ is not None
        sel = self.selected_idx_
        X_clean = self._clean(X_raw, self.med_)[:, sel]
        std_sel = self.std_[sel]
        med_sel = self.med_[sel]

        X_z, X_diff, X_rank = self._compute_cluster_blocks(X_clean, cluster_ids, std_sel)
        blocks = [X_z]
        if self.include_diff:
            blocks.append(X_diff)
        if self.include_rank:
            blocks.append(X_rank)
        if self.include_raw:
            blocks.append(np.clip((X_clean - med_sel[None, :]) / std_sel[None, :], -5.0, 5.0))
        return np.concatenate(blocks, axis=1)

    def fit_transform_by_folds(
        self,
        X_raw_list: list[np.ndarray],
        cl_list: list[np.ndarray],
        y_list: list[np.ndarray],
    ) -> np.ndarray:
        """Fit on concatenated training folds while computing cluster stats strictly per fold."""
        X_all = np.vstack(X_raw_list)
        y_all = np.concatenate(y_list)
        # Assign globally unique cluster IDs across training folds so folds never mix
        cl_global = []
        off = 0
        for cl in cl_list:
            _, inv = np.unique(cl, return_inverse=True)
            cl_global.append(inv + off)
            off += int(inv.max()) + 1 if len(inv) > 0 else 0
        cl_cat = np.concatenate(cl_global)
        self.fit(X_all, cl_cat, y_all)
        return np.vstack([self.transform(Xf, clf) for Xf, clf in zip(X_raw_list, cl_list)])


# ---------------------------------------------------------------------------
# 5. Residual Classifiers (Offset by Calibrated Base Ensemble Log-Probs)
# ---------------------------------------------------------------------------

@dataclass
class ResidualMultinomialLogit:
    """Multinomial logistic regression with calibrated base log-prob offset:

        logits(i, c) = alpha * base_logp(i, c) + X_i @ W[:, c] + b[c]

    Exact convex global optimum via L-BFGS-B. Works for any K classes (18 or 3 SF).
    """

    l2: float = 50.0
    fit_alpha: bool = True
    n_classes_: int = NUM_CLASSES
    alpha_: float = 1.0
    W_: np.ndarray | None = None
    b_: np.ndarray | None = None
    x_mean_: np.ndarray | None = None
    x_scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray, base_logp: np.ndarray, y: np.ndarray) -> "ResidualMultinomialLogit":
        X = np.asarray(X, dtype=np.float64)
        L = np.asarray(base_logp, dtype=np.float64)
        L = L - L.mean(axis=1, keepdims=True)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        C = L.shape[1]
        self.n_classes_ = C

        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = np.maximum(X.std(axis=0), 1e-6)
        Xs = np.clip((X - self.x_mean_) / self.x_scale_, -6.0, 6.0)
        rows = np.arange(n)

        n_w = d * C
        n_params = n_w + C + (1 if self.fit_alpha else 0)
        theta0 = np.zeros(n_params, dtype=np.float64)
        if self.fit_alpha:
            theta0[-1] = 1.0

        def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[:n_w].reshape(d, C)
            b = theta[n_w : n_w + C]
            alpha = float(theta[-1]) if self.fit_alpha else 1.0

            logits = alpha * L + Xs @ W + b[None, :]
            lsm = log_softmax(logits, axis=1)
            probs = np.exp(lsm)
            nll = -float(lsm[rows, y].mean())
            reg = 0.5 * self.l2 * (float(np.sum(W * W)) + 0.1 * float(np.sum(b * b))) / n
            if self.fit_alpha:
                reg += 0.5 * 1.0 * ((alpha - 1.0) ** 2) / n

            diff = probs
            diff[rows, y] -= 1.0
            diff /= n

            gW = Xs.T @ diff + (self.l2 / n) * W
            gb = diff.sum(axis=0) + (0.1 * self.l2 / n) * b
            if self.fit_alpha:
                galpha = float(np.sum(diff * L)) + (1.0 / n) * (alpha - 1.0)
                grad = np.concatenate([gW.ravel(), gb, np.array([galpha])])
            else:
                grad = np.concatenate([gW.ravel(), gb])
            return nll + reg, grad

        res = minimize(
            loss_and_grad,
            x0=theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 250, "ftol": 1e-7},
        )
        self.W_ = res.x[:n_w].reshape(d, C)
        self.b_ = res.x[n_w : n_w + C]
        self.alpha_ = float(res.x[-1]) if self.fit_alpha else 1.0
        return self

    def predict_proba(self, X: np.ndarray, base_logp: np.ndarray) -> np.ndarray:
        assert self.W_ is not None and self.b_ is not None
        X = np.asarray(X, dtype=np.float64)
        L = np.asarray(base_logp, dtype=np.float64)
        L = L - L.mean(axis=1, keepdims=True)
        Xs = np.clip((X - self.x_mean_) / self.x_scale_, -6.0, 6.0)
        logits = self.alpha_ * L + Xs @ self.W_ + self.b_[None, :]
        p = softmax(logits, axis=1)
        p = np.clip(p, 1e-12, 1.0)
        return p / p.sum(axis=1, keepdims=True)


@dataclass
class ResidualRelativeMLP:
    """1-hidden-layer residual MLP offset by calibrated base ensemble log-probs."""

    hidden: int = 32
    l2: float = 40.0
    seeds: tuple[int, ...] = (42, 43, 44)
    models_: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = field(default_factory=list)
    x_mean_: np.ndarray | None = None
    x_scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray, base_logp: np.ndarray, y: np.ndarray) -> "ResidualRelativeMLP":
        X = np.asarray(X, dtype=np.float64)
        L = np.asarray(base_logp, dtype=np.float64)
        L = L - L.mean(axis=1, keepdims=True)
        y = np.asarray(y, dtype=np.int64)
        n, d = X.shape
        C = L.shape[1]
        H = self.hidden
        self.x_mean_ = X.mean(axis=0)
        self.x_scale_ = np.maximum(X.std(axis=0), 1e-6)
        Xs = np.clip((X - self.x_mean_) / self.x_scale_, -6.0, 6.0)
        rows = np.arange(n)

        n1 = d * H
        n2 = n1 + H
        n3 = n2 + H * C
        n4 = n3 + C
        self.models_ = []

        for seed in self.seeds:
            rng = np.random.default_rng(seed)
            W1_0 = rng.normal(0.0, 0.15 / np.sqrt(max(d, 1)), size=(d, H))
            b1_0 = np.zeros(H)
            W2_0 = np.zeros((H, C))
            b2_0 = np.zeros(C)
            theta0 = np.concatenate([W1_0.ravel(), b1_0, W2_0.ravel(), b2_0, np.array([1.0])])

            def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                W1 = theta[:n1].reshape(d, H)
                b1 = theta[n1:n2]
                W2 = theta[n2:n3].reshape(H, C)
                b2 = theta[n3:n4]
                alpha = float(theta[n4])

                Z = Xs @ W1 + b1[None, :]
                A = np.tanh(Z)
                logits = alpha * L + A @ W2 + b2[None, :]
                lsm = log_softmax(logits, axis=1)
                probs = np.exp(lsm)
                nll = -float(lsm[rows, y].mean())
                reg = (
                    0.5 * self.l2 * (float(np.sum(W1 * W1)) + float(np.sum(W2 * W2)) + 0.1 * (float(np.sum(b1 * b1)) + float(np.sum(b2 * b2))))
                    + 0.5 * ((alpha - 1.0) ** 2)
                ) / n

                diff = probs
                diff[rows, y] -= 1.0
                diff /= n

                gW2 = A.T @ diff + (self.l2 / n) * W2
                gb2 = diff.sum(axis=0) + (0.1 * self.l2 / n) * b2
                dA = diff @ W2.T
                dZ = dA * (1.0 - A * A)
                gW1 = Xs.T @ dZ + (self.l2 / n) * W1
                gb1 = dZ.sum(axis=0) + (0.1 * self.l2 / n) * b1
                galpha = float(np.sum(diff * L)) + (alpha - 1.0) / n

                grad = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2, np.array([galpha])])
                return nll + reg, grad

            res = minimize(
                loss_and_grad,
                x0=theta0,
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 100, "ftol": 1e-5},
            )
            W1 = res.x[:n1].reshape(d, H)
            b1 = res.x[n1:n2]
            W2 = res.x[n2:n3].reshape(H, C)
            b2 = res.x[n3:n4]
            alpha = float(res.x[n4])
            self.models_.append((W1, b1, W2, b2, alpha))
        return self

    def predict_proba(self, X: np.ndarray, base_logp: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        L = np.asarray(base_logp, dtype=np.float64)
        L = L - L.mean(axis=1, keepdims=True)
        Xs = np.clip((X - self.x_mean_) / self.x_scale_, -6.0, 6.0)
        logits = np.zeros_like(L)
        for W1, b1, W2, b2, alpha in self.models_:
            A = np.tanh(Xs @ W1 + b1[None, :])
            logits += alpha * L + A @ W2 + b2[None, :]
        logits /= len(self.models_)
        p = softmax(logits, axis=1)
        p = np.clip(p, 1e-12, 1.0)
        return p / p.sum(axis=1, keepdims=True)


@dataclass
class ResidualLGBMEnsemble:
    """Inner-CV bagged residual LightGBM initialized from calibrated base ensemble log-probs."""

    num_leaves: int = 7
    max_depth: int = 3
    min_child_samples: int = 35
    learning_rate: float = 0.03
    reg_lambda: float = 25.0
    reg_alpha: float = 1.0
    colsample_bytree: float = 0.45
    subsample: float = 0.8
    max_rounds: int = 400
    n_jobs: int = 16
    boosters_: list[lgb.Booster] = field(default_factory=list)
    temp_: float = 1.0

    def fit_inner_cv(
        self,
        X_by_fold: dict[int, np.ndarray],
        base_probs_by_fold: dict[int, np.ndarray],
        y_by_fold: dict[int, np.ndarray],
        trn_folds: list[int],
    ) -> "ResidualLGBMEnsemble":
        # Fit base temperature on all training folds
        p_all = np.vstack([base_probs_by_fold[f] for f in trn_folds])
        y_all = np.concatenate([y_by_fold[f] for f in trn_folds])
        self.temp_ = _fit_temperature(p_all, y_all)
        n_classes = p_all.shape[1]

        self.boosters_ = []
        for vf in trn_folds:
            it_folds = [ff for ff in trn_folds if ff != vf]
            X_tr = np.vstack([X_by_fold[ff] for ff in it_folds])
            y_tr = np.concatenate([y_by_fold[ff] for ff in it_folds])
            L_tr = np.log(_normalize_probs(np.vstack([base_probs_by_fold[ff] for ff in it_folds]))) / self.temp_
            L_tr = L_tr - L_tr.mean(axis=1, keepdims=True)

            X_va = X_by_fold[vf]
            y_va = y_by_fold[vf]
            L_va = np.log(_normalize_probs(base_probs_by_fold[vf])) / self.temp_
            L_va = L_va - L_va.mean(axis=1, keepdims=True)

            # LightGBM multiclass init_score expects column-major / Fortran order flattened (C * N)
            dtr = lgb.Dataset(X_tr, label=y_tr, init_score=L_tr.ravel(order="F"))
            dva = lgb.Dataset(X_va, label=y_va, init_score=L_va.ravel(order="F"), reference=dtr)

            params = {
                "objective": "multiclass",
                "num_class": n_classes,
                "metric": "multi_logloss",
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "max_depth": self.max_depth,
                "min_child_samples": self.min_child_samples,
                "feature_fraction": self.colsample_bytree,
                "bagging_fraction": self.subsample,
                "bagging_freq": 1,
                "lambda_l2": self.reg_lambda,
                "lambda_l1": self.reg_alpha,
                "verbosity": -1,
                "num_threads": self.n_jobs,
                "seed": 42 + int(vf),
            }
            bst = lgb.train(
                params,
                dtr,
                num_boost_round=self.max_rounds,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            self.boosters_.append(bst)
        return self

    def predict_proba(self, X: np.ndarray, base_probs: np.ndarray) -> np.ndarray:
        L = np.log(_normalize_probs(base_probs)) / self.temp_
        L = L - L.mean(axis=1, keepdims=True)
        delta = np.zeros_like(L)
        for bst in self.boosters_:
            delta += bst.predict(X, raw_score=True)
        delta /= max(len(self.boosters_), 1)
        p = softmax(L + delta, axis=1)
        p = np.clip(p, 1e-12, 1.0)
        return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 6. Reusable Test-Time Wrapper
# ---------------------------------------------------------------------------

@dataclass
class SoftSlackClusterMatcher:
    """Clean test-time wrapper for Soft-Slack / Exact No-Duplicate Cluster Matching."""

    dup_penalty: float = 3.0
    distance_threshold: float = 0.78
    sim_mode: str = "tfidf_snn2"
    pre_sinkhorn_1side: bool = False
    pre_sinkhorn_tau: float = 0.75
    prob_temp: float = 1.0
    prob_boost: float = 0.5
    cal_temp_: float = 1.0

    def fit(self, oof_probs: np.ndarray, df: pd.DataFrame) -> "SoftSlackClusterMatcher":
        y = df["label"].to_numpy(dtype=np.int64)
        self.cal_temp_ = _fit_temperature(oof_probs, y)
        return self

    def transform_with_clusters(
        self,
        probs: np.ndarray,
        cluster_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        p = _normalize_probs(probs)
        p_cal = softmax(np.log(p) / self.cal_temp_, axis=1)
        if self.pre_sinkhorn_1side:
            p_in = apply_damped_sinkhorn(
                p_cal, cluster_ids, alpha=1.0, tau=self.pre_sinkhorn_tau, slack=1.0, one_sided=True
            )
        else:
            p_in = p_cal
        preds = apply_soft_slack_matching(p_in, cluster_ids, dup_penalty=self.dup_penalty, tau=1.0)
        ref = apply_bounded_dual_sinkhorn(
            p_in, cluster_ids, dup_penalty=self.dup_penalty, tau=0.85, alpha=1.0
        )
        p_out = apply_matching_prob_calibration(
            ref, preds, temp=self.prob_temp, boost=self.prob_boost, enforce_argmax=True
        )
        return p_out, preds

    def transform(self, texts: Sequence[str], probs: np.ndarray) -> np.ndarray:
        cl, _ = cluster_passages_unsupervised(
            texts, distance_threshold=self.distance_threshold, sim_mode=self.sim_mode
        )
        p_out, _ = self.transform_with_clusters(probs, cl)
        return p_out
