"""Reusable unsupervised prompt-clustering & balanced-accuracy post-processing module.

All methods are designed to be 100% leak-free:
- Unsupervised prompt clustering fits strictly on the passages of the target batch
  (each held-out validation fold independently in CV, or test.csv at inference).
- Ground-truth ``prompt_id`` is NEVER used by any model or hyperparameter selector;
  it is only accepted by diagnostic/oracle evaluation helpers.
- All hyperparameters are tuned strictly inside training folds (nested CV).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.special import log_softmax, softmax
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, log_loss, v_measure_score
from sklearn.preprocessing import StandardScaler, normalize

from .config import NUM_CLASSES
from .eval import _normalize_probs, evaluate_oof


# ---------------------------------------------------------------------------
# 1. Content-Only Representation & Unsupervised Prompt Clustering
# ---------------------------------------------------------------------------

def clean_content_texts(texts: Sequence[str]) -> list[str]:
    """Strip punctuation, digits, and case so passages cluster by topic, not model style."""
    out: list[str] = []
    for t in texts:
        s = str(t).lower()
        s = re.sub(r"[^a-z\s]+", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        out.append(s)
    return out


def build_content_similarity(
    texts: Sequence[str],
    mode: str = "tfidf_snn2",
    topk: int = 17,
    min_sim: float = 0.04,
    snn_alpha: float = 0.55,
    svd_components: int = 60,
    max_df: float = 0.25,
) -> np.ndarray:
    """Compute symmetric (N, N) content-only cosine similarity strictly within ``texts``.

    Modes:
    - ``tfidf``: content-only lowercased word 1-2 TF-IDF cosine similarity.
    - ``tfidf_svd``: blend of TF-IDF cosine and TruncatedSVD (LSA) cosine.
    - ``tfidf_snn2``: blend of TF-IDF cosine and thresholded top-k 2-hop SNN cosine.
    - ``word_prefix_snn2``: word + 5-char stem-prefix TF-IDF + 2-hop SNN cosine.
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n <= 3:
        return np.eye(n, dtype=np.float64)

    cleaned = clean_content_texts(texts)
    eff_max_df = max_df if n >= 20 else 1.0
    eff_min_df = 2 if n >= 10 else 1

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=eff_min_df,
        max_df=eff_max_df,
        token_pattern=r"(?u)\b[a-z]{3,}\b",
    )
    try:
        X = vec.fit_transform(cleaned)
    except ValueError:
        return np.eye(n, dtype=np.float64)

    if X.shape[1] == 0:
        return np.eye(n, dtype=np.float64)

    S1 = (X @ X.T).toarray().astype(np.float64)
    S1 = np.clip(S1, 0.0, 1.0)
    np.fill_diagonal(S1, 1.0)

    if mode == "tfidf":
        return S1

    if mode == "tfidf_svd":
        k = min(svd_components, n - 2, X.shape[1] - 1)
        if k < 2:
            return S1
        Z = TruncatedSVD(n_components=k, random_state=42).fit_transform(X)
        Z = normalize(Z)
        S2 = np.clip(Z @ Z.T, 0.0, 1.0)
        S = (1.0 - snn_alpha) * S1 + snn_alpha * S2
        np.fill_diagonal(S, 1.0)
        return np.clip(0.5 * (S + S.T), 0.0, 1.0)

    if mode == "word_prefix_snn2":
        stemmed = [" ".join(w[:5] for w in t.split() if len(w) >= 4) for t in cleaned]
        vec_s = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            min_df=eff_min_df,
            max_df=eff_max_df,
        )
        try:
            Xs = vec_s.fit_transform(stemmed)
            if Xs.shape[1] > 0:
                Ss = np.clip((Xs @ Xs.T).toarray().astype(np.float64), 0.0, 1.0)
                S1 = 0.55 * S1 + 0.45 * Ss
                np.fill_diagonal(S1, 1.0)
        except ValueError:
            pass

    # 2-hop shared-nearest-neighbor cosine diffusion (mode == tfidf_snn2 or word_prefix_snn2)
    S_sp = S1.copy()
    np.fill_diagonal(S_sp, 0.0)
    S_sp[S_sp < min_sim] = 0.0
    k_eff = min(topk, n - 1)
    if k_eff > 0 and k_eff < n - 1:
        idx = np.argpartition(-S_sp, kth=k_eff, axis=1)[:, k_eff:]
        S_sp[np.arange(n)[:, None], idx] = 0.0
    # Self-weight matches strongest neighbor so passages with few matches stay self-anchored
    row_max = S_sp.max(axis=1)
    np.fill_diagonal(S_sp, np.maximum(row_max, 1e-6))
    Z = normalize(S_sp, norm="l2", axis=1)
    S2 = np.clip(Z @ Z.T, 0.0, 1.0)
    S = (1.0 - snn_alpha) * S1 + snn_alpha * S2
    S = np.clip(0.5 * (S + S.T), 0.0, 1.0)
    np.fill_diagonal(S, 1.0)
    return S


def build_soft_neighbor_graph(
    sim_matrix: np.ndarray,
    thresh: float = 0.20,
    power: float = 1.5,
    topk: int | None = 17,
    row_normalize: bool = False,
) -> np.ndarray:
    """Build zero-diagonal soft neighbor affinity W_ij = max(0, S_ij - thresh)^power."""
    n = sim_matrix.shape[0]
    W = np.maximum(sim_matrix - thresh, 0.0).astype(np.float64)
    np.fill_diagonal(W, 0.0)
    if power != 1.0:
        W = np.power(W, power)
    if topk is not None and topk < n - 1:
        idx = np.argpartition(-W, kth=topk, axis=1)[:, topk:]
        W[np.arange(n)[:, None], idx] = 0.0
    if row_normalize:
        rs = W.sum(axis=1, keepdims=True)
        W = np.where(rs > 1e-12, W / np.maximum(rs, 1e-12), 0.0)
    return W


def cluster_passages_unsupervised(
    texts: Sequence[str],
    distance_threshold: float = 0.78,
    linkage: str = "average",
    sim_mode: str = "tfidf_snn2",
    method: str = "agglomerative",
    mutual_k: int = 15,
    sim_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Unsupervised prompt clustering on a batch of passages.

    Returns ``(cluster_ids, sim_matrix)``. Never uses labels or ``prompt_id``.
    """
    n = len(texts)
    S = build_content_similarity(texts, mode=sim_mode) if sim_matrix is None else sim_matrix
    if n <= 2:
        return np.arange(n, dtype=np.int64), S

    if method == "mutual_knn":
        S0 = S.copy()
        np.fill_diagonal(S0, 0.0)
        sim_thresh = 1.0 - distance_threshold
        k = min(mutual_k, n - 1)
        nbr_mask = np.zeros((n, n), dtype=bool)
        top_idx = np.argpartition(-S0, kth=k - 1, axis=1)[:, :k]
        nbr_mask[np.arange(n)[:, None], top_idx] = True
        adj = (nbr_mask & nbr_mask.T) & (S0 >= sim_thresh)
        _, labels = connected_components(adj.astype(np.int8), directed=False)
        return labels.astype(np.int64), S

    D = np.clip(1.0 - S, 0.0, 2.0)
    np.fill_diagonal(D, 0.0)
    cl = AgglomerativeClustering(
        metric="precomputed",
        linkage=linkage,
        distance_threshold=distance_threshold,
        n_clusters=None,
    )
    labels = cl.fit_predict(D).astype(np.int64)
    return labels, S


def evaluate_clustering_diagnostics(
    cluster_ids: np.ndarray,
    true_prompt_ids: np.ndarray,
) -> dict[str, float]:
    """Diagnostic-only clustering metrics vs ground-truth prompt_id."""
    y_true = np.asarray(true_prompt_ids)
    y_pred = np.asarray(cluster_ids)
    tot_pur = 0
    for c in np.unique(y_pred):
        _, cnts = np.unique(y_true[y_pred == c], return_counts=True)
        tot_pur += int(cnts.max())
    _, cl_sizes = np.unique(y_pred, return_counts=True)
    return {
        "ari": round(float(adjusted_rand_score(y_true, y_pred)), 5),
        "v_measure": round(float(v_measure_score(y_true, y_pred)), 5),
        "purity": round(float(tot_pur / max(len(y_true), 1)), 5),
        "n_clusters": int(len(cl_sizes)),
        "true_n_prompts": int(len(np.unique(y_true))),
        "mean_size": round(float(cl_sizes.mean()), 2),
        "median_size": round(float(np.median(cl_sizes)), 2),
        "min_size": int(cl_sizes.min()),
        "max_size": int(cl_sizes.max()),
    }


def _precompute_fold_similarities(
    df: pd.DataFrame,
    sim_mode: str = "tfidf_snn2",
) -> dict[int, np.ndarray]:
    """Compute unsupervised similarity matrix independently inside each fold."""
    folds = df["fold"].to_numpy()
    texts = df["text"].astype(str).tolist()
    out: dict[int, np.ndarray] = {}
    for f in sorted(np.unique(folds)):
        idx = np.flatnonzero(folds == f)
        fold_texts = [texts[i] for i in idx]
        out[int(f)] = build_content_similarity(fold_texts, mode=sim_mode)
    return out


# ---------------------------------------------------------------------------
# 2. Method A: Soft Neighbor Repulsion / Competition
# ---------------------------------------------------------------------------

def apply_soft_repulsion(
    probs: np.ndarray,
    W: np.ndarray,
    beta: float = 0.6,
    eps: float = 0.15,
    mode: str = "log_ratio",
    n_iters: int = 1,
    damp: float = 0.6,
    temp: float = 1.0,
) -> np.ndarray:
    """Softly penalize classes already claimed by content-similar neighbors.

    Works purely on the soft similarity graph W (no hard cluster cuts needed).
    """
    p0 = _normalize_probs(probs)
    lp0 = np.log(p0) / max(temp, 1e-4)
    p = p0.copy()
    for _ in range(max(n_iters, 1)):
        comp = W @ p  # (N, 18): soft count/mass of neighbors claiming each class
        if mode == "linear":
            logits = lp0 - beta * comp
        else:
            logits = lp0 - beta * np.log(eps + comp)
        p_new = softmax(logits, axis=1)
        if n_iters > 1:
            p = (1.0 - damp) * p + damp * p_new
        else:
            p = p_new
    return _normalize_probs(p)


def nested_cv_soft_repulsion(
    probs: np.ndarray,
    df: pd.DataFrame,
    sim_mode: str = "tfidf_snn2",
    sim_by_fold: dict[int, np.ndarray] | None = None,
    tune_metric: str = "bacc",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly nested 5-fold CV for Method A (soft neighbor repulsion)."""
    p_base = _normalize_probs(probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    if sim_by_fold is None:
        sim_by_fold = _precompute_fold_similarities(df, sim_mode=sim_mode)

    # Compact, well-regularized grid
    graph_grid = [
        (0.15, 1.0, False),
        (0.20, 1.0, False),
        (0.25, 1.0, False),
        (0.20, 1.5, False),
        (0.25, 1.5, False),
        (0.20, 2.0, False),
    ]
    beta_grid = [0.25, 0.45, 0.65, 0.85, 1.10, 1.40]
    mode_grid = [
        ("log_ratio", 0.15, 1),
        ("log_ratio", 0.25, 1),
        ("log_ratio", 0.20, 2),
        ("linear", 0.0, 1),
        ("linear", 0.0, 2),
    ]

    # Precompute W matrices per fold per graph config
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}
    W_cache: dict[tuple[int, int], np.ndarray] = {}
    for gi, (th, pw, rn) in enumerate(graph_grid):
        for f in unique_folds:
            W_cache[(int(f), gi)] = build_soft_neighbor_graph(
                sim_by_fold[int(f)], thresh=th, power=pw, topk=17, row_normalize=rn
            )

    # Precompute transformed probs per (fold, cfg) so nested outer CV is instantaneous
    cfg_list: list[dict[str, Any]] = []
    fold_preds: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    for gi, (th, pw, rn) in enumerate(graph_grid):
        for mode, eps, n_iters in mode_grid:
            for beta in beta_grid:
                cfg_list.append(
                    {
                        "thresh": th,
                        "power": pw,
                        "row_normalize": rn,
                        "mode": mode,
                        "eps": eps,
                        "n_iters": n_iters,
                        "beta": beta,
                    }
                )
                for f in unique_folds:
                    idx = fold_idx[int(f)]
                    p_tr = apply_soft_repulsion(
                        p_base[idx],
                        W_cache[(int(f), gi)],
                        beta=beta,
                        eps=eps,
                        mode=mode,
                        n_iters=n_iters,
                    )
                    fold_preds[int(f)].append(p_tr)

    oof_out = np.zeros_like(p_base)
    chosen_cfgs: list[dict[str, Any]] = []
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        y_trn = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        best_score = -1e9
        best_ci = 0
        for ci in range(len(cfg_list)):
            p_trn = np.vstack([fold_preds[ff][ci] for ff in trn_folds])
            if tune_metric == "log_loss":
                sc = -float(log_loss(y_trn, p_trn, labels=list(range(NUM_CLASSES))))
            else:
                # Tiny log-loss tiebreaker prevents flat plateau noise
                bacc = float(balanced_accuracy_score(y_trn, p_trn.argmax(1)))
                ll = float(log_loss(y_trn, p_trn, labels=list(range(NUM_CLASSES))))
                sc = bacc - 0.002 * ll
            if sc > best_score:
                best_score = sc
                best_ci = ci
        chosen_cfgs.append(cfg_list[best_ci])
        oof_out[fold_idx[int(f)]] = fold_preds[int(f)][best_ci]

    info = {
        "sim_mode": sim_mode,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "metrics": evaluate_oof(oof_out, df=df),
    }
    return oof_out, info


# ---------------------------------------------------------------------------
# 3. Method B: Damped Sinkhorn / Soft Optimal Transport
# ---------------------------------------------------------------------------

def apply_damped_sinkhorn(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.55,
    tau: float = 1.0,
    slack: float = 1.15,
    one_sided: bool = True,
    n_iters: int = 25,
    min_cluster_size: int = 3,
) -> np.ndarray:
    """Temperature-damped Sinkhorn scaling inside each reconstructed cluster.

    When ``one_sided=True`` (recommended for imbalanced test sets), column scaling
    only caps over-subscribed classes (``col_sum <= cap``) and NEVER inflates
    probability mass onto classes absent from an incomplete cluster.
    """
    p0 = _normalize_probs(probs)
    lp0 = np.log(p0)
    out = p0.copy()
    cl = np.asarray(cluster_ids)

    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        K = len(idx)
        if K < min_cluster_size:
            continue
        cap = max(1.0, K / float(NUM_CLASSES)) * slack
        Q = softmax(lp0[idx] / max(tau, 1e-4), axis=1)
        for _ in range(n_iters):
            col_sum = Q.sum(axis=0) + 1e-12
            if one_sided:
                col_scale = np.minimum(1.0, cap / col_sum)
            else:
                col_scale = cap / col_sum
            Q = Q * col_scale[None, :]
            Q = Q / (Q.sum(axis=1, keepdims=True) + 1e-12)
        Q = np.clip(Q, 1e-12, 1.0)
        comb = (1.0 - alpha) * lp0[idx] + alpha * np.log(Q)
        out[idx] = softmax(comb, axis=1)

    return _normalize_probs(out)


def nested_cv_damped_sinkhorn(
    probs: np.ndarray,
    df: pd.DataFrame,
    one_sided: bool = True,
    sim_mode: str = "tfidf_snn2",
    sim_by_fold: dict[int, np.ndarray] | None = None,
    oracle_clusters: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Strictly nested 5-fold CV for Method B (Damped Sinkhorn)."""
    p_base = _normalize_probs(probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    if not oracle_clusters and sim_by_fold is None:
        sim_by_fold = _precompute_fold_similarities(df, sim_mode=sim_mode)

    if oracle_clusters:
        dthresh_grid = [0.0]
    else:
        dthresh_grid = [0.70, 0.75, 0.80]

    alpha_grid = [0.35, 0.55, 0.75, 0.90, 1.0]
    tau_grid = [0.75, 1.0, 1.25]
    slack_grid = [1.0, 1.10, 1.25, 1.45] if one_sided else [1.0]

    # Precompute clusters per fold
    cl_cache: dict[tuple[int, int], np.ndarray] = {}
    texts = df["text"].astype(str).tolist()
    pids = df["prompt_id"].to_numpy()
    for di, dt in enumerate(dthresh_grid):
        for f in unique_folds:
            idx = fold_idx[int(f)]
            if oracle_clusters:
                _, cl = np.unique(pids[idx], return_inverse=True)
                cl_cache[(int(f), di)] = cl.astype(np.int64)
            else:
                ftexts = [texts[i] for i in idx]
                cl, _ = cluster_passages_unsupervised(
                    ftexts,
                    distance_threshold=dt,
                    sim_mode=sim_mode,
                    sim_matrix=sim_by_fold[int(f)],
                )
                cl_cache[(int(f), di)] = cl

    cfg_list: list[dict[str, Any]] = []
    fold_preds: dict[int, list[np.ndarray]] = {int(f): [] for f in unique_folds}
    for di, dt in enumerate(dthresh_grid):
        for tau in tau_grid:
            for slack in slack_grid:
                for alpha in alpha_grid:
                    cfg_list.append(
                        {
                            "distance_threshold": dt,
                            "alpha": alpha,
                            "tau": tau,
                            "slack": slack,
                            "one_sided": one_sided,
                        }
                    )
                    for f in unique_folds:
                        idx = fold_idx[int(f)]
                        p_tr = apply_damped_sinkhorn(
                            p_base[idx],
                            cl_cache[(int(f), di)],
                            alpha=alpha,
                            tau=tau,
                            slack=slack,
                            one_sided=one_sided,
                        )
                        fold_preds[int(f)].append(p_tr)

    oof_out = np.zeros_like(p_base)
    chosen_cfgs: list[dict[str, Any]] = []
    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        y_trn = np.concatenate([y[fold_idx[ff]] for ff in trn_folds])
        best_score = -1e9
        best_ci = 0
        for ci in range(len(cfg_list)):
            p_trn = np.vstack([fold_preds[ff][ci] for ff in trn_folds])
            bacc = float(balanced_accuracy_score(y_trn, p_trn.argmax(1)))
            ll = float(log_loss(y_trn, p_trn, labels=list(range(NUM_CLASSES))))
            sc = bacc - 0.002 * ll
            if sc > best_score:
                best_score = sc
                best_ci = ci
        chosen_cfgs.append(cfg_list[best_ci])
        oof_out[fold_idx[int(f)]] = fold_preds[int(f)][best_ci]

    info = {
        "one_sided": one_sided,
        "oracle_clusters": oracle_clusters,
        "sim_mode": sim_mode,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "metrics": evaluate_oof(oof_out, df=df),
    }
    return oof_out, info


# ---------------------------------------------------------------------------
# 4. Method C: Learned Shared-Parameter Cluster-Context Reranker
# ---------------------------------------------------------------------------

CLUSTER_CONTEXT_FEATURE_NAMES: list[str] = [
    "log_p_centered",
    "p_raw",
    "log_p_margin_to_best_other",
    "sum_other_p_soft",
    "log_sum_other_p_soft",
    "max_other_p_soft",
    "p_minus_max_other",
    "rel_share_in_neighbors",
    "zscore_logp_in_neighbors",
    "rank_in_cluster",
    "sinkhorn_1side_logp_delta",
    "sinkhorn_eq_logp_delta",
    "log_words_x_logp",
    "eff_deg_x_log_sum_other",
]


def extract_cluster_context_features(
    probs: np.ndarray,
    sim_matrix: np.ndarray,
    cluster_ids: np.ndarray,
    words: np.ndarray,
    graph_thresh: float = 0.20,
    graph_power: float = 1.5,
) -> np.ndarray:
    """Build compact (N, 18, F) class-agnostic cluster-context features for a batch."""
    p = _normalize_probs(probs)
    n, C = p.shape
    lp = np.log(p)
    lp_c = lp - lp.mean(axis=1, keepdims=True)

    # Margin to best other class in the same passage
    top2_idx = np.argpartition(-lp, kth=1, axis=1)[:, :2]
    rows = np.arange(n)
    best_cls = np.where(lp[rows, top2_idx[:, 0]] >= lp[rows, top2_idx[:, 1]], top2_idx[:, 0], top2_idx[:, 1])
    second_cls = np.where(best_cls == top2_idx[:, 0], top2_idx[:, 1], top2_idx[:, 0])
    max_val = lp[rows, best_cls][:, None]
    second_val = lp[rows, second_cls][:, None]
    is_best = np.zeros_like(lp, dtype=bool)
    is_best[rows, best_cls] = True
    best_other = np.where(is_best, second_val, max_val)
    lp_margin = lp - best_other

    # Soft neighbor graph features
    W = build_soft_neighbor_graph(sim_matrix, thresh=graph_thresh, power=graph_power, topk=17, row_normalize=False)
    deg = W.sum(axis=1, keepdims=True)  # effective neighborhood weight
    W_row = np.where(deg > 1e-12, W / np.maximum(deg, 1e-12), 0.0)

    sum_other_p = W @ p
    log_sum_other_p = np.log(0.10 + sum_other_p)

    # Max neighbor probability weighted by soft similarity normalized to [0, 1] per row
    w_max_row = np.maximum(W.max(axis=1, keepdims=True), 1e-12)
    W_peak = W / w_max_row  # strongest neighbor has weight 1.0 (0 if isolated)
    max_other_p = np.zeros_like(p)
    for i in range(n):
        nz = np.flatnonzero(W_peak[i] > 0.0)
        if len(nz) > 0:
            max_other_p[i] = (W_peak[i, nz, None] * p[nz]).max(axis=0)
    p_minus_max_other = p - max_other_p

    rel_share = p / (p + sum_other_p + 0.05)

    # Within-neighbor z-score of log_p (how standout is passage i for class c?)
    nbr_mean_lp = W_row @ lp_c
    nbr_sq_lp = W_row @ (lp_c ** 2)
    nbr_std_lp = np.sqrt(np.maximum(nbr_sq_lp - nbr_mean_lp ** 2, 0.0)) + 0.25
    has_nbr = (deg > 1e-8).astype(np.float64)
    zscore_nbr = has_nbr * (lp_c - nbr_mean_lp) / nbr_std_lp

    # Percentile rank within reconstructed cluster for each class (centered in [-0.5, 0.5])
    rank_in_cl = np.zeros_like(p)
    cl = np.asarray(cluster_ids)
    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        K = len(idx)
        if K <= 1:
            continue
        sub_p = p[idx]  # (K, C)
        order = np.argsort(sub_p, axis=0)
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order, np.arange(C)[None, :]] = np.linspace(-0.5, 0.5, K)[:, None]
        rank_in_cl[idx] = ranks

    # Damped Sinkhorn deltas (both one-sided cap and soft-equality)
    p_sk1 = apply_damped_sinkhorn(p, cl, alpha=1.0, tau=1.0, slack=1.15, one_sided=True)
    lp_sk1 = np.log(p_sk1)
    sk1_delta = (lp_sk1 - lp_sk1.mean(axis=1, keepdims=True)) - lp_c

    p_skeq = apply_damped_sinkhorn(p, cl, alpha=1.0, tau=1.0, slack=1.0, one_sided=False)
    lp_skeq = np.log(p_skeq)
    skeq_delta = (lp_skeq - lp_skeq.mean(axis=1, keepdims=True)) - lp_c

    # Passage length & cluster density interactions
    z_lw = (np.log1p(np.asarray(words, dtype=np.float64)) - 4.6) / 0.65
    z_lw = np.clip(z_lw, -2.5, 2.5)[:, None]
    lw_x_lp = z_lw * lp_c
    eff_deg_x_comp = np.log1p(deg) * log_sum_other_p

    feats = np.stack(
        [
            lp_c,
            p,
            lp_margin,
            sum_other_p,
            log_sum_other_p,
            max_other_p,
            p_minus_max_other,
            rel_share,
            zscore_nbr,
            rank_in_cl,
            sk1_delta,
            skeq_delta,
            lw_x_lp,
            eff_deg_x_comp,
        ],
        axis=-1,
    )
    return feats.astype(np.float64)


@dataclass
class SharedConditionalLogit:
    """Shared-parameter conditional logit: score(i, c) = w^T x_{i, c} (only F params!)."""

    l2: float = 1.0
    residual_col: int | None = 0
    weights_: np.ndarray | None = None
    scaler_mean_: np.ndarray | None = None
    scaler_scale_: np.ndarray | None = None

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        n, C, F = X.shape
        flat = X.reshape(n * C, F)
        if fit:
            self.scaler_mean_ = flat.mean(axis=0)
            self.scaler_scale_ = np.maximum(flat.std(axis=0), 1e-6)
        Xs = (flat - self.scaler_mean_) / self.scaler_scale_
        return Xs.reshape(n, C, F)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SharedConditionalLogit":
        n, C, F = X.shape
        Xs = self._standardize(X, fit=True)
        Xflat = np.ascontiguousarray(Xs.reshape(n * C, F))
        y = np.asarray(y, dtype=np.int64)
        base = X[:, :, self.residual_col] if self.residual_col is not None else np.zeros((n, C))
        rows = np.arange(n)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = base + (Xflat @ w).reshape(n, C)
            lsm = log_softmax(logits, axis=1)
            probs = np.exp(lsm)
            nll = -float(lsm[rows, y].mean())
            reg = 0.5 * self.l2 * float(np.dot(w, w)) / n
            diff = probs
            diff[rows, y] -= 1.0
            diff /= n
            grad = Xflat.T @ diff.ravel() + (self.l2 / n) * w
            return nll + reg, grad

        res = minimize(loss_and_grad, x0=np.zeros(F), jac=True, method="L-BFGS-B")
        self.weights_ = res.x.copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        n, C, F = X.shape
        Xs = self._standardize(X, fit=False)
        base = X[:, :, self.residual_col] if self.residual_col is not None else 0.0
        logits = base + (Xs.reshape(n * C, F) @ self.weights_).reshape(n, C)
        return _normalize_probs(softmax(logits, axis=1))


@dataclass
class SharedResidualMLP:
    """Tiny shared-parameter 1-hidden-layer residual MLP on (N, C, F) candidates."""

    hidden: int = 12
    l2: float = 5.0
    seeds: tuple[int, ...] = (42, 43, 44)
    residual_col: int = 0
    models_: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)
    scaler_mean_: np.ndarray | None = None
    scaler_scale_: np.ndarray | None = None

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        n, C, F = X.shape
        flat = X.reshape(n * C, F)
        if fit:
            self.scaler_mean_ = flat.mean(axis=0)
            self.scaler_scale_ = np.maximum(flat.std(axis=0), 1e-6)
        Xs = np.clip((flat - self.scaler_mean_) / self.scaler_scale_, -6.0, 6.0)
        return Xs.reshape(n, C, F)

    def _unpack(self, theta: np.ndarray, F: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        H = self.hidden
        W1 = theta[: F * H].reshape(F, H)
        b1 = theta[F * H : F * H + H]
        w2 = theta[F * H + H : F * H + 2 * H]
        return W1, b1, w2

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SharedResidualMLP":
        n, C, F = X.shape
        H = self.hidden
        Xs = self._standardize(X, fit=True)
        Xflat = Xs.reshape(n * C, F)
        base = X[:, :, self.residual_col]
        y = np.asarray(y, dtype=np.int64)
        rows = np.arange(n)
        self.models_ = []

        for seed in self.seeds:
            rng = np.random.default_rng(seed)
            W1_0 = rng.normal(0.0, 0.15 / np.sqrt(F), size=(F, H))
            b1_0 = np.zeros(H)
            w2_0 = np.zeros(H)
            theta0 = np.concatenate([W1_0.ravel(), b1_0, w2_0])

            def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
                W1, b1, w2 = self._unpack(theta, F)
                Z = Xflat @ W1 + b1[None, :]
                A = np.tanh(Z)
                delta = (A @ w2).reshape(n, C)
                logits = base + delta
                lsm = log_softmax(logits, axis=1)
                probs = np.exp(lsm)
                nll = -float(lsm[rows, y].mean())
                reg = 0.5 * self.l2 * float(np.dot(theta, theta)) / n

                dlogits = probs
                dlogits[rows, y] -= 1.0
                dlogits = (dlogits / n).reshape(n * C)

                gw2 = A.T @ dlogits
                dZ = (dlogits[:, None] * w2[None, :]) * (1.0 - A * A)
                gW1 = Xflat.T @ dZ
                gb1 = dZ.sum(axis=0)
                grad = np.concatenate([gW1.ravel(), gb1, gw2]) + (self.l2 / n) * theta
                return nll + reg, grad

            res = minimize(loss_and_grad, x0=theta0, jac=True, method="L-BFGS-B", options={"maxiter": 250})
            self.models_.append(self._unpack(res.x, F))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n, C, F = X.shape
        Xs = self._standardize(X, fit=False)
        Xflat = Xs.reshape(n * C, F)
        base = X[:, :, self.residual_col]
        logits = np.zeros((n, C), dtype=np.float64)
        for W1, b1, w2 in self.models_:
            A = np.tanh(Xflat @ W1 + b1[None, :])
            logits += base + (A @ w2).reshape(n, C)
        logits /= len(self.models_)
        return _normalize_probs(softmax(logits, axis=1))


def nested_cv_cluster_context_reranker(
    probs: np.ndarray,
    df: pd.DataFrame,
    model_type: str = "linear",
    sim_mode: str = "tfidf_snn2",
    distance_threshold: float = 0.78,
    sim_by_fold: dict[int, np.ndarray] | None = None,
    drop_sinkhorn_eq: bool = False,
) -> tuple[np.ndarray, list[Any], dict[str, Any]]:
    """Strictly nested 5-fold CV for Method C (shared-parameter cluster-context reranker).

    Returns ``(oof_probs, fitted_fold_models, info)``.
    """
    p_base = _normalize_probs(probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    words = df["words"].to_numpy(dtype=np.float64)
    texts = df["text"].astype(str).tolist()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    if sim_by_fold is None:
        sim_by_fold = _precompute_fold_similarities(df, sim_mode=sim_mode)

    # Extract features strictly fold-by-fold (unsupervised per fold!)
    X_by_fold: dict[int, np.ndarray] = {}
    for f in unique_folds:
        idx = fold_idx[int(f)]
        ftexts = [texts[i] for i in idx]
        cl, _ = cluster_passages_unsupervised(
            ftexts,
            distance_threshold=distance_threshold,
            sim_mode=sim_mode,
            sim_matrix=sim_by_fold[int(f)],
        )
        Xf = extract_cluster_context_features(p_base[idx], sim_by_fold[int(f)], cl, words[idx])
        if drop_sinkhorn_eq:
            keep = [i for i, nm in enumerate(CLUSTER_CONTEXT_FEATURE_NAMES) if nm != "sinkhorn_eq_logp_delta"]
            Xf = Xf[:, :, keep]
        X_by_fold[int(f)] = Xf

    l2_grid = [0.5, 2.0, 8.0, 25.0, 80.0] if model_type == "linear" else [5.0, 15.0, 40.0]
    oof_out = np.zeros_like(p_base)
    fitted_models: list[Any] = []
    chosen_l2s: list[float] = []
    feat_weights: list[np.ndarray] = []

    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        # Inner 4-fold CV to choose L2 regularization
        best_l2 = l2_grid[0]
        best_ll = float("inf")
        for l2 in l2_grid:
            inner_probs = []
            inner_y = []
            for vf in trn_folds:
                itf = [ff for ff in trn_folds if ff != vf]
                X_it = np.concatenate([X_by_fold[ff] for ff in itf], axis=0)
                y_it = np.concatenate([y[fold_idx[ff]] for ff in itf], axis=0)
                mdl = (
                    SharedConditionalLogit(l2=l2, residual_col=0)
                    if model_type == "linear"
                    else SharedResidualMLP(hidden=12, l2=l2, seeds=(42, 43), residual_col=0)
                )
                mdl.fit(X_it, y_it)
                inner_probs.append(mdl.predict_proba(X_by_fold[vf]))
                inner_y.append(y[fold_idx[vf]])
            ll = float(log_loss(np.concatenate(inner_y), np.vstack(inner_probs), labels=list(range(NUM_CLASSES))))
            if ll < best_ll:
                best_ll = ll
                best_l2 = l2

        X_tr = np.concatenate([X_by_fold[ff] for ff in trn_folds], axis=0)
        y_tr = np.concatenate([y[fold_idx[ff]] for ff in trn_folds], axis=0)
        final_mdl = (
            SharedConditionalLogit(l2=best_l2, residual_col=0)
            if model_type == "linear"
            else SharedResidualMLP(hidden=12, l2=best_l2, seeds=(42, 43, 44), residual_col=0)
        )
        final_mdl.fit(X_tr, y_tr)
        oof_out[fold_idx[int(f)]] = final_mdl.predict_proba(X_by_fold[int(f)])
        fitted_models.append(final_mdl)
        chosen_l2s.append(best_l2)
        if model_type == "linear" and final_mdl.weights_ is not None:
            feat_weights.append(final_mdl.weights_)

    feat_names = (
        [nm for nm in CLUSTER_CONTEXT_FEATURE_NAMES if nm != "sinkhorn_eq_logp_delta"]
        if drop_sinkhorn_eq
        else list(CLUSTER_CONTEXT_FEATURE_NAMES)
    )
    info: dict[str, Any] = {
        "model_type": model_type,
        "sim_mode": sim_mode,
        "distance_threshold": distance_threshold,
        "drop_sinkhorn_eq": drop_sinkhorn_eq,
        "chosen_l2s": chosen_l2s,
        "metrics": evaluate_oof(oof_out, df=df),
    }
    if feat_weights:
        mean_w = np.mean(feat_weights, axis=0)
        info["mean_feature_weights"] = {nm: round(float(w), 4) for nm, w in zip(feat_names, mean_w)}
    return oof_out, fitted_models, info


# ---------------------------------------------------------------------------
# 5. Method D: Regularized Balanced-Accuracy Class Multipliers
# ---------------------------------------------------------------------------

def _fit_temperature(probs: np.ndarray, y: np.ndarray) -> float:
    lp = np.log(_normalize_probs(probs))
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    rows = np.arange(n)

    def obj(u: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = float(np.exp(-u[0]))
        logits = lp * inv_t
        lsm = log_softmax(logits, axis=1)
        p = np.exp(lsm)
        nll = -float(lsm[rows, y].mean())
        # d(nll)/d(u) = -inv_t * mean_i(sum_c p_ic lp_ic - lp_{i, y_i})
        exp_lp = (p * lp).sum(axis=1)
        grad = -inv_t * float((exp_lp - lp[rows, y]).mean())
        return nll, np.array([grad], dtype=np.float64)

    res = minimize(obj, x0=np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(res.x[0]))


def fit_class_multipliers(
    probs: np.ndarray,
    y: np.ndarray,
    l2: float = 0.05,
    method: str = "smooth_bacc",
    tau: float = 0.25,
    shrink: float = 1.0,
    fit_temp: bool = True,
) -> tuple[float, np.ndarray]:
    """Fit temperature T and L2-regularized zero-mean class logit offsets b_c."""
    p = _normalize_probs(probs)
    y = np.asarray(y, dtype=np.int64)
    temp = _fit_temperature(p, y) if fit_temp else 1.0
    logits = np.log(p) / temp
    n, C = logits.shape
    rows = np.arange(n)

    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    sample_w = np.where(class_counts[y] > 0, 1.0 / (C * np.maximum(class_counts[y], 1.0)), 0.0)

    if method == "smooth_bacc":
        # Maximize smooth balanced accuracy: sum_i w_i * softmax((logits_i + b) / tau)_{y_i} - l2 * mean(b^2)
        inv_tau = 1.0 / max(tau, 1e-3)

        def loss_and_grad(b: np.ndarray) -> tuple[float, np.ndarray]:
            b0 = b - b.mean()
            q = softmax((logits + b0[None, :]) * inv_tau, axis=1)
            q_y = q[rows, y]
            smooth_bacc = float(np.dot(sample_w, q_y))
            reg = 0.5 * l2 * float(np.mean(b0 * b0))
            # d(-q_{i,y})/d(b_k) = -inv_tau * q_{i,y} * (1[k==y] - q_{i,k})
            coeff = sample_w * q_y * inv_tau  # (n,)
            grad = (coeff[:, None] * q).sum(axis=0)
            np.add.at(grad, y, -coeff)
            grad = grad + (l2 / C) * b0
            grad = grad - grad.mean()
            return -smooth_bacc + reg, grad

        res = minimize(loss_and_grad, x0=np.zeros(C), jac=True, method="L-BFGS-B", bounds=[(-1.5, 1.5)] * C)
        b_opt = res.x - res.x.mean()
        return temp, (shrink * b_opt)

    if method == "balanced_ce":
        # Class-balanced cross-entropy with L2 penalty on b
        def loss_and_grad_ce(b: np.ndarray) -> tuple[float, np.ndarray]:
            b0 = b - b.mean()
            lsm = log_softmax(logits + b0[None, :], axis=1)
            q = np.exp(lsm)
            loss = -float(np.dot(sample_w, lsm[rows, y])) + 0.5 * l2 * float(np.mean(b0 * b0))
            grad = (sample_w[:, None] * q).sum(axis=0)
            np.add.at(grad, y, -sample_w)
            grad = grad + (l2 / C) * b0
            grad = grad - grad.mean()
            return loss, grad

        res = minimize(loss_and_grad_ce, x0=np.zeros(C), jac=True, method="L-BFGS-B", bounds=[(-1.5, 1.5)] * C)
        b_opt = res.x - res.x.mean()
        return temp, (shrink * b_opt)

    # Coordinate ascent directly on regularized exact balanced accuracy
    b = np.zeros(C, dtype=np.float64)
    grid = np.linspace(-0.6, 0.6, 25)
    for _ in range(3):
        for c in range(C):
            best_v = b[c]
            best_sc = -1e9
            cur_logits = logits + b[None, :]
            for v in grid:
                cur_logits[:, c] = logits[:, c] + v
                b_try = b.copy()
                b_try[c] = v
                b_try -= b_try.mean()
                sc = float(balanced_accuracy_score(y, cur_logits.argmax(1))) - l2 * float(np.mean(b_try ** 2))
                if sc > best_sc:
                    best_sc = sc
                    best_v = v
            b[c] = best_v
            b -= b.mean()
    return temp, (shrink * b)


def apply_class_multipliers(probs: np.ndarray, temp: float, bias: np.ndarray) -> np.ndarray:
    logits = np.log(_normalize_probs(probs)) / max(temp, 1e-4) + np.asarray(bias, dtype=np.float64)[None, :]
    return _normalize_probs(softmax(logits, axis=1))


def nested_cv_class_multipliers(
    probs: np.ndarray,
    df: pd.DataFrame,
    method: str = "smooth_bacc",
) -> tuple[np.ndarray, list[tuple[float, np.ndarray]], dict[str, Any]]:
    """Strictly nested 5-fold CV for Method D (L2-regularized balanced-accuracy multipliers)."""
    p_base = _normalize_probs(probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    if method == "smooth_bacc":
        cfgs = [(l2, tau, sh) for l2 in [0.02, 0.08, 0.25, 0.80, 2.5] for tau in [0.20, 0.40] for sh in [0.5, 1.0]]
    elif method == "balanced_ce":
        cfgs = [(l2, 1.0, sh) for l2 in [0.05, 0.20, 0.80, 3.0] for sh in [0.5, 1.0]]
    else:
        cfgs = [(l2, 1.0, sh) for l2 in [0.02, 0.08, 0.25, 0.80] for sh in [0.5, 0.8]]

    oof_out = np.zeros_like(p_base)
    fitted_params: list[tuple[float, np.ndarray]] = []
    chosen_cfgs: list[dict[str, float]] = []

    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        best_cfg = cfgs[0]
        best_sc = -1e9
        for l2, tau, sh in cfgs:
            ip, iy = [], []
            for vf in trn_folds:
                it_idx = np.concatenate([fold_idx[ff] for ff in trn_folds if ff != vf])
                v_idx = fold_idx[vf]
                t_i, b_i = fit_class_multipliers(p_base[it_idx], y[it_idx], l2=l2, method=method, tau=tau, shrink=sh)
                ip.append(apply_class_multipliers(p_base[v_idx], t_i, b_i))
                iy.append(y[v_idx])
            p_in = np.vstack(ip)
            y_in = np.concatenate(iy)
            sc = float(balanced_accuracy_score(y_in, p_in.argmax(1))) - 0.002 * float(
                log_loss(y_in, p_in, labels=list(range(NUM_CLASSES)))
            )
            if sc > best_sc:
                best_sc = sc
                best_cfg = (l2, tau, sh)

        trn_idx = np.concatenate([fold_idx[ff] for ff in trn_folds])
        val_idx = fold_idx[int(f)]
        t_f, b_f = fit_class_multipliers(
            p_base[trn_idx], y[trn_idx], l2=best_cfg[0], method=method, tau=best_cfg[1], shrink=best_cfg[2]
        )
        oof_out[val_idx] = apply_class_multipliers(p_base[val_idx], t_f, b_f)
        fitted_params.append((t_f, b_f))
        chosen_cfgs.append({"l2": best_cfg[0], "tau": best_cfg[1], "shrink": best_cfg[2]})

    info = {
        "method": method,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "mean_abs_bias": round(float(np.mean([np.abs(b).mean() for _, b in fitted_params])), 5),
        "max_abs_bias": round(float(np.max([np.abs(b).max() for _, b in fitted_params])), 5),
        "metrics": evaluate_oof(oof_out, df=df),
    }
    return oof_out, fitted_params, info


# ---------------------------------------------------------------------------
# 6. Imbalanced-Split Robustness Stress Test
# ---------------------------------------------------------------------------

def stress_test_imbalanced_splits(
    base_probs: np.ndarray,
    df: pd.DataFrame,
    repulsion_cfgs: list[dict[str, Any]],
    sinkhorn_1side_cfgs: list[dict[str, Any]],
    sinkhorn_eq_cfgs: list[dict[str, Any]],
    reranker_models: list[Any],
    reranker_no_eq_models: list[Any],
    multiplier_params: list[tuple[float, np.ndarray]],
    sim_mode: str = "tfidf_snn2",
    reranker_dthresh: float = 0.78,
    n_seeds: int = 10,
    n_drop_classes: int = 6,
    drop_frac: float = 0.30,
) -> dict[str, Any]:
    """Stress-test all fitted post-processors on imbalanced, incomplete-cluster test splits.

    For each seed and each held-out fold f:
    1. Randomly pick ``n_drop_classes`` out of 18 classes and drop ``drop_frac`` of their rows.
    2. Re-run unsupervised content clustering ONLY on the remaining imbalanced validation fold!
    3. Apply every post-processor using ONLY the parameters learned on the balanced training folds!
    4. Measure balanced accuracy and log-loss vs the un-postprocessed base ensemble.
    """
    p_base = _normalize_probs(base_probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    words = df["words"].to_numpy(dtype=np.float64)
    texts = df["text"].astype(str).tolist()
    pids = df["prompt_id"].to_numpy()
    unique_folds = sorted(np.unique(folds))

    method_names = [
        "base",
        "A_soft_repulsion",
        "B_sinkhorn_1side",
        "B_sinkhorn_equality",
        "C_context_reranker",
        "C_context_reranker_no_eq",
        "D_class_multipliers",
        "C_no_eq_plus_D",
    ]
    bacc_scores: dict[str, list[float]] = {m: [] for m in method_names}
    ll_scores: dict[str, list[float]] = {m: [] for m in method_names}
    aris: list[float] = []
    mean_cl_sizes: list[float] = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        # Collect across all 5 folds for this seed to get a full imbalanced evaluation score
        seed_y: list[np.ndarray] = []
        seed_preds: dict[str, list[np.ndarray]] = {m: [] for m in method_names}

        for fi, f in enumerate(unique_folds):
            val_idx = np.flatnonzero(folds == f)
            drop_classes = set(rng.choice(NUM_CLASSES, size=n_drop_classes, replace=False).tolist())
            keep_mask = np.ones(len(val_idx), dtype=bool)
            for c in drop_classes:
                c_pos = np.flatnonzero(y[val_idx] == c)
                n_drop = int(round(len(c_pos) * drop_frac))
                if n_drop > 0 and n_drop < len(c_pos):
                    drop_sel = rng.choice(c_pos, size=n_drop, replace=False)
                    keep_mask[drop_sel] = False
            sub_idx = val_idx[keep_mask]
            sub_texts = [texts[i] for i in sub_idx]
            sub_p = p_base[sub_idx]
            sub_y = y[sub_idx]
            sub_w = words[sub_idx]
            seed_y.append(sub_y)

            # Strictly unsupervised clustering on the imbalanced sub-fold!
            S = build_content_similarity(sub_texts, mode=sim_mode)
            cl_rerank, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=reranker_dthresh, sim_mode=sim_mode, sim_matrix=S
            )
            diag = evaluate_clustering_diagnostics(cl_rerank, pids[sub_idx])
            aris.append(diag["ari"])
            mean_cl_sizes.append(diag["mean_size"])

            # Base
            seed_preds["base"].append(sub_p)

            # Method A
            rcfg = repulsion_cfgs[fi]
            W_a = build_soft_neighbor_graph(
                S, thresh=rcfg["thresh"], power=rcfg["power"], topk=17, row_normalize=rcfg["row_normalize"]
            )
            p_a = apply_soft_repulsion(
                sub_p, W_a, beta=rcfg["beta"], eps=rcfg["eps"], mode=rcfg["mode"], n_iters=rcfg["n_iters"]
            )
            seed_preds["A_soft_repulsion"].append(p_a)

            # Method B (one-sided)
            b1 = sinkhorn_1side_cfgs[fi]
            cl_b1, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=b1["distance_threshold"], sim_mode=sim_mode, sim_matrix=S
            )
            p_b1 = apply_damped_sinkhorn(
                sub_p, cl_b1, alpha=b1["alpha"], tau=b1["tau"], slack=b1["slack"], one_sided=True
            )
            seed_preds["B_sinkhorn_1side"].append(p_b1)

            # Method B (equality)
            beq = sinkhorn_eq_cfgs[fi]
            cl_beq, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=beq["distance_threshold"], sim_mode=sim_mode, sim_matrix=S
            )
            p_beq = apply_damped_sinkhorn(
                sub_p, cl_beq, alpha=beq["alpha"], tau=beq["tau"], slack=beq["slack"], one_sided=False
            )
            seed_preds["B_sinkhorn_equality"].append(p_beq)

            # Method C (full context reranker)
            X_ctx = extract_cluster_context_features(sub_p, S, cl_rerank, sub_w)
            p_c = reranker_models[fi].predict_proba(X_ctx)
            seed_preds["C_context_reranker"].append(p_c)

            # Method C (without equality Sinkhorn feature — pure asymmetric/imbalance-safe!)
            keep_cols = [i for i, nm in enumerate(CLUSTER_CONTEXT_FEATURE_NAMES) if nm != "sinkhorn_eq_logp_delta"]
            p_c_noeq = reranker_no_eq_models[fi].predict_proba(X_ctx[:, :, keep_cols])
            seed_preds["C_context_reranker_no_eq"].append(p_c_noeq)

            # Method D (regularized class multipliers)
            t_d, b_d = multiplier_params[fi]
            p_d = apply_class_multipliers(sub_p, t_d, b_d)
            seed_preds["D_class_multipliers"].append(p_d)

            # C_no_eq + D
            p_cd = apply_class_multipliers(p_c_noeq, t_d, b_d)
            seed_preds["C_no_eq_plus_D"].append(p_cd)

        y_all = np.concatenate(seed_y)
        for m in method_names:
            p_all = np.vstack(seed_preds[m])
            bacc_scores[m].append(float(balanced_accuracy_score(y_all, p_all.argmax(1))))
            ll_scores[m].append(float(log_loss(y_all, p_all, labels=list(range(NUM_CLASSES)))))

    base_b = np.array(bacc_scores["base"])
    summary: dict[str, Any] = {
        "n_seeds": n_seeds,
        "n_drop_classes": n_drop_classes,
        "drop_frac": drop_frac,
        "imbalanced_clustering_ari_mean": round(float(np.mean(aris)), 4),
        "imbalanced_cluster_size_mean": round(float(np.mean(mean_cl_sizes)), 2),
        "methods": {},
    }
    for m in method_names:
        arr = np.array(bacc_scores[m])
        delta = arr - base_b
        summary["methods"][m] = {
            "bacc_mean": round(float(arr.mean()), 5),
            "bacc_std": round(float(arr.std()), 5),
            "delta_bacc_mean": round(float(delta.mean()), 5),
            "delta_bacc_min": round(float(delta.min()), 5),
            "delta_bacc_max": round(float(delta.max()), 5),
            "win_rate": round(float((delta > 0).mean()), 3),
            "ll_mean": round(float(np.mean(ll_scores[m])), 5),
        }
    return summary


def stress_test_mixed_skew_splits(
    base_probs: np.ndarray,
    df: pd.DataFrame,
    repulsion_cfgs: list[dict[str, Any]],
    sinkhorn_1side_cfgs: list[dict[str, Any]],
    sinkhorn_eq_cfgs: list[dict[str, Any]],
    reranker_no_eq_models: list[Any],
    sim_mode: str = "tfidf_snn2",
    reranker_dthresh: float = 0.78,
    n_seeds: int = 10,
    n_drop_classes: int = 4,
    n_dup_classes: int = 4,
    dup_frac: float = 0.35,
) -> dict[str, Any]:
    """Regime 3 stress test: BOTH dropped classes AND duplicate models within the same prompt.

    Simulates non-uniform test prompts where some models appear 0 times, some 1 time, and
    some 2 times inside the same prompt (or accidentally merged clusters).
    """
    p_base = _normalize_probs(base_probs)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    words = df["words"].to_numpy(dtype=np.float64)
    texts = df["text"].astype(str).tolist()
    unique_folds = sorted(np.unique(folds))

    method_names = [
        "base",
        "A_soft_repulsion",
        "B_sinkhorn_1side_tuned",
        "B_sinkhorn_1side_soft",
        "B_sinkhorn_equality",
        "C_context_reranker_no_eq",
    ]
    bacc_scores: dict[str, list[float]] = {m: [] for m in method_names}
    ll_scores: dict[str, list[float]] = {m: [] for m in method_names}

    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)
        seed_y: list[np.ndarray] = []
        seed_preds: dict[str, list[np.ndarray]] = {m: [] for m in method_names}

        for fi, f in enumerate(unique_folds):
            val_idx = np.flatnonzero(folds == f)
            perm_c = rng.permutation(NUM_CLASSES)
            drop_cls = set(perm_c[:n_drop_classes].tolist())
            dup_cls = set(perm_c[n_drop_classes : n_drop_classes + n_dup_classes].tolist())

            sel_list: list[int] = []
            for idx in val_idx:
                c = int(y[idx])
                if c in drop_cls and rng.random() < dup_frac:
                    continue
                sel_list.append(int(idx))
                if c in dup_cls and rng.random() < dup_frac:
                    sel_list.append(int(idx))
            sub_idx = np.array(sel_list, dtype=np.int64)
            sub_texts = [texts[i] for i in sub_idx]
            sub_p = p_base[sub_idx]
            sub_y = y[sub_idx]
            sub_w = words[sub_idx]
            seed_y.append(sub_y)

            S = build_content_similarity(sub_texts, mode=sim_mode)
            cl_rerank, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=reranker_dthresh, sim_mode=sim_mode, sim_matrix=S
            )

            seed_preds["base"].append(sub_p)

            rcfg = repulsion_cfgs[fi]
            W_a = build_soft_neighbor_graph(
                S, thresh=rcfg["thresh"], power=rcfg["power"], topk=17, row_normalize=rcfg["row_normalize"]
            )
            seed_preds["A_soft_repulsion"].append(
                apply_soft_repulsion(sub_p, W_a, beta=rcfg["beta"], eps=rcfg["eps"], mode=rcfg["mode"], n_iters=rcfg["n_iters"])
            )

            b1 = sinkhorn_1side_cfgs[fi]
            cl_b1, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=b1["distance_threshold"], sim_mode=sim_mode, sim_matrix=S
            )
            seed_preds["B_sinkhorn_1side_tuned"].append(
                apply_damped_sinkhorn(sub_p, cl_b1, alpha=b1["alpha"], tau=b1["tau"], slack=b1["slack"], one_sided=True)
            )
            seed_preds["B_sinkhorn_1side_soft"].append(
                apply_damped_sinkhorn(sub_p, cl_b1, alpha=0.75, tau=0.85, slack=1.20, one_sided=True)
            )

            beq = sinkhorn_eq_cfgs[fi]
            cl_beq, _ = cluster_passages_unsupervised(
                sub_texts, distance_threshold=beq["distance_threshold"], sim_mode=sim_mode, sim_matrix=S
            )
            seed_preds["B_sinkhorn_equality"].append(
                apply_damped_sinkhorn(sub_p, cl_beq, alpha=beq["alpha"], tau=beq["tau"], slack=beq["slack"], one_sided=False)
            )

            X_ctx = extract_cluster_context_features(sub_p, S, cl_rerank, sub_w)
            keep_cols = [i for i, nm in enumerate(CLUSTER_CONTEXT_FEATURE_NAMES) if nm != "sinkhorn_eq_logp_delta"]
            seed_preds["C_context_reranker_no_eq"].append(
                reranker_no_eq_models[fi].predict_proba(X_ctx[:, :, keep_cols])
            )

        y_all = np.concatenate(seed_y)
        for m in method_names:
            p_all = np.vstack(seed_preds[m])
            bacc_scores[m].append(float(balanced_accuracy_score(y_all, p_all.argmax(1))))
            ll_scores[m].append(float(log_loss(y_all, p_all, labels=list(range(NUM_CLASSES)))))

    base_b = np.array(bacc_scores["base"])
    summary: dict[str, Any] = {
        "n_seeds": n_seeds,
        "n_drop_classes": n_drop_classes,
        "n_dup_classes": n_dup_classes,
        "dup_frac": dup_frac,
        "methods": {},
    }
    for m in method_names:
        arr = np.array(bacc_scores[m])
        delta = arr - base_b
        summary["methods"][m] = {
            "bacc_mean": round(float(arr.mean()), 5),
            "bacc_std": round(float(arr.std()), 5),
            "delta_bacc_mean": round(float(delta.mean()), 5),
            "delta_bacc_min": round(float(delta.min()), 5),
            "delta_bacc_max": round(float(delta.max()), 5),
            "win_rate": round(float((delta > 0).mean()), 3),
            "ll_mean": round(float(np.mean(ll_scores[m])), 5),
        }
    return summary


@dataclass
class TestTimeClusterPostprocessor:
    """Reusable test-time unsupervised prompt-clustering post-processor for Phase 3/4 inference.

    Usage:
        pp = TestTimeClusterPostprocessor(mode="sinkhorn_1side", alpha=0.85, tau=0.80, slack=1.10)
        test_probs_pp = pp.transform(test_texts, test_probs, test_words)
    """

    mode: str = "sinkhorn_1side"  # "sinkhorn_1side" | "soft_repulsion" | "context_reranker_no_eq"
    sim_mode: str = "tfidf_snn2"
    distance_threshold: float = 0.75
    alpha: float = 0.85
    tau: float = 0.80
    slack: float = 1.10
    beta: float = 1.20
    repulsion_thresh: float = 0.15
    reranker_model_: SharedConditionalLogit | None = None

    def fit(self, df: pd.DataFrame, oof_probs: np.ndarray, l2: float = 25.0) -> "TestTimeClusterPostprocessor":
        """Fit shared-parameter context reranker on OOF folds (only needed for context_reranker_no_eq)."""
        if self.mode != "context_reranker_no_eq":
            return self
        folds = df["fold"].to_numpy()
        texts = df["text"].astype(str).tolist()
        words = df["words"].to_numpy(dtype=np.float64)
        y = df["label"].to_numpy(dtype=np.int64)
        p_base = _normalize_probs(oof_probs)
        keep_cols = [i for i, nm in enumerate(CLUSTER_CONTEXT_FEATURE_NAMES) if nm != "sinkhorn_eq_logp_delta"]
        X_list, y_list = [], []
        for f in sorted(np.unique(folds)):
            idx = np.flatnonzero(folds == f)
            ftexts = [texts[i] for i in idx]
            cl, S = cluster_passages_unsupervised(
                ftexts, distance_threshold=self.distance_threshold, sim_mode=self.sim_mode
            )
            Xf = extract_cluster_context_features(p_base[idx], S, cl, words[idx])[:, :, keep_cols]
            X_list.append(Xf)
            y_list.append(y[idx])
        self.reranker_model_ = SharedConditionalLogit(l2=l2, residual_col=0).fit(
            np.concatenate(X_list, axis=0), np.concatenate(y_list, axis=0)
        )
        return self

    def transform(
        self,
        texts: Sequence[str],
        probs: np.ndarray,
        words: np.ndarray | None = None,
    ) -> np.ndarray:
        p = _normalize_probs(probs)
        if len(texts) < 6:
            return p
        cl, S = cluster_passages_unsupervised(
            texts, distance_threshold=self.distance_threshold, sim_mode=self.sim_mode
        )
        if self.mode == "soft_repulsion":
            W = build_soft_neighbor_graph(S, thresh=self.repulsion_thresh, power=1.0, topk=17)
            return apply_soft_repulsion(p, W, beta=self.beta, eps=0.15, mode="log_ratio", n_iters=1)
        if self.mode == "context_reranker_no_eq":
            assert self.reranker_model_ is not None, "Call .fit(df, oof_probs) first for context_reranker_no_eq"
            if words is None:
                words = np.array([len(str(t).split()) for t in texts], dtype=np.float64)
            keep_cols = [i for i, nm in enumerate(CLUSTER_CONTEXT_FEATURE_NAMES) if nm != "sinkhorn_eq_logp_delta"]
            X = extract_cluster_context_features(p, S, cl, words)[:, :, keep_cols]
            return self.reranker_model_.predict_proba(X)
        return apply_damped_sinkhorn(p, cl, alpha=self.alpha, tau=self.tau, slack=self.slack, one_sided=True)
