"""Post-Assignment (PA) evaluation, paired prompt-level bootstrap, and frozen Panel-Val split.

Primary gate for all model/data/architecture decisions (Phase A1):
- Evaluates every model on calibrated Post-Assignment balanced accuracy (PA) using
  strictly unsupervised per-fold prompt clustering (tfidf_snn2) — both One-Sided
  Damped Sinkhorn and Exact Equality Hungarian.
- Uses vectorized paired prompt-level bootstrap (resampling whole panels with
  replacement) to report honest standard errors, 95% CIs, and p-values.
- Builds and loads the frozen 300-panel (5,400-row) Panel-Val holdout carved from
  clean 18-model pool panels, guaranteeing zero prompt overlap with future training pools.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from .config import FAMILY_MAP, MODELS, NUM_CLASSES, PROCESSED_DIR, SIBLING_GROUPS
from .eval import _normalize_probs, evaluate_oof
from .postprocess import (
    _fit_temperature,
    apply_damped_sinkhorn,
    cluster_passages_unsupervised,
    evaluate_clustering_diagnostics,
)

PANEL_VAL_PATH = PROCESSED_DIR / "panel_val.parquet"
PANEL_VAL_PROMPTS_PATH = PROCESSED_DIR / "panel_val_excluded_prompts.json"
PANEL_VAL_HASHES_PATH = PROCESSED_DIR / "panel_val_excluded_hashes.npy"
POOL_NOVAL_PATH = PROCESSED_DIR / "pool_full_clean_t1t2_noval.parquet"

_CLI_HARNESS_SOURCES = {
    "ystsuji/ntl-stage1-pool-union-meta:openai_codex_gen",
    "ystsuji/ntl-stage1-pool-union-meta:claude_code_gen",
}


def text_sha1(s: str) -> str:
    return hashlib.sha1(str(s).strip().encode("utf-8", errors="ignore")).hexdigest()


def calibrate_probs_nested(probs: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Out-of-fold temperature scaling so every model enters PA decoding fairly calibrated."""
    p = _normalize_probs(probs)
    lp = np.log(p)
    out = np.zeros_like(p)
    temps: list[float] = []
    for f in np.unique(folds):
        trn = folds != f
        val = folds == f
        t = _fit_temperature(p[trn], y[trn])
        temps.append(float(t))
        out[val] = softmax(lp[val] / max(t, 1e-4), axis=1)
    return _normalize_probs(out), temps


def get_fold_unsupervised_clusters(
    df: pd.DataFrame,
    sim_mode: str = "tfidf_snn2",
    distance_threshold: float = 0.78,
    linkage: str = "average",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Cluster each fold independently using unsupervised content similarity (zero prompt_id)."""
    n = len(df)
    global_cids = np.full(n, -1, dtype=np.int64)
    folds = df["fold"].to_numpy() if "fold" in df.columns else np.zeros(n, dtype=np.int64)
    offset = 0
    fold_stats = []
    for f in sorted(np.unique(folds)):
        idx = np.flatnonzero(folds == f)
        texts = df.iloc[idx]["text"].astype(str).tolist()
        cids, _ = cluster_passages_unsupervised(
            texts,
            distance_threshold=distance_threshold,
            linkage=linkage,
            sim_mode=sim_mode,
        )
        uniq = np.unique(cids)
        remap = {int(c): offset + i for i, c in enumerate(uniq)}
        mapped = np.array([remap[int(c)] for c in cids], dtype=np.int64)
        global_cids[idx] = mapped
        offset += len(uniq)
        if "prompt_id" in df.columns:
            diag = evaluate_clustering_diagnostics(mapped, df.iloc[idx]["prompt_id"].to_numpy())
            fold_stats.append(diag)

    summary = {}
    if fold_stats:
        for k in ("ari", "v_measure", "purity", "n_pred_clusters", "n_true_prompts"):
            if k in fold_stats[0]:
                summary[k] = float(np.mean([s[k] for s in fold_stats]))
    return global_cids, summary


def decode_hungarian_eq(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    min_cluster_size: int = 3,
) -> np.ndarray:
    """Exact linear-sum-assignment (1-to-1 permutation) per cluster maximizing sum log-prob.

    For clusters with K <= 18, solves exact rectangular Hungarian assignment.
    For rare over-merged clusters with K > 18, assigns the best 18 rows 1-to-1
    and repeats on remaining rows so every row receives a valid class.
    """
    p = _normalize_probs(probs)
    lp = np.log(p)
    preds = np.argmax(lp, axis=1).astype(np.int64)
    cl = np.asarray(cluster_ids)

    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        K = len(idx)
        if K < min_cluster_size:
            continue
        rem = list(idx)
        while len(rem) >= min_cluster_size:
            sub_lp = lp[rem]
            if len(rem) <= NUM_CLASSES:
                r_ind, c_ind = linear_sum_assignment(-sub_lp)
                for r, c in zip(r_ind, c_ind):
                    preds[rem[r]] = int(c)
                rem = []
            else:
                # K > 18: rectangular assignment matches the optimal 18 rows to all 18 classes
                r_ind, c_ind = linear_sum_assignment(-sub_lp)
                matched = set()
                for r, c in zip(r_ind, c_ind):
                    preds[rem[r]] = int(c)
                    matched.add(int(r))
                rem = [rem[i] for i in range(len(rem)) if i not in matched]
        for i in rem:
            preds[i] = int(np.argmax(lp[i]))
    return preds


def decode_sinkhorn_1side(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    alpha: float = 0.85,
    tau: float = 0.80,
    slack: float = 1.02,
    n_iters: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """One-sided damped Sinkhorn returning (adjusted_probs, preds)."""
    adj = apply_damped_sinkhorn(
        probs,
        cluster_ids,
        alpha=alpha,
        tau=tau,
        slack=slack,
        one_sided=True,
        n_iters=n_iters,
    )
    return adj, np.argmax(adj, axis=1).astype(np.int64)


def _panel_bacc_matrix(
    y_true: np.ndarray,
    preds: np.ndarray,
    panel_indices: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute per-panel (M, C) correct-count and total-count matrices for O(B*M*C) bootstrap."""
    M = len(panel_indices)
    corr = np.zeros((M, NUM_CLASSES), dtype=np.float64)
    tot = np.zeros((M, NUM_CLASSES), dtype=np.float64)
    for m, idx in enumerate(panel_indices):
        yt = y_true[idx]
        yp = preds[idx]
        for c in range(NUM_CLASSES):
            mask = yt == c
            cnt = int(mask.sum())
            if cnt:
                tot[m, c] = cnt
                corr[m, c] = float((yp[mask] == c).sum())
    return corr, tot


def _bacc_from_counts(corr_sum: np.ndarray, tot_sum: np.ndarray) -> np.ndarray:
    """Compute balanced accuracy for each bootstrap replicate (B, C) -> (B,)."""
    valid = tot_sum > 0
    rec = np.divide(corr_sum, np.where(valid, tot_sum, 1.0))
    return np.sum(np.where(valid, rec, 0.0), axis=1) / np.maximum(valid.sum(axis=1), 1)


def prompt_bootstrap_se(
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    preds: np.ndarray,
    n_boot: int = 3000,
    seed: int = 42,
) -> dict[str, float]:
    """Single-model prompt-level bootstrap SE & 95% CI on balanced accuracy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    uniq_p = np.unique(prompt_ids)
    panel_idx = [np.flatnonzero(prompt_ids == p) for p in uniq_p]
    M = len(panel_idx)
    corr, tot = _panel_bacc_matrix(y_true, preds, panel_idx)
    point = float(balanced_accuracy_score(y_true, preds))

    rng = np.random.default_rng(seed)
    # Chunk bootstrap draws to keep memory tiny
    vals = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(s + chunk, n_boot)
        draw = rng.integers(0, M, size=(e - s, M))
        # Count weights per panel for fast matmul: (B_chunk, M)
        W = np.zeros((e - s, M), dtype=np.float64)
        np.add.at(W, (np.arange(e - s)[:, None], draw), 1.0)
        vals[s:e] = _bacc_from_counts(W @ corr, W @ tot)

    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "bacc": round(point, 5),
        "se": round(float(vals.std(ddof=1)), 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "n_panels": int(M),
    }


def paired_prompt_bootstrap(
    y_true: np.ndarray,
    prompt_ids: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    probs_a: np.ndarray | None = None,
    probs_b: np.ndarray | None = None,
    n_boot: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired prompt-level bootstrap comparing model B minus model A.

    Returns exact point estimates, delta = B - A, paired SE, 95% CI, z-score,
    one-sided p-value P(delta <= 0), and optional paired log-loss delta.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    pred_a = np.asarray(pred_a, dtype=np.int64)
    pred_b = np.asarray(pred_b, dtype=np.int64)
    uniq_p = np.unique(prompt_ids)
    panel_idx = [np.flatnonzero(prompt_ids == p) for p in uniq_p]
    M = len(panel_idx)

    corr_a, tot_a = _panel_bacc_matrix(y_true, pred_a, panel_idx)
    corr_b, tot_b = _panel_bacc_matrix(y_true, pred_b, panel_idx)
    pt_a = float(balanced_accuracy_score(y_true, pred_a))
    pt_b = float(balanced_accuracy_score(y_true, pred_b))
    pt_delta = pt_b - pt_a

    has_ll = probs_a is not None and probs_b is not None
    if has_ll:
        pa = _normalize_probs(probs_a)
        pb = _normalize_probs(probs_b)
        nll_a = -np.log(pa[np.arange(len(y_true)), y_true])
        nll_b = -np.log(pb[np.arange(len(y_true)), y_true])
        panel_nll_diff = np.array([(nll_b[idx] - nll_a[idx]).sum() for idx in panel_idx], dtype=np.float64)
        panel_cnt = np.array([len(idx) for idx in panel_idx], dtype=np.float64)
        ll_a = float(nll_a.mean())
        ll_b = float(nll_b.mean())
        ll_deltas = np.empty(n_boot, dtype=np.float64)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for s in range(0, n_boot, chunk):
        e = min(s + chunk, n_boot)
        draw = rng.integers(0, M, size=(e - s, M))
        W = np.zeros((e - s, M), dtype=np.float64)
        np.add.at(W, (np.arange(e - s)[:, None], draw), 1.0)
        tot_w = W @ tot_a
        ba = _bacc_from_counts(W @ corr_a, tot_w)
        bb = _bacc_from_counts(W @ corr_b, tot_w)
        deltas[s:e] = bb - ba
        if has_ll:
            ll_deltas[s:e] = (W @ panel_nll_diff) / np.maximum(W @ panel_cnt, 1.0)

    se = float(deltas.std(ddof=1))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_one = float(np.mean(deltas <= 0.0))
    p_two = float(2.0 * min(p_one, 1.0 - p_one))
    res: dict[str, Any] = {
        "bacc_a": round(pt_a, 5),
        "bacc_b": round(pt_b, 5),
        "delta": round(pt_delta, 5),
        "se_delta": round(se, 5),
        "ci95_lo": round(float(lo), 5),
        "ci95_hi": round(float(hi), 5),
        "ci_half_width": round(float(0.5 * (hi - lo)), 5),
        "z_score": round(float(pt_delta / max(se, 1e-9)), 2),
        "p_one_sided_b_gt_a": round(p_one, 4),
        "p_two_sided": round(p_two, 4),
        "n_panels": int(M),
    }
    if has_ll:
        ll_se = float(ll_deltas.std(ddof=1))
        ll_lo, ll_hi = np.percentile(ll_deltas, [2.5, 97.5])
        res["ll_a"] = round(ll_a, 5)
        res["ll_b"] = round(ll_b, 5)
        res["ll_delta"] = round(ll_b - ll_a, 5)
        res["ll_se_delta"] = round(ll_se, 5)
        res["ll_ci95"] = [round(float(ll_lo), 5), round(float(ll_hi), 5)]
    return res


def _sibling_recalls(y_true: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    out = {}
    for cname, mnames in SIBLING_GROUPS.items():
        cids = [MODELS.index(m) for m in mnames]
        recs = []
        for c in cids:
            mask = y_true == c
            if mask.any():
                recs.append(float((preds[mask] == c).mean()))
        out[cname] = round(float(np.mean(recs)), 4) if recs else 0.0
    return out


def evaluate_pa_full(
    probs: np.ndarray,
    df: pd.DataFrame,
    unsup_clusters: np.ndarray | None = None,
    calibrate_nested: bool = True,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Comprehensive pre-assignment + post-assignment (PA) evaluation on a panel DataFrame."""
    y = df["label"].to_numpy(dtype=np.int64)
    prompt_ids = df["prompt_id"].to_numpy()
    p_raw = _normalize_probs(probs)

    if calibrate_nested and "fold" in df.columns:
        p_cal, temps = calibrate_probs_nested(p_raw, y, df["fold"].to_numpy())
    else:
        t = _fit_temperature(p_raw, y)
        p_cal = _normalize_probs(softmax(np.log(p_raw) / max(t, 1e-4), axis=1))
        temps = [float(t)]

    if unsup_clusters is None:
        unsup_clusters, _ = get_fold_unsupervised_clusters(df)

    pre_preds = np.argmax(p_cal, axis=1)
    sink_probs, sink_preds = decode_sinkhorn_1side(p_cal, unsup_clusters)
    hung_preds = decode_hungarian_eq(p_cal, unsup_clusters)
    oracle_hung_preds = decode_hungarian_eq(p_cal, prompt_ids)

    fam_y = np.array([FAMILY_MAP[MODELS[c]] for c in y])
    fam_pre = np.array([FAMILY_MAP[MODELS[c]] for c in pre_preds])
    fam_hung = np.array([FAMILY_MAP[MODELS[c]] for c in hung_preds])

    pre_boot = prompt_bootstrap_se(y, prompt_ids, pre_preds, n_boot=n_boot)
    sink_boot = prompt_bootstrap_se(y, prompt_ids, sink_preds, n_boot=n_boot)
    hung_boot = prompt_bootstrap_se(y, prompt_ids, hung_preds, n_boot=n_boot)

    return {
        "pre_bacc": pre_boot["bacc"],
        "pre_se": pre_boot["se"],
        "raw_ll": round(float(log_loss(y, p_raw, labels=list(range(NUM_CLASSES)))), 5),
        "cal_ll": round(float(log_loss(y, p_cal, labels=list(range(NUM_CLASSES)))), 5),
        "mean_temp": round(float(np.mean(temps)), 4),
        "fam_pre_bacc": round(float(balanced_accuracy_score(fam_y, fam_pre)), 5),
        "pa_sinkhorn_bacc": sink_boot["bacc"],
        "pa_sinkhorn_se": sink_boot["se"],
        "pa_sinkhorn_ll": round(float(log_loss(y, sink_probs, labels=list(range(NUM_CLASSES)))), 5),
        "pa_hungarian_bacc": hung_boot["bacc"],
        "pa_hungarian_se": hung_boot["se"],
        "pa_hungarian_oracle": round(float(balanced_accuracy_score(y, oracle_hung_preds)), 5),
        "fam_pa_hungarian": round(float(balanced_accuracy_score(fam_y, fam_hung)), 5),
        "pre_siblings": _sibling_recalls(y, pre_preds),
        "pa_hungarian_siblings": _sibling_recalls(y, hung_preds),
        "pa_sinkhorn_siblings": _sibling_recalls(y, sink_preds),
    }


def _row_structural_host_score(df: pd.DataFrame) -> np.ndarray:
    """Zero-train-label structural host-likeness score for Panel-Val selection.

    Checks host format properties (no train labels or host_sim used):
    - Starts with uppercase ASCII letter
    - Ends with '.'
    - Word count in host range [36, 275] (peak around 60-180)
    - Not from CLI harness sources (codex / claude_code)
    """
    texts = df["text"].astype(str)
    starts_cap = texts.str.match(r"^[A-Z]").to_numpy(dtype=np.float64)
    ends_dot = texts.str.rstrip().str.endswith(".").to_numpy(dtype=np.float64)
    words = df["words"].to_numpy(dtype=np.float64)
    in_range = ((words >= 36) & (words <= 275)).astype(np.float64)
    # Soft preference for typical host length window [55, 200]
    in_core = ((words >= 55) & (words <= 200)).astype(np.float64)
    not_cli = (~df["source"].isin(_CLI_HARNESS_SOURCES)).to_numpy(dtype=np.float64)
    return 1.5 * starts_cap + 1.5 * ends_dot + 1.0 * in_range + 0.5 * in_core + 1.5 * not_cli


def build_panel_val(n_panels: int = 300, seed: int = 42, force: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Carve frozen Panel-Val (300 complete 18-model panels = 5,400 rows) from clean pool_scored.

    Also writes:
    - panel_val_excluded_prompts.json (all 300 held-out prompt_canon strings)
    - panel_val_excluded_hashes.npy (SHA1 hashes of ALL rows belonging to those 300 prompts)
    - pool_full_clean_t1t2_noval.parquet (clean+T1+T2 pool strictly excluding all 300 prompts)
    """
    if PANEL_VAL_PATH.exists() and POOL_NOVAL_PATH.exists() and not force:
        pv = pd.read_parquet(PANEL_VAL_PATH)
        with open(PANEL_VAL_PROMPTS_PATH) as f:
            meta = json.load(f)
        return pv, meta

    scored = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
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
        bad_r = is_kimi & scored["gen_reasoning"].astype(str).str.lower().isin(["low", "none", "off", "minimal"])
        mask &= ~bad_r

    clean_op = scored.loc[mask].copy().reset_index(drop=True)
    clean_op["struct_score"] = _row_structural_host_score(clean_op)

    # Identify all prompts containing all 18 models
    pstats = clean_op.groupby("prompt_canon").agg(
        n_models=("label", "nunique"),
        n_rows=("label", "size"),
        mean_struct=("struct_score", "mean"),
        n_sources=("source", "nunique"),
    )
    complete = pstats[pstats["n_models"] == NUM_CLASSES].copy()
    if len(complete) < n_panels:
        raise ValueError(f"Only {len(complete)} complete 18-model panels available, requested {n_panels}")

    # Deterministic tie-breaking jitter so selection is reproducible & structurally host-like
    rng = np.random.default_rng(seed)
    complete["rank_score"] = complete["mean_struct"] + 0.05 * np.minimum(complete["n_sources"], 8) + rng.uniform(0, 1e-4, len(complete))
    selected_prompts = complete.sort_values("rank_score", ascending=False).head(n_panels).index.tolist()
    selected_set = set(selected_prompts)

    # Pick exactly 1 best structural-host-like row per (prompt_canon, label)
    cand = clean_op[clean_op["prompt_canon"].isin(selected_set)].copy()
    cand["tie"] = rng.uniform(0, 1e-6, len(cand))
    cand = cand.sort_values(["prompt_canon", "label", "struct_score", "tie"], ascending=[True, True, False, False])
    pv = cand.drop_duplicates(subset=["prompt_canon", "label"], keep="first").copy()

    # Assign deterministic prompt_id & 5 evaluation batches (60 panels each, mimicking test/fold sizes)
    prompt_to_id = {p: f"pv_{i:04d}" for i, p in enumerate(selected_prompts)}
    pv["prompt_id"] = pv["prompt_canon"].map(prompt_to_id)
    prompt_to_fold = {p: i % 5 for i, p in enumerate(selected_prompts)}
    pv["fold"] = pv["prompt_canon"].map(prompt_to_fold).astype(np.int64)
    pv = pv[["prompt_id", "prompt_canon", "text", "model", "label", "source", "words", "fold"]].reset_index(drop=True)
    assert len(pv) == n_panels * NUM_CLASSES, f"Expected {n_panels * NUM_CLASSES}, got {len(pv)}"

    # Collect ALL hashes from ALL rows of those 300 prompts (not just the 18 chosen rows!)
    all_holdout_rows = scored[scored["prompt_canon"].isin(selected_set)]
    excluded_hashes = sorted({text_sha1(t) for t in all_holdout_rows["text"].astype(str).tolist()})
    excluded_hash_set = set(excluded_hashes)

    # Build pool_full_clean_t1t2_noval.parquet excluding EVERY row from those 300 prompts
    extra = pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet")[["text", "model", "label", "source", "words"]].copy()
    op_noval = clean_op[~clean_op["prompt_canon"].isin(selected_set)][["text", "model", "label", "source", "words"]].copy()
    extra_hashes = [text_sha1(t) for t in extra["text"].astype(str).tolist()]
    extra_keep = [h not in excluded_hash_set for h in extra_hashes]
    extra_noval = extra.loc[extra_keep].copy()

    pool_noval = pd.concat([op_noval, extra_noval], ignore_index=True)
    counts = pool_noval["label"].value_counts().to_dict()
    inv_w = pool_noval["label"].map(lambda c: (len(pool_noval) / NUM_CLASSES) / counts[c]).astype("float32")
    pool_noval["sample_weight"] = inv_w / inv_w.mean()
    pool_noval = pool_noval.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    pv.to_parquet(PANEL_VAL_PATH, index=False)
    pool_noval.to_parquet(POOL_NOVAL_PATH, index=False)
    np.save(PANEL_VAL_HASHES_PATH, np.array(excluded_hashes, dtype="U40"))
    meta = {
        "n_panels": int(n_panels),
        "n_rows": int(len(pv)),
        "total_excluded_pool_rows": int(len(all_holdout_rows)),
        "extra_rows_excluded_by_hash": int(len(extra) - len(extra_noval)),
        "pool_noval_rows": int(len(pool_noval)),
        "excluded_prompts": selected_prompts,
        "source_counts_top10": pv["source"].value_counts().head(10).to_dict(),
    }
    with open(PANEL_VAL_PROMPTS_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    return pv, meta


def load_panel_val() -> pd.DataFrame:
    if not PANEL_VAL_PATH.exists():
        pv, _ = build_panel_val()
        return pv
    return pd.read_parquet(PANEL_VAL_PATH)
