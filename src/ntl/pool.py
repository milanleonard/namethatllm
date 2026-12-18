"""Open Pool deduplication, per-model adversarial validation, curation, and sampling utilities."""
from __future__ import annotations

import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from .config import MODEL_TO_IDX, MODELS, NUM_CLASSES, OPENPOOL_DIR, PROCESSED_DIR
from .folds import load_folds

POOL_SCORED_PATH = PROCESSED_DIR / "pool_scored.parquet"
POOL_DEV10_PATH = PROCESSED_DIR / "pool_dev10.parquet"
POOL_DEV10_RANDOM_PATH = PROCESSED_DIR / "pool_dev10_random.parquet"
POOL_REPORT_PATH = PROCESSED_DIR / "pool_curation_report.json"

_WS_RE = re.compile(r"\s+")

# Known corrupted / quantized / text-edited / off-protocol filters from openpool metadata audit
BAD_ROUTES = frozenset({
    "modal_llamacpp_UD-IQ3_XXS",  # 3-bit quantized local GGUF
})
BAD_REASONING_RAW = frozenset({
    "mt2",   # multi-turn rewrite prompt, not single-turn host generation
    "calm",  # temp 0.3 + custom system prompt
})
# adurey explicitly ran post-processing replacing Gemini em-dashes with commas
POST_EDITED_SOURCE_LABS = frozenset({
    ("adurey/ntl-proxy-gen-20261031", "google"),
})

MIN_WORDS = 35
MAX_WORDS = 280


def normalize_text(text: str) -> str:
    """Collapse all whitespace runs to a single space and strip ends."""
    return _WS_RE.sub(" ", str(text).strip())


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()


def deduplicate_pool(
    pool_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Strictly deduplicate openpool against train.csv and within itself.

    Checks both exact text hash and whitespace-normalized text hash.
    Verifies all labels map cleanly to `ntl.config.MODELS` (int 0..17).
    """
    if train_df is None:
        train_df = load_folds()

    n_raw = len(pool_df)
    df = pool_df.copy()

    # Validate model names
    unknown_models = sorted(set(df["model"].unique()) - set(MODELS))
    if unknown_models:
        raise ValueError(f"Unknown models in openpool: {unknown_models}")

    df["text"] = df["text"].astype(str)
    train_texts = train_df["text"].astype(str)

    train_exact_hashes = set(train_texts.map(_sha256))
    train_norm_hashes = set(train_texts.map(lambda s: _sha256(normalize_text(s))))

    pool_exact_hashes = df["text"].map(_sha256)
    pool_norm_hashes = df["text"].map(lambda s: _sha256(normalize_text(s)))

    mask_train_exact = pool_exact_hashes.isin(train_exact_hashes)
    mask_train_norm = (~mask_train_exact) & pool_norm_hashes.isin(train_norm_hashes)
    n_train_exact = int(mask_train_exact.sum())
    n_train_norm = int(mask_train_norm.sum())

    keep = ~(mask_train_exact | mask_train_norm)
    df = df.loc[keep].reset_index(drop=True)
    pool_exact_hashes = pool_exact_hashes.loc[keep].reset_index(drop=True)
    pool_norm_hashes = pool_norm_hashes.loc[keep].reset_index(drop=True)

    # Deduplicate internally (exact then whitespace-normalized)
    dup_exact = pool_exact_hashes.duplicated(keep="first")
    n_dup_exact = int(dup_exact.sum())
    df = df.loc[~dup_exact].reset_index(drop=True)
    pool_norm_hashes = pool_norm_hashes.loc[~dup_exact].reset_index(drop=True)

    dup_norm = pool_norm_hashes.duplicated(keep="first")
    n_dup_norm = int(dup_norm.sum())
    df = df.loc[~dup_norm].reset_index(drop=True)

    # Canonical columns
    df["label"] = df["model"].map(MODEL_TO_IDX).astype("int64")
    df["words"] = df["text"].str.split().str.len().astype("int32")
    df["source"] = df["source_dataset"].astype(str)

    # Final verification assertions
    final_exact = set(df["text"].map(_sha256))
    final_norm = set(df["text"].map(lambda s: _sha256(normalize_text(s))))
    assert len(final_exact & train_exact_hashes) == 0, "Exact train leak detected!"
    assert len(final_norm & train_norm_hashes) == 0, "Normalized train leak detected!"
    assert len(final_exact) == len(df), "Internal exact duplicates remain!"
    assert len(final_norm) == len(df), "Internal normalized duplicates remain!"
    assert set(df["label"].unique()) == set(range(NUM_CLASSES)), "Missing classes after dedup!"

    stats = {
        "rows_before_dedup": n_raw,
        "dropped_train_exact": n_train_exact,
        "dropped_train_norm": n_train_norm,
        "dropped_internal_exact": n_dup_exact,
        "dropped_internal_norm": n_dup_norm,
        "rows_after_dedup": len(df),
    }
    return df, stats


def _fit_one_model_adversarial(args: tuple[Any, ...]) -> dict[str, Any]:
    """Worker: 5-fold adversarial validator (host train vs openpool) for one model."""
    # Prevent BLAS/OMP thread oversubscription inside multiprocessing workers
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    (
        model_name,
        host_texts,
        host_folds,
        pool_indices,
        pool_texts,
        pool_groups,
        C,
        char_max_features,
        word_max_features,
    ) = args

    n_host = len(host_texts)
    n_pool = len(pool_texts)

    # Group pool rows into 5 folds by prompt_canon so identical prompts don't leak across adv folds
    gkf = GroupKFold(n_splits=5)
    pool_folds = np.zeros(n_pool, dtype=np.int32)
    for f, (_, val_idx) in enumerate(gkf.split(np.zeros(n_pool), groups=pool_groups)):
        pool_folds[val_idx] = f

    all_texts = host_texts + pool_texts
    y = np.concatenate([np.ones(n_host, dtype=np.int32), np.zeros(n_pool, dtype=np.int32)])
    folds = np.concatenate([host_folds.astype(np.int32), pool_folds])

    oof_logit = np.zeros(len(y), dtype=np.float64)
    oof_raw_prob = np.zeros(len(y), dtype=np.float64)

    for f in range(5):
        trn = folds != f
        val = folds == f
        trn_texts = [all_texts[i] for i in np.flatnonzero(trn)]
        val_texts = [all_texts[i] for i in np.flatnonzero(val)]

        v_char = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            max_features=char_max_features,
            sublinear_tf=True,
            lowercase=False,
            min_df=2,
            dtype=np.float32,
        )
        v_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=word_max_features,
            sublinear_tf=True,
            lowercase=False,
            min_df=2,
            token_pattern=r"(?u)\b\w+\b|[^\w\s]",
            dtype=np.float32,
        )
        X_trn = hstack([v_char.fit_transform(trn_texts), v_word.fit_transform(trn_texts)]).tocsr()
        X_val = hstack([v_char.transform(val_texts), v_word.transform(val_texts)]).tocsr()

        clf = LogisticRegression(
            C=C,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        )
        clf.fit(X_trn, y[trn])
        oof_logit[val] = clf.decision_function(X_val)
        oof_raw_prob[val] = clf.predict_proba(X_val)[:, 1]

    # Out-of-fold Platt (sigmoid) calibration on balanced weights so probabilities are calibrated
    # under equal effective prior (0.5 host / 0.5 pool)
    oof_cal_prob = np.zeros(len(y), dtype=np.float64)
    for f in range(5):
        trn = folds != f
        val = folds == f
        cal = LogisticRegression(C=1e6, class_weight="balanced", solver="lbfgs", max_iter=500)
        cal.fit(oof_logit[trn].reshape(-1, 1), y[trn])
        oof_cal_prob[val] = cal.predict_proba(oof_logit[val].reshape(-1, 1))[:, 1]

    auc_raw = float(roc_auc_score(y, oof_logit))
    auc_cal = float(roc_auc_score(y, oof_cal_prob))

    host_cal_prob = oof_cal_prob[:n_host]
    pool_cal_prob = oof_cal_prob[n_host:]
    pool_logit = oof_logit[n_host:]

    # Rescale calibrated probability cleanly so mean(host_sim) == 1.0 per model
    mean_p = float(np.mean(pool_cal_prob))
    host_sim = pool_cal_prob / max(mean_p, 1e-12)

    # Effective sample size share: (sum w)^2 / (N * sum w^2)
    ess_share = float((host_sim.sum() ** 2) / (len(host_sim) * np.sum(host_sim ** 2)))

    return {
        "model": model_name,
        "pool_indices": pool_indices,
        "adv_logit": pool_logit.astype(np.float32),
        "adv_prob": pool_cal_prob.astype(np.float32),
        "host_sim": host_sim.astype(np.float32),
        "host_adv_prob": host_cal_prob.astype(np.float32),
        "n_host": n_host,
        "n_pool": n_pool,
        "auc_raw": round(auc_raw, 5),
        "auc_cal": round(auc_cal, 5),
        "mean_pool_prob": round(mean_p, 5),
        "mean_host_prob": round(float(np.mean(host_cal_prob)), 5),
        "ess_share": round(ess_share, 4),
        "sim_quantiles": {
            q_name: round(float(val), 4)
            for q_name, val in zip(
                ["q05", "q10", "q25", "q50", "q75", "q90", "q95", "max"],
                np.quantile(host_sim, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]),
            )
        },
    }


def run_adversarial_validation(
    pool_df: pd.DataFrame,
    train_df: pd.DataFrame | None = None,
    *,
    C: float = 1.0,
    char_max_features: int = 120_000,
    word_max_features: int = 80_000,
    n_jobs: int = 6,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run per-model 5-fold adversarial validation (host train vs openpool).

    Adds columns `adv_logit`, `adv_prob`, and `host_sim` (mean=1.0 per model) to a copy of `pool_df`.
    Returns `(scored_df, adv_report)`.
    """
    if train_df is None:
        train_df = load_folds()

    tasks = []
    for m in MODELS:
        hm = train_df[train_df["model"] == m]
        pm = pool_df[pool_df["model"] == m]
        groups = pm["prompt_canon"].fillna("").astype(str).to_numpy()
        # Replace empty prompt_canon with unique row ids so they aren't lumped into one group
        empty = groups == ""
        if empty.any():
            groups = groups.copy()
            groups[empty] = pm["id"].astype(str).to_numpy()[empty]
        tasks.append(
            (
                m,
                hm["text"].astype(str).tolist(),
                hm["fold"].to_numpy(dtype=np.int32),
                pm.index.to_numpy(dtype=np.int64),
                pm["text"].astype(str).tolist(),
                groups,
                C,
                char_max_features,
                word_max_features,
            )
        )

    n_workers = max(1, min(n_jobs, len(tasks)))
    if n_workers == 1:
        results = [_fit_one_model_adversarial(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_fit_one_model_adversarial, tasks))

    df = pool_df.copy()
    df["adv_logit"] = np.nan
    df["adv_prob"] = np.nan
    df["host_sim"] = np.nan

    per_model_stats: dict[str, Any] = {}
    host_probs_by_model: dict[str, np.ndarray] = {}

    for res in results:
        idx = res["pool_indices"]
        df.loc[idx, "adv_logit"] = res["adv_logit"]
        df.loc[idx, "adv_prob"] = res["adv_prob"]
        df.loc[idx, "host_sim"] = res["host_sim"]
        host_probs_by_model[res["model"]] = res["host_adv_prob"]
        per_model_stats[res["model"]] = {
            k: v
            for k, v in res.items()
            if k not in ("pool_indices", "adv_logit", "adv_prob", "host_sim", "host_adv_prob")
        }

    assert df["host_sim"].notna().all(), "Missing host_sim values!"
    df["adv_logit"] = df["adv_logit"].astype(np.float32)
    df["adv_prob"] = df["adv_prob"].astype(np.float32)
    df["host_sim"] = df["host_sim"].astype(np.float32)

    # Compute per-source and per-(model, source, reasoning) mean host_sim & AUC vs host
    slice_reports = compute_slice_adversarial_stats(df, host_probs_by_model)

    adv_report = {
        "mean_model_auc": round(float(np.mean([v["auc_cal"] for v in per_model_stats.values()])), 5),
        "per_model": per_model_stats,
        **slice_reports,
    }
    return df, adv_report


def compute_slice_adversarial_stats(
    df: pd.DataFrame,
    host_probs_by_model: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute per-source, per-(model, source), and per-(model, source, reasoning) stats."""
    # 1. Per-source summary (across all models in that source)
    src_rows = []
    for src, g in df.groupby("source"):
        # Weighted average of per-model AUCs within this source
        aucs = []
        weights = []
        for m, gm in g.groupby("model"):
            hp = host_probs_by_model[m]
            pp = gm["adv_prob"].to_numpy()
            if len(pp) >= 5:
                y_s = np.concatenate([np.ones(len(hp)), np.zeros(len(pp))])
                p_s = np.concatenate([hp, pp])
                aucs.append(float(roc_auc_score(y_s, p_s)))
                weights.append(len(pp))
        w_auc = float(np.average(aucs, weights=weights)) if weights else np.nan
        src_rows.append(
            {
                "source": src,
                "passages": int(len(g)),
                "models": int(g["model"].nunique()),
                "mean_host_sim": round(float(g["host_sim"].mean()), 4),
                "median_host_sim": round(float(g["host_sim"].median()), 4),
                "mean_adv_auc": round(w_auc, 4) if not np.isnan(w_auc) else None,
                "mean_style_score": round(float(g["style_score"].mean()), 4) if "style_score" in g else None,
            }
        )
    src_rows.sort(key=lambda r: r["mean_host_sim"])

    # 2. Per-(model, source) summary
    ms_rows = []
    for (m, src), g in df.groupby(["model", "source"]):
        hp = host_probs_by_model[m]
        pp = g["adv_prob"].to_numpy()
        y_s = np.concatenate([np.ones(len(hp)), np.zeros(len(pp))])
        p_s = np.concatenate([hp, pp])
        auc = float(roc_auc_score(y_s, p_s))
        ms_rows.append(
            {
                "model": m,
                "source": src,
                "passages": int(len(g)),
                "mean_host_sim": round(float(g["host_sim"].mean()), 4),
                "adv_auc": round(auc, 4),
            }
        )
    ms_rows.sort(key=lambda r: r["mean_host_sim"])

    # 3. Per-(model, reasoning) summary
    mr_rows = []
    for (m, rsn), g in df.groupby(["model", "gen_reasoning"]):
        hp = host_probs_by_model[m]
        pp = g["adv_prob"].to_numpy()
        y_s = np.concatenate([np.ones(len(hp)), np.zeros(len(pp))])
        p_s = np.concatenate([hp, pp])
        auc = float(roc_auc_score(y_s, p_s))
        mr_rows.append(
            {
                "model": m,
                "gen_reasoning": rsn,
                "passages": int(len(g)),
                "mean_host_sim": round(float(g["host_sim"].mean()), 4),
                "adv_auc": round(auc, 4),
            }
        )
    mr_rows.sort(key=lambda r: (r["model"], -r["mean_host_sim"]))

    # 4. Per-(model, source, reasoning) summary (for cells with >= 25 rows)
    msr_rows = []
    for (m, src, rsn), g in df.groupby(["model", "source", "gen_reasoning"]):
        if len(g) < 25:
            continue
        hp = host_probs_by_model[m]
        pp = g["adv_prob"].to_numpy()
        y_s = np.concatenate([np.ones(len(hp)), np.zeros(len(pp))])
        p_s = np.concatenate([hp, pp])
        auc = float(roc_auc_score(y_s, p_s))
        msr_rows.append(
            {
                "model": m,
                "source": src,
                "gen_reasoning": rsn,
                "passages": int(len(g)),
                "mean_host_sim": round(float(g["host_sim"].mean()), 4),
                "adv_auc": round(auc, 4),
            }
        )
    msr_rows.sort(key=lambda r: r["mean_host_sim"])

    return {
        "per_source": src_rows,
        "per_model_source": ms_rows,
        "per_model_reasoning": mr_rows,
        "per_model_source_reasoning": msr_rows,
    }


def assign_curation_flags(
    df: pd.DataFrame,
    *,
    clean_cell_min_sim: float = 0.65,
    clean_row_min_sim: float = 0.40,
    hf_cell_min_sim: float = 0.85,
    hf_row_min_sim: float = 0.85,
    hf_min_per_class: int = 1800,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign `is_clean_v1` and `is_high_fidelity` boolean flags to scored openpool.

    `is_clean_v1`: removes protocol/quantized/post-edited/off-length rows, clearly degraded
    (model, source) cells, and bottom-tail off-distribution rows.
    `is_high_fidelity`: stricter subset of `is_clean_v1` focused on host-like cells and rows,
    guaranteeing at least `hf_min_per_class` rows per class (capped by `is_clean_v1` count).
    """
    out = df.copy()

    # 1. Structural & safety checks
    ok_len = (out["words"] >= MIN_WORDS) & (out["words"] <= MAX_WORDS)
    ok_flags = (
        ~out["flag_gemini37_routing_risk"].astype(bool)
        & ~out["flag_near_train_prompt"].astype(bool)
        & ~out["flag_train_prompt_regen"].astype(bool)
    )
    ok_route = ~out["gen_route"].isin(BAD_ROUTES)
    ok_rsn_raw = ~out["gen_reasoning_raw"].isin(BAD_REASONING_RAW)
    ok_not_edited = ~out.apply(lambda r: (r["source"], r["lab"]) in POST_EDITED_SOURCE_LABS, axis=1)

    # Known severely mismatched reasoning settings: kimi-k3 with reasoning explicitly off/low/other
    ok_kimi_rsn = ~((out["model"] == "kimi-k3") & out["gen_reasoning"].isin(["off", "low", "other"]))

    # Cell-level (model, source) mean host_sim (only penalize cells with >= 30 rows so tiny cells aren't noisy)
    cell_stats = out.groupby(["model", "source"])["host_sim"].agg(["size", "mean"]).reset_index()
    bad_clean_cells = set(
        zip(
            cell_stats.loc[(cell_stats["size"] >= 30) & (cell_stats["mean"] < clean_cell_min_sim), "model"],
            cell_stats.loc[(cell_stats["size"] >= 30) & (cell_stats["mean"] < clean_cell_min_sim), "source"],
        )
    )
    ok_clean_cell = ~pd.MultiIndex.from_frame(out[["model", "source"]]).isin(bad_clean_cells)

    is_clean = (
        ok_len
        & ok_flags
        & ok_route
        & ok_rsn_raw
        & ok_not_edited
        & ok_kimi_rsn
        & ok_clean_cell
        & (out["host_sim"] >= clean_row_min_sim)
    )
    out["is_clean_v1"] = is_clean.astype(bool)

    # 2. High-fidelity subset of is_clean_v1
    bad_hf_cells = set(
        zip(
            cell_stats.loc[(cell_stats["size"] >= 30) & (cell_stats["mean"] < hf_cell_min_sim), "model"],
            cell_stats.loc[(cell_stats["size"] >= 30) & (cell_stats["mean"] < hf_cell_min_sim), "source"],
        )
    )
    ok_hf_cell = ~pd.MultiIndex.from_frame(out[["model", "source"]]).isin(bad_hf_cells)

    is_hf = out["is_clean_v1"] & ok_hf_cell & (out["host_sim"] >= hf_row_min_sim)

    # Guarantee every class has at least `hf_min_per_class` rows (up to its is_clean_v1 count)
    # by relaxing threshold per-class only if needed (e.g. for smaller classes like qwen3.8-max)
    is_hf_arr = is_hf.to_numpy(dtype=bool).copy()
    per_class_thresholds: dict[str, float] = {}
    for m in MODELS:
        m_mask = (out["model"] == m).to_numpy()
        m_clean_idx = np.flatnonzero(m_mask & out["is_clean_v1"].to_numpy())
        m_hf_count = int(is_hf_arr[m_mask].sum())
        target = min(hf_min_per_class, len(m_clean_idx))
        if m_hf_count < target:
            # Take top `target` rows from is_clean_v1 by host_sim
            sims = out["host_sim"].to_numpy()[m_clean_idx]
            order = np.argsort(-sims)
            chosen = m_clean_idx[order[:target]]
            is_hf_arr[m_mask] = False
            is_hf_arr[chosen] = True
            per_class_thresholds[m] = round(float(sims[order[target - 1]]), 4)
        else:
            per_class_thresholds[m] = hf_row_min_sim

    out["is_high_fidelity"] = is_hf_arr

    summary = {
        "clean_cell_min_sim": clean_cell_min_sim,
        "clean_row_min_sim": clean_row_min_sim,
        "hf_cell_min_sim": hf_cell_min_sim,
        "hf_row_min_sim": hf_row_min_sim,
        "hf_min_per_class": hf_min_per_class,
        "dropped_bad_route": int((~ok_route).sum()),
        "dropped_bad_reasoning_raw": int((~ok_rsn_raw).sum()),
        "dropped_post_edited": int((~ok_not_edited).sum()),
        "dropped_kimi_bad_rsn": int((~ok_kimi_rsn).sum()),
        "bad_clean_cells": sorted([f"{m} :: {s}" for m, s in bad_clean_cells]),
        "bad_hf_cells_count": len(bad_hf_cells),
        "is_clean_v1_total": int(out["is_clean_v1"].sum()),
        "is_high_fidelity_total": int(out["is_high_fidelity"].sum()),
        "is_clean_v1_per_class": {m: int(out.loc[out["model"] == m, "is_clean_v1"].sum()) for m in MODELS},
        "is_high_fidelity_per_class": {m: int(out.loc[out["model"] == m, "is_high_fidelity"].sum()) for m in MODELS},
        "hf_effective_min_sim_per_class": per_class_thresholds,
    }
    return out, summary


def sample_dev_pool(
    df: pd.DataFrame,
    *,
    per_class: int = 1200,
    max_source_share: float = 0.35,
    use_match_weight: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample balanced curated dev pool (`per_class` x 18 classes).

    Prioritizes clean/high-fidelity rows by `host_sim` (with optional gentle typography
    alignment & panel diversity boost), enforcing:
      1. At most 1 row per `prompt_canon` per class (unique prompts per class).
      2. Source diversity cap (`max_source_share` per class, relaxed automatically only if
         a class has too few sources to reach `per_class`).
    """
    rng = np.random.default_rng(seed)
    selected_parts = []

    for m in MODELS:
        # Primary candidate pool: is_high_fidelity; fallback to is_clean_v1 if needed
        gm = df[(df["model"] == m) & df["is_high_fidelity"]].copy()
        if len(gm) < per_class:
            gm = df[(df["model"] == m) & df["is_clean_v1"]].copy()
        if len(gm) < per_class:
            gm = df[df["model"] == m].copy()

        # Priority score: primarily host_sim, with small tie-breaking / typography & panel bonus
        # Keeping host_sim dominant (exponent 1.0) while mildly rewarding typography match & multi-model prompts
        score = gm["host_sim"].to_numpy(dtype=np.float64)
        if use_match_weight and "match_weight" in gm.columns:
            mw = np.clip(gm["match_weight"].to_numpy(dtype=np.float64), 0.25, 4.0)
            score = score * (mw ** 0.25)
        if "panel_labels" in gm.columns:
            pl = gm["panel_labels"].to_numpy(dtype=np.float64)
            # Mild 0..15% boost for shared multi-model prompts to reduce topic-label shortcuts
            score = score * (1.0 + 0.15 * np.clip((pl - 1.0) / 17.0, 0.0, 1.0))

        # Tiny deterministic jitter for tie-breaking
        score = score + rng.uniform(0.0, 1e-6, size=len(gm))
        gm["_priority"] = score
        gm = gm.sort_values("_priority", ascending=False)

        # Deduplicate prompt_canon within class (keep highest priority row per prompt)
        has_prompt = gm["prompt_canon"].fillna("").astype(str) != ""
        gm_with_p = gm[has_prompt].drop_duplicates(subset=["prompt_canon"], keep="first")
        gm_no_p = gm[~has_prompt]
        gm_dedup = pd.concat([gm_with_p, gm_no_p], axis=0).sort_values("_priority", ascending=False)

        # Enforce source diversity cap per class
        n_sources = max(1, int(gm_dedup["source"].nunique()))
        # If a class has very few sources (e.g., gemini-3.7-flash with 6 sources), adapt cap cleanly
        eff_share = max(max_source_share, min(0.60, 1.5 / n_sources))
        src_cap = int(np.ceil(per_class * eff_share))

        chosen_idx = []
        overflow_idx = []
        src_counts: dict[str, int] = {}

        for idx, src in zip(gm_dedup.index, gm_dedup["source"]):
            c = src_counts.get(src, 0)
            if c < src_cap:
                chosen_idx.append(idx)
                src_counts[src] = c + 1
                if len(chosen_idx) == per_class:
                    break
            else:
                overflow_idx.append(idx)

        # Fill remainder from overflow if source cap left us short
        if len(chosen_idx) < per_class:
            need = per_class - len(chosen_idx)
            chosen_idx.extend(overflow_idx[:need])

        # Final fallback if unique prompts < per_class
        if len(chosen_idx) < per_class:
            already = set(chosen_idx)
            rem = [i for i in gm.index if i not in already]
            chosen_idx.extend(rem[: per_class - len(chosen_idx)])

        assert len(chosen_idx) == per_class, f"Expected {per_class} for {m}, got {len(chosen_idx)}"
        part = df.loc[chosen_idx].copy()
        selected_parts.append(part)

    out = pd.concat(selected_parts, axis=0, ignore_index=True)
    # Deterministic shuffle
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert len(out) == per_class * NUM_CLASSES
    return out


def sample_random_pool(
    df: pd.DataFrame,
    *,
    per_class: int = 1200,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample balanced random control pool (`per_class` x 18) uniformly from ALL deduped pool rows."""
    parts = []
    for i, m in enumerate(MODELS):
        gm = df[df["model"] == m]
        assert len(gm) >= per_class, f"Class {m} only has {len(gm)} rows (< {per_class})"
        parts.append(gm.sample(n=per_class, random_state=seed + i))
    out = pd.concat(parts, axis=0, ignore_index=True)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    assert len(out) == per_class * NUM_CLASSES
    return out


def load_pool(variant: str = "dev10") -> pd.DataFrame:
    """Load a processed openpool dataset by variant name.

    Variants:
      - 'dev10': curated balanced 21,600-row fast-research pool
      - 'dev10_random': uniform random balanced 21,600-row control pool
      - 'scored': full deduplicated & adversarially scored openpool
      - 'clean_v1': full scored pool filtered to is_clean_v1 == True
      - 'high_fidelity': full scored pool filtered to is_high_fidelity == True
    """
    if variant == "dev10":
        return pd.read_parquet(POOL_DEV10_PATH)
    if variant == "dev10_random":
        return pd.read_parquet(POOL_DEV10_RANDOM_PATH)
    if variant == "scored":
        return pd.read_parquet(POOL_SCORED_PATH)
    if variant == "clean_v1":
        df = pd.read_parquet(POOL_SCORED_PATH)
        return df[df["is_clean_v1"]].reset_index(drop=True)
    if variant == "high_fidelity":
        df = pd.read_parquet(POOL_SCORED_PATH)
        return df[df["is_high_fidelity"]].reset_index(drop=True)
    raise ValueError(f"Unknown pool variant: {variant!r}")


def load_curation_report() -> dict[str, Any]:
    return json.loads(POOL_REPORT_PATH.read_text())
