"""Build & verify the complete Phase 2 Kaggle offline artifacts dataset (/data/namethatllm/kaggle_bundle/ds_p2_artifacts).

Runs strictly on CPU (CUDA_VISIBLE_DEVICES=""). Refits and serializes in 100% sklearn-version-agnostic formats:
  - 4 neural models (5 folds each; ModernBERT converted to fp16 safetensors; LoRA adapters + cls_head.pt)
  - 3 top full-pool CPU models (cls_tfidf_sgd_fullpool_t1t2, cls_tfidf_lr_fullpool, cls_stylo_zstd_mlp_fullpool_t1)
  - 3 sibling specialists (gpt56, gemflash, claude_glm high-res TF-IDF 3-seed SGD)
  - Exact OOF-fitted meta-stacker + specialist fusion + imbalance-safe 1-sided Sinkhorn config (meta_config.json)
  - Minimal ntl/ inference helper package

Usage:
    CUDA_VISIBLE_DEVICES="" pt-q -t 24 -m 40 -n build_p2_bundle -- \
        env PYTHONUNBUFFERED=1 /data/namethatllm/venv/bin/python scripts/build_kaggle_bundle.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
os.environ.setdefault("MKL_NUM_THREADS", "24")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "24")

import gc
import json
import multiprocessing as mp
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import zstandard as zstd
from safetensors.numpy import save_file as save_np_safetensors
from safetensors.torch import save_file as save_torch_safetensors
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from ntl.config import MODEL_TO_IDX, MODELS, MODELS_DIR, NUM_CLASSES, OOF_DIR, OPENPOOL_DIR, PROCESSED_DIR
from ntl.eval import _normalize_probs, evaluate_oof
from ntl.folds import load_folds
from ntl.kaggle_cpu import (
    ResMLP,
    predict_sgd_ovr_bundle,
    predict_sgd_temp_bundle,
    predict_stylo_zstd_mlp_bundle,
    preprocess_punct_char,
    preprocess_punct_ws,
    save_multiview_tfidf,
)
from ntl.meta_stacker import (
    DEFAULT_SPECIALIST_CLUSTERS,
    _calibrate_log_stack,
    _fit_temp_k,
    _normalize_probs_k,
    _predict_structured_blend,
    _solve_structured_blend,
    fit_structured_blend,
    fuse_sibling_specialists,
    load_specialist_oofs,
)
from ntl.postprocess import (
    _fit_temperature,
    _precompute_fold_similarities,
    apply_damped_sinkhorn,
    cluster_passages_unsupervised,
    nested_cv_damped_sinkhorn,
)

N_JOBS = 24
SEED = 42
OUT_ROOT = Path("/data/namethatllm/kaggle_bundle/ds_p2_artifacts")
REPO_NTL_DIR = Path("/home/milleo/.t3/projects/namethatllm/src/ntl")

TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}

BUNDLE_MODELS = [
    "llm_qwen3_17b_dev10_clean",
    "llm_llama32_1b_dev10_clean",
    "llm_gemma3_1b_dev10_clean",
    "enc_modernbert_dev10_clean",
    "cls_tfidf_sgd_fullpool_t1t2",
    "cls_tfidf_lr_fullpool",
    "cls_stylo_zstd_mlp_fullpool_t1",
]

_RE_WS_NORM = re.compile(r"\s+")


def _norm_text_key(s: str) -> str:
    return _RE_WS_NORM.sub(" ", s.strip().lower())


def load_clean_openpool_scored() -> pd.DataFrame:
    """Exact clean openpool filter used by run_extra_data_ablation.py, run_fullpool_cpu_beast.py, run_sibling_specialists.py."""
    df = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    mask = pd.Series(True, index=df.index)
    for c in [
        "flag_kb_proxy_after_ruling",
        "flag_gemini37_routing_risk",
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
    ]:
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
    out = df.loc[mask, ["text", "label", "source"]].reset_index(drop=True)
    out["text"] = out["text"].fillna("").astype(str)
    out["label"] = out["label"].astype(np.int64)
    return out


def load_clean_fullpool_classical(train_df: pd.DataFrame) -> pd.DataFrame:
    """Exact 155,836-row clean openpool used by cls_tfidf_lr_fullpool in run_classical_suite.py."""
    pool_path = OPENPOOL_DIR / "ntl_open_pool.parquet"
    cols = [
        "id",
        "text",
        "model",
        "source_dataset",
        "match_weight",
        "style_score",
        "flag_kb_proxy",
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
        "flag_gemini37_routing_risk",
    ]
    p = pd.read_parquet(pool_path, columns=cols)
    mask = (
        (~p["flag_kb_proxy"].fillna(False))
        & (~p["flag_near_train_prompt"].fillna(False))
        & (~p["flag_train_prompt_regen"].fillna(False))
        & (~p["flag_gemini37_routing_risk"].fillna(False))
        & p["model"].isin(MODEL_TO_IDX)
        & p["text"].notna()
    )
    p = p.loc[mask].copy()
    p["text"] = p["text"].astype(str)
    p = p[p["text"].str.strip().str.len() > 0].copy()

    train_keys = {_norm_text_key(t) for t in train_df["text"].tolist()}
    p["_key"] = [_norm_text_key(t) for t in p["text"].tolist()]
    p = p[~p["_key"].isin(train_keys)].drop_duplicates(subset=["_key"]).drop(columns=["_key"])
    p["label"] = p["model"].map(MODEL_TO_IDX).astype(np.int64)
    p["match_weight"] = p["match_weight"].fillna(1.0).astype(np.float64)
    return p.reset_index(drop=True)


def _fit_one_view_worker(args: tuple[str, dict, float, str | None, list[str], list[str]]):
    name, params, scale, punct_mode, pool_texts, train_texts = args
    t0 = time.time()
    p = dict(params)
    if punct_mode == "char_non_alnum":
        inp_p = [preprocess_punct_char(s) for s in pool_texts]
        inp_t = [preprocess_punct_char(s) for s in train_texts]
    elif punct_mode == "ws_regex":
        inp_p = [preprocess_punct_ws(s) for s in pool_texts]
        inp_t = [preprocess_punct_ws(s) for s in train_texts]
    else:
        inp_p = pool_texts
        inp_t = train_texts

    vec = TfidfVectorizer(**p)
    Xp = vec.fit_transform(inp_p)
    Xt = vec.transform(inp_t)
    if scale != 1.0:
        Xp.data *= np.float32(scale)
        Xt.data *= np.float32(scale)
    print(f"    [TF-IDF {name}] shape={Xp.shape} ({time.time() - t0:.1f}s)", flush=True)
    return name, vec, scale, punct_mode, Xp, Xt


def fit_parallel_tfidf(
    specs: list[tuple[str, dict, float, str | None]],
    pool_texts: list[str],
    train_texts: list[str],
) -> tuple[list[dict[str, Any]], csr_matrix, csr_matrix]:
    tasks = [(name, params, scale, pmode, pool_texts, train_texts) for name, params, scale, pmode in specs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx) as ex:
        results = list(ex.map(_fit_one_view_worker, tasks))
    views = [{"name": r[0], "vec": r[1], "scale": r[2], "punct_mode": r[3]} for r in results]
    X_pool = hstack([r[4] for r in results], format="csr", dtype=np.float32)
    X_train = hstack([r[5] for r in results], format="csr", dtype=np.float32)
    del results
    gc.collect()
    return views, X_pool, X_train


def compute_balanced_weights(y_train: np.ndarray, y_pool: np.ndarray, num_classes: int, train_share: float) -> np.ndarray:
    t_counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    w_t = 1.0 / np.maximum(t_counts[y_train], 1.0)
    w_t *= train_share / max(w_t.sum(), 1e-12)

    p_counts = np.bincount(y_pool, minlength=num_classes).astype(np.float64)
    w_p = 1.0 / np.maximum(p_counts[y_pool], 1.0)
    w_p *= (1.0 - train_share) / max(w_p.sum(), 1e-12)

    w = np.concatenate([w_t, w_p])
    w *= len(w) / max(w.sum(), 1e-12)
    return w


# ---------------------------------------------------------------------------
# Step 1: Stage Neural Checkpoints + Minimal ntl/ Package
# ---------------------------------------------------------------------------
def stage_neural_and_code() -> None:
    print("\n=== STEP 1: Staging Neural Checkpoints & ntl/ Code ===", flush=True)
    t0 = time.time()

    # Copy minimal ntl/ helper files
    ntl_dst = OUT_ROOT / "ntl"
    ntl_dst.mkdir(parents=True, exist_ok=True)
    for fn in ["__init__.py", "config.py", "eval.py", "folds.py", "features_stylo.py", "postprocess.py", "kaggle_cpu.py"]:
        shutil.copy2(REPO_NTL_DIR / fn, ntl_dst / fn)

    # Copy 3 LLM LoRA adapters (fold0..4 only: adapter_model.safetensors + cls_head.pt)
    for exp in ["llm_qwen3_17b_dev10_clean", "llm_llama32_1b_dev10_clean", "llm_gemma3_1b_dev10_clean"]:
        for f in range(5):
            src = MODELS_DIR / exp / f"fold{f}"
            dst = OUT_ROOT / "neural" / exp / f"fold{f}"
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / "adapter_model.safetensors", dst / "adapter_model.safetensors")
            shutil.copy2(src / "cls_head.pt", dst / "cls_head.pt")
        print(f"  Staged 5 folds of {exp}", flush=True)

    # Convert ModernBERT 5 folds to fp16 safetensors (halves size from 2.98 GB -> ~1.43 GB!)
    mb_dst = OUT_ROOT / "neural" / "enc_modernbert_dev10_clean"
    mb_dst.mkdir(parents=True, exist_ok=True)
    for f in range(5):
        out_sf = mb_dst / f"fold{f}.safetensors"
        if out_sf.exists():
            continue
        sd = torch.load(MODELS_DIR / "enc_modernbert_dev10_clean" / f"fold{f}.pt", map_location="cpu", weights_only=True)
        sd_fp16 = {}
        for k, v in sd.items():
            if v.is_floating_point():
                v16 = v.to(torch.float16).contiguous()
                assert torch.isfinite(v16).all(), f"Non-finite fp16 tensor in ModernBERT fold{f} key={k}"
                sd_fp16[k] = v16
            else:
                sd_fp16[k] = v.contiguous()
        save_torch_safetensors(sd_fp16, str(out_sf))
        del sd, sd_fp16
    print(f"  Converted 5 folds of enc_modernbert_dev10_clean to fp16 safetensors ({time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Step 2: Fit & Serialize cls_tfidf_sgd_fullpool_t1t2 (307,283 pool + 2,699 train)
# ---------------------------------------------------------------------------
def build_tfidf_sgd_t1t2(folds_df: pd.DataFrame, clean_op: pd.DataFrame, extra_all: pd.DataFrame) -> None:
    out_dir = OUT_ROOT / "cpu_models" / "cls_tfidf_sgd_fullpool_t1t2"
    if (out_dir / "sgd_weights.safetensors").exists():
        print("\n=== STEP 2: cls_tfidf_sgd_fullpool_t1t2 already exists, skipping ===", flush=True)
        return

    t0 = time.time()
    pool_all = pd.concat([clean_op, extra_all], ignore_index=True)
    print(f"\n=== STEP 2: Fitting cls_tfidf_sgd_fullpool_t1t2 (pool={len(pool_all)}, train={len(folds_df)}) ===", flush=True)

    p_texts = pool_all["text"].astype(str).tolist()
    p_y = pool_all["label"].to_numpy(dtype=np.int64)
    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)

    specs = [
        ("char1_5", dict(analyzer="char", ngram_range=(1, 5), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=3, dtype=np.float32), 1.0, None),
        ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0, None),
        ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=150_000, sublinear_tf=True, lowercase=True, min_df=3, dtype=np.float32), 1.0, None),
        ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=None, dtype=np.float32), 1.0, "char_non_alnum"),
    ]
    views, X_pool, X_train = fit_parallel_tfidf(specs, p_texts, t_texts)

    X_all = vstack([X_pool, X_train], format="csr")
    y_all = np.concatenate([p_y, t_y])
    train_share = 0.35

    cls_counts = np.bincount(p_y, minlength=NUM_CLASSES).astype(np.float64)
    p_w = (len(p_y) / NUM_CLASSES) / np.maximum(cls_counts[p_y], 1.0)
    p_w *= (1.0 - train_share) / p_w.sum()

    t_counts = np.bincount(t_y, minlength=NUM_CLASSES).astype(np.float64)
    t_w = (len(t_y) / NUM_CLASSES) / np.maximum(t_counts[t_y], 1.0)
    t_w *= train_share / t_w.sum()

    w_all = np.concatenate([p_w, t_w])
    w_all = w_all * (len(w_all) / w_all.sum())

    weights: dict[str, np.ndarray] = {}
    ref_probs = np.zeros((16, NUM_CLASSES), dtype=np.float64)
    seeds = (42, 1337, 2027)
    for si, sd in enumerate(seeds):
        clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-6, max_iter=60, tol=1e-4, n_jobs=N_JOBS, random_state=sd)
        clf.fit(X_all, y_all, sample_weight=w_all)
        weights[f"coef_{si}"] = np.ascontiguousarray(clf.coef_, dtype=np.float32)
        weights[f"intercept_{si}"] = np.ascontiguousarray(clf.intercept_, dtype=np.float64)
        ref_probs += clf.predict_proba(X_train[:16]) / len(seeds)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_multiview_tfidf(out_dir, views)
    save_np_safetensors(weights, str(out_dir / "sgd_weights.safetensors"))
    (out_dir / "model_meta.json").write_text(
        json.dumps({"model_type": "sgd_ovr", "n_seeds": len(seeds), "num_classes": NUM_CLASSES, "pool_rows": len(pool_all), "train_rows": len(folds_df)}, indent=2)
    )

    # Exact bit-equivalence verification on 16 train rows
    re_probs = predict_sgd_ovr_bundle(out_dir, t_texts[:16])
    max_diff = float(np.abs(re_probs - ref_probs).max())
    print(f"  DONE cls_tfidf_sgd_fullpool_t1t2 in {time.time() - t0:.1f}s | verify max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"Mismatch in cls_tfidf_sgd_fullpool_t1t2: {max_diff}"

    del pool_all, views, X_pool, X_train, X_all, weights
    gc.collect()


# ---------------------------------------------------------------------------
# Step 3: Fit & Serialize cls_tfidf_lr_fullpool (155,836 match-weighted openpool + 2,699 train)
# ---------------------------------------------------------------------------
def build_tfidf_lr_fullpool(folds_df: pd.DataFrame) -> None:
    out_dir = OUT_ROOT / "cpu_models" / "cls_tfidf_lr_fullpool"
    if (out_dir / "sgd_weights.safetensors").exists():
        print("\n=== STEP 3: cls_tfidf_lr_fullpool already exists, skipping ===", flush=True)
        return

    t0 = time.time()
    fullpool_df = load_clean_fullpool_classical(folds_df)
    print(f"\n=== STEP 3: Fitting cls_tfidf_lr_fullpool (pool={len(fullpool_df)}, train={len(folds_df)}) ===", flush=True)

    p_texts = fullpool_df["text"].astype(str).tolist()
    p_y = fullpool_df["label"].to_numpy(dtype=np.int64)
    mw_pool = fullpool_df["match_weight"].to_numpy(dtype=np.float64)

    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)
    groups = folds_df["prompt_id"].to_numpy()
    n_trn = len(folds_df)

    specs = [
        ("char1_5", dict(analyzer="char", ngram_range=(1, 5), max_features=450_000, sublinear_tf=True, lowercase=False, min_df=5, dtype=np.float32), 1.15, None),
        ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=300_000, sublinear_tf=True, lowercase=False, min_df=5, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0, None),
        ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=130_000, sublinear_tf=True, lowercase=True, min_df=5, token_pattern=r"(?u)\b\w+\b", dtype=np.float32), 0.65, None),
        ("punct1_4", dict(analyzer="word", ngram_range=(1, 4), max_features=20_000, sublinear_tf=True, lowercase=False, min_df=5, token_pattern=r"\S+", dtype=np.float32), 0.45, "ws_regex"),
    ]
    views, X_pool, X_train = fit_parallel_tfidf(specs, p_texts, t_texts)

    # Exact match-weighted balanced sample weights from run_classical_suite.py
    train_share = 0.35
    w_trn = np.zeros(n_trn, dtype=np.float64)
    for c in range(NUM_CLASSES):
        m = t_y == c
        if m.any():
            w_trn[m] = 1.0 / m.sum()
    w_trn *= train_share / max(w_trn.sum(), 1e-12)

    mw = np.clip(mw_pool, 0.5, 2.0)
    w_pool = np.zeros(len(p_y), dtype=np.float64)
    for c in range(NUM_CLASSES):
        m = p_y == c
        if m.any():
            w_pool[m] = mw[m] / max(mw[m].sum(), 1e-12)
    w_pool *= (1.0 - train_share) / max(w_pool.sum(), 1e-12)

    X_all = vstack([X_train, X_pool], format="csr")
    y_all = np.concatenate([t_y, p_y])
    w_all = np.concatenate([w_trn, w_pool])
    w_all *= len(w_all) / max(w_all.sum(), 1e-12)

    # Internal 2-fold StratifiedGroupKFold on train.csv to calibrate margin temperature (exact match!)
    cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    oof_margins = np.zeros((n_trn, NUM_CLASSES), dtype=np.float64)
    pool_idx = np.arange(n_trn, X_all.shape[0])
    for in_tr, in_va in cv_in.split(np.zeros(n_trn), t_y, groups=groups):
        fit_idx = np.concatenate([in_tr, pool_idx])
        clf_in = SGDClassifier(loss="log_loss", alpha=3e-6, max_iter=60, tol=1e-3, n_jobs=N_JOBS, random_state=SEED)
        clf_in.fit(X_all[fit_idx], y_all[fit_idx], sample_weight=w_all[fit_idx])
        oof_margins[in_va] = clf_in.decision_function(X_all[in_va])

    res = minimize(
        lambda t: log_loss(t_y, softmax(oof_margins / np.exp(t[0]), axis=1), labels=list(range(NUM_CLASSES))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    temp = float(np.exp(res.x[0]))

    # 3-seed averaged linear decision_function (exact linear average!)
    seeds = (42, 142, 242)
    coef_sum = None
    int_sum = None
    ref_margins = np.zeros((16, NUM_CLASSES), dtype=np.float64)
    for sd in seeds:
        clf = SGDClassifier(loss="log_loss", alpha=3e-6, max_iter=60, tol=1e-3, n_jobs=N_JOBS, random_state=sd)
        clf.fit(X_all, y_all, sample_weight=w_all)
        coef_sum = clf.coef_.astype(np.float64) if coef_sum is None else (coef_sum + clf.coef_.astype(np.float64))
        int_sum = clf.intercept_.astype(np.float64) if int_sum is None else (int_sum + clf.intercept_.astype(np.float64))
        ref_margins += clf.decision_function(X_train[:16]) / len(seeds)

    coef_avg = np.ascontiguousarray(coef_sum / len(seeds), dtype=np.float32)
    int_avg = np.ascontiguousarray(int_sum / len(seeds), dtype=np.float64)
    ref_probs = softmax(ref_margins / temp, axis=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_multiview_tfidf(out_dir, views)
    save_np_safetensors({"coef": coef_avg, "intercept": int_avg}, str(out_dir / "sgd_weights.safetensors"))
    (out_dir / "model_meta.json").write_text(
        json.dumps({"model_type": "sgd_temp", "temp": temp, "num_classes": NUM_CLASSES, "pool_rows": len(fullpool_df), "train_rows": n_trn}, indent=2)
    )

    re_probs = predict_sgd_temp_bundle(out_dir, t_texts[:16])
    max_diff = float(np.abs(re_probs - ref_probs).max())
    print(f"  DONE cls_tfidf_lr_fullpool in {time.time() - t0:.1f}s | temp={temp:.4f} | verify max_abs_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"Mismatch in cls_tfidf_lr_fullpool: {max_diff}"

    del fullpool_df, views, X_pool, X_train, X_all
    gc.collect()


# ---------------------------------------------------------------------------
# Step 4: Fit & Serialize cls_stylo_zstd_mlp_fullpool_t1 (81k balanced T1 + 2,699 train)
# ---------------------------------------------------------------------------
def build_stylo_zstd_mlp_t1(folds_df: pd.DataFrame, pool_t1: pd.DataFrame) -> None:
    out_dir = OUT_ROOT / "cpu_models" / "cls_stylo_zstd_mlp_fullpool_t1"
    if (out_dir / "mlp_seed2.pt").exists():
        print("\n=== STEP 4: cls_stylo_zstd_mlp_fullpool_t1 already exists, skipping ===", flush=True)
        return

    t0 = time.time()
    print(f"\n=== STEP 4: Fitting cls_stylo_zstd_mlp_fullpool_t1 (pool_t1={len(pool_t1)}, train={len(folds_df)}) ===", flush=True)

    p_texts = pool_t1["text"].astype(str).tolist()
    p_y = pool_t1["label"].to_numpy(dtype=np.int64)
    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)
    groups = folds_df["prompt_id"].to_numpy()

    # Exact balanced 4500/class sample matching run_fullpool_cpu_beast.py
    rng = np.random.default_rng(SEED)
    bal_parts = []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(p_y == c)
        bal_parts.append(rng.choice(idx, size=min(4500, len(idx)), replace=False))
    bal_idx = np.concatenate(bal_parts)
    rng.shuffle(bal_idx)

    pool_bal_texts = [p_texts[i] for i in bal_idx]
    y_pool_bal = p_y[bal_idx]

    # 1. Load cached stylometrics (exact columns from stylo_train.parquet)
    stylo_train_df = pd.read_parquet(PROCESSED_DIR / "stylo_train.parquet")
    assert (stylo_train_df["id"].to_numpy() == folds_df["id"].to_numpy()).all()
    stylo_cols = [c for c in stylo_train_df.columns if c != "id"]
    X_stylo_train = stylo_train_df[stylo_cols].to_numpy(dtype=np.float32)

    stylo_pool_df = pd.read_parquet(PROCESSED_DIR / "stylo_pool_clean_t1.parquet")
    assert len(stylo_pool_df) == len(pool_t1)
    X_stylo_pool_bal = stylo_pool_df.iloc[bal_idx][stylo_cols].to_numpy(dtype=np.float32)
    del stylo_train_df, stylo_pool_df
    gc.collect()

    # 2. Fit exact 4-view TF-IDF on pool_t1 + SVD(256) on balanced pool
    specs_4v = [
        ("char1_5", dict(analyzer="char", ngram_range=(1, 5), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=4, dtype=np.float32), 1.15, None),
        ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0, None),
        ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=150_000, sublinear_tf=True, lowercase=True, min_df=4, dtype=np.float32), 0.65, None),
        ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=None, dtype=np.float32), 0.45, "char_non_alnum"),
    ]
    views, X_pool_tf, X_train_tf = fit_parallel_tfidf(specs_4v, p_texts, t_texts)

    t_s = time.time()
    svd = TruncatedSVD(n_components=256, n_iter=5, random_state=SEED)
    svd_pool_bal = svd.fit_transform(X_pool_tf[bal_idx]).astype(np.float32)
    svd_train = svd.transform(X_train_tf).astype(np.float32)
    svd_components_fp16 = np.ascontiguousarray(svd.components_, dtype=np.float16)
    print(f"  Fit TruncatedSVD(256) in {time.time() - t_s:.1f}s | components={svd_components_fp16.shape}", flush=True)
    del svd, X_pool_tf, X_train_tf
    gc.collect()

    # 3. 4-fold internal OOF Zstd(110k, L9) for training ResMLP + full dicts for test inference
    t_z = time.time()
    train_bytes = [t.encode("utf-8") for t in t_texts]
    pool_bytes = [t.encode("utf-8") for t in pool_bal_texts]

    def _base_lens(b_list: list[bytes]) -> np.ndarray:
        n = len(b_list)
        chunk = max(256, n // (N_JOBS * 2))
        rngs = [(i, min(i + chunk, n)) for i in range(0, n, chunk)]

        def _work(ij):
            lo, hi = ij
            comp = zstd.ZstdCompressor(level=9)
            return lo, np.fromiter((max(len(comp.compress(b_list[k])), 1) for k in range(lo, hi)), dtype=np.float64, count=hi - lo)

        out = np.empty(n, dtype=np.float64)
        with ThreadPoolExecutor(max_workers=N_JOBS) as ex:
            for lo, arr in ex.map(_work, rngs):
                out[lo : lo + len(arr)] = arr
        return out

    def _train_dicts(tb, yt, pb, yp, rng_seed: int) -> list[zstd.ZstdCompressionDict]:
        r_loc = np.random.default_rng(rng_seed)
        per_cls = []
        for c in range(NUM_CLASSES):
            p_i = np.flatnonzero(yp == c)
            if len(p_i) > 4500:
                p_i = r_loc.choice(p_i, size=4500, replace=False)
            s = [pb[i] for i in p_i]
            t_i = np.flatnonzero(yt == c)
            ts = [tb[i] for i in t_i]
            for _ in range(4):
                s.extend(ts)
            per_cls.append(s)

        def _one(c: int) -> zstd.ZstdCompressionDict:
            s = per_cls[c]
            tot_b = sum(len(x) for x in s)
            if len(s) >= 16 and tot_b >= 8192:
                eff = min(110_000, max(8192, tot_b // 4))
                try:
                    return zstd.train_dictionary(eff, s)
                except zstd.ZstdError:
                    pass
            return zstd.ZstdCompressionDict(b"\n".join(s)[:110_000], dict_type=zstd.DICT_TYPE_RAWCONTENT)

        with ThreadPoolExecutor(max_workers=min(N_JOBS, NUM_CLASSES)) as ex:
            return list(ex.map(_one, range(NUM_CLASSES)))

    def _score_ratios(b_list: list[bytes], b_lens: np.ndarray, dicts: list[zstd.ZstdCompressionDict]) -> np.ndarray:
        n = len(b_list)
        chunks_per_cls = max(1, (N_JOBS * 2) // NUM_CLASSES)
        chunk_sz = max(256, (n + chunks_per_cls - 1) // chunks_per_cls)
        tasks = [(c, lo, min(lo + chunk_sz, n)) for c in range(NUM_CLASSES) for lo in range(0, n, chunk_sz)]

        def _run(task):
            c, lo, hi = task
            comp = zstd.ZstdCompressor(level=9, dict_data=dicts[c])
            return c, lo, np.fromiter((len(comp.compress(b_list[k])) for k in range(lo, hi)), dtype=np.float64, count=hi - lo)

        c_lens = np.empty((n, NUM_CLASSES), dtype=np.float64)
        with ThreadPoolExecutor(max_workers=N_JOBS) as ex:
            for c, lo, arr in ex.map(_run, tasks):
                c_lens[lo : lo + len(arr), c] = arr
        return c_lens / b_lens[:, None]

    train_base = _base_lens(train_bytes)
    pool_base = _base_lens(pool_bytes)

    oof_t_ratios = np.zeros((len(train_bytes), NUM_CLASSES), dtype=np.float64)
    oof_p_ratios = np.zeros((len(pool_bytes), NUM_CLASSES), dtype=np.float64)
    t_splits = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED).split(np.zeros(len(t_y)), t_y, groups=groups))
    p_splits = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED).split(np.zeros(len(y_pool_bal)), y_pool_bal))
    for k in range(4):
        t_tr, t_va = t_splits[k]
        p_tr, p_va = p_splits[k]
        dk = _train_dicts([train_bytes[i] for i in t_tr], t_y[t_tr], [pool_bytes[i] for i in p_tr], y_pool_bal[p_tr], SEED + 100 * k)
        oof_t_ratios[t_va] = _score_ratios([train_bytes[i] for i in t_va], train_base[t_va], dk)
        oof_p_ratios[p_va] = _score_ratios([pool_bytes[i] for i in p_va], pool_base[p_va], dk)

    oof_ratios_all = np.vstack([oof_t_ratios, oof_p_ratios])
    col_mean = oof_ratios_all.mean(axis=0)
    final_dicts = _train_dicts(train_bytes, t_y, pool_bytes, y_pool_bal, SEED + 999)

    def _ratios_to_mat(ratios: np.ndarray) -> np.ndarray:
        cen = ratios - col_mean[None, :]
        rm = cen.mean(axis=1, keepdims=True)
        rs = np.maximum(cen.std(axis=1, keepdims=True), 1e-6)
        z_adv = -(cen - rm) / rs
        pr = softmax(z_adv / 0.75, axis=1)
        ent = -(np.clip(pr, 1e-12, 1.0) * np.log(np.clip(pr, 1e-12, 1.0))).sum(axis=1, keepdims=True)
        part = np.partition(cen, 1, axis=1)
        return np.hstack([ratios, z_adv, pr, ratios.min(axis=1, keepdims=True), part[:, 0:1], part[:, 1:2] - part[:, 0:1], ratios.std(axis=1, keepdims=True), ent]).astype(np.float32)

    z_all = _ratios_to_mat(oof_ratios_all)
    print(f"  Built 4-fold OOF Zstd(110k) + final 18 dicts in {time.time() - t_z:.1f}s", flush=True)

    # 4. Fit StandardScaler + 3-seed ResMLP
    X_all = np.hstack([
        np.vstack([X_stylo_train, X_stylo_pool_bal]),
        z_all,
        np.vstack([svd_train, svd_pool_bal]),
    ]).astype(np.float32, copy=False)
    y_all = np.concatenate([t_y, y_pool_bal])
    w_all = compute_balanced_weights(t_y, y_pool_bal, num_classes=NUM_CLASSES, train_share=0.35)

    sc = StandardScaler()
    X_s = np.clip(sc.fit_transform(np.nan_to_num(X_all, nan=0.0, posinf=0.0, neginf=0.0)), -8.0, 8.0).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "zstd_dicts").mkdir(parents=True, exist_ok=True)
    for c, d in enumerate(final_dicts):
        (out_dir / "zstd_dicts" / f"zstd_dict_{c:02d}.zdict").write_bytes(d.as_bytes())

    save_multiview_tfidf(out_dir, views)
    save_np_safetensors({"components": svd_components_fp16}, str(out_dir / "svd_components.safetensors"))
    save_np_safetensors(
        {"mean": np.ascontiguousarray(sc.mean_, dtype=np.float32), "scale": np.ascontiguousarray(sc.scale_, dtype=np.float32)},
        str(out_dir / "scaler.safetensors"),
    )

    torch.set_num_threads(16)
    ds = TensorDataset(
        torch.from_numpy(X_s),
        torch.from_numpy(y_all.astype(np.int64)),
        torch.from_numpy(w_all.astype(np.float32)),
    )
    seeds = (42, 142, 242)
    for si, sd in enumerate(seeds):
        t_m = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        g = torch.Generator().manual_seed(sd)
        loader = DataLoader(ds, batch_size=512, shuffle=True, generator=g, drop_last=False)
        model = ResMLP(in_dim=X_s.shape[1], hidden=512, num_classes=NUM_CLASSES, dropout=0.35)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.0e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20, eta_min=1.5e-3 * 0.02)
        model.train()
        for _ in range(20):
            for xb, yb, wb in loader:
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss_vec = F.cross_entropy(logits, yb, reduction="none", label_smoothing=0.04)
                loss = (loss_vec * wb).sum() / wb.sum().clamp(min=1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / f"mlp_seed{si}.pt")
        print(f"  Trained ResMLP seed {si} in {time.time() - t_m:.1f}s", flush=True)

    (out_dir / "model_meta.json").write_text(
        json.dumps(
            {
                "model_type": "stylo_zstd_mlp",
                "num_classes": NUM_CLASSES,
                "n_seeds": len(seeds),
                "hidden": 512,
                "dropout": 0.35,
                "stylo_cols": stylo_cols,
                "zstd_col_mean": [float(x) for x in col_mean],
                "zstd_level": 9,
                "zstd_softmax_temp": 0.75,
                "pool_bal_rows": int(len(y_pool_bal)),
                "train_rows": int(len(t_y)),
            },
            indent=2,
        )
    )

    # Smoke verify bundle inference on 8 train rows
    p_chk = predict_stylo_zstd_mlp_bundle(out_dir, t_texts[:8], n_jobs=4)
    assert np.isfinite(p_chk).all() and np.allclose(p_chk.sum(axis=1), 1.0, atol=1e-5)
    print(f"  DONE cls_stylo_zstd_mlp_fullpool_t1 in {time.time() - t0:.1f}s | smoke top1 acc on train[:8]={float((p_chk.argmax(1) == t_y[:8]).mean()):.3f}", flush=True)

    del views, svd_components_fp16, X_all, X_s, ds, z_all, svd_pool_bal, svd_train
    gc.collect()


# ---------------------------------------------------------------------------
# Step 5: Fit & Serialize 3 Dedicated Sibling Specialists (gpt56, gemflash, claude_glm)
# ---------------------------------------------------------------------------
def build_sibling_specialists(folds_df: pd.DataFrame, pool_t1: pd.DataFrame) -> None:
    print("\n=== STEP 5: Fitting 3 High-Res Sibling Specialists (SGD) ===", flush=True)
    # Exact CV-selected hyperparameters from /data/namethatllm/processed/specialists/*_metrics.json
    spec_cfgs = {
        "gpt56": {"alpha": 2e-5, "train_share": 0.10},
        "gemflash": {"alpha": 2e-5, "train_share": 0.16},
        "claude_glm": {"alpha": 5e-6, "train_share": 0.10},
    }

    y_global = folds_df["label"].to_numpy(dtype=np.int64)
    t_texts_all = folds_df["text"].astype(str).tolist()

    for cname, mnames in DEFAULT_SPECIALIST_CLUSTERS.items():
        out_dir = OUT_ROOT / "cpu_models" / "specialists" / cname
        if (out_dir / "sgd_weights.safetensors").exists():
            print(f"  Specialist {cname} already exists, skipping", flush=True)
            continue

        t0 = time.time()
        g_ids = [MODEL_TO_IDX[m] for m in mnames]
        id_to_loc = {g: i for i, g in enumerate(g_ids)}
        K = len(g_ids)
        cfg = spec_cfgs[cname]

        pool_sub = pool_t1[pool_t1["label"].isin(g_ids)].reset_index(drop=True)
        p_texts = pool_sub["text"].astype(str).tolist()
        y_pool_c = np.array([id_to_loc[int(g)] for g in pool_sub["label"].to_numpy()], dtype=np.int64)

        trn_c_idx = np.flatnonzero(np.isin(y_global, g_ids))
        t_texts_c = [t_texts_all[i] for i in trn_c_idx]
        y_trn_c = np.array([id_to_loc[int(y_global[i])] for i in trn_c_idx], dtype=np.int64)
        print(f"  [{cname}] K={K} pool={len(p_texts)} train={len(t_texts_c)} alpha={cfg['alpha']} ts={cfg['train_share']}", flush=True)

        specs_c = [
            ("char1_6", dict(analyzer="char", ngram_range=(1, 6), max_features=400_000, sublinear_tf=True, lowercase=False, min_df=5, dtype=np.float32), 1.15, None),
            ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=5, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0, None),
            ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=120_000, sublinear_tf=True, lowercase=True, min_df=5, dtype=np.float32), 0.65, None),
            ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=25_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=None, dtype=np.float32), 0.45, "char_non_alnum"),
        ]
        views, X_pool_c, X_trn_c = fit_parallel_tfidf(specs_c, p_texts, t_texts_c)

        X_all = vstack([X_trn_c, X_pool_c], format="csr")
        y_all = np.concatenate([y_trn_c, y_pool_c])
        w_all = compute_balanced_weights(y_trn_c, y_pool_c, num_classes=K, train_share=cfg["train_share"])

        seeds = (42, 1337, 2027)
        weights: dict[str, np.ndarray] = {}
        ref_probs = np.zeros((16, K), dtype=np.float64)
        for si, sd in enumerate(seeds):
            clf = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=cfg["alpha"],
                max_iter=60,
                tol=1e-4,
                n_jobs=N_JOBS,
                random_state=sd,
            )
            clf.fit(X_all, y_all, sample_weight=w_all)
            weights[f"coef_{si}"] = np.ascontiguousarray(clf.coef_, dtype=np.float32)
            weights[f"intercept_{si}"] = np.ascontiguousarray(clf.intercept_, dtype=np.float64)
            ref_probs += clf.predict_proba(X_trn_c[:16]) / len(seeds)

        out_dir.mkdir(parents=True, exist_ok=True)
        save_multiview_tfidf(out_dir, views)
        save_np_safetensors(weights, str(out_dir / "sgd_weights.safetensors"))
        (out_dir / "model_meta.json").write_text(
            json.dumps(
                {
                    "model_type": "sgd_ovr",
                    "cluster": cname,
                    "models": mnames,
                    "global_ids": g_ids,
                    "num_classes": K,
                    "n_seeds": len(seeds),
                    "alpha": cfg["alpha"],
                    "train_share": cfg["train_share"],
                    "pool_rows": len(p_texts),
                    "train_rows": len(t_texts_c),
                },
                indent=2,
            )
        )

        re_probs = predict_sgd_ovr_bundle(out_dir, t_texts_c[:16])
        max_diff = float(np.abs(re_probs - ref_probs).max())
        print(f"  DONE specialist {cname} in {time.time() - t0:.1f}s | verify max_abs_diff={max_diff:.2e}", flush=True)
        assert max_diff < 1e-4, f"Mismatch in specialist {cname}: {max_diff}"

        del pool_sub, views, X_pool_c, X_trn_c, X_all, weights
        gc.collect()


# ---------------------------------------------------------------------------
# Step 6: Fit Exact Meta-Stacker, Specialist Fusion, and Sinkhorn Config on OOFs
# ---------------------------------------------------------------------------
def build_meta_config(folds_df: pd.DataFrame) -> None:
    print("\n=== STEP 6: Fitting & Verifying Exact Meta-Stacker Config ===", flush=True)
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    texts = folds_df["text"].astype(str).tolist()
    log_words = np.log1p(folds_df["words"].to_numpy(dtype=np.float64))

    probs_list = [_normalize_probs(np.load(OOF_DIR / n / "oof_probs.npy")) for n in BUNDLE_MODELS]

    # Use exact SGD-only specialist OOFs (matching the serialized SGD specialists 1-to-1!)
    raw_specs = load_specialist_oofs()
    sgd_specs = {
        cname: {
            "oof": sdata["components"]["sgd"],
            "global_ids": sdata["global_ids"],
            "models": sdata["models"],
            "components": {},
        }
        for cname, sdata in raw_specs.items()
    }

    # 1. Exact nested 5-fold CV verification
    p_str_oof, info_str = fit_structured_blend(BUNDLE_MODELS, probs_list, folds_df, allow_family=False)
    p_sp_oof, info_sp = fuse_sibling_specialists(p_str_oof, folds_df, specialists=sgd_specs, use_components=False)
    sim_by_fold = _precompute_fold_similarities(folds_df, sim_mode="tfidf_snn2")
    p_cl_nested, info_cl_nested = nested_cv_damped_sinkhorn(
        p_sp_oof, folds_df, one_sided=True, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold
    )

    # Also verify exact fixed Sinkhorn1 config (majority nested fold choice: dt=0.80, alpha=1.0, tau=0.75, slack=1.0)
    sinkhorn_cfg = {
        "sim_mode": "tfidf_snn2",
        "distance_threshold": 0.80,
        "alpha": 1.0,
        "tau": 0.75,
        "slack": 1.0,
        "one_sided": True,
        "n_iters": 25,
        "min_cluster_size": 3,
    }
    p_cl_fixed = np.zeros_like(p_sp_oof)
    for f in range(5):
        idx = np.flatnonzero(folds == f)
        cl, _ = cluster_passages_unsupervised(
            [texts[i] for i in idx],
            distance_threshold=sinkhorn_cfg["distance_threshold"],
            sim_mode=sinkhorn_cfg["sim_mode"],
            sim_matrix=sim_by_fold[f],
        )
        p_cl_fixed[idx] = apply_damped_sinkhorn(
            p_sp_oof[idx],
            cl,
            alpha=sinkhorn_cfg["alpha"],
            tau=sinkhorn_cfg["tau"],
            slack=sinkhorn_cfg["slack"],
            one_sided=sinkhorn_cfg["one_sided"],
            n_iters=sinkhorn_cfg["n_iters"],
            min_cluster_size=sinkhorn_cfg["min_cluster_size"],
        )
    m_cl_fixed = evaluate_oof(p_cl_fixed, df=folds_df)

    # 2. Fit full-OOF structured blend parameters (reg_w0=8.0, reg_len=250.0, prob_floor=0.006 — exact nested CV majority!)
    prob_floor = 0.006
    reg_w0 = 8.0
    reg_len = 250.0
    all_mask = np.ones(len(folds_df), dtype=bool)
    L_all, _, temps = _calibrate_log_stack(probs_list, all_mask, all_mask, y, prob_floor=prob_floor)
    mu_len = float(log_words.mean())
    sd_len = float(max(log_words.std(), 1e-6))
    z_len = np.clip((log_words - mu_len) / sd_len, -2.5, 2.5)
    w0, w1, _ = _solve_structured_blend(L_all, z_len, y, reg_w0=reg_w0, reg_len=reg_len, reg_fam=None)

    # 3. Fit full-OOF specialist fusion parameters (strictly on out-of-fold p_str_oof vs out-of-fold sgd_specs!)
    alpha_grid = np.linspace(0.0, 1.0, 41)
    spec_fusion: dict[str, dict[str, Any]] = {}
    for cname, sdata in sgd_specs.items():
        g_ids = sdata["global_ids"]
        K = len(g_ids)
        id_to_loc = {g: i for i, g in enumerate(g_ids)}
        c_idx = np.flatnonzero(np.isin(y, g_ids))
        y_loc = np.array([id_to_loc[int(g)] for g in y[c_idx]], dtype=np.int64)

        q_base = _normalize_probs_k(p_str_oof[c_idx][:, g_ids], K)
        lp_base = np.log(q_base)
        t_base = _fit_temp_k(lp_base, y_loc)

        q_spec = _normalize_probs_k(sdata["oof"][c_idx], K)
        lp_spec = np.log(q_spec)
        t_spec = _fit_temp_k(lp_spec, y_loc)

        cal_base = lp_base / t_base
        cal_spec = lp_spec / t_spec
        best_alpha, best_ll = 0.0, float("inf")
        for a in alpha_grid:
            ll = float(log_loss(y_loc, softmax((1.0 - a) * cal_base + a * cal_spec, axis=1), labels=list(range(K))))
            if ll < best_ll:
                best_ll, best_alpha = ll, float(a)

        spec_fusion[cname] = {
            "global_ids": g_ids,
            "models": sdata["models"],
            "t_base": float(t_base),
            "t_spec": float(t_spec),
            "alpha": float(best_alpha),
            "nested_cv_mean_alpha": float(info_sp["mean_alphas"][cname]),
        }

    meta_cfg = {
        "models": BUNDLE_MODELS,
        "canonical_classes": MODELS,
        "structured_blend": {
            "prob_floor": prob_floor,
            "reg_w0": reg_w0,
            "reg_len": reg_len,
            "mu_len": mu_len,
            "sd_len": sd_len,
            "temps": [float(x) for x in temps],
            "w0": [float(x) for x in w0],
            "w1": [float(x) for x in w1],
        },
        "specialist_fusion": spec_fusion,
        "sinkhorn_1side": sinkhorn_cfg,
        "verified_nested_cv": {
            "structured_blend_only": {
                "balanced_accuracy": info_str["metrics"]["balanced_accuracy"],
                "log_loss": info_str["metrics"]["log_loss"],
                "fold_std": info_str["metrics"]["fold_std"],
            },
            "pre_cluster_plus_specialists": {
                "balanced_accuracy": info_sp["metrics"]["balanced_accuracy"],
                "log_loss": info_sp["metrics"]["log_loss"],
                "fold_std": info_sp["metrics"]["fold_std"],
                "sibling_recall": info_sp["metrics"]["sibling_recall"],
            },
            "soft_cluster_sinkhorn_1side_nested": {
                "balanced_accuracy": info_cl_nested["metrics"]["balanced_accuracy"],
                "log_loss": info_cl_nested["metrics"]["log_loss"],
                "fold_std": info_cl_nested["metrics"]["fold_std"],
                "sibling_recall": info_cl_nested["metrics"]["sibling_recall"],
            },
            "soft_cluster_sinkhorn_1side_fixed": {
                "balanced_accuracy": m_cl_fixed["balanced_accuracy"],
                "log_loss": m_cl_fixed["log_loss"],
                "fold_std": m_cl_fixed["fold_std"],
                "sibling_recall": m_cl_fixed["sibling_recall"],
            },
        },
    }
    (OUT_ROOT / "meta_config.json").write_text(json.dumps(meta_cfg, indent=2))
    (OUT_ROOT / "dataset-metadata.json").write_text(
        json.dumps(
            {
                "title": "NTL Phase 2 Artifacts",
                "id": "milanleonard/ntl-p2-artifacts",
                "licenses": [{"name": "other"}],
            },
            indent=2,
        )
    )

    print("  Saved meta_config.json!", flush=True)
    print("  Full-OOF temps:", {n: round(float(t), 4) for n, t in zip(BUNDLE_MODELS, temps)}, flush=True)
    print("  Full-OOF w0:   ", {n: round(float(w), 4) for n, w in zip(BUNDLE_MODELS, w0)}, flush=True)
    print("  Full-OOF w1:   ", {n: round(float(w), 4) for n, w in zip(BUNDLE_MODELS, w1)}, flush=True)
    print("  Spec fusion:   ", {c: (round(v["alpha"], 3), round(v["t_base"], 3), round(v["t_spec"], 3)) for c, v in spec_fusion.items()}, flush=True)
    print("  VERIFIED CV SUMMARY:", json.dumps(meta_cfg["verified_nested_cv"], indent=2), flush=True)


def main() -> None:
    t_all = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    folds_df = load_folds()
    clean_op = load_clean_openpool_scored()
    extra_all = pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet")[["text", "label", "source"]]
    extra_all["text"] = extra_all["text"].fillna("").astype(str)
    extra_all["label"] = extra_all["label"].astype(np.int64)
    extra_t1 = extra_all[extra_all["source"].isin(TIER1_SOURCES)].reset_index(drop=True)
    pool_t1 = pd.concat([clean_op, extra_t1], ignore_index=True)

    stage_neural_and_code()
    build_tfidf_sgd_t1t2(folds_df, clean_op, extra_all)
    build_tfidf_lr_fullpool(folds_df)
    build_stylo_zstd_mlp_t1(folds_df, pool_t1)
    build_sibling_specialists(folds_df, pool_t1)
    build_meta_config(folds_df)

    print(f"\nALL BUNDLE ARTIFACTS BUILT & VERIFIED in {(time.time() - t_all) / 60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
