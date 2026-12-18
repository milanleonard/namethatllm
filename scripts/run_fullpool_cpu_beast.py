"""Full-Pool (244.6k Clean+T1) CPU Classical, Compression & Dense Model Suite.

Builds and saves 6 strictly leak-free 5-fold OOFs on the frozen competition split:
  1. cls_tfidf_nbsvm_fullpool_t1        : 4-view TF-IDF + NB log-count-ratio L2 SGD (244.6k + train)
  2. cls_tfidf_char6_fullpool_t1        : Deep char(2,6)+char_wb(3,6)+punct(1,4) 3-seed SGD (244.6k + train)
  3. cls_stylo_zstd_lgbm_fullpool_t1    : 133 stylo + balanced-cap Zstd(110k) + SVD(256) -> LightGBM
  4. cls_stylo_zstd_catboost_fullpool_t1: 133 stylo + balanced-cap Zstd(110k) + SVD(256) -> CatBoost
  5. cls_stylo_zstd_xgb_fullpool_t1     : 133 stylo + balanced-cap Zstd(110k) + SVD(256) -> XGBoost (hist)
  6. cls_stylo_zstd_mlp_fullpool_t1     : 133 stylo + balanced-cap Zstd(110k) + SVD(256) -> 3-seed ResMLP

Run via:
  pt-q -t 32 -m 48 -n cpu_beast -- env PYTHONUNBUFFERED=1 /data/namethatllm/venv/bin/python scripts/run_fullpool_cpu_beast.py
"""
from __future__ import annotations

import os

# Enforce CPU-only and clean 32-thread execution BEFORE numerical imports
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "32"
os.environ["OPENBLAS_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["NUMEXPR_NUM_THREADS"] = "32"

import argparse
import gc
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
import zstandard as zstd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from torch.utils.data import DataLoader, TensorDataset

from ntl.config import NUM_CLASSES, PROCESSED_DIR
from ntl.eval import save_oof
from ntl.features_stylo import _extract_single
from ntl.folds import load_folds

N_JOBS = 32
SEED = 42
TRAIN_SHARE = 0.35
BAL_PER_CLASS = 4500

TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}

STYLO_POOL_CACHE = PROCESSED_DIR / "stylo_pool_clean_t1.parquet"
SVD_CACHE = PROCESSED_DIR / "svd256_pool_bal_t1.npz"


# ---------------------------------------------------------------------------
# Data loading & multiprocessing stylometric extraction
# ---------------------------------------------------------------------------
def load_pool_t1() -> pd.DataFrame:
    """Load the exact 244,615 metadata-clean Open Pool + Tier-1 harvested rows (NEVER uses host_sim)."""
    df = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet")
    mask = pd.Series(True, index=df.index)
    for col in [
        "flag_kb_proxy_after_ruling",
        "flag_gemini37_routing_risk",
        "flag_near_train_prompt",
        "flag_train_prompt_regen",
    ]:
        if col in df.columns:
            mask &= ~df[col].fillna(False).astype(bool)
    if "max_cos_train" in df.columns:
        mask &= df["max_cos_train"].fillna(0.0) < 0.25
    if "max_sim_train_prompt" in df.columns:
        mask &= df["max_sim_train_prompt"].fillna(0.0) < 0.35
    if "gen_reasoning" in df.columns:
        is_kimi = df["model"] == "kimi-k3"
        bad_r = is_kimi & df["gen_reasoning"].astype(str).str.lower().isin(
            ["low", "none", "off", "minimal"]
        )
        mask &= ~bad_r

    clean_op = df.loc[mask, ["text", "label", "source"]].reset_index(drop=True)
    extra = pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet")[["text", "label", "source"]]
    extra_t1 = extra[extra["source"].isin(TIER1_SOURCES)].reset_index(drop=True)

    pool_t1 = pd.concat([clean_op, extra_t1], ignore_index=True)
    pool_t1["text"] = pool_t1["text"].fillna("").astype(str)
    pool_t1["label"] = pool_t1["label"].astype(np.int64)
    return pool_t1


def _stylo_chunk_worker(args: tuple[list[str], list[str]]) -> np.ndarray:
    texts, cols = args
    out = np.empty((len(texts), len(cols)), dtype=np.float32)
    for i, t in enumerate(texts):
        d = _extract_single(t)
        for j, c in enumerate(cols):
            out[i, j] = d[c]
    return out


def extract_or_load_stylo_pool(
    pool_texts: list[str],
    stylo_cols: list[str],
    cache_path: Path = STYLO_POOL_CACHE,
    n_workers: int = N_JOBS,
) -> np.ndarray:
    if cache_path.exists():
        t0 = time.time()
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(pool_texts) and list(cached.columns) == stylo_cols:
            print(
                f"Loaded cached pool stylometrics from {cache_path}: shape={cached.shape} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            return cached.to_numpy(dtype=np.float32)

    t0 = time.time()
    chunk_size = 1024
    chunks = [
        (pool_texts[i : i + chunk_size], stylo_cols)
        for i in range(0, len(pool_texts), chunk_size)
    ]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        mats = list(ex.map(_stylo_chunk_worker, chunks))

    X_stylo = np.vstack(mats).astype(np.float32, copy=False)
    del mats
    gc.collect()
    pd.DataFrame(X_stylo, columns=stylo_cols).to_parquet(cache_path, index=False)
    print(
        f"Extracted & cached pool stylometrics to {cache_path}: shape={X_stylo.shape} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return X_stylo


def sample_balanced_indices(labels: np.ndarray, per_class: int = BAL_PER_CLASS, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        take = min(per_class, len(idx))
        chosen.append(rng.choice(idx, size=take, replace=False))
    all_idx = np.concatenate(chosen)
    rng.shuffle(all_idx)
    return all_idx


def compute_balanced_weights(
    y_train: np.ndarray,
    y_pool: np.ndarray,
    num_classes: int = NUM_CLASSES,
    train_share: float = TRAIN_SHARE,
) -> np.ndarray:
    t_counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    w_t = 1.0 / np.maximum(t_counts[y_train], 1.0)
    w_t *= train_share / max(w_t.sum(), 1e-12)

    p_counts = np.bincount(y_pool, minlength=num_classes).astype(np.float64)
    w_p = 1.0 / np.maximum(p_counts[y_pool], 1.0)
    w_p *= (1.0 - train_share) / max(w_p.sum(), 1e-12)

    w = np.concatenate([w_t, w_p])
    w *= len(w) / max(w.sum(), 1e-12)
    return w


def fit_temp_on_margins(margins: np.ndarray, y: np.ndarray, num_classes: int = NUM_CLASSES) -> float:
    res = minimize(
        lambda t: log_loss(y, softmax(margins / np.exp(t[0]), axis=1), labels=list(range(num_classes))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def nested_temp_calibrate(oof_margins: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Strictly leak-free 1-scalar nested out-of-fold temperature calibration on raw margins."""
    oof_p = np.zeros_like(oof_margins, dtype=np.float64)
    for f in range(5):
        trn = folds != f
        val = folds == f
        temp = fit_temp_on_margins(oof_margins[trn], y[trn], NUM_CLASSES)
        oof_p[val] = softmax(oof_margins[val] / temp, axis=1)
    return oof_p


# ---------------------------------------------------------------------------
# Parallel Multi-View TF-IDF Builder
# ---------------------------------------------------------------------------
def _punct_preprocessor(s: str) -> str:
    return "".join(ch if not ch.isalnum() else " " for ch in s)


def _fit_one_tfidf_view(args: tuple[str, dict, float, list[str], list[str]]) -> tuple[str, csr_matrix, csr_matrix]:
    name, params, scale, pool_texts, train_texts = args
    t0 = time.time()
    p = dict(params)
    if p.pop("punct_mode", False):
        p["preprocessor"] = _punct_preprocessor
    vec = TfidfVectorizer(**p)
    Xp = vec.fit_transform(pool_texts)
    Xt = vec.transform(train_texts)
    if scale != 1.0:
        Xp.data *= np.float32(scale)
        Xt.data *= np.float32(scale)
    print(f"    [TF-IDF view {name}] shape={Xp.shape} ({time.time() - t0:.1f}s)", flush=True)
    return name, Xp, Xt


def build_parallel_tfidf(
    specs: list[tuple[str, dict, float]],
    pool_texts: list[str],
    train_texts: list[str],
) -> tuple[csr_matrix, csr_matrix]:
    """Fit multiple TF-IDF views in parallel across separate processes (3-4x faster!)."""
    t0 = time.time()
    tasks = [(name, params, scale, pool_texts, train_texts) for name, params, scale in specs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx) as ex:
        results = list(ex.map(_fit_one_tfidf_view, tasks))
    Xp_list = [r[1] for r in results]
    Xt_list = [r[2] for r in results]
    X_pool = hstack(Xp_list, format="csr", dtype=np.float32)
    X_train = hstack(Xt_list, format="csr", dtype=np.float32)
    del Xp_list, Xt_list, results
    gc.collect()
    print(f"  [Parallel TF-IDF] Combined X_pool={X_pool.shape}, X_train={X_train.shape} in {time.time() - t0:.1f}s", flush=True)
    return X_pool, X_train


# ---------------------------------------------------------------------------
# Sparse Model 1: Full-Pool 4-View TF-IDF NB-SVM
# ---------------------------------------------------------------------------
def _fit_nbsvm_fold_fast(
    Xtr: csr_matrix,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: csr_matrix,
    alpha_nb: float = 0.5,
    alpha_sgd: float = 2.0e-6,
    max_workers: int = 3,
    seed: int = SEED,
) -> np.ndarray:
    """Memory-safe OvR NB-weighted L2-normalized SGD(log_loss) sharing read-only CSR indices/indptr."""
    n_rows = Xtr.shape[0]
    Y_w = csr_matrix(
        (wtr.astype(np.float64), (ytr, np.arange(n_rows, dtype=np.int32))),
        shape=(NUM_CLASSES, n_rows),
    )
    class_sums = np.asarray((Y_w @ Xtr).todense(), dtype=np.float64)
    total_sum = class_sums.sum(axis=0)
    del Y_w

    def _one_class(c: int) -> np.ndarray:
        p_vec = class_sums[c] + alpha_nb
        q_vec = (total_sum - class_sums[c]) + alpha_nb
        p_vec /= max(p_vec.sum(), 1e-12)
        q_vec /= max(q_vec.sum(), 1e-12)
        r = np.log(p_vec / q_vec).astype(np.float32)

        # Share read-only indices/indptr (zero copy!), only allocate float32 data buffer
        tr_data = Xtr.data * r[Xtr.indices]
        Xc_nb = csr_matrix((tr_data, Xtr.indices, Xtr.indptr), shape=Xtr.shape, copy=False)
        normalize(Xc_nb, norm="l2", axis=1, copy=False)

        va_data = Xva.data * r[Xva.indices]
        Xe_nb = csr_matrix((va_data, Xva.indices, Xva.indptr), shape=Xva.shape, copy=False)
        normalize(Xe_nb, norm="l2", axis=1, copy=False)

        pos_y = (ytr == c).astype(np.int32)
        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha_sgd,
            max_iter=45,
            tol=1e-3,
            random_state=seed + c,
        )
        clf.fit(Xc_nb, pos_y, sample_weight=wtr)
        scores = clf.decision_function(Xe_nb)
        del Xc_nb, Xe_nb, tr_data, va_data
        return scores

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        cols = list(ex.map(_one_class, range(NUM_CLASSES)))
    return np.column_stack(cols)


def run_nbsvm_and_svd(
    pool_texts: list[str],
    y_pool: np.ndarray,
    bal_idx: np.ndarray,
    folds_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    print("\n" + "=" * 72, flush=True)
    print("MODEL 1: cls_tfidf_nbsvm_fullpool_t1 (244.6k clean+T1 + train)", flush=True)
    print("=" * 72, flush=True)
    t0_all = time.time()
    train_texts = folds_df["text"].astype(str).tolist()
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()

    specs_4v = [
        ("char1_5", dict(analyzer="char", ngram_range=(1, 5), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=4, dtype=np.float32), 1.15),
        ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0),
        ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=150_000, sublinear_tf=True, lowercase=True, min_df=4, dtype=np.float32), 0.65),
        ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=None, punct_mode=True, dtype=np.float32), 0.45),
    ]
    X_pool, X_train = build_parallel_tfidf(specs_4v, pool_texts, train_texts)

    # Load cached SVD(256) if present, else fit strictly on disjoint balanced pool
    if SVD_CACHE.exists():
        z = np.load(SVD_CACHE)
        svd_pool_bal = z["svd_pool_bal"]
        svd_train = z["svd_train"]
        print(f"  Loaded cached SVD(256) from {SVD_CACHE}: pool={svd_pool_bal.shape}", flush=True)
    else:
        t_s = time.time()
        svd = TruncatedSVD(n_components=256, n_iter=5, random_state=SEED)
        svd_pool_bal = svd.fit_transform(X_pool[bal_idx]).astype(np.float32)
        svd_train = svd.transform(X_train).astype(np.float32)
        del svd
        gc.collect()
        np.savez_compressed(SVD_CACHE, svd_pool_bal=svd_pool_bal, svd_train=svd_train, bal_idx=bal_idx)
        print(f"  [SVD(256)] Fit strictly on balanced pool in {time.time() - t_s:.1f}s", flush=True)

    oof_margins = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    for f in range(5):
        t0 = time.time()
        trn = np.flatnonzero(folds != f)
        val = np.flatnonzero(folds == f)
        X_f = vstack([X_train[trn], X_pool], format="csr")
        y_f = np.concatenate([y[trn], y_pool])
        w_f = compute_balanced_weights(y[trn], y_pool, train_share=TRAIN_SHARE)

        oof_margins[val] = _fit_nbsvm_fold_fast(
            X_f, y_f, w_f, X_train[val],
            alpha_nb=0.5, alpha_sgd=2.0e-6, max_workers=2, seed=SEED + f,
        )
        bacc = balanced_accuracy_score(y[val], oof_margins[val].argmax(axis=1))
        print(f"  [NB-SVM Fold {f}] bacc={bacc:.5f} ({time.time() - t0:.1f}s)", flush=True)
        del X_f
        gc.collect()

    del X_pool, X_train
    gc.collect()

    oof_probs = nested_temp_calibrate(oof_margins, y, folds)
    m = save_oof(
        "cls_tfidf_nbsvm_fullpool_t1",
        oof_probs,
        meta={
            "family": "classical_sparse",
            "data": f"fullpool_t1_{len(y_pool)}+train",
            "solver": "nbsvm_l2_ovr_sgd_nested_temp",
            "alpha_nb": 0.5,
            "alpha_sgd": 2e-6,
            "train_share": TRAIN_SHARE,
        },
        df=folds_df,
    )
    print(
        f"SAVED cls_tfidf_nbsvm_fullpool_t1 ({time.time() - t0_all:.1f}s) -> "
        f"bacc={m['balanced_accuracy']:.5f} ll={m['log_loss']:.4f} cal_ll={m['calibrated_log_loss']:.4f} "
        f"gpt56={m['sibling_recall']['gpt56']:.4f} gem_fl={m['sibling_recall']['gemini_flash']:.4f} "
        f"claude={m['sibling_recall']['claude']:.4f} glm={m['sibling_recall']['glm']:.4f}",
        flush=True,
    )
    return svd_pool_bal, svd_train


# ---------------------------------------------------------------------------
# Sparse Model 2: Deeper char(2,6) + char_wb(3,6) + punct(1,4) 3-seed SGD
# ---------------------------------------------------------------------------
def run_char6_fullpool(
    pool_texts: list[str],
    y_pool: np.ndarray,
    folds_df: pd.DataFrame,
) -> dict:
    print("\n" + "=" * 72, flush=True)
    print("MODEL 2: cls_tfidf_char6_fullpool_t1 (char2-6 + char_wb3-6 + punct1-4)", flush=True)
    print("=" * 72, flush=True)
    t0_all = time.time()
    train_texts = folds_df["text"].astype(str).tolist()
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()

    specs_c6 = [
        ("char2_6", dict(analyzer="char", ngram_range=(2, 6), max_features=450_000, sublinear_tf=True, lowercase=False, min_df=5, dtype=np.float32), 1.15),
        ("charwb3_6", dict(analyzer="char_wb", ngram_range=(3, 6), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=5, dtype=np.float32), 1.0),
        ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=None, punct_mode=True, dtype=np.float32), 0.45),
    ]
    X_pool, X_train = build_parallel_tfidf(specs_c6, pool_texts, train_texts)

    oof = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    for f in range(5):
        t0 = time.time()
        trn = np.flatnonzero(folds != f)
        val = np.flatnonzero(folds == f)
        X_f = vstack([X_train[trn], X_pool], format="csr")
        y_f = np.concatenate([y[trn], y_pool])
        w_f = compute_balanced_weights(y[trn], y_pool, train_share=TRAIN_SHARE)

        fold_p = np.zeros((len(val), NUM_CLASSES), dtype=np.float64)
        for sd in (42 + f, 1337 + f, 2027 + f):
            clf = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=1.5e-6,
                max_iter=55,
                tol=1e-4,
                n_jobs=N_JOBS,
                random_state=sd,
            )
            clf.fit(X_f, y_f, sample_weight=w_f)
            fold_p += clf.predict_proba(X_train[val]) / 3.0
        oof[val] = fold_p
        bacc = balanced_accuracy_score(y[val], oof[val].argmax(axis=1))
        print(f"  [Char6 Fold {f}] bacc={bacc:.5f} ({time.time() - t0:.1f}s)", flush=True)
        del X_f
        gc.collect()

    del X_pool, X_train
    gc.collect()

    m = save_oof(
        "cls_tfidf_char6_fullpool_t1",
        oof,
        meta={
            "family": "classical_sparse",
            "data": f"fullpool_t1_{len(y_pool)}+train",
            "views": "char(2,6)+char_wb(3,6)+punct(1,4)",
            "solver": "sgd_log_loss_3seed",
            "alpha": 1.5e-6,
            "train_share": TRAIN_SHARE,
        },
        df=folds_df,
    )
    print(
        f"SAVED cls_tfidf_char6_fullpool_t1 ({time.time() - t0_all:.1f}s) -> "
        f"bacc={m['balanced_accuracy']:.5f} ll={m['log_loss']:.4f} cal_ll={m['calibrated_log_loss']:.4f} "
        f"gpt56={m['sibling_recall']['gpt56']:.4f} gem_fl={m['sibling_recall']['gemini_flash']:.4f} "
        f"claude={m['sibling_recall']['claude']:.4f} glm={m['sibling_recall']['glm']:.4f}",
        flush=True,
    )
    return m


# ---------------------------------------------------------------------------
# Fast 32-Thread Strictly Fold-Safe Balanced-Cap Zstd Compression Extractor
# ---------------------------------------------------------------------------
class FastBalancedZstdExtractor:
    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dict_size: int = 110_000,
        level: int = 9,
        softmax_temp: float = 0.75,
        n_jobs: int = N_JOBS,
        pool_cap_per_class: int = BAL_PER_CLASS,
        train_repeat: int = 4,
        seed: int = SEED,
    ) -> None:
        self.num_classes = num_classes
        self.dict_size = dict_size
        self.level = level
        self.softmax_temp = softmax_temp
        self.n_jobs = n_jobs
        self.pool_cap_per_class = pool_cap_per_class
        self.train_repeat = train_repeat
        self.seed = seed
        self.dicts_: list[zstd.ZstdCompressionDict] = []
        self.col_mean_: np.ndarray | None = None

    def compute_base_lens(self, text_bytes: list[bytes]) -> np.ndarray:
        n = len(text_bytes)
        chunk = max(256, n // (self.n_jobs * 2))
        ranges = [(i, min(i + chunk, n)) for i in range(0, n, chunk)]

        def _score_chunk(rng_ij: tuple[int, int]) -> tuple[int, np.ndarray]:
            lo, hi = rng_ij
            comp = zstd.ZstdCompressor(level=self.level)
            arr = np.fromiter(
                (max(len(comp.compress(text_bytes[k])), 1) for k in range(lo, hi)),
                dtype=np.float64,
                count=hi - lo,
            )
            return lo, arr

        out = np.empty(n, dtype=np.float64)
        with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
            for lo, arr in ex.map(_score_chunk, ranges):
                out[lo : lo + len(arr)] = arr
        return out

    def _train_dicts(
        self,
        train_bytes: list[bytes],
        y_train: np.ndarray,
        pool_bytes: list[bytes],
        y_pool: np.ndarray,
        rng_seed: int,
    ) -> list[zstd.ZstdCompressionDict]:
        rng = np.random.default_rng(rng_seed)
        per_class_samples: list[list[bytes]] = []
        for c in range(self.num_classes):
            p_idx = np.flatnonzero(y_pool == c)
            if len(p_idx) > self.pool_cap_per_class:
                p_idx = rng.choice(p_idx, size=self.pool_cap_per_class, replace=False)
            samples = [pool_bytes[i] for i in p_idx]

            t_idx = np.flatnonzero(y_train == c)
            if len(t_idx) > 0 and self.train_repeat > 0:
                t_samples = [train_bytes[i] for i in t_idx]
                for _ in range(self.train_repeat):
                    samples.extend(t_samples)
            per_class_samples.append(samples)

        def _build_one(c: int) -> zstd.ZstdCompressionDict:
            s = per_class_samples[c]
            total_b = sum(len(x) for x in s)
            if len(s) >= 16 and total_b >= 8192:
                eff = min(self.dict_size, max(8192, total_b // 4))
                try:
                    return zstd.train_dictionary(eff, s)
                except zstd.ZstdError:
                    pass
            raw = b"\n".join(s)[: self.dict_size]
            return zstd.ZstdCompressionDict(raw, dict_type=zstd.DICT_TYPE_RAWCONTENT)

        with ThreadPoolExecutor(max_workers=min(self.n_jobs, self.num_classes)) as ex:
            return list(ex.map(_build_one, range(self.num_classes)))

    def _score_ratios(
        self,
        text_bytes: list[bytes],
        base_lens: np.ndarray,
        dicts: list[zstd.ZstdCompressionDict],
    ) -> np.ndarray:
        n = len(text_bytes)
        chunks_per_cls = max(1, (self.n_jobs * 2) // max(self.num_classes, 1))
        chunk_sz = max(256, (n + chunks_per_cls - 1) // chunks_per_cls)
        tasks = [
            (c, lo, min(lo + chunk_sz, n))
            for c in range(self.num_classes)
            for lo in range(0, n, chunk_sz)
        ]

        def _run_task(task: tuple[int, int, int]) -> tuple[int, int, np.ndarray]:
            c, lo, hi = task
            comp = zstd.ZstdCompressor(level=self.level, dict_data=dicts[c])
            arr = np.fromiter(
                (len(comp.compress(text_bytes[k])) for k in range(lo, hi)),
                dtype=np.float64,
                count=hi - lo,
            )
            return c, lo, arr

        c_lens = np.empty((n, self.num_classes), dtype=np.float64)
        with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
            for c, lo, arr in ex.map(_run_task, tasks):
                c_lens[lo : lo + len(arr), c] = arr
        return c_lens / base_lens[:, None]

    def _ratios_to_matrix(self, ratios: np.ndarray) -> np.ndarray:
        assert self.col_mean_ is not None
        centered = ratios - self.col_mean_[None, :]
        row_mean = centered.mean(axis=1, keepdims=True)
        row_std = np.maximum(centered.std(axis=1, keepdims=True), 1e-6)
        z_adv = -(centered - row_mean) / row_std

        probs = softmax(z_adv / self.softmax_temp, axis=1)
        probs_clip = np.clip(probs, 1e-12, 1.0)
        entropy = -(probs_clip * np.log(probs_clip)).sum(axis=1, keepdims=True)

        part = np.partition(centered, 1, axis=1)
        best_cen = part[:, 0:1]
        margin_1_2 = part[:, 1:2] - part[:, 0:1]
        best_ratio = ratios.min(axis=1, keepdims=True)
        ratio_std = ratios.std(axis=1, keepdims=True)

        return np.hstack(
            [ratios, z_adv, probs, best_ratio, best_cen, margin_1_2, ratio_std, entropy]
        ).astype(np.float32)

    def fit_transform_fold(
        self,
        train_bytes: list[bytes],
        train_base: np.ndarray,
        y_train: np.ndarray,
        train_groups: np.ndarray,
        pool_bytes: list[bytes],
        pool_base: np.ndarray,
        y_pool: np.ndarray,
        val_bytes: list[bytes],
        val_base: np.ndarray,
        n_splits: int = 4,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_trn = len(train_bytes)
        n_pool = len(pool_bytes)
        oof_trn_ratios = np.zeros((n_trn, self.num_classes), dtype=np.float64)
        oof_pool_ratios = np.zeros((n_pool, self.num_classes), dtype=np.float64)

        cv_t = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        cv_p = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
        t_splits = list(cv_t.split(np.zeros(n_trn), y_train, groups=train_groups))
        p_splits = list(cv_p.split(np.zeros(n_pool), y_pool))

        for k in range(n_splits):
            t_tr, t_va = t_splits[k]
            p_tr, p_va = p_splits[k]
            d_k = self._train_dicts(
                [train_bytes[i] for i in t_tr],
                y_train[t_tr],
                [pool_bytes[i] for i in p_tr],
                y_pool[p_tr],
                rng_seed=self.seed + 100 * k,
            )
            oof_trn_ratios[t_va] = self._score_ratios([train_bytes[i] for i in t_va], train_base[t_va], d_k)
            oof_pool_ratios[p_va] = self._score_ratios([pool_bytes[i] for i in p_va], pool_base[p_va], d_k)

        oof_all = np.vstack([oof_trn_ratios, oof_pool_ratios])
        self.col_mean_ = oof_all.mean(axis=0)

        self.dicts_ = self._train_dicts(
            train_bytes, y_train, pool_bytes, y_pool, rng_seed=self.seed + 999
        )
        val_ratios = self._score_ratios(val_bytes, val_base, self.dicts_)
        return self._ratios_to_matrix(oof_all), self._ratios_to_matrix(val_ratios)


# ---------------------------------------------------------------------------
# PyTorch CPU ResMLP (3-seed)
# ---------------------------------------------------------------------------
class ResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 512, num_classes: int = NUM_CLASSES, dropout: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = F.gelu(h + self.block1(h))
        h = F.gelu(h + self.block2(h))
        return self.head(h)


def train_predict_resmlp(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: np.ndarray,
    seeds: tuple[int, ...],
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    weight_decay: float = 2.0e-2,
) -> np.ndarray:
    torch.set_num_threads(16)
    sc = StandardScaler()
    Xtr_s = np.clip(
        sc.fit_transform(np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)), -8.0, 8.0
    ).astype(np.float32)
    Xva_s = np.clip(
        sc.transform(np.nan_to_num(Xva, nan=0.0, posinf=0.0, neginf=0.0)), -8.0, 8.0
    ).astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(Xtr_s),
        torch.from_numpy(ytr.astype(np.int64)),
        torch.from_numpy(wtr.astype(np.float32)),
    )
    Xva_t = torch.from_numpy(Xva_s)

    probs_sum = np.zeros((len(Xva_s), NUM_CLASSES), dtype=np.float64)
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        g = torch.Generator().manual_seed(sd)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False)

        model = ResMLP(in_dim=Xtr_s.shape[1], hidden=512, num_classes=NUM_CLASSES, dropout=0.35)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        model.train()
        for _ in range(epochs):
            for xb, yb, wb in loader:
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss_vec = F.cross_entropy(logits, yb, reduction="none", label_smoothing=0.04)
                loss = (loss_vec * wb).sum() / wb.sum().clamp(min=1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(Xva_t).numpy()
        probs_sum += softmax(val_logits, axis=1)

    return probs_sum / len(seeds)


# ---------------------------------------------------------------------------
# Dense Stage: 133 Stylo + Zstd(110k) + SVD(256) -> LGBM, CatBoost, XGBoost, ResMLP
# ---------------------------------------------------------------------------
def run_dense_suite(
    folds_df: pd.DataFrame,
    X_stylo_train: np.ndarray,
    pool_bal_texts: list[str],
    y_pool_bal: np.ndarray,
    X_stylo_pool_bal: np.ndarray,
    svd_pool_bal: np.ndarray,
    svd_train: np.ndarray,
) -> dict[str, dict]:
    print("\n" + "=" * 72, flush=True)
    print(
        f"MODELS 3-6: DENSE SUITE (pool_bal={len(pool_bal_texts)} rows, 133 stylo + 59 zstd + 256 SVD = 448 feats)",
        flush=True,
    )
    print("=" * 72, flush=True)
    t0_all = time.time()

    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    groups = folds_df["prompt_id"].to_numpy()
    train_texts = folds_df["text"].astype(str).tolist()

    t_b = time.time()
    train_bytes = [t.encode("utf-8") for t in train_texts]
    pool_bytes = [t.encode("utf-8") for t in pool_bal_texts]
    zstd_helper = FastBalancedZstdExtractor(dict_size=110_000, level=9, n_jobs=N_JOBS, seed=SEED)
    train_base = zstd_helper.compute_base_lens(train_bytes)
    pool_base = zstd_helper.compute_base_lens(pool_bytes)
    print(f"  Pre-computed Zstd(L9) base lengths in {time.time() - t_b:.1f}s", flush=True)

    oof_lgbm = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    oof_cat = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    oof_xgb = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)
    oof_mlp = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float64)

    for f in range(5):
        t0 = time.time()
        trn = np.flatnonzero(folds != f)
        val = np.flatnonzero(folds == f)

        t_z = time.time()
        comp = FastBalancedZstdExtractor(
            num_classes=NUM_CLASSES,
            dict_size=110_000,
            level=9,
            softmax_temp=0.75,
            n_jobs=N_JOBS,
            pool_cap_per_class=BAL_PER_CLASS,
            train_repeat=4,
            seed=SEED + f,
        )
        z_tr, z_va = comp.fit_transform_fold(
            [train_bytes[i] for i in trn],
            train_base[trn],
            y[trn],
            groups[trn],
            pool_bytes,
            pool_base,
            y_pool_bal,
            [train_bytes[i] for i in val],
            train_base[val],
            n_splits=4,
        )
        print(f"  [Dense Fold {f}] Zstd(110k) shape={z_tr.shape} ({time.time() - t_z:.1f}s)", flush=True)

        Xtr = np.hstack(
            [
                np.vstack([X_stylo_train[trn], X_stylo_pool_bal]),
                z_tr,
                np.vstack([svd_train[trn], svd_pool_bal]),
            ]
        ).astype(np.float32, copy=False)
        Xva = np.hstack([X_stylo_train[val], z_va, svd_train[val]]).astype(np.float32, copy=False)
        y_comb = np.concatenate([y[trn], y_pool_bal])
        w_comb = compute_balanced_weights(y[trn], y_pool_bal, train_share=TRAIN_SHARE)
        del z_tr, z_va

        # 3. LightGBM (32 threads)
        t_m = time.time()
        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=850,
            learning_rate=0.04,
            num_leaves=63,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=N_JOBS,
            random_state=SEED + f,
            verbose=-1,
        )
        gbm.fit(Xtr, y_comb, sample_weight=w_comb)
        oof_lgbm[val] = gbm.predict_proba(Xva)
        b_lgb = balanced_accuracy_score(y[val], oof_lgbm[val].argmax(1))
        print(f"  [Dense Fold {f}] LGBM     bacc={b_lgb:.5f} ({time.time() - t_m:.1f}s)", flush=True)
        del gbm

        # 4. CatBoost (32 threads)
        t_m = time.time()
        cb = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1200,
            learning_rate=0.07,
            depth=6,
            l2_leaf_reg=6.0,
            rsm=0.35,
            border_count=128,
            thread_count=N_JOBS,
            random_seed=SEED + f,
            task_type="CPU",
            allow_writing_files=False,
            verbose=0,
        )
        cb.fit(Xtr, y_comb, sample_weight=w_comb)
        oof_cat[val] = cb.predict_proba(Xva)
        b_cat = balanced_accuracy_score(y[val], oof_cat[val].argmax(1))
        print(f"  [Dense Fold {f}] CatBoost bacc={b_cat:.5f} ({time.time() - t_m:.1f}s)", flush=True)
        del cb

        # 5. XGBoost (hist, 32 threads, pure CPU via Booster.update to keep CUDA_VISIBLE_DEVICES="")
        t_m = time.time()
        dtr = xgb.DMatrix(Xtr, label=y_comb, weight=w_comb)
        dva = xgb.DMatrix(Xva)
        xgb_params = {
            "objective": "multi:softprob",
            "num_class": NUM_CLASSES,
            "tree_method": "hist",
            "device": "cpu",
            "eta": 0.045,
            "max_depth": 6,
            "min_child_weight": 10.0,
            "subsample": 0.8,
            "colsample_bytree": 0.4,
            "alpha": 1.0,
            "lambda": 5.0,
            "max_bin": 256,
            "nthread": N_JOBS,
            "seed": SEED + f,
            "verbosity": 0,
        }
        bst = xgb.Booster(xgb_params, [dtr])
        for it in range(800):
            bst.update(dtr, it)
        oof_xgb[val] = bst.predict(dva)
        b_xgb = balanced_accuracy_score(y[val], oof_xgb[val].argmax(1))
        print(f"  [Dense Fold {f}] XGBoost  bacc={b_xgb:.5f} ({time.time() - t_m:.1f}s)", flush=True)
        del bst, dtr, dva

        # 6. 3-seed PyTorch CPU ResMLP
        t_m = time.time()
        oof_mlp[val] = train_predict_resmlp(
            Xtr,
            y_comb,
            w_comb,
            Xva,
            seeds=(SEED + f, SEED + 100 + f, SEED + 200 + f),
            epochs=20,
            batch_size=512,
            lr=1.5e-3,
            weight_decay=2.0e-2,
        )
        b_mlp = balanced_accuracy_score(y[val], oof_mlp[val].argmax(1))
        print(f"  [Dense Fold {f}] ResMLP   bacc={b_mlp:.5f} ({time.time() - t_m:.1f}s)", flush=True)

        del Xtr, Xva
        gc.collect()
        print(f"  [Dense Fold {f}] fold total elapsed: {time.time() - t0:.1f}s", flush=True)

    specs = [
        ("cls_stylo_zstd_lgbm_fullpool_t1", oof_lgbm, {"family": "classical_gbdt", "model": "lightgbm", "pool_bal": len(y_pool_bal), "zstd_dict": 110000, "svd": 256, "train_share": TRAIN_SHARE}),
        ("cls_stylo_zstd_catboost_fullpool_t1", oof_cat, {"family": "classical_gbdt", "model": "catboost", "pool_bal": len(y_pool_bal), "zstd_dict": 110000, "svd": 256, "train_share": TRAIN_SHARE}),
        ("cls_stylo_zstd_xgb_fullpool_t1", oof_xgb, {"family": "classical_gbdt", "model": "xgboost_hist", "pool_bal": len(y_pool_bal), "zstd_dict": 110000, "svd": 256, "train_share": TRAIN_SHARE}),
        ("cls_stylo_zstd_mlp_fullpool_t1", oof_mlp, {"family": "classical_mlp", "model": "resmlp_3seed", "pool_bal": len(y_pool_bal), "zstd_dict": 110000, "svd": 256, "train_share": TRAIN_SHARE}),
    ]
    results = {}
    print("\n--- Dense Suite Saved OOF Summary ---", flush=True)
    for name, probs, meta in specs:
        m = save_oof(name, probs, meta=meta, df=folds_df)
        results[name] = m
        print(
            f"SAVED {name:36s}: bacc={m['balanced_accuracy']:.5f} ll={m['log_loss']:.4f} "
            f"cal_ll={m['calibrated_log_loss']:.4f} gpt56={m['sibling_recall']['gpt56']:.4f} "
            f"gem_fl={m['sibling_recall']['gemini_flash']:.4f} claude={m['sibling_recall']['claude']:.4f} "
            f"glm={m['sibling_recall']['glm']:.4f}",
            flush=True,
        )
    print(f"Dense Suite finished in {(time.time() - t0_all) / 60:.2f} min", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Full-Pool (244.6k clean+T1) CPU Beast Suite")
    parser.add_argument("--stage", choices=["all", "nbsvm", "char6", "dense"], default="all")
    args = parser.parse_args()

    t_start = time.time()
    folds_df = load_folds()
    pool_t1 = load_pool_t1()
    print(
        f"Loaded folds={folds_df.shape}, pool_t1={len(pool_t1)} rows "
        f"(min_cls={pool_t1['label'].value_counts().min()}, max_cls={pool_t1['label'].value_counts().max()})",
        flush=True,
    )

    stylo_train_df = pd.read_parquet(PROCESSED_DIR / "stylo_train.parquet")
    assert (stylo_train_df["id"].to_numpy() == folds_df["id"].to_numpy()).all(), "stylo_train id mismatch!"
    stylo_train_df = stylo_train_df.drop(columns=["id"])
    stylo_cols = list(stylo_train_df.columns)
    X_stylo_train = stylo_train_df.to_numpy(dtype=np.float32)

    pool_texts = pool_t1["text"].tolist()
    y_pool = pool_t1["label"].to_numpy(dtype=np.int64)
    bal_idx = sample_balanced_indices(y_pool, per_class=BAL_PER_CLASS, seed=SEED)

    X_stylo_pool = extract_or_load_stylo_pool(pool_texts, stylo_cols, STYLO_POOL_CACHE, n_workers=N_JOBS)
    X_stylo_pool_bal = X_stylo_pool[bal_idx].copy()
    del X_stylo_pool
    gc.collect()

    svd_pool_bal, svd_train = None, None
    if args.stage in ("all", "nbsvm"):
        svd_pool_bal, svd_train = run_nbsvm_and_svd(pool_texts, y_pool, bal_idx, folds_df)

    if args.stage in ("all", "char6"):
        run_char6_fullpool(pool_texts, y_pool, folds_df)

    if args.stage in ("all", "dense"):
        if svd_pool_bal is None:
            z = np.load(SVD_CACHE)
            svd_pool_bal = z["svd_pool_bal"]
            svd_train = z["svd_train"]
            bal_idx = z["bal_idx"]
            print(f"Loaded cached SVD(256) from {SVD_CACHE}", flush=True)

        pool_bal_texts = [pool_texts[i] for i in bal_idx]
        y_pool_bal = y_pool[bal_idx]
        run_dense_suite(
            folds_df=folds_df,
            X_stylo_train=X_stylo_train,
            pool_bal_texts=pool_bal_texts,
            y_pool_bal=y_pool_bal,
            X_stylo_pool_bal=X_stylo_pool_bal,
            svd_pool_bal=svd_pool_bal,
            svd_train=svd_train,
        )

    print(f"\nALL DONE in {(time.time() - t_start) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
