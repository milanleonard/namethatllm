"""CPU Classical & Stylometric Model Suite for Name That LLM.

Trains and evaluates 10 diverse, strictly leak-free CPU models on the frozen
5-fold StratifiedGroupKFold split (ntl.folds.load_folds()), saving every
OOF probability matrix (2699, 18) via ntl.eval.save_oof().

Usage:
    pt-q -t 14 -m 24 -n cls_all -- env PYTHONUNBUFFERED=1 /data/namethatllm/venv/bin/python scripts/run_classical_suite.py --stage all
"""
from __future__ import annotations

import os

# Enforce CPU-only and clean 14-thread sharing before importing numpy/torch/lgbm
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "14"
os.environ["OPENBLAS_NUM_THREADS"] = "14"
os.environ["MKL_NUM_THREADS"] = "14"
os.environ["NUMEXPR_NUM_THREADS"] = "14"

import argparse
import gc
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from ntl.config import MODEL_TO_IDX, NUM_CLASSES, OPENPOOL_DIR, PROCESSED_DIR
from ntl.eval import save_oof
from ntl.features_stylo import ClassCompressionExtractor, extract_stylo_df
from ntl.folds import load_folds

N_JOBS = 14
SEED = 42
torch.set_num_threads(N_JOBS)

_RE_PUNCT_SEQ = re.compile(r"[^\w\s]")
_RE_WS_NORM = re.compile(r"\s+")


def _norm_text_key(s: str) -> str:
    return _RE_WS_NORM.sub(" ", s.strip().lower())


def _extract_punct_strings(texts: Sequence[str]) -> list[str]:
    return [" ".join(_RE_PUNCT_SEQ.findall(t)) for t in texts]


def fit_transform_multiview_tfidf(
    fit_texts: Sequence[str],
    transform_texts: Sequence[str],
    char_ngram: tuple[int, int] = (1, 5),
    min_df_char: int = 3,
    min_df_word: int = 3,
    max_feat_char: int = 350_000,
    max_feat_word: int = 220_000,
    max_feat_word_lc: int = 100_000,
    max_feat_punct: int = 15_000,
) -> tuple[csr_matrix, csr_matrix]:
    """Fit 4-view TF-IDF strictly on `fit_texts` and transform `(fit_texts, transform_texts)`."""
    v_char = TfidfVectorizer(
        analyzer="char",
        ngram_range=char_ngram,
        lowercase=False,
        sublinear_tf=True,
        min_df=min_df_char,
        max_features=max_feat_char,
        dtype=np.float32,
    )
    v_word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        lowercase=False,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b|[^\w\s]",
        min_df=min_df_word,
        max_features=max_feat_word,
        dtype=np.float32,
    )
    v_word_lc = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        lowercase=True,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
        min_df=min_df_word,
        max_features=max_feat_word_lc,
        dtype=np.float32,
    )
    v_punct = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 4),
        lowercase=False,
        sublinear_tf=True,
        token_pattern=r"\S+",
        min_df=min_df_word,
        max_features=max_feat_punct,
        dtype=np.float32,
    )

    fit_punct = _extract_punct_strings(fit_texts)
    trf_punct = _extract_punct_strings(transform_texts)

    Xc_f = v_char.fit_transform(fit_texts)
    Xc_t = v_char.transform(transform_texts)

    Xw_f = v_word.fit_transform(fit_texts)
    Xw_t = v_word.transform(transform_texts)

    Xwl_f = v_word_lc.fit_transform(fit_texts)
    Xwl_t = v_word_lc.transform(transform_texts)

    Xp_f = v_punct.fit_transform(fit_punct)
    Xp_t = v_punct.transform(trf_punct)

    X_fit = hstack([Xc_f * 1.15, Xw_f * 1.0, Xwl_f * 0.65, Xp_f * 0.45], format="csr", dtype=np.float32)
    X_trf = hstack([Xc_t * 1.15, Xw_t * 1.0, Xwl_t * 0.65, Xp_t * 0.45], format="csr", dtype=np.float32)
    return X_fit, X_trf


def load_clean_fullpool(train_df: pd.DataFrame) -> pd.DataFrame:
    """Load full clean openpool excluding flag_kb_proxy and deduplicated against train.csv."""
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


def load_or_build_dev10(train_df: pd.DataFrame, fullpool_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, str]:
    """Use /data/namethatllm/processed/pool_dev10.parquet if it exists; else build balanced 1200/class."""
    dev10_path = PROCESSED_DIR / "pool_dev10.parquet"
    if dev10_path.exists():
        p = pd.read_parquet(dev10_path)
        if "label" not in p.columns:
            p["label"] = p["model"].map(MODEL_TO_IDX).astype(np.int64)
        else:
            p["label"] = p["label"].astype(np.int64)
        if "match_weight" not in p.columns:
            p["match_weight"] = 1.0
        else:
            p["match_weight"] = p["match_weight"].fillna(1.0).astype(np.float64)
        train_keys = {_norm_text_key(t) for t in train_df["text"].tolist()}
        keep = [_norm_text_key(str(t)) not in train_keys for t in p["text"].tolist()]
        p = p.loc[keep].reset_index(drop=True)
        return p, str(dev10_path)

    if fullpool_df is None:
        fullpool_df = load_clean_fullpool(train_df)

    parts = []
    for c in range(NUM_CLASSES):
        sub = fullpool_df[fullpool_df["label"] == c]
        n_take = min(1200, len(sub))
        parts.append(sub.sample(n=n_take, random_state=SEED + c))
    dev10 = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return dev10, "built_in_memory_1200_per_class_from_openpool"


def compute_balanced_sample_weights(
    n_train: int,
    y_train: np.ndarray,
    y_pool: np.ndarray,
    pool_match_weight: np.ndarray,
    train_total_share: float = 0.45,
) -> np.ndarray:
    """Compute per-class balanced sample weights combining train_fold and pool, normalized to mean=1."""
    w_trn = np.zeros(n_train, dtype=np.float64)
    for c in range(NUM_CLASSES):
        m = y_train == c
        cnt = m.sum()
        if cnt > 0:
            w_trn[m] = 1.0 / cnt
    w_trn = w_trn * (train_total_share / max(w_trn.sum(), 1e-12))

    mw = np.clip(np.asarray(pool_match_weight, dtype=np.float64), 0.5, 2.0)
    w_pool = np.zeros(len(y_pool), dtype=np.float64)
    for c in range(NUM_CLASSES):
        m = y_pool == c
        if m.any():
            sub_mw = mw[m]
            w_pool[m] = sub_mw / max(sub_mw.sum(), 1e-12)
    w_pool = w_pool * ((1.0 - train_total_share) / max(w_pool.sum(), 1e-12))

    w = np.concatenate([w_trn, w_pool])
    w = w * (len(w) / max(w.sum(), 1e-12))
    return w


def fit_temp_on_margins(margins: np.ndarray, y: np.ndarray) -> float:
    res = minimize(
        lambda t: log_loss(y, softmax(margins / np.exp(t[0]), axis=1), labels=list(range(NUM_CLASSES))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    return float(np.exp(res.x[0]))


def fit_predict_sgd_lr(
    Xtr: csr_matrix,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: csr_matrix,
    n_train_rows: int,
    train_groups: np.ndarray,
    alpha: float = 1e-5,
    seeds: tuple[int, ...] = (42, 142, 242),
) -> np.ndarray:
    """Multi-seed SGD(log_loss) with leak-free internal-OOF temperature calibration on train_fold."""
    # Single internal 2-fold calibration on train_fold to align probability sharpness
    y_train_only = ytr[:n_train_rows]
    cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seeds[0])
    oof_margins = np.zeros((n_train_rows, NUM_CLASSES), dtype=np.float64)
    pool_idx = np.arange(n_train_rows, Xtr.shape[0])
    for in_tr, in_va in cv_in.split(np.zeros(n_train_rows), y_train_only, groups=train_groups):
        fit_idx = np.concatenate([in_tr, pool_idx])
        clf_in = SGDClassifier(
            loss="log_loss", alpha=alpha, max_iter=60, tol=1e-3, n_jobs=N_JOBS, random_state=seeds[0]
        )
        clf_in.fit(Xtr[fit_idx], ytr[fit_idx], sample_weight=wtr[fit_idx])
        oof_margins[in_va] = clf_in.decision_function(Xtr[in_va])
    temp = fit_temp_on_margins(oof_margins, y_train_only)

    val_margins = np.zeros((Xva.shape[0], NUM_CLASSES), dtype=np.float64)
    for sd in seeds:
        clf = SGDClassifier(
            loss="log_loss", alpha=alpha, max_iter=60, tol=1e-3, n_jobs=N_JOBS, random_state=sd
        )
        clf.fit(Xtr, ytr, sample_weight=wtr)
        val_margins += clf.decision_function(Xva)
    val_margins /= len(seeds)
    return softmax(val_margins / temp, axis=1)


def fit_predict_calibrated_svc(
    Xtr: csr_matrix,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: csr_matrix,
    n_train_rows: int,
    train_groups: np.ndarray,
    C: float = 0.3,
    tol: float = 1e-2,
    seed: int = SEED,
) -> np.ndarray:
    """Fit LinearSVC(dual=True) and calibrate softmax temperature strictly on internal-OOF train_fold margins."""
    y_train_only = ytr[:n_train_rows]
    cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    oof_margins = np.zeros((n_train_rows, NUM_CLASSES), dtype=np.float64)
    pool_idx = np.arange(n_train_rows, Xtr.shape[0])

    for in_tr, in_va in cv_in.split(np.zeros(n_train_rows), y_train_only, groups=train_groups):
        fit_idx = np.concatenate([in_tr, pool_idx])
        clf_in = LinearSVC(C=C, dual=True, tol=tol, max_iter=500, random_state=seed)
        clf_in.fit(Xtr[fit_idx], ytr[fit_idx], sample_weight=wtr[fit_idx])
        oof_margins[in_va] = clf_in.decision_function(Xtr[in_va])

    temp = fit_temp_on_margins(oof_margins, y_train_only)

    clf = LinearSVC(C=C, dual=True, tol=tol, max_iter=500, random_state=seed)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    val_margins = clf.decision_function(Xva)
    return softmax(val_margins / temp, axis=1)


def fit_predict_nbsvm(
    Xtr: csr_matrix,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: csr_matrix,
    n_train_rows: int,
    train_groups: np.ndarray,
    alpha_nb: float = 0.5,
    alpha_sgd: float = 1e-5,
    max_workers: int = 3,
    seed: int = SEED,
) -> np.ndarray:
    """Multiclass OvR L2-normalized NB-weighted SGD(log_loss) with leak-free internal-OOF temp calibration."""
    w_col = csr_matrix(wtr.astype(np.float32)[:, None])
    Xtr_w = Xtr.multiply(w_col).tocsr()
    total_feat = np.asarray(Xtr_w.sum(axis=0)).ravel().astype(np.float64)

    def _fit_one_class(c: int, fit_idx: np.ndarray | None, X_eval: csr_matrix) -> np.ndarray:
        if fit_idx is None:
            Xc = Xtr
            wc = wtr
            pos_mask = ytr == c
            p_vec = np.asarray(Xtr_w[pos_mask].sum(axis=0)).ravel().astype(np.float64) + alpha_nb
            q_vec = (total_feat - (p_vec - alpha_nb)) + alpha_nb
        else:
            Xc = Xtr[fit_idx]
            wc = wtr[fit_idx]
            Xc_w = Xtr_w[fit_idx]
            pos_mask = ytr[fit_idx] == c
            p_vec = np.asarray(Xc_w[pos_mask].sum(axis=0)).ravel().astype(np.float64) + alpha_nb
            tot_sub = np.asarray(Xc_w.sum(axis=0)).ravel().astype(np.float64)
            q_vec = (tot_sub - (p_vec - alpha_nb)) + alpha_nb

        p_vec /= max(p_vec.sum(), 1e-12)
        q_vec /= max(q_vec.sum(), 1e-12)
        r = np.log(p_vec / q_vec).astype(np.float32)

        # In-place L2 normalization on float32 NB-weighted copy keeps RAM tight
        Xc_nb = Xc.multiply(r).tocsr().astype(np.float32, copy=False)
        normalize(Xc_nb, norm="l2", axis=1, copy=False)
        Xe_nb = X_eval.multiply(r).tocsr().astype(np.float32, copy=False)
        normalize(Xe_nb, norm="l2", axis=1, copy=False)
        clf = SGDClassifier(
            loss="log_loss", alpha=alpha_sgd, max_iter=60, tol=1e-3, random_state=seed + c
        )
        clf.fit(Xc_nb, pos_mask.astype(np.int32), sample_weight=wc)
        out = clf.decision_function(Xe_nb)
        del Xc_nb, Xe_nb
        return out

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        val_cols = list(ex.map(lambda c: _fit_one_class(c, None, Xva), range(NUM_CLASSES)))
    val_margins = np.column_stack(val_cols)

    y_train_only = ytr[:n_train_rows]
    cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    oof_margins = np.zeros((n_train_rows, NUM_CLASSES), dtype=np.float64)
    pool_idx = np.arange(n_train_rows, Xtr.shape[0])
    for in_tr, in_va in cv_in.split(np.zeros(n_train_rows), y_train_only, groups=train_groups):
        fit_idx = np.concatenate([in_tr, pool_idx])
        X_in_va = Xtr[in_va]
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            in_cols = list(ex.map(lambda c: _fit_one_class(c, fit_idx, X_in_va), range(NUM_CLASSES)))
        oof_margins[in_va] = np.column_stack(in_cols)

    del Xtr_w
    gc.collect()
    temp = fit_temp_on_margins(oof_margins, y_train_only)
    return softmax(val_margins / temp, axis=1)


# ---------------------------------------------------------------------------
# CPU PyTorch Residual MLP for Dense Stylometrics + Compression + SVD
# ---------------------------------------------------------------------------
class ResMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 384, num_classes: int = NUM_CLASSES, dropout: float = 0.35):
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
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
        )
        self.head = nn.Linear(hidden // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = F.gelu(h + self.block1(h))
        h = self.block2(h)
        return self.head(h)


def train_predict_mlp(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: np.ndarray,
    seeds: tuple[int, ...] = (42, 1042),
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
) -> np.ndarray:
    """Standardize strictly on Xtr, train multi-seed CPU PyTorch ResMLP with weighted CE + label smoothing."""
    sc = StandardScaler()
    Xtr_s = np.clip(sc.fit_transform(np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)), -8.0, 8.0).astype(np.float32)
    Xva_s = np.clip(sc.transform(np.nan_to_num(Xva, nan=0.0, posinf=0.0, neginf=0.0)), -8.0, 8.0).astype(np.float32)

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

        model = ResMLP(in_dim=Xtr_s.shape[1], hidden=384, num_classes=NUM_CLASSES, dropout=0.35)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

        model.train()
        for _ in range(epochs):
            for xb, yb, wb in loader:
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss_vec = F.cross_entropy(logits, yb, reduction="none", label_smoothing=0.05)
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
# Stage 1: Train-only Baselines
# ---------------------------------------------------------------------------
def run_stage_train(df: pd.DataFrame, stylo_train: pd.DataFrame) -> dict[str, dict]:
    print("\n" + "=" * 72)
    print("STAGE 1: TRAIN-ONLY BASELINES")
    print("=" * 72)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    texts = df["text"].tolist()
    groups = df["prompt_id"].to_numpy()
    X_stylo_all = stylo_train.to_numpy(dtype=np.float32)

    oof_tfidf_lr = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_stylo_lgbm = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)

    lgbm_importances = []
    comp_cols: list[str] = []

    t0_all = time.time()
    for f in range(5):
        t0 = time.time()
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        trn_texts = [texts[i] for i in trn_idx]
        val_texts = [texts[i] for i in val_idx]

        # 1. Multi-view TF-IDF + LR (train-only)
        Xtr, Xva = fit_transform_multiview_tfidf(
            trn_texts, val_texts, char_ngram=(1, 6), min_df_char=2, min_df_word=2
        )
        lr = LogisticRegression(C=8.0, solver="lbfgs", max_iter=1000, random_state=SEED + f)
        lr.fit(Xtr, y[trn_idx])
        oof_tfidf_lr[val_idx] = lr.predict_proba(Xva)
        bacc_lr = balanced_accuracy_score(y[val_idx], oof_tfidf_lr[val_idx].argmax(axis=1))

        # 2. Dense stylo + fold-safe class-conditional compression -> LightGBM (train-only)
        comp = ClassCompressionExtractor(dict_size=65536, level=9, n_jobs=N_JOBS, seed=SEED + f)
        c_trn_df = comp.fit_transform_oof(trn_texts, y[trn_idx], groups=groups[trn_idx], n_splits=4)
        c_val_df = comp.transform(val_texts)
        if not comp_cols:
            comp_cols = list(c_trn_df.columns)

        Xtr_d = np.hstack([X_stylo_all[trn_idx], c_trn_df.to_numpy(dtype=np.float32)])
        Xva_d = np.hstack([X_stylo_all[val_idx], c_val_df.to_numpy(dtype=np.float32)])

        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=550,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.6,
            reg_alpha=0.5,
            reg_lambda=2.0,
            n_jobs=N_JOBS,
            random_state=SEED + f,
            verbose=-1,
        )
        gbm.fit(Xtr_d, y[trn_idx])
        oof_stylo_lgbm[val_idx] = gbm.predict_proba(Xva_d)
        lgbm_importances.append(gbm.booster_.feature_importance(importance_type="gain"))
        bacc_gbm = balanced_accuracy_score(y[val_idx], oof_stylo_lgbm[val_idx].argmax(axis=1))

        print(f"  [Train-only Fold {f}] tfidf_lr={bacc_lr:.4f} | stylo_lgbm={bacc_gbm:.4f} ({time.time()-t0:.1f}s)")

    m_lr = save_oof(
        "cls_tfidf_lr_train",
        oof_tfidf_lr,
        meta={"family": "classical_sparse", "data": "train_only", "views": "char1-6+word1-3+wordlc1-2+punct1-4", "C": 8.0},
        df=df,
    )
    m_gbm = save_oof(
        "cls_stylo_lgbm_train",
        oof_stylo_lgbm,
        meta={"family": "classical_gbdt", "data": "train_only", "features": f"{stylo_train.shape[1]}_stylo+{len(comp_cols)}_zstd"},
        df=df,
    )
    print(f"Saved cls_tfidf_lr_train   : bacc={m_lr['balanced_accuracy']:.5f} LL={m_lr['log_loss']:.4f} cal_LL={m_lr['calibrated_log_loss']:.4f}")
    print(f"Saved cls_stylo_lgbm_train : bacc={m_gbm['balanced_accuracy']:.5f} LL={m_gbm['log_loss']:.4f} cal_LL={m_gbm['calibrated_log_loss']:.4f}")
    print(f"Stage 1 finished in {time.time() - t0_all:.1f}s")

    feat_names = list(stylo_train.columns) + comp_cols
    mean_gain = np.mean(lgbm_importances, axis=0)
    top_feats = sorted(zip(feat_names, mean_gain.tolist()), key=lambda kv: -kv[1])[:40]
    return {"cls_tfidf_lr_train": m_lr, "cls_stylo_lgbm_train": m_gbm, "top_feats_train_lgbm": top_feats}


# ---------------------------------------------------------------------------
# Stage 2: Dev10 Pool + Upweighted Train (Sparse + Dense Suite)
# ---------------------------------------------------------------------------
def run_stage_dev10(
    df: pd.DataFrame,
    stylo_train: pd.DataFrame,
    dev10_df: pd.DataFrame,
    dev10_source: str,
) -> dict[str, dict]:
    print("\n" + "=" * 72)
    print(f"STAGE 2: DEV10 POOL ({len(dev10_df)} rows) + UPWEIGHTED TRAIN")
    print(f"  Pool source: {dev10_source}")
    print("=" * 72)

    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    texts = df["text"].tolist()
    groups = df["prompt_id"].to_numpy()
    X_stylo_tr_all = stylo_train.to_numpy(dtype=np.float32)

    pool_texts = dev10_df["text"].tolist()
    y_pool = dev10_df["label"].to_numpy(dtype=np.int64)
    mw_pool = dev10_df["match_weight"].to_numpy(dtype=np.float64)

    t0_all = time.time()

    # 1. Fit 4-view TF-IDF ONCE strictly on disjoint dev10 pool (0% train.csv overlap -> 100% leak-free!)
    t_v = time.time()
    X_pool_tfidf, X_train_tfidf = fit_transform_multiview_tfidf(
        pool_texts,
        texts,
        char_ngram=(1, 5),
        min_df_char=3,
        min_df_word=3,
        max_feat_char=350_000,
        max_feat_word=220_000,
        max_feat_word_lc=100_000,
        max_feat_punct=15_000,
    )
    print(f"  Fit TF-IDF on dev10 ONCE + transform train: pool={X_pool_tfidf.shape}, train={X_train_tfidf.shape} ({time.time()-t_v:.1f}s)")

    # 2. Fit TruncatedSVD(256) ONCE strictly on disjoint dev10 pool (unsupervised, 100% leak-free!)
    t_s = time.time()
    svd = TruncatedSVD(n_components=256, n_iter=5, random_state=SEED)
    svd_pool = svd.fit_transform(X_pool_tfidf).astype(np.float32)
    svd_train = svd.transform(X_train_tfidf).astype(np.float32)
    del svd
    gc.collect()
    print(f"  Fit TruncatedSVD(256) on dev10 ONCE: pool={svd_pool.shape} ({time.time()-t_s:.1f}s)")

    oof_lr = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_svm = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_nbsvm = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)

    # --- Phase 2A: Sparse Linear Models on Dev10 + Train ---
    print("\n--- Stage 2A: Sparse TF-IDF Models (LR, LinearSVC, NB-SVM) ---")
    for f in range(5):
        t0 = time.time()
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        n_trn = len(trn_idx)

        y_comb = np.concatenate([y[trn_idx], y_pool])
        w_comb = compute_balanced_sample_weights(
            n_train=n_trn,
            y_train=y[trn_idx],
            y_pool=y_pool,
            pool_match_weight=mw_pool,
            train_total_share=0.40,
        )

        Xtr = vstack([X_train_tfidf[trn_idx], X_pool_tfidf], format="csr")
        Xva = X_train_tfidf[val_idx]

        t_m = time.time()
        oof_lr[val_idx] = fit_predict_sgd_lr(
            Xtr, y_comb, w_comb, Xva,
            n_train_rows=n_trn, train_groups=groups[trn_idx],
            alpha=1e-5, seeds=(SEED + f, SEED + 100 + f, SEED + 200 + f),
        )
        print(f"  [Dev10-Sparse Fold {f}] tfidf_lr_dev10    : bacc={balanced_accuracy_score(y[val_idx], oof_lr[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        t_m = time.time()
        oof_svm[val_idx] = fit_predict_calibrated_svc(
            Xtr, y_comb, w_comb, Xva,
            n_train_rows=n_trn, train_groups=groups[trn_idx],
            C=0.25, tol=1e-2, seed=SEED + f,
        )
        print(f"  [Dev10-Sparse Fold {f}] tfidf_svm_dev10   : bacc={balanced_accuracy_score(y[val_idx], oof_svm[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        t_m = time.time()
        oof_nbsvm[val_idx] = fit_predict_nbsvm(
            Xtr, y_comb, w_comb, Xva,
            n_train_rows=n_trn, train_groups=groups[trn_idx],
            alpha_nb=0.5, alpha_sgd=1e-5, max_workers=3, seed=SEED + f,
        )
        print(f"  [Dev10-Sparse Fold {f}] tfidf_nbsvm_dev10 : bacc={balanced_accuracy_score(y[val_idx], oof_nbsvm[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        del Xtr, Xva
        gc.collect()
        print(f"  [Dev10-Sparse Fold {f}] fold elapsed: {time.time() - t0:.1f}s")

    # Free sparse matrices completely before dense extraction & GBDT/CatBoost/MLP!
    del X_pool_tfidf, X_train_tfidf
    gc.collect()

    results = {}
    sparse_specs = [
        ("cls_tfidf_lr_dev10", oof_lr, {"family": "classical_sparse", "data": "dev10+train", "solver": "sgd_log_loss_3seed", "alpha": 1e-5, "train_share": 0.40}),
        ("cls_tfidf_svm_dev10", oof_svm, {"family": "classical_sparse", "data": "dev10+train", "solver": "LinearSVC", "C": 0.25, "cal": "oof_temp"}),
        ("cls_tfidf_nbsvm_dev10", oof_nbsvm, {"family": "classical_sparse", "data": "dev10+train", "solver": "nbsvm_l2_sgd", "alpha_nb": 0.5, "alpha_sgd": 1e-5}),
    ]
    for name, probs, meta in sparse_specs:
        meta["pool_source"] = dev10_source
        m = save_oof(name, probs, meta=meta, df=df)
        results[name] = m
        print(f"Saved {name:26s}: bacc={m['balanced_accuracy']:.5f} LL={m['log_loss']:.4f} cal_LL={m['calibrated_log_loss']:.4f}")

    # --- Phase 2B: Dense Stylo + ClassCompression + SVD Models (LGBM, CatBoost, ResMLP) ---
    print("\n--- Stage 2B: Dense Stylo + Compression + SVD Models (LightGBM, CatBoost, ResMLP) ---")
    t_st = time.time()
    stylo_pool = extract_stylo_df(pool_texts, n_jobs=N_JOBS)
    X_stylo_pool = stylo_pool.to_numpy(dtype=np.float32)
    print(f"  Extracted dev10 stylo features: {stylo_pool.shape} in {time.time() - t_st:.1f}s")

    oof_lgbm = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_cat = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_mlp = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)

    lgbm_importances = []
    comp_cols: list[str] = []

    for f in range(5):
        t0 = time.time()
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        n_trn = len(trn_idx)

        trn_texts_comb = [texts[i] for i in trn_idx] + pool_texts
        val_texts = [texts[i] for i in val_idx]
        y_comb = np.concatenate([y[trn_idx], y_pool])
        w_comb = compute_balanced_sample_weights(
            n_train=n_trn,
            y_train=y[trn_idx],
            y_pool=y_pool,
            pool_match_weight=mw_pool,
            train_total_share=0.40,
        )

        # Strictly fold-safe supervised class-conditional compression (internal OOF on train_fold + pool)
        t_m = time.time()
        comb_groups = np.concatenate(
            [groups[trn_idx].astype(str), np.array([f"pool_{i}" for i in range(len(pool_texts))], dtype=object)]
        )
        comp = ClassCompressionExtractor(dict_size=65536, level=9, n_jobs=N_JOBS, seed=SEED + f)
        c_tr_df = comp.fit_transform_oof(trn_texts_comb, y_comb, groups=comb_groups, n_splits=5)
        c_va_df = comp.transform(val_texts)
        if not comp_cols:
            comp_cols = list(c_tr_df.columns)
        c_tr = c_tr_df.to_numpy(dtype=np.float32)
        c_va = c_va_df.to_numpy(dtype=np.float32)
        print(f"  [Dev10-Dense Fold {f}] ClassCompression    : shape={c_tr.shape} ({time.time()-t_m:.1f}s)")

        X_stylo_comb = np.vstack([X_stylo_tr_all[trn_idx], X_stylo_pool])
        X_stylo_val = X_stylo_tr_all[val_idx]
        svd_tr = np.vstack([svd_train[trn_idx], svd_pool])
        svd_va = svd_train[val_idx]

        # Matrix for GBDTs: stylo (133) + compression (59) + SVD(128) = 320
        Xtr_gbdt = np.hstack([X_stylo_comb, c_tr, svd_tr[:, :128]])
        Xva_gbdt = np.hstack([X_stylo_val, c_va, svd_va[:, :128]])

        # 7. cls_stylo_lgbm_dev10
        t_m = time.time()
        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=850,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            n_jobs=N_JOBS,
            random_state=SEED + f,
            verbose=-1,
        )
        gbm.fit(Xtr_gbdt, y_comb, sample_weight=w_comb)
        oof_lgbm[val_idx] = gbm.predict_proba(Xva_gbdt)
        lgbm_importances.append(gbm.booster_.feature_importance(importance_type="gain"))
        print(f"  [Dev10-Dense Fold {f}] stylo_lgbm_dev10    : bacc={balanced_accuracy_score(y[val_idx], oof_lgbm[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        # 8. cls_stylo_catboost_dev10
        t_m = time.time()
        cb = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1200,
            learning_rate=0.06,
            depth=6,
            l2_leaf_reg=5.0,
            rsm=0.5,
            thread_count=N_JOBS,
            random_seed=SEED + f,
            task_type="CPU",
            allow_writing_files=False,
            verbose=0,
        )
        cb.fit(Xtr_gbdt, y_comb, sample_weight=w_comb)
        oof_cat[val_idx] = cb.predict_proba(Xva_gbdt)
        print(f"  [Dev10-Dense Fold {f}] stylo_catboost_dev10: bacc={balanced_accuracy_score(y[val_idx], oof_cat[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        # 9. cls_stylo_mlp_dev10: stylo (133) + compression (59) + SVD(256) = 448
        t_m = time.time()
        Xtr_mlp = np.hstack([X_stylo_comb, c_tr, svd_tr])
        Xva_mlp = np.hstack([X_stylo_val, c_va, svd_va])
        oof_mlp[val_idx] = train_predict_mlp(
            Xtr_mlp,
            y_comb,
            w_comb,
            Xva_mlp,
            seeds=(SEED + f, SEED + 100 + f),
            epochs=24,
            batch_size=256,
            lr=1.5e-3,
            weight_decay=2e-2,
        )
        print(f"  [Dev10-Dense Fold {f}] stylo_mlp_dev10     : bacc={balanced_accuracy_score(y[val_idx], oof_mlp[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        del Xtr_gbdt, Xva_gbdt, Xtr_mlp, Xva_mlp, svd_tr, svd_va, c_tr, c_va
        gc.collect()
        print(f"  [Dev10-Dense Fold {f}] fold elapsed: {time.time() - t0:.1f}s")

    del svd_pool, svd_train, X_stylo_pool
    gc.collect()

    dense_specs = [
        ("cls_stylo_lgbm_dev10", oof_lgbm, {"family": "classical_gbdt", "data": "dev10+train", "svd": 128}),
        ("cls_stylo_catboost_dev10", oof_cat, {"family": "classical_gbdt", "data": "dev10+train", "svd": 128}),
        ("cls_stylo_mlp_dev10", oof_mlp, {"family": "classical_mlp", "data": "dev10+train", "svd": 256}),
    ]
    print("\n--- Stage 2B Saved OOF Summary ---")
    for name, probs, meta in dense_specs:
        meta["pool_source"] = dev10_source
        m = save_oof(name, probs, meta=meta, df=df)
        results[name] = m
        print(f"Saved {name:26s}: bacc={m['balanced_accuracy']:.5f} LL={m['log_loss']:.4f} cal_LL={m['calibrated_log_loss']:.4f}")
    print(f"Stage 2 finished in {time.time() - t0_all:.1f}s")

    feat_names = list(stylo_train.columns) + comp_cols + [f"svd_{i:03d}" for i in range(128)]
    mean_gain = np.mean(lgbm_importances, axis=0)
    top_feats = sorted(zip(feat_names, mean_gain.tolist()), key=lambda kv: -kv[1])[:40]
    results["top_feats_dev10_lgbm"] = top_feats
    return results


# ---------------------------------------------------------------------------
# Stage 3: Full Clean OpenPool (~155.8k rows) + Upweighted Train
# ---------------------------------------------------------------------------
def run_stage_fullpool(df: pd.DataFrame, fullpool_df: pd.DataFrame) -> dict[str, dict]:
    print("\n" + "=" * 72)
    print(f"STAGE 3: FULL CLEAN OPENPOOL ({len(fullpool_df)} rows) + UPWEIGHTED TRAIN")
    print("=" * 72)

    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    texts = df["text"].tolist()
    groups = df["prompt_id"].to_numpy()

    pool_texts = fullpool_df["text"].tolist()
    y_pool = fullpool_df["label"].to_numpy(dtype=np.int64)
    mw_pool = fullpool_df["match_weight"].to_numpy(dtype=np.float64)

    t0_all = time.time()

    # Fit 4-view TF-IDF ONCE strictly on disjoint full clean pool (0% train.csv overlap -> 100% leak-free!)
    t_v = time.time()
    X_pool_tfidf, X_train_tfidf = fit_transform_multiview_tfidf(
        pool_texts,
        texts,
        char_ngram=(1, 5),
        min_df_char=5,
        min_df_word=5,
        max_feat_char=450_000,
        max_feat_word=300_000,
        max_feat_word_lc=130_000,
        max_feat_punct=20_000,
    )
    print(f"  Fit TF-IDF on fullpool ONCE + transform train: pool={X_pool_tfidf.shape}, train={X_train_tfidf.shape} ({time.time()-t_v:.1f}s)")

    oof_lr_full = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_mh_full = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)

    for f in range(5):
        t0 = time.time()
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)
        n_trn = len(trn_idx)

        y_comb = np.concatenate([y[trn_idx], y_pool])
        # Equal class totals; train fold gets 35% of effective weight (~39x per train row vs pool row)
        w_comb = compute_balanced_sample_weights(
            n_train=n_trn,
            y_train=y[trn_idx],
            y_pool=y_pool,
            pool_match_weight=mw_pool,
            train_total_share=0.35,
        )

        Xtr = vstack([X_train_tfidf[trn_idx], X_pool_tfidf], format="csr")
        Xva = X_train_tfidf[val_idx]

        # 6. cls_tfidf_lr_fullpool (3-seed calibrated SGD log_loss on FULL clean pool + upweighted train)
        t_m = time.time()
        oof_lr_full[val_idx] = fit_predict_sgd_lr(
            Xtr, y_comb, w_comb, Xva,
            n_train_rows=n_trn, train_groups=groups[trn_idx],
            alpha=3e-6, seeds=(SEED + f, SEED + 100 + f, SEED + 200 + f),
        )
        print(f"  [FullPool Fold {f}] tfidf_lr_fullpool    : bacc={balanced_accuracy_score(y[val_idx], oof_lr_full[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        # Bonus strong fullpool model: calibrated SGD modified_huber (smooth quadratic-hinge SVM, zero extra RAM!)
        t_m = time.time()
        y_train_only = y_comb[:n_trn]
        cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + f)
        oof_m = np.zeros((n_trn, NUM_CLASSES), dtype=np.float64)
        pool_idx = np.arange(n_trn, Xtr.shape[0])
        for in_tr, in_va in cv_in.split(np.zeros(n_trn), y_train_only, groups=groups[trn_idx]):
            fit_idx = np.concatenate([in_tr, pool_idx])
            clf_in = SGDClassifier(loss="modified_huber", alpha=4e-6, max_iter=50, tol=1e-3, n_jobs=N_JOBS, random_state=SEED + f)
            clf_in.fit(Xtr[fit_idx], y_comb[fit_idx], sample_weight=w_comb[fit_idx])
            oof_m[in_va] = clf_in.decision_function(Xtr[in_va])
        temp_mh = fit_temp_on_margins(oof_m, y_train_only)
        val_m = np.zeros((Xva.shape[0], NUM_CLASSES), dtype=np.float64)
        for sd in (SEED + f, SEED + 100 + f):
            clf_mh = SGDClassifier(loss="modified_huber", alpha=4e-6, max_iter=50, tol=1e-3, n_jobs=N_JOBS, random_state=sd)
            clf_mh.fit(Xtr, y_comb, sample_weight=w_comb)
            val_m += clf_mh.decision_function(Xva)
        val_m /= 2.0
        oof_mh_full[val_idx] = softmax(val_m / temp_mh, axis=1)
        print(f"  [FullPool Fold {f}] tfidf_svm_fullpool   : bacc={balanced_accuracy_score(y[val_idx], oof_mh_full[val_idx].argmax(1)):.4f} ({time.time()-t_m:.1f}s)")

        del Xtr, Xva
        gc.collect()
        print(f"  [FullPool Fold {f}] total elapsed: {time.time() - t0:.1f}s")

    del X_pool_tfidf, X_train_tfidf
    gc.collect()

    m_lr = save_oof(
        "cls_tfidf_lr_fullpool",
        oof_lr_full,
        meta={"family": "classical_sparse", "data": f"fullpool_{len(fullpool_df)}+train", "solver": "sgd_log_loss_3seed", "alpha": 3e-6, "train_share": 0.35},
        df=df,
    )
    m_svm = save_oof(
        "cls_tfidf_svm_fullpool",
        oof_mh_full,
        meta={"family": "classical_sparse", "data": f"fullpool_{len(fullpool_df)}+train", "solver": "sgd_modified_huber_2seed", "alpha": 4e-6, "train_share": 0.35},
        df=df,
    )
    print(f"\nSaved cls_tfidf_lr_fullpool  : bacc={m_lr['balanced_accuracy']:.5f} LL={m_lr['log_loss']:.4f} cal_LL={m_lr['calibrated_log_loss']:.4f}")
    print(f"Saved cls_tfidf_svm_fullpool : bacc={m_svm['balanced_accuracy']:.5f} LL={m_svm['log_loss']:.4f} cal_LL={m_svm['calibrated_log_loss']:.4f}")
    print(f"Stage 3 finished in {time.time() - t0_all:.1f}s")
    return {"cls_tfidf_lr_fullpool": m_lr, "cls_tfidf_svm_fullpool": m_svm}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CPU Classical & Stylometric Model Suite")
    parser.add_argument(
        "--stage",
        choices=["all", "train", "dev10", "fullpool"],
        default="all",
        help="Which stage(s) to run",
    )
    args = parser.parse_args()

    t_start = time.time()
    df = load_folds()
    print(f"Loaded frozen folds: {df.shape}, folds={sorted(df['fold'].unique().tolist())}")

    # Load or extract dense stylometric features for train.csv
    stylo_path = PROCESSED_DIR / "stylo_train.parquet"
    if stylo_path.exists():
        loaded = pd.read_parquet(stylo_path)
        if len(loaded) == len(df) and "id" in loaded.columns and (loaded["id"].to_numpy() == df["id"].to_numpy()).all():
            stylo_train = loaded.drop(columns=["id"])
            print(f"Loaded cached train stylometrics from {stylo_path}: shape={stylo_train.shape}")
        else:
            stylo_train = None
    else:
        stylo_train = None

    if stylo_train is None:
        t0 = time.time()
        stylo_train = extract_stylo_df(df["text"].tolist(), n_jobs=N_JOBS)
        stylo_to_save = stylo_train.copy()
        stylo_to_save.insert(0, "id", df["id"].to_numpy())
        stylo_to_save.to_parquet(stylo_path, index=False)
        print(f"Saved train stylometric features to {stylo_path}: shape={stylo_train.shape} ({time.time()-t0:.1f}s)")

    fi_path = PROCESSED_DIR / "classical_feature_importance.json"
    fi_data = json.loads(fi_path.read_text()) if fi_path.exists() else {}

    if args.stage in ("all", "train"):
        res1 = run_stage_train(df, stylo_train)
        fi_data["train_lgbm_top40"] = res1["top_feats_train_lgbm"]
        fi_path.write_text(json.dumps(fi_data, indent=2))

    fullpool_df = None
    if args.stage in ("all", "dev10"):
        dev10_path = PROCESSED_DIR / "pool_dev10.parquet"
        if not dev10_path.exists():
            fullpool_df = load_clean_fullpool(df)
        dev10_df, dev10_source = load_or_build_dev10(df, fullpool_df=fullpool_df)
        res2 = run_stage_dev10(df, stylo_train, dev10_df, dev10_source)
        fi_data["dev10_lgbm_top40"] = res2["top_feats_dev10_lgbm"]
        fi_path.write_text(json.dumps(fi_data, indent=2))
        del dev10_df
        gc.collect()

    if args.stage in ("all", "fullpool"):
        if fullpool_df is None:
            fullpool_df = load_clean_fullpool(df)
        run_stage_fullpool(df, fullpool_df)

    print(f"\nALL REQUESTED STAGES COMPLETE in {(time.time() - t_start) / 60:.2f} min.")


if __name__ == "__main__":
    main()
