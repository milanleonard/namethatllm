"""Dedicated High-Resolution Sibling-Cluster Specialists (244.6k Clean+T1 Pool + Train).

Trains strictly leak-free 5-fold specialists on the 3 hardest confusion clusters:
  - Cluster A (gpt56)     : gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra (3-way)
  - Cluster B (gemflash)  : gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash (3-way)
  - Cluster C (claude_glm): 5 Claude models + glm-5.3 + glm-5.3-flash (7-way)

Each cluster combines:
  1. High-res char(1,6)+word(1,3)+word_lc(1,2)+punct(1,4) TF-IDF 3-seed SGD(log_loss)
     with strictly in-fold CV-tuned (alpha, train_share)
  2. Within-cluster OvR NB-SVM (comparing each sibling strictly against its cluster rivals)
  3. Within-cluster balanced-cap Zstd(110k, L9) + 133 stylometrics + cluster SVD(128) -> LightGBM

Saves cluster-conditional OOFs to /data/namethatllm/processed/specialists/ and builds
a strictly leak-free specialist-refined 18-class OOF (cls_specialist_refined_t1).

Run via:
  pt-q -t 32 -m 48 -n cpu_specialists -- env PYTHONUNBUFFERED=1 /data/namethatllm/venv/bin/python scripts/run_sibling_specialists.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "32"
os.environ["OPENBLAS_NUM_THREADS"] = "32"
os.environ["MKL_NUM_THREADS"] = "32"
os.environ["NUMEXPR_NUM_THREADS"] = "32"

import gc
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import zstandard as zstd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack, vstack
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import normalize

from ntl.config import MODEL_TO_IDX, OOF_DIR, PROCESSED_DIR
from ntl.eval import evaluate_oof, save_oof
from ntl.folds import load_folds

N_JOBS = 32
SEED = 42
BAL_PER_CLASS = 5000

TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}

CLUSTERS: dict[str, list[str]] = {
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "gemflash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "claude_glm": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "glm-5.3",
        "glm-5.3-flash",
    ],
}

SPECIALISTS_DIR = PROCESSED_DIR / "specialists"
STYLO_POOL_CACHE = PROCESSED_DIR / "stylo_pool_clean_t1.parquet"


def load_pool_t1() -> pd.DataFrame:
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


def _punct_preprocessor(s: str) -> str:
    return "".join(ch if not ch.isalnum() else " " for ch in s)


def _fit_one_tfidf_view(args: tuple[str, dict, float, list[str], list[str]]) -> tuple[str, csr_matrix, csr_matrix]:
    name, params, scale, pool_texts, train_texts = args
    p = dict(params)
    if p.pop("punct_mode", False):
        p["preprocessor"] = _punct_preprocessor
    vec = TfidfVectorizer(**p)
    Xp = vec.fit_transform(pool_texts)
    Xt = vec.transform(train_texts)
    if scale != 1.0:
        Xp.data *= np.float32(scale)
        Xt.data *= np.float32(scale)
    return name, Xp, Xt


def build_parallel_tfidf(
    specs: list[tuple[str, dict, float]],
    pool_texts: list[str],
    train_texts: list[str],
) -> tuple[csr_matrix, csr_matrix]:
    tasks = [(name, params, scale, pool_texts, train_texts) for name, params, scale in specs]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx) as ex:
        results = list(ex.map(_fit_one_tfidf_view, tasks))
    X_pool = hstack([r[1] for r in results], format="csr", dtype=np.float32)
    X_train = hstack([r[2] for r in results], format="csr", dtype=np.float32)
    del results
    gc.collect()
    return X_pool, X_train


def compute_balanced_weights(
    y_train: np.ndarray,
    y_pool: np.ndarray,
    num_classes: int,
    train_share: float,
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


def fit_temp_on_logits(logits: np.ndarray, y: np.ndarray, num_classes: int) -> float:
    res = minimize(
        lambda t: log_loss(y, softmax(logits / np.exp(t[0]), axis=1), labels=list(range(num_classes))),
        x0=[0.0],
        method="Nelder-Mead",
    )
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def _norm_probs(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Fast 32-thread Within-Cluster Balanced Zstd Extractor
# ---------------------------------------------------------------------------
class ClusterZstdExtractor:
    def __init__(
        self,
        num_classes: int,
        dict_size: int = 110_000,
        level: int = 9,
        softmax_temp: float = 0.75,
        n_jobs: int = N_JOBS,
        pool_cap_per_class: int = BAL_PER_CLASS,
        train_repeat: int = 2,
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
        chunk_sz = max(128, (n + chunks_per_cls - 1) // chunks_per_cls)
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

        diffs = []
        for i in range(self.num_classes):
            for j in range(i + 1, self.num_classes):
                diffs.append((centered[:, i] - centered[:, j])[:, None])
        blocks = [ratios, z_adv, probs, best_ratio, best_cen, margin_1_2, ratio_std, entropy]
        if diffs:
            blocks.append(np.hstack(diffs))
        return np.hstack(blocks).astype(np.float32)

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

        dicts = self._train_dicts(train_bytes, y_train, pool_bytes, y_pool, rng_seed=self.seed + 999)
        val_ratios = self._score_ratios(val_bytes, val_base, dicts)
        return self._ratios_to_matrix(oof_all), self._ratios_to_matrix(val_ratios)


# ---------------------------------------------------------------------------
# Strictly In-Fold CV Tuning for Specialist SGD + Fast Within-Cluster NB-SVM
# ---------------------------------------------------------------------------
def tune_sgd_hyperparams_in_fold(
    X_trn: csr_matrix,
    y_trn: np.ndarray,
    groups_trn: np.ndarray,
    X_pool: csr_matrix,
    y_pool: np.ndarray,
    num_classes: int,
    seed: int,
) -> tuple[float, float]:
    """Tune (alpha, train_share) strictly on internal 2-fold StratifiedGroupKFold of trn_c."""
    cv_in = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    splits = list(cv_in.split(np.zeros(len(y_trn)), y_trn, groups=groups_trn))

    best_cfg = (3e-5, 0.15)
    best_ll = float("inf")

    for train_share in (0.10, 0.20, 0.35):
        for alpha in (5e-6, 2e-5, 6e-5, 2e-4):
            oof_in = np.zeros((len(y_trn), num_classes), dtype=np.float64)
            for in_tr, in_va in splits:
                X_sub = vstack([X_trn[in_tr], X_pool], format="csr")
                y_sub = np.concatenate([y_trn[in_tr], y_pool])
                w_sub = compute_balanced_weights(y_trn[in_tr], y_pool, num_classes=num_classes, train_share=train_share)
                clf = SGDClassifier(
                    loss="log_loss",
                    penalty="l2",
                    alpha=alpha,
                    max_iter=45,
                    tol=1e-3,
                    n_jobs=N_JOBS,
                    random_state=seed,
                )
                clf.fit(X_sub, y_sub, sample_weight=w_sub)
                oof_in[in_va] = clf.predict_proba(X_trn[in_va])
            ll = float(log_loss(y_trn, _norm_probs(oof_in), labels=list(range(num_classes))))
            if ll < best_ll:
                best_ll = ll
                best_cfg = (alpha, train_share)
    return best_cfg


def fit_cluster_nbsvm_margins(
    Xtr: csr_matrix,
    ytr: np.ndarray,
    wtr: np.ndarray,
    Xva: csr_matrix,
    num_classes: int,
    alpha_nb: float = 0.5,
    alpha_sgd: float = 3.0e-5,
    seed: int = SEED,
) -> np.ndarray:
    """Fast OvR NB-SVM returning raw validation margins (calibrated strictly out-of-fold)."""
    n_rows = Xtr.shape[0]
    Y_w = csr_matrix(
        (wtr.astype(np.float64), (ytr, np.arange(n_rows, dtype=np.int32))),
        shape=(num_classes, n_rows),
    )
    cs = np.asarray((Y_w @ Xtr).todense(), dtype=np.float64)
    tot = cs.sum(axis=0)
    del Y_w

    def _one_c(c: int) -> np.ndarray:
        p_vec = cs[c] + alpha_nb
        q_vec = (tot - cs[c]) + alpha_nb
        p_vec /= max(p_vec.sum(), 1e-12)
        q_vec /= max(q_vec.sum(), 1e-12)
        r = np.log(p_vec / q_vec).astype(np.float32)

        Xc = Xtr.copy()
        Xc.data *= r[Xc.indices]
        normalize(Xc, norm="l2", axis=1, copy=False)

        Xe = Xva.copy()
        Xe.data *= r[Xe.indices]
        normalize(Xe, norm="l2", axis=1, copy=False)

        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=alpha_sgd,
            max_iter=50,
            tol=1e-3,
            random_state=seed + c,
        )
        clf.fit(Xc, (ytr == c).astype(np.int32), sample_weight=wtr)
        out = clf.decision_function(Xe)
        del Xc, Xe
        return out

    with ThreadPoolExecutor(max_workers=min(num_classes, 7)) as ex:
        cols = list(ex.map(_one_c, range(num_classes)))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Nested Leak-Free Blend of Cluster Specialist Components
# ---------------------------------------------------------------------------
def nested_cluster_blend(
    comp_oofs: list[np.ndarray],
    folds: np.ndarray,
    y_global: np.ndarray,
    global_ids: list[int],
) -> tuple[np.ndarray, list[float]]:
    K = len(global_ids)
    id_to_local = {g: i for i, g in enumerate(global_ids)}
    in_cluster = np.isin(y_global, global_ids)
    y_local = np.array([id_to_local.get(int(g), -1) for g in y_global], dtype=np.int64)

    n_comp = len(comp_oofs)
    oof_blend = np.zeros((len(y_global), K), dtype=np.float64)
    fold_weights = []

    for f in range(5):
        trn_c = (folds != f) & in_cluster
        val_all = folds == f

        cal_trn = []
        cal_val = []
        for p in comp_oofs:
            lp = np.log(_norm_probs(p))
            temp = fit_temp_on_logits(lp[trn_c], y_local[trn_c], K)
            cal_trn.append(np.log(_norm_probs(softmax(lp[trn_c] / temp, axis=1))))
            cal_val.append(np.log(_norm_probs(softmax(lp[val_all] / temp, axis=1))))

        stack_trn = np.stack(cal_trn, axis=0)
        stack_val = np.stack(cal_val, axis=0)

        def loss_fn(w_raw: np.ndarray) -> float:
            w = softmax(w_raw)
            comb = np.tensordot(w, stack_trn, axes=([0], [0]))
            return float(log_loss(y_local[trn_c], softmax(comb, axis=1), labels=list(range(K))))

        res = minimize(loss_fn, x0=np.zeros(n_comp), method="BFGS")
        w = softmax(res.x)
        fold_weights.append(w)
        oof_blend[val_all] = softmax(np.tensordot(w, stack_val, axes=([0], [0])), axis=1)

    return oof_blend, [round(float(x), 4) for x in np.mean(fold_weights, axis=0)]


# ---------------------------------------------------------------------------
# Train One Cluster Specialist
# ---------------------------------------------------------------------------
def train_cluster_specialist(
    cname: str,
    model_names: list[str],
    pool_t1: pd.DataFrame,
    X_stylo_pool: np.ndarray,
    folds_df: pd.DataFrame,
    X_stylo_train: np.ndarray,
    base_oof: np.ndarray,
    train_bytes_all: list[bytes],
    train_base_all: np.ndarray,
) -> dict:
    t0_all = time.time()
    global_ids = [MODEL_TO_IDX[m] for m in model_names]
    id_to_local = {g: i for i, g in enumerate(global_ids)}
    K = len(global_ids)

    print("\n" + "=" * 72, flush=True)
    print(f"CLUSTER SPECIALIST: {cname} ({K}-way: {model_names})", flush=True)
    print("=" * 72, flush=True)

    pool_mask = pool_t1["label"].isin(global_ids).to_numpy()
    pool_idx_orig = np.flatnonzero(pool_mask)
    pool_texts_c = pool_t1.iloc[pool_idx_orig]["text"].tolist()
    y_pool_c = np.array([id_to_local[int(g)] for g in pool_t1.iloc[pool_idx_orig]["label"].to_numpy()], dtype=np.int64)
    print(
        f"  Pool rows in {cname}: {len(pool_texts_c)} "
        f"(counts={np.bincount(y_pool_c, minlength=K).tolist()})",
        flush=True,
    )

    train_texts_all = folds_df["text"].astype(str).tolist()
    y_global = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    groups = folds_df["prompt_id"].to_numpy()
    in_cluster_train = np.isin(y_global, global_ids)
    y_local_train = np.array([id_to_local.get(int(g), -1) for g in y_global], dtype=np.int64)

    # Balanced subset of cluster pool for Zstd + LightGBM + SVD
    rng = np.random.default_rng(SEED)
    per_cls_cap = min(BAL_PER_CLASS, int(np.bincount(y_pool_c, minlength=K).min()))
    bal_local_idx = []
    for c in range(K):
        idx_c = np.flatnonzero(y_pool_c == c)
        bal_local_idx.append(rng.choice(idx_c, size=per_cls_cap, replace=False))
    bal_local_idx = np.concatenate(bal_local_idx)
    rng.shuffle(bal_local_idx)

    # 1. Parallel High-Res Within-Cluster TF-IDF strictly on pool_texts_c (ZERO train.csv overlap!)
    t_v = time.time()
    specs_c = [
        ("char1_6", dict(analyzer="char", ngram_range=(1, 6), max_features=400_000, sublinear_tf=True, lowercase=False, min_df=5, dtype=np.float32), 1.15),
        ("word1_3", dict(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=5, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32), 1.0),
        ("wordlc1_2", dict(analyzer="word", ngram_range=(1, 2), max_features=120_000, sublinear_tf=True, lowercase=True, min_df=5, dtype=np.float32), 0.65),
        ("punct1_4", dict(analyzer="char", ngram_range=(1, 4), max_features=25_000, sublinear_tf=True, lowercase=False, min_df=4, token_pattern=None, punct_mode=True, dtype=np.float32), 0.45),
    ]
    X_pool_c, X_train_all_c = build_parallel_tfidf(specs_c, pool_texts_c, train_texts_all)
    print(f"  [{cname}] Built high-res TF-IDF: pool={X_pool_c.shape} in {time.time() - t_v:.1f}s", flush=True)

    # Fit within-cluster SVD(128) strictly on disjoint balanced cluster pool
    t_s = time.time()
    svd = TruncatedSVD(n_components=128, n_iter=5, random_state=SEED)
    svd_pool_bal = svd.fit_transform(X_pool_c[bal_local_idx]).astype(np.float32)
    svd_train_all = svd.transform(X_train_all_c).astype(np.float32)
    del svd
    gc.collect()
    print(f"  [{cname}] Fit cluster SVD(128) on {len(bal_local_idx)} balanced rows in {time.time() - t_s:.1f}s", flush=True)

    # Precompute Zstd bytes & base lengths for balanced cluster pool
    pool_bal_texts = [pool_texts_c[i] for i in bal_local_idx]
    y_pool_bal = y_pool_c[bal_local_idx]
    X_stylo_pool_bal = X_stylo_pool[pool_idx_orig[bal_local_idx]]
    pool_bal_bytes = [t.encode("utf-8") for t in pool_bal_texts]
    zstd_helper = ClusterZstdExtractor(num_classes=K, dict_size=110_000, level=9, n_jobs=N_JOBS, seed=SEED)
    pool_bal_base = zstd_helper.compute_base_lens(pool_bal_bytes)

    oof_sgd = np.zeros((len(folds_df), K), dtype=np.float64)
    oof_nb_margins = np.zeros((len(folds_df), K), dtype=np.float64)
    oof_lgbm = np.zeros((len(folds_df), K), dtype=np.float64)
    chosen_cfgs = []

    dense_train_share = 0.18 if K <= 3 else 0.25
    zstd_train_rep = 2 if K <= 3 else 3

    for f in range(5):
        t0 = time.time()
        trn_c = np.flatnonzero((folds != f) & in_cluster_train)
        val_all = np.flatnonzero(folds == f)
        val_c = np.flatnonzero((folds == f) & in_cluster_train)
        y_trn_c = y_local_train[trn_c]

        # Strictly in-fold CV tuning of (alpha, train_share) on trn_c!
        best_alpha, best_share = tune_sgd_hyperparams_in_fold(
            X_train_all_c[trn_c], y_trn_c, groups[trn_c], X_pool_c, y_pool_c, num_classes=K, seed=SEED + f
        )
        chosen_cfgs.append({"fold": f, "alpha": best_alpha, "train_share": best_share})

        X_f = vstack([X_train_all_c[trn_c], X_pool_c], format="csr")
        y_f = np.concatenate([y_trn_c, y_pool_c])
        w_f = compute_balanced_weights(y_trn_c, y_pool_c, num_classes=K, train_share=best_share)

        # 1a. 3-seed High-Res TF-IDF SGD(log_loss)
        fold_p = np.zeros((len(val_all), K), dtype=np.float64)
        for sd in (42 + f, 1337 + f, 2027 + f):
            clf = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=best_alpha,
                max_iter=60,
                tol=1e-4,
                n_jobs=N_JOBS,
                random_state=sd,
            )
            clf.fit(X_f, y_f, sample_weight=w_f)
            fold_p += clf.predict_proba(X_train_all_c[val_all]) / 3.0
        oof_sgd[val_all] = fold_p

        # 1b. Within-Cluster NB-SVM (using fold-tuned regularization & train_share)
        oof_nb_margins[val_all] = fit_cluster_nbsvm_margins(
            X_f, y_f, w_f, X_train_all_c[val_all],
            num_classes=K, alpha_nb=0.5, alpha_sgd=best_alpha, seed=SEED + f,
        )
        del X_f

        # 1c. Within-Cluster Zstd(110k, L9) + Stylo(133) + SVD(128) -> Regularized LightGBM
        comp = ClusterZstdExtractor(
            num_classes=K,
            dict_size=110_000,
            level=9,
            softmax_temp=0.75,
            n_jobs=N_JOBS,
            pool_cap_per_class=per_cls_cap,
            train_repeat=zstd_train_rep,
            seed=SEED + f,
        )
        z_tr, z_va = comp.fit_transform_fold(
            [train_bytes_all[i] for i in trn_c],
            train_base_all[trn_c],
            y_trn_c,
            groups[trn_c],
            pool_bal_bytes,
            pool_bal_base,
            y_pool_bal,
            [train_bytes_all[i] for i in val_all],
            train_base_all[val_all],
            n_splits=4,
        )

        Xtr_d = np.hstack(
            [
                np.vstack([X_stylo_train[trn_c], X_stylo_pool_bal]),
                z_tr,
                np.vstack([svd_train_all[trn_c], svd_pool_bal]),
            ]
        ).astype(np.float32, copy=False)
        Xva_d = np.hstack([X_stylo_train[val_all], z_va, svd_train_all[val_all]]).astype(np.float32, copy=False)
        y_comb_d = np.concatenate([y_trn_c, y_pool_bal])
        w_comb_d = compute_balanced_weights(y_trn_c, y_pool_bal, num_classes=K, train_share=dense_train_share)

        gbm = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=K,
            n_estimators=650,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.4,
            reg_alpha=2.0,
            reg_lambda=10.0,
            n_jobs=N_JOBS,
            random_state=SEED + f,
            verbose=-1,
        )
        gbm.fit(Xtr_d, y_comb_d, sample_weight=w_comb_d)
        oof_lgbm[val_all] = gbm.predict_proba(Xva_d)

        b_sgd = balanced_accuracy_score(y_local_train[val_c], oof_sgd[val_c].argmax(1))
        b_nb = balanced_accuracy_score(y_local_train[val_c], oof_nb_margins[val_c].argmax(1))
        b_lgb = balanced_accuracy_score(y_local_train[val_c], oof_lgbm[val_c].argmax(1))
        print(
            f"  [{cname} Fold {f}] (a={best_alpha:.0e}, ts={best_share:.2f}) "
            f"sgd={b_sgd:.4f} | nbsvm={b_nb:.4f} | zstd_lgbm={b_lgb:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
        del z_tr, z_va, Xtr_d, Xva_d, gbm
        gc.collect()

    del X_pool_c, X_train_all_c, svd_pool_bal, svd_train_all
    gc.collect()

    # Leak-free nested 5-fold temp calibration on NB-SVM margins
    oof_nbsvm = np.zeros_like(oof_nb_margins, dtype=np.float64)
    for f in range(5):
        trn_c = (folds != f) & in_cluster_train
        val_all = folds == f
        temp = fit_temp_on_logits(oof_nb_margins[trn_c], y_local_train[trn_c], K)
        oof_nbsvm[val_all] = softmax(oof_nb_margins[val_all] / temp, axis=1)

    # Nested leak-free within-cluster specialist blend
    oof_blend, blend_weights = nested_cluster_blend(
        [oof_sgd, oof_nbsvm, oof_lgbm],
        folds=folds,
        y_global=y_global,
        global_ids=global_ids,
    )

    # Evaluate exact within-cluster metrics vs baseline cls_tfidf_sgd_fullpool_t1 restricted to cluster
    c_mask = in_cluster_train
    y_c_true = y_local_train[c_mask]
    base_c = _norm_probs(base_oof[c_mask][:, global_ids])

    def _eval_c(p: np.ndarray) -> dict[str, float]:
        pn = _norm_probs(p)
        return {
            "bacc": round(float(balanced_accuracy_score(y_c_true, pn.argmax(1))), 5),
            "log_loss": round(float(log_loss(y_c_true, pn, labels=list(range(K)))), 5),
        }

    m_base = _eval_c(base_c)
    m_sgd = _eval_c(oof_sgd[c_mask])
    m_nb = _eval_c(oof_nbsvm[c_mask])
    m_lgb = _eval_c(oof_lgbm[c_mask])
    m_blend = _eval_c(oof_blend[c_mask])
    delta_bacc = round(m_blend["bacc"] - m_base["bacc"], 5)

    print(f"\n  === {cname} WITHIN-CLUSTER SUMMARY ({int(c_mask.sum())} train rows, {K} classes) ===", flush=True)
    print(f"    Baseline (cls_tfidf_sgd_fullpool_t1) : bacc={m_base['bacc']:.5f}  ll={m_base['log_loss']:.4f}", flush=True)
    print(f"    Specialist High-Res TF-IDF SGD       : bacc={m_sgd['bacc']:.5f}  ll={m_sgd['log_loss']:.4f}", flush=True)
    print(f"    Specialist Within-Cluster NB-SVM     : bacc={m_nb['bacc']:.5f}  ll={m_nb['log_loss']:.4f}", flush=True)
    print(f"    Specialist Zstd+Stylo+SVD LightGBM   : bacc={m_lgb['bacc']:.5f}  ll={m_lgb['log_loss']:.4f}", flush=True)
    print(
        f"    Specialist Nested Blend {blend_weights} : bacc={m_blend['bacc']:.5f}  ll={m_blend['log_loss']:.4f}  "
        f"(delta bacc = {delta_bacc:+.5f})",
        flush=True,
    )

    SPECIALISTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(SPECIALISTS_DIR / f"{cname}_oof.npy", oof_blend.astype(np.float32))
    np.savez_compressed(
        SPECIALISTS_DIR / f"{cname}_components.npz",
        sgd=oof_sgd.astype(np.float32),
        nbsvm=oof_nbsvm.astype(np.float32),
        lgbm=oof_lgbm.astype(np.float32),
        blend=oof_blend.astype(np.float32),
        global_class_indices=np.array(global_ids, dtype=np.int64),
    )
    metrics = {
        "cluster": cname,
        "models": model_names,
        "global_class_indices": global_ids,
        "pool_rows": int(len(pool_texts_c)),
        "train_rows": int(c_mask.sum()),
        "in_fold_tuned_cfgs": chosen_cfgs,
        "blend_weights_sgd_nbsvm_lgbm": blend_weights,
        "baseline_cls_tfidf_sgd_fullpool_t1": m_base,
        "specialist_sgd": m_sgd,
        "specialist_nbsvm": m_nb,
        "specialist_lgbm": m_lgb,
        "specialist_blend": m_blend,
        "delta_bacc_vs_baseline": delta_bacc,
        "elapsed_sec": round(time.time() - t0_all, 1),
    }
    (SPECIALISTS_DIR / f"{cname}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return {"oof": oof_blend, "metrics": metrics, "global_ids": global_ids}


# ---------------------------------------------------------------------------
# Build Leak-Free Specialist-Refined 18-Class OOF (cls_specialist_refined_t1)
# ---------------------------------------------------------------------------
def build_specialist_refined_oof(
    base_oof: np.ndarray,
    cluster_results: dict[str, dict],
    folds_df: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    base_p = _norm_probs(base_oof)
    oof_refined = base_p.copy()

    tuned_alphas: dict[str, list[float]] = {c: [] for c in cluster_results}
    tuned_temps: dict[str, list[float]] = {c: [] for c in cluster_results}
    alpha_grid = np.linspace(0.0, 1.0, 41)

    for f in range(5):
        trn_all = np.flatnonzero(folds != f)
        val_all = np.flatnonzero(folds == f)
        p_val = base_p[val_all].copy()

        for cname, res in cluster_results.items():
            g_ids = res["global_ids"]
            K = len(g_ids)
            id_to_local = {g: i for i, g in enumerate(g_ids)}
            spec_p = _norm_probs(res["oof"])

            trn_c = trn_all[np.isin(y[trn_all], g_ids)]
            y_loc = np.array([id_to_local[int(g)] for g in y[trn_c]], dtype=np.int64)

            q_base_trn = _norm_probs(base_p[trn_c][:, g_ids])
            q_spec_trn = _norm_probs(spec_p[trn_c])
            lp_base_trn = np.log(q_base_trn)
            lp_spec_trn = np.log(q_spec_trn)

            t_base = fit_temp_on_logits(lp_base_trn, y_loc, K)
            t_spec = fit_temp_on_logits(lp_spec_trn, y_loc, K)
            cal_base_trn = lp_base_trn / t_base
            cal_spec_trn = lp_spec_trn / t_spec

            best_alpha = 0.0
            best_ll = float("inf")
            for alpha in alpha_grid:
                comb = (1.0 - alpha) * cal_base_trn + alpha * cal_spec_trn
                ll = float(log_loss(y_loc, softmax(comb, axis=1), labels=list(range(K))))
                if ll < best_ll:
                    best_ll = ll
                    best_alpha = float(alpha)

            tuned_alphas[cname].append(round(best_alpha, 4))
            tuned_temps[cname].append(round(t_spec, 4))

            mass = p_val[:, g_ids].sum(axis=1, keepdims=True)
            q_base_val = _norm_probs(p_val[:, g_ids])
            q_spec_val = _norm_probs(spec_p[val_all])
            comb_val = (1.0 - best_alpha) * (np.log(q_base_val) / t_base) + best_alpha * (np.log(q_spec_val) / t_spec)
            q_ref = softmax(comb_val, axis=1)
            p_val[:, g_ids] = mass * q_ref

        oof_refined[val_all] = _norm_probs(p_val)

    info = {
        "tuned_alphas_per_fold": tuned_alphas,
        "mean_alphas": {c: round(float(np.mean(v)), 4) for c, v in tuned_alphas.items()},
        "tuned_spec_temps_per_fold": tuned_temps,
    }
    return oof_refined, info


def main() -> None:
    t_start = time.time()
    folds_df = load_folds()
    pool_t1 = load_pool_t1()
    print(f"Loaded folds={folds_df.shape}, pool_t1={len(pool_t1)} rows", flush=True)

    stylo_train_df = pd.read_parquet(PROCESSED_DIR / "stylo_train.parquet")
    assert (stylo_train_df["id"].to_numpy() == folds_df["id"].to_numpy()).all()
    stylo_cols = [c for c in stylo_train_df.columns if c != "id"]
    X_stylo_train = stylo_train_df[stylo_cols].to_numpy(dtype=np.float32)

    assert STYLO_POOL_CACHE.exists(), f"Missing {STYLO_POOL_CACHE}; run scripts/run_fullpool_cpu_beast.py first!"
    stylo_pool_df = pd.read_parquet(STYLO_POOL_CACHE)
    assert len(stylo_pool_df) == len(pool_t1), f"Row mismatch in {STYLO_POOL_CACHE}"
    X_stylo_pool = stylo_pool_df[stylo_cols].to_numpy(dtype=np.float32)
    del stylo_pool_df
    gc.collect()
    print(f"Loaded stylo caches: train={X_stylo_train.shape}, pool={X_stylo_pool.shape}", flush=True)

    base_oof_path = OOF_DIR / "cls_tfidf_sgd_fullpool_t1" / "oof_probs.npy"
    assert base_oof_path.exists(), f"Missing baseline OOF: {base_oof_path}"
    base_oof = np.load(base_oof_path)
    base_metrics = evaluate_oof(base_oof, df=folds_df)
    print(
        f"Loaded baseline cls_tfidf_sgd_fullpool_t1: bacc={base_metrics['balanced_accuracy']:.5f} "
        f"ll={base_metrics['log_loss']:.4f}",
        flush=True,
    )

    train_bytes_all = [t.encode("utf-8") for t in folds_df["text"].astype(str).tolist()]
    z_helper = ClusterZstdExtractor(num_classes=3, dict_size=110_000, level=9, n_jobs=N_JOBS, seed=SEED)
    train_base_all = z_helper.compute_base_lens(train_bytes_all)

    cluster_results: dict[str, dict] = {}
    for cname, mnames in CLUSTERS.items():
        cluster_results[cname] = train_cluster_specialist(
            cname=cname,
            model_names=mnames,
            pool_t1=pool_t1,
            X_stylo_pool=X_stylo_pool,
            folds_df=folds_df,
            X_stylo_train=X_stylo_train,
            base_oof=base_oof,
            train_bytes_all=train_bytes_all,
            train_base_all=train_base_all,
        )

    oof_refined, refine_info = build_specialist_refined_oof(base_oof, cluster_results, folds_df)
    m_ref = save_oof(
        "cls_specialist_refined_t1",
        oof_refined,
        meta={
            "family": "classical_specialist",
            "base_model": "cls_tfidf_sgd_fullpool_t1",
            "clusters": list(CLUSTERS.keys()),
            **refine_info,
        },
        df=folds_df,
    )

    summary = {
        "base_model": "cls_tfidf_sgd_fullpool_t1",
        "base_bacc": base_metrics["balanced_accuracy"],
        "base_ll": base_metrics["log_loss"],
        "refined_bacc": m_ref["balanced_accuracy"],
        "refined_ll": m_ref["log_loss"],
        "delta_bacc": round(m_ref["balanced_accuracy"] - base_metrics["balanced_accuracy"], 5),
        "delta_ll": round(m_ref["log_loss"] - base_metrics["log_loss"], 5),
        "base_sibling_recall": base_metrics["sibling_recall"],
        "refined_sibling_recall": m_ref["sibling_recall"],
        "refine_info": refine_info,
        "clusters": {c: r["metrics"] for c, r in cluster_results.items()},
    }
    (SPECIALISTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n" + "=" * 72, flush=True)
    print("SPECIALIST-REFINED 18-CLASS OOF SUMMARY (cls_specialist_refined_t1)", flush=True)
    print("=" * 72, flush=True)
    print(f"  Mean tuned alphas: {refine_info['mean_alphas']}", flush=True)
    print(
        f"  Baseline  cls_tfidf_sgd_fullpool_t1 : bacc={base_metrics['balanced_accuracy']:.5f}  "
        f"ll={base_metrics['log_loss']:.4f}  sib={base_metrics['sibling_recall']}",
        flush=True,
    )
    print(
        f"  Refined   cls_specialist_refined_t1 : bacc={m_ref['balanced_accuracy']:.5f}  "
        f"ll={m_ref['log_loss']:.4f}  sib={m_ref['sibling_recall']}",
        flush=True,
    )
    print(
        f"  Gain vs baseline: delta_bacc={summary['delta_bacc']:+.5f}, delta_ll={summary['delta_ll']:+.5f}",
        flush=True,
    )
    print(f"\nALL SPECIALISTS COMPLETE in {(time.time() - t_start) / 60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
