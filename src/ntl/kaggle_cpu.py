"""Version-agnostic serialization and inference for NTL CPU models (sparse TF-IDF SGD, SVD, Zstd, ResMLP).

Avoids pickling sklearn/numpy/python objects across Python 3.12/sklearn 1.9 <-> Python 3.13/sklearn 1.6.
All weights are stored as JSON + gzipped vocabularies + safetensors/npy + raw Zstd dicts + PyTorch state_dicts.
"""
from __future__ import annotations

import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import zstandard as zstd
from safetensors.numpy import load_file as load_np_safetensors
from safetensors.numpy import save_file as save_np_safetensors
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

_RE_PUNCT_SEQ = re.compile(r"[^\w\s]")


def preprocess_punct_char(s: str) -> str:
    return "".join(ch if not ch.isalnum() else " " for ch in s)


def preprocess_punct_ws(s: str) -> str:
    return " ".join(_RE_PUNCT_SEQ.findall(s))


def save_multiview_tfidf(
    out_dir: Path,
    views: list[dict[str, Any]],
) -> None:
    """Save a list of fitted TfidfVectorizer views in a 100% sklearn-version-agnostic format.

    Each item in `views` must have:
      - name: str
      - vec: fitted TfidfVectorizer
      - scale: float
      - punct_mode: None | "char_non_alnum" | "ws_regex"
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_views = []
    idf_tensors: dict[str, np.ndarray] = {}

    for idx, item in enumerate(views):
        vec = item["vec"]
        name = item["name"]
        vocab = {k: int(v) for k, v in vec.vocabulary_.items()}
        vocab_file = f"vocab_{idx}_{name}.json.gz"
        with gzip.open(out_dir / vocab_file, "wt", encoding="utf-8", compresslevel=5) as fh:
            json.dump(vocab, fh, ensure_ascii=False, separators=(",", ":"))

        idf_tensors[f"idf_{idx}"] = np.asarray(vec.idf_, dtype=np.float32)
        meta_views.append(
            {
                "idx": idx,
                "name": name,
                "vocab_file": vocab_file,
                "analyzer": vec.analyzer,
                "ngram_range": list(vec.ngram_range),
                "lowercase": bool(vec.lowercase),
                "sublinear_tf": bool(vec.sublinear_tf),
                "token_pattern": vec.token_pattern,
                "punct_mode": item.get("punct_mode"),
                "scale": float(item.get("scale", 1.0)),
                "n_features": int(len(vocab)),
            }
        )

    save_np_safetensors(idf_tensors, str(out_dir / "tfidf_idfs.safetensors"))
    (out_dir / "tfidf_views.json").write_text(json.dumps(meta_views, indent=2))


def transform_multiview_tfidf(model_dir: Path, texts: Sequence[str]) -> csr_matrix:
    """Transform `texts` using a saved version-agnostic multi-view TF-IDF bundle."""
    meta_views = json.loads((model_dir / "tfidf_views.json").read_text())
    idf_tensors = load_np_safetensors(str(model_dir / "tfidf_idfs.safetensors"))

    text_list = [str(t) for t in texts]
    punct_char_cache: list[str] | None = None
    punct_ws_cache: list[str] | None = None

    blocks: list[csr_matrix] = []
    for vm in meta_views:
        idx = vm["idx"]
        vpath = model_dir / vm["vocab_file"]
        if vpath.exists():
            with gzip.open(vpath, "rt", encoding="utf-8") as fh:
                vocab = json.load(fh)
        else:
            # Kaggle auto-decompresses .json.gz dataset files to .json on unpack
            plain_path = model_dir / vm["vocab_file"].removesuffix(".gz")
            with open(plain_path, "rt", encoding="utf-8") as fh:
                vocab = json.load(fh)
        idf = idf_tensors[f"idf_{idx}"].astype(np.float32, copy=False)

        pmode = vm.get("punct_mode")
        if pmode == "char_non_alnum":
            if punct_char_cache is None:
                punct_char_cache = [preprocess_punct_char(s) for s in text_list]
            inp = punct_char_cache
        elif pmode == "ws_regex":
            if punct_ws_cache is None:
                punct_ws_cache = [preprocess_punct_ws(s) for s in text_list]
            inp = punct_ws_cache
        else:
            inp = text_list

        cv_kwargs: dict[str, Any] = {
            "vocabulary": vocab,
            "analyzer": vm["analyzer"],
            "ngram_range": tuple(vm["ngram_range"]),
            "lowercase": bool(vm["lowercase"]),
            "dtype": np.float32,
        }
        if vm["analyzer"] == "word" and vm.get("token_pattern") is not None:
            cv_kwargs["token_pattern"] = vm["token_pattern"]

        X = CountVectorizer(**cv_kwargs).transform(inp).tocsr()
        X.data = X.data.astype(np.float32, copy=False)
        if vm.get("sublinear_tf", True) and X.nnz > 0:
            np.log(X.data, out=X.data)
            X.data += np.float32(1.0)
        if X.nnz > 0:
            X.data *= idf[X.indices]
        normalize(X, norm="l2", axis=1, copy=False)
        scale = float(vm.get("scale", 1.0))
        if scale != 1.0 and X.nnz > 0:
            X.data *= np.float32(scale)
        blocks.append(X)

    return hstack(blocks, format="csr", dtype=np.float32)


def sgd_ovr_predict_proba(X: csr_matrix, coef: np.ndarray, intercept: np.ndarray) -> np.ndarray:
    """Exact sklearn SGDClassifier(loss='log_loss').predict_proba for K >= 3 classes."""
    scores = np.asarray(X @ coef.T, dtype=np.float64) + intercept.astype(np.float64)[None, :]
    probs = 1.0 / (1.0 + np.exp(-np.clip(scores, -500.0, 500.0)))
    row_sums = probs.sum(axis=1, keepdims=True)
    k = probs.shape[1]
    return np.where(row_sums > 0.0, probs / np.maximum(row_sums, 1e-12), 1.0 / k)


def predict_sgd_ovr_bundle(model_dir: Path, texts: Sequence[str]) -> np.ndarray:
    """Predict averaged multi-seed OvR SGD log-loss probabilities from a saved bundle."""
    X = transform_multiview_tfidf(model_dir, texts)
    meta = json.loads((model_dir / "model_meta.json").read_text())
    weights = load_np_safetensors(str(model_dir / "sgd_weights.safetensors"))
    n_seeds = int(meta["n_seeds"])
    num_classes = int(meta["num_classes"])
    probs = np.zeros((X.shape[0], num_classes), dtype=np.float64)
    for s in range(n_seeds):
        coef = weights[f"coef_{s}"].astype(np.float32, copy=False)
        intercept = weights[f"intercept_{s}"].astype(np.float64, copy=False)
        probs += sgd_ovr_predict_proba(X, coef, intercept) / n_seeds
    return probs


def predict_sgd_temp_bundle(model_dir: Path, texts: Sequence[str]) -> np.ndarray:
    """Predict temperature-calibrated linear margin softmax probabilities (cls_tfidf_lr_fullpool)."""
    X = transform_multiview_tfidf(model_dir, texts)
    meta = json.loads((model_dir / "model_meta.json").read_text())
    weights = load_np_safetensors(str(model_dir / "sgd_weights.safetensors"))
    coef = weights["coef"].astype(np.float32, copy=False)
    intercept = weights["intercept"].astype(np.float64, copy=False)
    temp = float(meta["temp"])
    margins = np.asarray(X @ coef.T, dtype=np.float64) + intercept[None, :]
    return softmax(margins / temp, axis=1)


class ResMLP(nn.Module):
    """Exact ResMLP architecture matching scripts/run_fullpool_cpu_beast.py."""

    def __init__(self, in_dim: int, hidden: int = 512, num_classes: int = 18, dropout: float = 0.35):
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


def score_zstd_features(
    texts: Sequence[str],
    dict_dir: Path,
    col_mean: np.ndarray,
    level: int = 9,
    softmax_temp: float = 0.75,
    n_jobs: int = 4,
) -> np.ndarray:
    """Compute exact 59-dim Zstd class-compression features matching FastBalancedZstdExtractor."""
    text_bytes = [str(t).encode("utf-8") for t in texts]
    n = len(text_bytes)
    num_classes = len(col_mean)

    base_comp = zstd.ZstdCompressor(level=level)
    base_lens = np.fromiter(
        (max(len(base_comp.compress(b)), 1) for b in text_bytes),
        dtype=np.float64,
        count=n,
    )

    dicts = [
        zstd.ZstdCompressionDict((dict_dir / f"zstd_dict_{c:02d}.zdict").read_bytes())
        for c in range(num_classes)
    ]

    def _score_cls(c: int) -> tuple[int, np.ndarray]:
        comp = zstd.ZstdCompressor(level=level, dict_data=dicts[c])
        arr = np.fromiter(
            (len(comp.compress(b)) for b in text_bytes),
            dtype=np.float64,
            count=n,
        )
        return c, arr

    c_lens = np.empty((n, num_classes), dtype=np.float64)
    with ThreadPoolExecutor(max_workers=min(n_jobs, num_classes)) as ex:
        for c, arr in ex.map(_score_cls, range(num_classes)):
            c_lens[:, c] = arr

    ratios = c_lens / base_lens[:, None]
    centered = ratios - col_mean[None, :]
    row_mean = centered.mean(axis=1, keepdims=True)
    row_std = np.maximum(centered.std(axis=1, keepdims=True), 1e-6)
    z_adv = -(centered - row_mean) / row_std

    probs = softmax(z_adv / softmax_temp, axis=1)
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


def predict_stylo_zstd_mlp_bundle(
    model_dir: Path,
    texts: Sequence[str],
    n_jobs: int = 4,
) -> np.ndarray:
    """Predict 3-seed ResMLP probabilities from saved 133-stylo + 59-Zstd + 256-SVD bundle."""
    from .features_stylo import _extract_single

    meta = json.loads((model_dir / "model_meta.json").read_text())
    stylo_cols: list[str] = meta["stylo_cols"]
    col_mean = np.asarray(meta["zstd_col_mean"], dtype=np.float64)
    level = int(meta["zstd_level"])
    softmax_temp = float(meta["zstd_softmax_temp"])
    num_classes = int(meta["num_classes"])
    n_seeds = int(meta["n_seeds"])
    hidden = int(meta.get("hidden", 512))
    dropout = float(meta.get("dropout", 0.35))

    text_list = [str(t) for t in texts]
    # 1. Stylometrics (133)
    X_stylo = np.empty((len(text_list), len(stylo_cols)), dtype=np.float32)
    for i, t in enumerate(text_list):
        d = _extract_single(t)
        for j, c in enumerate(stylo_cols):
            X_stylo[i, j] = d[c]

    # 2. Zstd (59)
    X_zstd = score_zstd_features(
        text_list,
        dict_dir=model_dir / "zstd_dicts",
        col_mean=col_mean,
        level=level,
        softmax_temp=softmax_temp,
        n_jobs=n_jobs,
    )

    # 3. 4-view TF-IDF -> SVD(256)
    X_tfidf = transform_multiview_tfidf(model_dir, text_list)
    svd_w = load_np_safetensors(str(model_dir / "svd_components.safetensors"))["components"]
    X_svd = np.asarray(X_tfidf @ svd_w.astype(np.float32, copy=False).T, dtype=np.float32)
    del X_tfidf, svd_w

    X_raw = np.hstack([X_stylo, X_zstd, X_svd]).astype(np.float32, copy=False)
    scaler = load_np_safetensors(str(model_dir / "scaler.safetensors"))
    mean = scaler["mean"].astype(np.float32)
    scale = scaler["scale"].astype(np.float32)
    X_clean = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    X_s = np.clip((X_clean - mean[None, :]) / np.maximum(scale[None, :], 1e-12), -8.0, 8.0).astype(np.float32)

    X_t = torch.from_numpy(X_s)
    probs_sum = np.zeros((len(text_list), num_classes), dtype=np.float64)
    for s in range(n_seeds):
        mdl = ResMLP(in_dim=X_s.shape[1], hidden=hidden, num_classes=num_classes, dropout=dropout)
        sd = torch.load(model_dir / f"mlp_seed{s}.pt", map_location="cpu", weights_only=True)
        mdl.load_state_dict(sd, strict=True)
        mdl.eval()
        with torch.no_grad():
            logits = mdl(X_t).numpy()
        probs_sum += softmax(logits, axis=1)
    return probs_sum / n_seeds
