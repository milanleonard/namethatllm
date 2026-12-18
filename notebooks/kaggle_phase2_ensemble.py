"""Name That LLM — Offline 2x T4 Phase 2 (+ Phase 4 CPU) Ensemble Submission Script.

Models included (7 base models + 3 dedicated sibling specialists):
  Neural (5 folds each, pure-PyTorch LoRA — zero peft/torchao issues, fast /tmp NVMe staging):
    1. llm_qwen3_17b_dev10_clean   (Qwen3-1.7B LoRA + cls_head, stats prefix, max_len=352)
    2. llm_llama32_1b_dev10_clean  (Llama-3.2-1B-Instruct LoRA + cls_head, plain, max_len=320)
    3. llm_gemma3_1b_dev10_clean   (gemma-3-1b-it LoRA + cls_head, stats prefix, max_len=352)
    4. enc_modernbert_dev10_clean  (ModernBERT-base fp16 full fine-tune, mean pool, max_len=384)
  CPU Full-Pool Models (version-agnostic safetensors/numpy/zstd/PyTorch):
    5. cls_tfidf_sgd_fullpool_t1t2    (307.3k clean+T1+T2 + train, 4-view TF-IDF 3-seed SGD)
    6. cls_tfidf_lr_fullpool          (155.8k match-weighted openpool + train, 4-view TF-IDF temp-cal SGD)
    7. cls_stylo_zstd_mlp_fullpool_t1 (133 stylo + 18x110k Zstd + SVD256 + 3-seed ResMLP)
  Dedicated Sibling Specialists (high-res char(1,6)+word+punct 3-seed SGD):
    - gpt56 (3-way), gemflash (3-way), claude_glm (7-way)
  Meta-Stacker + Optional Imbalance-Safe Soft Prompt Clustering:
    - Structured length-aware log-odds blend + per-model temperatures + sibling specialist fusion
    - USE_SOFT_CLUSTER=True enables imbalance-safe one-sided Damped Sinkhorn (tfidf_snn2)
"""
from __future__ import annotations

import gc
import gzip
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# ============================================================================
# SUBMISSION VARIANT FLAG
#   False -> Submission 1: Pre-cluster calibrated ensemble (CV 0.5842 bacc, LL 1.1126)
#   True  -> Submission 2: + Imbalance-safe 1-sided Damped Sinkhorn (CV 0.7383-0.7416 bacc)
# ============================================================================
USE_SOFT_CLUSTER = False

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.numpy import load_file as load_np_safetensors
from safetensors.torch import load_file as load_torch_safetensors
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

IS_KAGGLE = Path("/kaggle/input").exists()
STAGE_ROOT = Path("/tmp/ntl_stage")
LORA_TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


# ----------------------------------------------------------------------------
# Path Discovery & Fast Sequential Local Staging (avoids Kaggle GCS FUSE mmap stalls)
# ----------------------------------------------------------------------------
def _first_existing(candidates: list[str | None]) -> Path:
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(f"None of candidate paths exist: {candidates}")


def _resolve_subdir(root: Path, name: str, marker: str) -> Path:
    for cand in [root / name, root / name / name, root]:
        if (cand / marker).exists():
            return cand
    for p in root.rglob(marker):
        if name in str(p.parent):
            return p.parent
    raise FileNotFoundError(f"Could not find subdir '{name}' with marker '{marker}' under {root}")


def _copy_file_fast(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=16 * 1024 * 1024)


def _stage_dir(src_dir: Path, tag: str) -> tuple[Path, bool]:
    """Copy a directory sequentially to local NVMe /tmp on Kaggle to avoid slow FUSE mmap."""
    if not IS_KAGGLE:
        return src_dir, False
    dst = STAGE_ROOT / tag
    if dst.exists():
        shutil.rmtree(dst)
    t0 = time.time()
    n_bytes = 0
    for root, _, files in os.walk(src_dir):
        rel = Path(root).relative_to(src_dir)
        for fn in files:
            s = Path(root) / fn
            d = dst / rel / fn
            _copy_file_fast(s, d)
            n_bytes += s.stat().st_size
    print(f"  [stage {tag}] copied {n_bytes / 1e6:.1f} MB to /tmp in {time.time() - t0:.1f}s", flush=True)
    return dst, True


def _unstage(path: Path, should_remove: bool) -> None:
    if should_remove and path.exists():
        shutil.rmtree(path, ignore_errors=True)


COMP_DIR = _first_existing([
    os.environ.get("NTL_COMP_DIR"),
    "/kaggle/input/competitions/name-that-llm",
    "/kaggle/input/name-that-llm",
    "/data/namethatllm/raw/comp",
])
BASE_DIR = _first_existing([
    os.environ.get("NTL_BASE_DIR"),
    "/kaggle/input/datasets/milanleonard/ntl-base-weights-p2",
    "/kaggle/input/ntl-base-weights-p2",
    "/data/namethatllm/kaggle_bundle/ds_base_weights",
])
ART_DIR = _first_existing([
    os.environ.get("NTL_ARTIFACTS_DIR"),
    "/kaggle/input/datasets/milanleonard/ntl-p2-artifacts",
    "/kaggle/input/ntl-p2-artifacts",
    "/data/namethatllm/kaggle_bundle/ds_p2_artifacts",
])

NTL_PKG_PARENT = _resolve_subdir(ART_DIR, "ntl", "kaggle_cpu.py").parent
if str(NTL_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(NTL_PKG_PARENT))

import ntl.kaggle_cpu as _kcpu
from ntl.config import MODELS, NUM_CLASSES
from ntl.features_stylo import format_stats_prefix
from ntl.kaggle_cpu import (
    predict_sgd_ovr_bundle,
    predict_sgd_temp_bundle,
    predict_stylo_zstd_mlp_bundle,
    preprocess_punct_char,
    preprocess_punct_ws,
)
from ntl.postprocess import apply_damped_sinkhorn, cluster_passages_unsupervised


# Patch transform_multiview_tfidf to handle Kaggle's automatic .json.gz -> .json decompression!
def _patched_transform_multiview_tfidf(model_dir: Path, texts: Sequence[str]) -> csr_matrix:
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


_kcpu.transform_multiview_tfidf = _patched_transform_multiview_tfidf


def _norm_probs(p: np.ndarray, k: int = NUM_CLASSES) -> np.ndarray:
    arr = np.asarray(p, dtype=np.float64)
    assert arr.ndim == 2 and arr.shape[1] == k, f"Expected (N, {k}), got {arr.shape}"
    assert np.isfinite(arr).all(), "Non-finite probabilities detected!"
    arr = np.clip(arr, 1e-12, 1.0)
    return arr / arr.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Pure-PyTorch LoRA Wrapper (bit-for-bit exact vs PEFT, zero peft/torchao issues!)
# ----------------------------------------------------------------------------
class _LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, scaling: float = 2.0):
        super().__init__()
        self.base = base
        self.scaling = scaling
        self.lora_A: torch.Tensor | None = None
        self.lora_B: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_A is not None and self.lora_B is not None:
            out = out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return out


def _wrap_lora_modules(model: nn.Module, targets: set[str], scaling: float = 2.0) -> dict[str, _LoRALinear]:
    wrapped: dict[str, _LoRALinear] = {}
    for mod_name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                full_name = f"{mod_name}.{child_name}" if mod_name else child_name
                w = _LoRALinear(child, scaling=scaling)
                setattr(mod, child_name, w)
                wrapped[full_name] = w
    return wrapped


def _load_lora_adapter(
    wrapped: dict[str, _LoRALinear],
    sd: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> None:
    loaded = 0
    for k, v in sd.items():
        if not k.endswith(".lora_A.weight"):
            continue
        prefix = k[: -len(".lora_A.weight")]
        mod_key = prefix[len("base_model.model.") :] if prefix.startswith("base_model.model.") else prefix
        assert mod_key in wrapped, f"LoRA target missing: {mod_key}"
        kb = prefix + ".lora_B.weight"
        wrapped[mod_key].lora_A = v.to(device=device, dtype=dtype, non_blocking=True)
        wrapped[mod_key].lora_B = sd[kb].to(device=device, dtype=dtype, non_blocking=True)
        loaded += 1
    assert loaded == len(wrapped), f"Loaded {loaded} LoRA layers != wrapped {len(wrapped)}"


# ----------------------------------------------------------------------------
# Neural Inference Helpers (Length-Sorted Batching + fp16 NaN Guard)
# ----------------------------------------------------------------------------
def _length_sorted_batches(texts: list[str], batch_size: int) -> tuple[list[int], list[list[int]]]:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    return order, batches


def _run_llm_5fold(
    exp_name: str,
    base_sub: str,
    use_stats_prefix: bool,
    max_len: int,
    texts_raw: list[str],
    device: torch.device,
    batch_size: int = 16,
    check_fp16_safety: bool = False,
) -> np.ndarray:
    t0 = time.time()
    src_base = _resolve_subdir(BASE_DIR, base_sub, "config.json")
    neural_root = _resolve_subdir(ART_DIR, "neural", f"{exp_name}/fold0/cls_head.pt")
    src_exp = neural_root / exp_name

    base_path, rm_base = _stage_dir(src_base, f"base_{base_sub}")
    exp_dir, rm_exp = _stage_dir(src_exp, f"exp_{exp_name}")

    try:
        texts = [f"{format_stats_prefix(t)}\n{t}" for t in texts_raw] if use_stats_prefix else list(texts_raw)
        tok = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"

        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.cuda.set_device(device)

        use_dtype = torch.float16 if is_cuda else torch.float32

        if is_cuda and check_fp16_safety:
            # Load once in fp32 from fast local /tmp, compare against in-place fp16 on longest 2 texts
            longest_idx = sorted(range(len(texts)), key=lambda i: -len(texts[i]))[: min(2, len(texts))]
            chk_enc = tok([texts[i] for i in longest_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            chk_ids = chk_enc["input_ids"].to(device)
            chk_mask = chk_enc["attention_mask"].to(device)
            seq_idx = torch.arange(chk_ids.size(1), device=device).unsqueeze(0)
            last_pos = (chk_mask.long() * seq_idx).argmax(dim=1)
            bsz_idx = torch.arange(chk_ids.size(0), device=device)

            base = AutoModelForCausalLM.from_pretrained(
                str(base_path), dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
            ).to(device)
            base.config.use_cache = False
            wrapped = _wrap_lora_modules(base, LORA_TARGETS, scaling=2.0)
            hidden_size = getattr(base.config, "hidden_size", None) or base.config.text_config.hidden_size
            cls_head = nn.Linear(hidden_size, NUM_CLASSES).to(device)
            sd0 = load_torch_safetensors(str(exp_dir / "fold0" / "adapter_model.safetensors"))
            cls_head.load_state_dict(torch.load(exp_dir / "fold0" / "cls_head.pt", map_location=device, weights_only=True))
            _load_lora_adapter(wrapped, sd0, device, torch.float32)
            base.eval(); cls_head.eval()
            with torch.no_grad():
                h32 = base.model(input_ids=chk_ids, attention_mask=chk_mask, use_cache=False).last_hidden_state
                p32 = F.softmax(cls_head(h32[bsz_idx, last_pos, :].float()), dim=-1).cpu().numpy()

            # Test fp16 in-place
            base.half()
            _load_lora_adapter(wrapped, sd0, device, torch.float16)
            with torch.no_grad():
                h16 = base.model(input_ids=chk_ids, attention_mask=chk_mask, use_cache=False).last_hidden_state
                p16 = F.softmax(cls_head(h16[bsz_idx, last_pos, :].float()), dim=-1).cpu().numpy()

            finite16 = bool(np.isfinite(p16).all())
            diff16 = float(np.abs(np.nan_to_num(p16) - p32).max())
            ok_fp16 = finite16 and diff16 < 0.03
            print(f"  [{exp_name}] T4 fp16 check: finite={finite16} max_diff={diff16:.4f} -> {'fp16' if ok_fp16 else 'fp32'}", flush=True)
            if ok_fp16:
                use_dtype = torch.float16
            else:
                del base, wrapped, cls_head
                gc.collect()
                torch.cuda.empty_cache()
                use_dtype = torch.float32
                base = AutoModelForCausalLM.from_pretrained(
                    str(base_path), dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
                ).to(device)
                base.config.use_cache = False
                wrapped = _wrap_lora_modules(base, LORA_TARGETS, scaling=2.0)
                cls_head = nn.Linear(hidden_size, NUM_CLASSES).to(device)
        else:
            base = AutoModelForCausalLM.from_pretrained(
                str(base_path), dtype=use_dtype, local_files_only=True, attn_implementation="sdpa"
            ).to(device)
            base.config.use_cache = False
            wrapped = _wrap_lora_modules(base, LORA_TARGETS, scaling=2.0)
            hidden_size = getattr(base.config, "hidden_size", None) or base.config.text_config.hidden_size
            cls_head = nn.Linear(hidden_size, NUM_CLASSES).to(device)

        backbone = base.model
        eff_bs = batch_size if use_dtype == torch.float16 else max(4, batch_size // 2)
        _, batches = _length_sorted_batches(texts, eff_bs)
        encoded_batches = []
        for b_idx in batches:
            enc = tok([texts[i] for i in b_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            encoded_batches.append((b_idx, enc["input_ids"], enc["attention_mask"]))

        n = len(texts)
        probs_sum = np.zeros((n, NUM_CLASSES), dtype=np.float64)
        n_nan_fallbacks = 0

        for f in range(5):
            fdir = exp_dir / f"fold{f}"
            sd = load_torch_safetensors(str(fdir / "adapter_model.safetensors"))
            _load_lora_adapter(wrapped, sd, device, use_dtype)
            cls_head.load_state_dict(torch.load(fdir / "cls_head.pt", map_location=device, weights_only=True))
            base.eval()
            cls_head.eval()

            fold_p = np.zeros((n, NUM_CLASSES), dtype=np.float64)
            with torch.no_grad():
                for b_idx, ids_cpu, mask_cpu in encoded_batches:
                    ids = ids_cpu.to(device, non_blocking=True)
                    mask = mask_cpu.to(device, non_blocking=True)
                    seq_idx = torch.arange(ids.size(1), device=device).unsqueeze(0)
                    last_pos = (mask.long() * seq_idx).argmax(dim=1)
                    bsz_idx = torch.arange(ids.size(0), device=device)

                    out = backbone(input_ids=ids, attention_mask=mask, use_cache=False)
                    pooled = out.last_hidden_state[bsz_idx, last_pos, :].float()
                    logits = cls_head(pooled)
                    if not torch.isfinite(logits).all():
                        n_nan_fallbacks += 1
                        logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    fold_p[b_idx] = F.softmax(logits, dim=-1).cpu().numpy()

            probs_sum += fold_p / 5.0

        del base, wrapped, cls_head, backbone, encoded_batches
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        print(
            f"  [DONE {exp_name}] device={device} dtype={use_dtype} N={n} nan_fallbacks={n_nan_fallbacks} time={time.time() - t0:.1f}s",
            flush=True,
        )
        return _norm_probs(probs_sum)
    finally:
        _unstage(base_path, rm_base)
        _unstage(exp_dir, rm_exp)


class _ModernBertWrapper(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = AutoModel.from_config(cfg)
        self.head = nn.Linear(cfg.hidden_size, NUM_CLASSES)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).type_as(h)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        return self.head(pooled.float())


def _run_modernbert_5fold(
    texts_raw: list[str],
    device: torch.device,
    max_len: int = 384,
    batch_size: int = 32,
) -> np.ndarray:
    t0 = time.time()
    exp_name = "enc_modernbert_dev10_clean"
    cfg_dir = _resolve_subdir(BASE_DIR, "modernbert_config", "config.json")
    neural_root = _resolve_subdir(ART_DIR, "neural", f"{exp_name}/fold0.safetensors")
    exp_dir, rm_exp = _stage_dir(neural_root / exp_name, f"exp_{exp_name}")

    try:
        is_cuda = device.type == "cuda"
        if is_cuda:
            torch.cuda.set_device(device)

        tok = AutoTokenizer.from_pretrained(str(cfg_dir), local_files_only=True)
        cfg = AutoConfig.from_pretrained(str(cfg_dir), local_files_only=True)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        cfg._attn_implementation = "sdpa"

        model = _ModernBertWrapper(cfg)
        _, batches = _length_sorted_batches(texts_raw, batch_size)
        encoded_batches = []
        for b_idx in batches:
            enc = tok([texts_raw[i] for i in b_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
            encoded_batches.append((b_idx, enc["input_ids"], enc["attention_mask"]))

        n = len(texts_raw)
        probs_sum = np.zeros((n, NUM_CLASSES), dtype=np.float64)
        n_nan_fallbacks = 0

        for f in range(5):
            sd = load_torch_safetensors(str(exp_dir / f"fold{f}.safetensors"))
            model.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True)
            model.to(device)
            model.eval()

            fold_p = np.zeros((n, NUM_CLASSES), dtype=np.float64)
            with torch.no_grad():
                for b_idx, ids_cpu, mask_cpu in encoded_batches:
                    ids = ids_cpu.to(device, non_blocking=True)
                    mask = mask_cpu.to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=is_cuda):
                        logits = model(ids, mask)
                    if not torch.isfinite(logits).all():
                        n_nan_fallbacks += 1
                        with torch.amp.autocast("cuda", enabled=False):
                            logits = model(ids, mask)
                    fold_p[b_idx] = F.softmax(logits.float(), dim=-1).cpu().numpy()

            probs_sum += fold_p / 5.0

        del model, encoded_batches
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

        print(
            f"  [DONE {exp_name}] device={device} N={n} nan_fallbacks={n_nan_fallbacks} time={time.time() - t0:.1f}s",
            flush=True,
        )
        return _norm_probs(probs_sum)
    finally:
        _unstage(exp_dir, rm_exp)


# ----------------------------------------------------------------------------
# Exact Meta-Stacker + Specialist Fusion + Optional Soft Prompt Clustering
# ----------------------------------------------------------------------------
def apply_meta_stack(
    preds: dict[str, np.ndarray],
    spec_preds: dict[str, np.ndarray],
    words: np.ndarray,
    meta_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    model_names: list[str] = meta_cfg["models"]
    sb = meta_cfg["structured_blend"]
    prob_floor = float(sb["prob_floor"])
    temps = np.asarray(sb["temps"], dtype=np.float64)
    w0 = np.asarray(sb["w0"], dtype=np.float64)
    w1 = np.asarray(sb["w1"], dtype=np.float64)
    mu_len = float(sb["mu_len"])
    sd_len = float(sb["sd_len"])

    n = len(words)
    z_len = np.clip((np.log1p(words.astype(np.float64)) - mu_len) / max(sd_len, 1e-6), -2.5, 2.5)

    L = np.empty((len(model_names), n, NUM_CLASSES), dtype=np.float64)
    for i, name in enumerate(model_names):
        p = _norm_probs(preds[name], NUM_CLASSES)
        pt = softmax(np.log(p) / temps[i], axis=1)
        if prob_floor > 0.0:
            pt = (1.0 - prob_floor) * pt + (prob_floor / NUM_CLASSES)
        lp = np.log(np.clip(pt, 1e-12, 1.0))
        L[i] = lp - lp.mean(axis=1, keepdims=True)

    M, N, C = L.shape
    logits = (w0 @ L.reshape(M, N * C) + w1 @ (L * z_len[None, :, None]).reshape(M, N * C)).reshape(N, C)
    p_struct = _norm_probs(softmax(logits, axis=1), NUM_CLASSES)

    p_fused = p_struct.copy()
    for cname, scfg in meta_cfg["specialist_fusion"].items():
        alpha = float(scfg["alpha"])
        if alpha <= 0.0 or cname not in spec_preds:
            continue
        g_ids = scfg["global_ids"]
        K = len(g_ids)
        t_base = float(scfg["t_base"])
        t_spec = float(scfg["t_spec"])

        q_base = _norm_probs(p_fused[:, g_ids], K)
        q_spec = _norm_probs(spec_preds[cname], K)
        comb = (1.0 - alpha) * (np.log(q_base) / t_base) + alpha * (np.log(q_spec) / t_spec)
        q_ref = softmax(comb, axis=1)
        mass = p_fused[:, g_ids].sum(axis=1, keepdims=True)
        p_fused[:, g_ids] = mass * q_ref

    return p_struct, _norm_probs(p_fused, NUM_CLASSES)


def main() -> None:
    t_start = time.time()
    print(f"=== NTL Phase 2 Ensemble Inference (USE_SOFT_CLUSTER={USE_SOFT_CLUSTER}) ===", flush=True)
    print(
        f"COMP_DIR={COMP_DIR}\n"
        f"BASE_DIR={BASE_DIR} ({sorted(os.listdir(BASE_DIR))})\n"
        f"ART_DIR={ART_DIR} ({sorted(os.listdir(ART_DIR))})",
        flush=True,
    )

    meta_path = _resolve_subdir(ART_DIR, ".", "meta_config.json") / "meta_config.json"
    meta_cfg = json.loads(meta_path.read_text())
    assert meta_cfg["canonical_classes"] == MODELS, "Canonical class list mismatch!"

    test_df = pd.read_csv(COMP_DIR / "test.csv")
    texts = test_df["text"].fillna("").astype(str).tolist()
    words = test_df["text"].fillna("").astype(str).str.split().str.len().to_numpy(dtype=np.int32)
    n_test = len(test_df)
    print(f"Loaded test.csv: N={n_test} rows, mean_words={words.mean():.1f}, median_words={np.median(words):.1f}", flush=True)

    # ------------------------------------------------------------------
    # 1. Neural Models (clean sequential on cuda:0 with fast /tmp NVMe staging)
    # ------------------------------------------------------------------
    t_nn = time.time()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    dev = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    print(f"Detected GPUs: {n_gpus}, running sequential inference on {dev}", flush=True)

    preds: dict[str, np.ndarray] = {}
    preds["llm_qwen3_17b_dev10_clean"] = _run_llm_5fold(
        "llm_qwen3_17b_dev10_clean", "qwen3_17b", True, 352, texts, dev, batch_size=16, check_fp16_safety=False
    )
    preds["llm_llama32_1b_dev10_clean"] = _run_llm_5fold(
        "llm_llama32_1b_dev10_clean", "llama32_1b", False, 320, texts, dev, batch_size=16, check_fp16_safety=False
    )
    preds["llm_gemma3_1b_dev10_clean"] = _run_llm_5fold(
        "llm_gemma3_1b_dev10_clean", "gemma3_1b", True, 352, texts, dev, batch_size=16, check_fp16_safety=True
    )
    preds["enc_modernbert_dev10_clean"] = _run_modernbert_5fold(texts, dev, max_len=384, batch_size=32)
    print(f"All 4 neural models complete in {time.time() - t_nn:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # 2. CPU Full-Pool Models + 3 Sibling Specialists (staged via /tmp on Kaggle)
    # ------------------------------------------------------------------
    cpu_src = _resolve_subdir(ART_DIR, "cpu_models", "cls_tfidf_sgd_fullpool_t1t2/model_meta.json")
    cpu_root, rm_cpu = _stage_dir(cpu_src, "cpu_models")
    n_cpu = min(os.cpu_count() or 4, 8)
    try:
        t_c = time.time()
        preds["cls_tfidf_sgd_fullpool_t1t2"] = _norm_probs(
            predict_sgd_ovr_bundle(cpu_root / "cls_tfidf_sgd_fullpool_t1t2", texts)
        )
        gc.collect()
        print(f"  [DONE cls_tfidf_sgd_fullpool_t1t2] time={time.time() - t_c:.1f}s", flush=True)

        t_c = time.time()
        preds["cls_tfidf_lr_fullpool"] = _norm_probs(
            predict_sgd_temp_bundle(cpu_root / "cls_tfidf_lr_fullpool", texts)
        )
        gc.collect()
        print(f"  [DONE cls_tfidf_lr_fullpool] time={time.time() - t_c:.1f}s", flush=True)

        t_c = time.time()
        preds["cls_stylo_zstd_mlp_fullpool_t1"] = _norm_probs(
            predict_stylo_zstd_mlp_bundle(cpu_root / "cls_stylo_zstd_mlp_fullpool_t1", texts, n_jobs=n_cpu)
        )
        gc.collect()
        print(f"  [DONE cls_stylo_zstd_mlp_fullpool_t1] time={time.time() - t_c:.1f}s", flush=True)

        spec_preds: dict[str, np.ndarray] = {}
        for cname in ("gpt56", "gemflash", "claude_glm"):
            t_c = time.time()
            sdir = cpu_root / "specialists" / cname
            spec_preds[cname] = predict_sgd_ovr_bundle(sdir, texts)
            gc.collect()
            print(f"  [DONE specialist:{cname}] time={time.time() - t_c:.1f}s", flush=True)
    finally:
        _unstage(cpu_root, rm_cpu)

    # ------------------------------------------------------------------
    # 3. Exact Meta-Stacking + Specialist Fusion + Optional Soft Clustering
    # ------------------------------------------------------------------
    p_struct, p_pre = apply_meta_stack(preds, spec_preds, words, meta_cfg)
    changed_spec = float((p_struct.argmax(1) != p_pre.argmax(1)).mean())
    print(f"\nMeta-stack complete: specialist fusion changed {changed_spec * 100:.2f}% argmax predictions", flush=True)

    if USE_SOFT_CLUSTER:
        t_cl = time.time()
        sk = meta_cfg["sinkhorn_1side"]
        cl_ids, _ = cluster_passages_unsupervised(
            texts,
            distance_threshold=float(sk["distance_threshold"]),
            sim_mode=str(sk["sim_mode"]),
        )
        p_final = apply_damped_sinkhorn(
            p_pre,
            cl_ids,
            alpha=float(sk["alpha"]),
            tau=float(sk["tau"]),
            slack=float(sk["slack"]),
            one_sided=bool(sk["one_sided"]),
            n_iters=int(sk["n_iters"]),
            min_cluster_size=int(sk["min_cluster_size"]),
        )
        _, cl_sizes = np.unique(cl_ids, return_counts=True)
        pct_in_ge3 = float(np.sum(cl_sizes[cl_sizes >= int(sk["min_cluster_size"])]) / max(n_test, 1))
        changed_cl = float((p_pre.argmax(1) != p_final.argmax(1)).mean())
        print(
            f"[Soft-Cluster Sinkhorn1] time={time.time() - t_cl:.1f}s | n_clusters={len(cl_sizes)} "
            f"| size min={int(cl_sizes.min())} med={float(np.median(cl_sizes)):.1f} "
            f"mean={float(cl_sizes.mean()):.2f} max={int(cl_sizes.max())} "
            f"| pct_rows_ge3={pct_in_ge3 * 100:.1f}% | argmax_changed={changed_cl * 100:.2f}%",
            flush=True,
        )
    else:
        p_final = p_pre

    # ------------------------------------------------------------------
    # 4. Exact Schema Validation & Write submission.parquet
    # ------------------------------------------------------------------
    assert np.isfinite(p_final).all(), "Non-finite values in p_final!"
    pred_idx = p_final.argmax(axis=1)
    pred_models = [MODELS[int(i)] for i in pred_idx]

    sub = pd.DataFrame({"id": test_df["id"].astype(str), "model": pd.Series(pred_models, dtype="object")})
    assert list(sub.columns) == ["id", "model"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == n_test, f"Row count mismatch: {len(sub)} != {n_test}"
    assert (sub["id"].to_numpy() == test_df["id"].astype(str).to_numpy()).all(), "ID order mismatch!"
    assert sub["id"].notna().all() and sub["model"].notna().all(), "Null values in submission!"
    assert set(sub["model"].unique()).issubset(set(MODELS)), f"Invalid model names: {set(sub['model'].unique()) - set(MODELS)}"

    sample_path = COMP_DIR / "sample_submission.parquet"
    if sample_path.exists():
        sample_df = pd.read_parquet(sample_path)
        assert list(sample_df.columns) == list(sub.columns), f"Schema mismatch vs sample_submission: {sample_df.columns}"

    out_path = Path("submission.parquet")
    sub.to_parquet(out_path, index=False)
    print(f"\nWrote {out_path.resolve()} ({out_path.stat().st_size} bytes, rows={len(sub)})", flush=True)

    vc = sub["model"].value_counts()
    print("\nPredicted class distribution:")
    for m in MODELS:
        cnt = int(vc.get(m, 0))
        print(f"  {m:26s}: {cnt:5d} ({100.0 * cnt / max(n_test, 1):5.2f}%)")
    print(f"\nTOTAL WALL TIME: {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
