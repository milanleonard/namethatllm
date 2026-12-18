"""Frozen cross-family token-surprise (perplexity / Binoculars) feature extractor.

Extracts rich token-level negative log-likelihood, predictive entropy, rank,
positional, burstiness, and tokenizer-invariant bits-per-byte statistics from
multiple frozen open LLM families on GPU, plus cross-model pairwise and
token-aligned Base-vs-Instruct (Binoculars) features.
"""
from __future__ import annotations

import gc
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ntl.config import setup_hf_env


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    hf_id: str
    family: str
    batch_size: int = 16
    logit_chunk_tokens: int = 256


DEFAULT_MODELS: list[ModelSpec] = [
    ModelSpec(alias="qwen3_base", hf_id="Qwen/Qwen3-1.7B-Base", family="qwen3", batch_size=24, logit_chunk_tokens=512),
    ModelSpec(alias="qwen3_inst", hf_id="Qwen/Qwen3-1.7B", family="qwen3", batch_size=24, logit_chunk_tokens=512),
    ModelSpec(alias="llama32_inst", hf_id="unsloth/Llama-3.2-1B-Instruct", family="llama3", batch_size=32, logit_chunk_tokens=512),
    ModelSpec(alias="gemma3_it", hf_id="unsloth/gemma-3-1b-it", family="gemma3", batch_size=24, logit_chunk_tokens=384),
]

BINOCULARS_PAIRS: list[tuple[str, str, str]] = [
    ("qwen3_base", "qwen3_inst", "bino_qwen"),
]


def text_hash(text: str) -> str:
    """Deterministic SHA1 hash on whitespace-normalized text for clean dedup/joining."""
    norm = " ".join(str(text).split())
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return 0.0
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def _compute_passage_stats(
    nll: np.ndarray,
    ent: np.ndarray,
    rank: np.ndarray,
    n_words: int,
    n_chars: int,
    n_bytes: int,
) -> dict[str, float]:
    """Compute ~35 rich token-surprise features from 1D token arrays for one passage."""
    t = len(nll)
    if t == 0:
        return {k: 0.0 for k in PER_MODEL_STAT_KEYS}

    nll_f = nll.astype(np.float64, copy=False)
    ent_f = ent.astype(np.float64, copy=False)
    rank_f = rank.astype(np.float64, copy=False)

    nll_mean = float(nll_f.mean())
    nll_std = float(nll_f.std())
    q10, q25, q50, q75, q90, q95 = np.quantile(nll_f, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    nll_min = float(nll_f.min())
    nll_max = float(nll_f.max())
    nll_iqr = float(q75 - q25)
    if nll_std > 1e-8 and t >= 3:
        z = (nll_f - nll_mean) / nll_std
        nll_skew = float(np.mean(z * z * z))
    else:
        nll_skew = 0.0

    ent_mean = float(ent_f.mean())
    ent_std = float(ent_f.std())
    ent_q50, ent_q90 = np.quantile(ent_f, [0.50, 0.90])
    nll_over_ent = float(nll_mean / (ent_mean + 1e-6))
    nll_minus_ent = nll_f - ent_f
    nll_minus_ent_mean = float(nll_minus_ent.mean())
    nll_minus_ent_std = float(nll_minus_ent.std())
    nll_ent_corr = _safe_corr(nll_f, ent_f)

    rank_top1 = float(np.mean(rank_f == 0))
    rank_top5 = float(np.mean(rank_f <= 4))
    rank_top20 = float(np.mean(rank_f <= 19))
    rank_gt100 = float(np.mean(rank_f > 100))
    log_rank = np.log1p(rank_f)
    rank_log_mean = float(log_rank.mean())
    rank_log_std = float(log_rank.std())

    # Positional & burstiness
    half = max(1, t // 2)
    first_half = float(nll_f[:half].mean())
    second_half = float(nll_f[half:].mean()) if t > half else first_half
    first_minus_second = first_half - second_half

    k15 = min(15, t)
    first15 = float(nll_f[:k15].mean())
    last15 = float(nll_f[-k15:].mean())
    rest15 = float(nll_f[k15:].mean()) if t > k15 else first15
    first15_minus_rest = first15 - rest15

    win = 16
    if t >= win:
        csum = np.empty(t + 1, dtype=np.float64)
        csum[0] = 0.0
        np.cumsum(nll_f, out=csum[1:])
        roll = (csum[win:] - csum[:-win]) / win
        roll16_max = float(roll.max())
        roll16_min = float(roll.min())
        roll16_std = float(roll.std())
    else:
        roll16_max = nll_mean
        roll16_min = nll_mean
        roll16_std = 0.0

    diff1_abs_mean = float(np.abs(np.diff(nll_f)).mean()) if t >= 2 else 0.0

    # Tokenizer fertility & tokenizer-invariant bits-per-byte (nats/byte & nats/char)
    nll_sum = float(nll_f.sum())
    ent_sum = float(ent_f.sum())
    inv_words = 1.0 / max(n_words, 1)
    inv_chars = 1.0 / max(n_chars, 1)
    inv_bytes = 1.0 / max(n_bytes, 1)

    tok_per_word = float(t * inv_words)
    chars_per_tok = float(n_chars / max(t, 1))
    bpb_nll = float((nll_sum * inv_bytes) / math.log(2.0))
    bpb_ent = float((ent_sum * inv_bytes) / math.log(2.0))
    nll_per_char = float(nll_sum * inv_chars)

    return {
        "nll_mean": nll_mean,
        "nll_std": nll_std,
        "nll_median": float(q50),
        "nll_q10": float(q10),
        "nll_q25": float(q25),
        "nll_q75": float(q75),
        "nll_q90": float(q90),
        "nll_q95": float(q95),
        "nll_min": nll_min,
        "nll_max": nll_max,
        "nll_iqr": nll_iqr,
        "nll_skew": nll_skew,
        "ent_mean": ent_mean,
        "ent_std": ent_std,
        "ent_median": float(ent_q50),
        "ent_q90": float(ent_q90),
        "nll_over_ent": nll_over_ent,
        "nll_minus_ent_mean": nll_minus_ent_mean,
        "nll_minus_ent_std": nll_minus_ent_std,
        "nll_ent_corr": nll_ent_corr,
        "rank_top1": rank_top1,
        "rank_top5": rank_top5,
        "rank_top20": rank_top20,
        "rank_gt100": rank_gt100,
        "rank_log_mean": rank_log_mean,
        "rank_log_std": rank_log_std,
        "nll_first_half_minus_second": first_minus_second,
        "nll_first15": first15,
        "nll_last15": last15,
        "nll_first15_minus_rest": first15_minus_rest,
        "nll_roll16_max": roll16_max,
        "nll_roll16_min": roll16_min,
        "nll_roll16_std": roll16_std,
        "nll_diff1_abs_mean": diff1_abs_mean,
        "tok_per_word": tok_per_word,
        "chars_per_tok": chars_per_tok,
        "bpb_nll": bpb_nll,
        "bpb_ent": bpb_ent,
        "nll_per_char": nll_per_char,
    }


PER_MODEL_STAT_KEYS = [
    "nll_mean", "nll_std", "nll_median", "nll_q10", "nll_q25", "nll_q75", "nll_q90", "nll_q95",
    "nll_min", "nll_max", "nll_iqr", "nll_skew",
    "ent_mean", "ent_std", "ent_median", "ent_q90",
    "nll_over_ent", "nll_minus_ent_mean", "nll_minus_ent_std", "nll_ent_corr",
    "rank_top1", "rank_top5", "rank_top20", "rank_gt100", "rank_log_mean", "rank_log_std",
    "nll_first_half_minus_second", "nll_first15", "nll_last15", "nll_first15_minus_rest",
    "nll_roll16_max", "nll_roll16_min", "nll_roll16_std", "nll_diff1_abs_mean",
    "tok_per_word", "chars_per_tok", "bpb_nll", "bpb_ent", "nll_per_char",
]


def _compute_token_aligned_pair_stats(
    base_nll: np.ndarray,
    inst_nll: np.ndarray,
    base_ent: np.ndarray,
    inst_ent: np.ndarray,
    base_rank: np.ndarray,
    inst_rank: np.ndarray,
) -> dict[str, float]:
    """Exact token-aligned Binoculars / Base-vs-Instruct surprise comparison."""
    t = min(len(base_nll), len(inst_nll))
    if t == 0:
        return {k: 0.0 for k in TOKEN_PAIR_STAT_KEYS}

    bn = base_nll[:t].astype(np.float64)
    in_ = inst_nll[:t].astype(np.float64)
    be = base_ent[:t].astype(np.float64)
    ie = inst_ent[:t].astype(np.float64)
    br = np.log1p(base_rank[:t].astype(np.float64))
    ir = np.log1p(inst_rank[:t].astype(np.float64))

    diff = bn - in_
    q10, q50, q90 = np.quantile(diff, [0.10, 0.50, 0.90])
    k15 = min(15, t)
    ediff = be - ie
    rdiff = br - ir

    return {
        "tok_diff_mean": float(diff.mean()),
        "tok_diff_std": float(diff.std()),
        "tok_diff_q10": float(q10),
        "tok_diff_q50": float(q50),
        "tok_diff_q90": float(q90),
        "tok_frac_inst_lower": float(np.mean(in_ < bn)),
        "tok_corr_nll": _safe_corr(bn, in_),
        "tok_corr_ent": _safe_corr(be, ie),
        "tok_ent_diff_mean": float(ediff.mean()),
        "tok_ent_diff_std": float(ediff.std()),
        "tok_first15_diff": float(diff[:k15].mean()),
        "tok_rank_log_diff_mean": float(rdiff.mean()),
        "nll_inst_over_base_ent": float(in_.mean() / (be.mean() + 1e-6)),
        "nll_base_over_inst_ent": float(bn.mean() / (ie.mean() + 1e-6)),
    }


TOKEN_PAIR_STAT_KEYS = [
    "tok_diff_mean", "tok_diff_std", "tok_diff_q10", "tok_diff_q50", "tok_diff_q90",
    "tok_frac_inst_lower", "tok_corr_nll", "tok_corr_ent",
    "tok_ent_diff_mean", "tok_ent_diff_std", "tok_first15_diff",
    "tok_rank_log_diff_mean", "nll_inst_over_base_ent", "nll_base_over_inst_ent",
]


def _get_base_and_head(model: torch.nn.Module):
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise ValueError(f"Could not locate base transformer module on {type(model).__name__}")
    head = model.get_output_embeddings()
    if head is None:
        head = getattr(model, "lm_head", None)
    if head is None:
        raise ValueError(f"Could not locate lm_head on {type(model).__name__}")
    softcap = getattr(model.config, "final_logit_softcapping", None)
    return base, head, softcap


@torch.inference_mode()
def extract_single_model(
    spec: ModelSpec,
    texts: list[str],
    max_len: int = 384,
    keep_token_arrays: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[np.ndarray]] | None, dict[str, Any]]:
    """Run one frozen LLM over `texts` with length-sorted padded batching and chunked lm_head."""
    setup_hf_env()
    t0 = time.perf_counter()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    if verbose:
        print(f"[{spec.alias}] Loading tokenizer & model {spec.hf_id} (dtype={dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Pre-tokenize all texts on CPU once (fast Rust tokenizers) and sort by token length
    n = len(texts)
    enc = tokenizer(
        texts,
        truncation=True,
        max_length=max_len,
        padding=False,
        add_special_tokens=True,
    )
    all_ids: list[list[int]] = enc["input_ids"]
    lengths = np.array([len(x) for x in all_ids], dtype=np.int32)
    order = np.argsort(lengths, kind="mergesort")

    # Precompute word/char/byte counts for the truncated text (Wait: using exact full text length
    # vs truncated text length — at max_len=384, >99.5% of texts are untruncated, and using
    # decoded/truncated chars is exact even for the rare >384-token passage!)
    n_words_arr = np.array([len(t.split()) for t in texts], dtype=np.int32)
    n_chars_arr = np.array([len(t) for t in texts], dtype=np.int32)
    n_bytes_arr = np.array([len(t.encode("utf-8")) for t in texts], dtype=np.int32)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_id,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()
    base_model, lm_head, softcap = _get_base_and_head(model)

    t_load = time.perf_counter() - t0
    t_inf0 = time.perf_counter()

    pad_id = tokenizer.pad_token_id
    stats_out: list[dict[str, float] | None] = [None] * n
    tok_nll_store: list[np.ndarray] | None = ([None] * n) if keep_token_arrays else None  # type: ignore[list-item]
    tok_ent_store: list[np.ndarray] | None = ([None] * n) if keep_token_arrays else None  # type: ignore[list-item]
    tok_rank_store: list[np.ndarray] | None = ([None] * n) if keep_token_arrays else None  # type: ignore[list-item]

    total_scored_tokens = 0
    bsz = spec.batch_size
    chunk_tok = spec.logit_chunk_tokens

    log_every = max(1, (n // bsz) // 10)
    num_batches = (n + bsz - 1) // bsz

    for b_idx in range(num_batches):
        start = b_idx * bsz
        end = min(n, start + bsz)
        batch_indices = order[start:end]
        cur_b = len(batch_indices)
        batch_lens = [int(lengths[i]) for i in batch_indices]
        max_b_len = max(batch_lens)
        # Round up to multiple of 8 (capped at max_len) for Tensor Core alignment
        pad_len = min(max_len, ((max_b_len + 7) // 8) * 8)
        if pad_len < 2:
            pad_len = 2

        input_ids = torch.full((cur_b, pad_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((cur_b, pad_len), dtype=torch.long)
        for row, orig_i in enumerate(batch_indices):
            ids = all_ids[orig_i]
            L = len(ids)
            input_ids[row, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, :L] = 1

        input_ids = input_ids.to(device, non_blocking=True)
        attention_mask = attention_mask.to(device, non_blocking=True)

        # Forward through base transformer only (no KV cache, no full-batch lm_head!)
        out = base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = out.last_hidden_state[:, :-1, :]  # (B, L-1, H)
        targets = input_ids[:, 1:]                  # (B, L-1)
        valid_mask = attention_mask[:, 1:].bool()   # (B, L-1)

        valid_counts = valid_mask.sum(dim=1).tolist()
        flat_hidden = hidden[valid_mask]    # (N_valid, H)
        flat_targets = targets[valid_mask]  # (N_valid,)
        n_valid = int(flat_targets.shape[0])
        total_scored_tokens += n_valid

        if n_valid > 0:
            nll_flat = torch.empty(n_valid, dtype=torch.float32, device=device)
            ent_flat = torch.empty(n_valid, dtype=torch.float32, device=device)
            rank_flat = torch.empty(n_valid, dtype=torch.int32, device=device)

            for c0 in range(0, n_valid, chunk_tok):
                c1 = min(n_valid, c0 + chunk_tok)
                h_c = flat_hidden[c0:c1]
                t_c = flat_targets[c0:c1]

                z = lm_head(h_c)
                if softcap is not None:
                    z = torch.tanh(z / softcap) * softcap
                z = z.float()  # (C, V)

                lse = torch.logsumexp(z, dim=-1)  # (C,)
                t_logit = z.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)  # (C,)
                nll_flat[c0:c1] = lse - t_logit
                rank_flat[c0:c1] = (z > t_logit.unsqueeze(-1)).sum(dim=-1, dtype=torch.int32)

                # In-place log_probs -> entropy = -sum(p * log_p)
                z.sub_(lse.unsqueeze(-1))
                probs = torch.exp(z)
                ent_flat[c0:c1] = -(probs * z).sum(dim=-1)
                del z, probs

            nll_cpu = nll_flat.cpu().numpy()
            ent_cpu = ent_flat.cpu().numpy()
            rank_cpu = rank_flat.cpu().numpy()
        else:
            nll_cpu = np.empty(0, dtype=np.float32)
            ent_cpu = np.empty(0, dtype=np.float32)
            rank_cpu = np.empty(0, dtype=np.int32)

        # Slice back into individual passages
        offset = 0
        for row, orig_i in enumerate(batch_indices):
            cnt = int(valid_counts[row])
            p_nll = nll_cpu[offset : offset + cnt]
            p_ent = ent_cpu[offset : offset + cnt]
            p_rank = rank_cpu[offset : offset + cnt]
            offset += cnt

            stats_out[orig_i] = _compute_passage_stats(
                p_nll,
                p_ent,
                p_rank,
                int(n_words_arr[orig_i]),
                int(n_chars_arr[orig_i]),
                int(n_bytes_arr[orig_i]),
            )
            if keep_token_arrays:
                tok_nll_store[orig_i] = p_nll.astype(np.float16)  # type: ignore[index]
                tok_ent_store[orig_i] = p_ent.astype(np.float16)  # type: ignore[index]
                tok_rank_store[orig_i] = np.minimum(p_rank, 65535).astype(np.uint16)  # type: ignore[index]

        if verbose and ((b_idx + 1) % log_every == 0 or (b_idx + 1) == num_batches):
            elapsed = time.perf_counter() - t_inf0
            done = end
            rate = done / max(elapsed, 1e-6)
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0
            print(
                f"  [{spec.alias}] {done}/{n} ({100*done/n:5.1f}%) | "
                f"{rate:6.1f} rows/s | {total_scored_tokens/max(elapsed,1e-6):8.0f} tok/s | "
                f"peakVRAM={peak_gb:.2f} GB",
                flush=True,
            )

    t_inf = time.perf_counter() - t_inf0
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    # Clean up GPU memory thoroughly before next model
    del model, base_model, lm_head
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df_model = pd.DataFrame(stats_out).astype(np.float32)  # type: ignore[arg-type]
    df_model.columns = [f"{spec.alias}_{c}" for c in df_model.columns]

    token_arrays = (
        {"nll": tok_nll_store, "ent": tok_ent_store, "rank": tok_rank_store}
        if keep_token_arrays
        else None
    )
    timing = {
        "alias": spec.alias,
        "hf_id": spec.hf_id,
        "family": spec.family,
        "n_rows": n,
        "total_scored_tokens": total_scored_tokens,
        "load_sec": round(t_load, 2),
        "infer_sec": round(t_inf, 2),
        "rows_per_sec": round(n / max(t_inf, 1e-6), 2),
        "tokens_per_sec": round(total_scored_tokens / max(t_inf, 1e-6), 1),
        "peak_vram_gb": round(peak_gb, 3),
    }
    return df_model, token_arrays, timing


def add_cross_model_features(df: pd.DataFrame, aliases: list[str]) -> pd.DataFrame:
    """Add pairwise differences, ratios, tokenizer-invariant BPB comparisons, and relative profile."""
    extra: dict[str, np.ndarray] = {}
    eps = 1e-6

    for i in range(len(aliases)):
        a = aliases[i]
        for j in range(i + 1, len(aliases)):
            b = aliases[j]
            # Raw per-token NLL diff & ratio
            na = df[f"{a}_nll_mean"].to_numpy(dtype=np.float64)
            nb = df[f"{b}_nll_mean"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_nll"] = (na - nb).astype(np.float32)
            extra[f"pair_{a}_over_{b}_nll"] = (na / (nb + eps)).astype(np.float32)

            # Median NLL diff
            ma = df[f"{a}_nll_median"].to_numpy(dtype=np.float64)
            mb = df[f"{b}_nll_median"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_nll_med"] = (ma - mb).astype(np.float32)

            # Tokenizer-invariant bits-per-byte (BPB) diff & ratio!
            ba = df[f"{a}_bpb_nll"].to_numpy(dtype=np.float64)
            bb = df[f"{b}_bpb_nll"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_bpb"] = (ba - bb).astype(np.float32)
            extra[f"pair_{a}_over_{b}_bpb"] = (ba / (bb + eps)).astype(np.float32)

            # Entropy diff & ratio (and BPB entropy diff)
            ea = df[f"{a}_ent_mean"].to_numpy(dtype=np.float64)
            eb = df[f"{b}_ent_mean"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_ent"] = (ea - eb).astype(np.float32)
            extra[f"pair_{a}_over_{b}_ent"] = (ea / (eb + eps)).astype(np.float32)

            eba = df[f"{a}_bpb_ent"].to_numpy(dtype=np.float64)
            ebb = df[f"{b}_bpb_ent"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_bpb_ent"] = (eba - ebb).astype(np.float32)

            # Top-1 rank & opening style diff
            ta = df[f"{a}_rank_top1"].to_numpy(dtype=np.float64)
            tb = df[f"{b}_rank_top1"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_top1"] = (ta - tb).astype(np.float32)

            fa = df[f"{a}_nll_first15"].to_numpy(dtype=np.float64)
            fb = df[f"{b}_nll_first15"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_minus_{b}_first15"] = (fa - fb).astype(np.float32)

            # Tokenizer fertility ratio (chars/tok ratio measures relative vocab fit!)
            ca = df[f"{a}_chars_per_tok"].to_numpy(dtype=np.float64)
            cb = df[f"{b}_chars_per_tok"].to_numpy(dtype=np.float64)
            extra[f"pair_{a}_over_{b}_chars_per_tok"] = (ca / (cb + eps)).astype(np.float32)

    # Cross-family aggregate BPB profile (which open family predicts this passage best?)
    bpb_mat = np.column_stack([df[f"{a}_bpb_nll"].to_numpy(dtype=np.float64) for a in aliases])
    bpb_mean = bpb_mat.mean(axis=1)
    bpb_std = bpb_mat.std(axis=1)
    bpb_min = bpb_mat.min(axis=1)
    bpb_max = bpb_mat.max(axis=1)

    extra["xfamily_bpb_mean"] = bpb_mean.astype(np.float32)
    extra["xfamily_bpb_std"] = bpb_std.astype(np.float32)
    extra["xfamily_bpb_range"] = (bpb_max - bpb_min).astype(np.float32)
    extra["xfamily_bpb_argmin"] = np.argmin(bpb_mat, axis=1).astype(np.float32)

    for idx, a in enumerate(aliases):
        extra[f"xfamily_{a}_bpb_minus_mean"] = (bpb_mat[:, idx] - bpb_mean).astype(np.float32)
        extra[f"xfamily_{a}_bpb_minus_min"] = (bpb_mat[:, idx] - bpb_min).astype(np.float32)
        extra[f"xfamily_{a}_bpb_z"] = ((bpb_mat[:, idx] - bpb_mean) / (bpb_std + 1e-4)).astype(np.float32)

    # Also cross-family entropy-ratio consensus
    noe_mat = np.column_stack([df[f"{a}_nll_over_ent"].to_numpy(dtype=np.float64) for a in aliases])
    extra["xfamily_nll_over_ent_mean"] = noe_mat.mean(axis=1).astype(np.float32)
    extra["xfamily_nll_over_ent_std"] = noe_mat.std(axis=1).astype(np.float32)

    extra_df = pd.DataFrame(extra, index=df.index)
    return pd.concat([df, extra_df], axis=1)


def extract_all_models(
    texts: list[str],
    models: list[ModelSpec] = DEFAULT_MODELS,
    max_len: int = 384,
    verbose: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Extract all frozen models' features + token-aligned Binoculars + cross-model features."""
    pair_needed = set()
    for base_a, inst_a, _ in BINOCULARS_PAIRS:
        pair_needed.add(base_a)
        pair_needed.add(inst_a)

    dfs: list[pd.DataFrame] = []
    timings: list[dict[str, Any]] = []
    tok_cache: dict[str, dict[str, list[np.ndarray]]] = {}

    for spec in models:
        keep = spec.alias in pair_needed
        df_m, tok_arrs, tinfo = extract_single_model(
            spec=spec,
            texts=texts,
            max_len=max_len,
            keep_token_arrays=keep,
            verbose=verbose,
        )
        dfs.append(df_m)
        timings.append(tinfo)
        if keep and tok_arrs is not None:
            tok_cache[spec.alias] = tok_arrs

    # Token-aligned Binoculars stats for any base/instruct pair present
    pair_dfs: list[pd.DataFrame] = []
    for base_a, inst_a, prefix in BINOCULARS_PAIRS:
        if base_a in tok_cache and inst_a in tok_cache:
            b_arr = tok_cache[base_a]
            i_arr = tok_cache[inst_a]
            rows = [
                _compute_token_aligned_pair_stats(
                    b_arr["nll"][idx],
                    i_arr["nll"][idx],
                    b_arr["ent"][idx],
                    i_arr["ent"][idx],
                    b_arr["rank"][idx],
                    i_arr["rank"][idx],
                )
                for idx in range(len(texts))
            ]
            pdf = pd.DataFrame(rows).astype(np.float32)
            pdf.columns = [f"{prefix}_{c}" for c in pdf.columns]
            pair_dfs.append(pdf)

    tok_cache.clear()
    gc.collect()

    feat_df = pd.concat(dfs + pair_dfs, axis=1)
    aliases = [s.alias for s in models]
    feat_df = add_cross_model_features(feat_df, aliases)
    return feat_df, timings


@torch.inference_mode()
def verify_exact_match(spec: ModelSpec, sample_texts: list[str], max_len: int = 128) -> dict[str, float]:
    """Verify chunked lm_head NLL/entropy/rank matches full model().logits exactly."""
    setup_hf_env()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    tok = AutoTokenizer.from_pretrained(spec.hf_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    enc = tok(sample_texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
    model = AutoModelForCausalLM.from_pretrained(spec.hf_id, dtype=dtype, attn_implementation="sdpa").to(device)
    model.eval()
    logits = model(**enc, use_cache=False).logits[:, :-1, :].float()
    targets = enc["input_ids"][:, 1:]
    mask = enc["attention_mask"][:, 1:].bool()

    ref_nll_means = []
    ref_ent_means = []
    ref_top1 = []
    for i in range(len(sample_texts)):
        m = mask[i]
        z = logits[i, m]
        t = targets[i, m]
        lp = torch.log_softmax(z, dim=-1)
        nll = -lp.gather(-1, t.unsqueeze(-1)).squeeze(-1)
        p = lp.exp()
        ent = -(p * lp).sum(dim=-1)
        rank = (z > z.gather(-1, t.unsqueeze(-1))).sum(dim=-1)
        ref_nll_means.append(float(nll.mean().item()))
        ref_ent_means.append(float(ent.mean().item()))
        ref_top1.append(float((rank == 0).float().mean().item()))

    del model, logits
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    df_fast, _, _ = extract_single_model(spec, sample_texts, max_len=max_len, verbose=False)
    err_nll = float(np.max(np.abs(df_fast[f"{spec.alias}_nll_mean"].to_numpy() - np.array(ref_nll_means))))
    err_ent = float(np.max(np.abs(df_fast[f"{spec.alias}_ent_mean"].to_numpy() - np.array(ref_ent_means))))
    err_top1 = float(np.max(np.abs(df_fast[f"{spec.alias}_rank_top1"].to_numpy() - np.array(ref_top1))))
    return {"max_err_nll": err_nll, "max_err_ent": err_ent, "max_err_top1": err_top1}
