"""Step 2 Fast Verifiable Neural Pillar Ablations (~10-12 min each on 3060 Ti).

Tests each breakthrough ONE BY ONE on the exact same clean 54,007-row panel-rich pool
(pool_ablation_54k.parquet, 0 overlap with Host train or frozen 5,400-row Panel-Val):

  - 2A_base:            Standard ModernBERT-base (last layer mean_pool, standard CE, plain Stage-2)
  - 2B_multidepth_attn: Pillar 1 — Learned multi-depth layer mix (last 8 layers) + [AttnPool, MeanPool, MaxPool] + 5x MSD
  - 2C_panel_c1:        Pillar 2a — Within-prompt panel-batching + CLIP column softmax + topic-subtracted embedding CE (training-only! eval is 100% per-passage!)
  - 2D_replay_swa:      Pillar 5 — Replay-regularized Stage-2 (50% host + 50% clean pool replay + EMA) from 2A Stage-1 ckpt
  - 2E_quote_masked:    Pillar 2b — Quote-masked input view (stops memorizing quoted content)
  - 2F_neural_twin:     Pillar 3 — Centred Twin head on OOF neural embeddings [logits, h_i - mean_C(h)] across ALL 5 test regimes

Run via:
  pt-q -t 8 -m 16 -n step2-pillars -- /data/namethatllm/venv/bin/python scripts/exp_step2_modernbert_pillars.py
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from ntl.config import MODELS, MODELS_DIR, NUM_CLASSES, PROCESSED_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from ntl.eval import _normalize_probs, evaluate_oof, save_oof
from ntl.eval_pa import calibrate_probs_nested, load_panel_val, paired_prompt_bootstrap
from ntl.fast_batch import TokenBudgetBatcher, pretokenize_texts
from ntl.folds import load_folds
from ntl.postprocess import cluster_passages_unsupervised

ABL_DIR = PROCESSED_DIR / "step2_pillars"
POOL_54K = PROCESSED_DIR / "pool_ablation_54k.parquet"
_RE_QUOTES = re.compile(r'["“][^"”]{2,160}["”]')


class PillarModernBert(nn.Module):
    """Supports both baseline (last-layer mean) and Pillar 1 (Multi-Depth + Attn/Mean/Max + 5x MSD)."""

    def __init__(self, model_name: str, multidepth_attn: bool = False, n_mix_layers: int = 8):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        self.backbone = AutoModel.from_pretrained(model_name, config=cfg, dtype=torch.float32)
        self.multidepth_attn = multidepth_attn
        self.n_mix_layers = n_mix_layers
        d = cfg.hidden_size
        self.hidden_size = d

        if multidepth_attn:
            self.layer_logits = nn.Parameter(torch.zeros(n_mix_layers))
            self.attn_vec = nn.Sequential(nn.Linear(d, d // 2), nn.Tanh(), nn.Linear(d // 2, 1))
            self.proj = nn.Sequential(nn.Linear(3 * d, d), nn.LayerNorm(d), nn.GELU())
            self.msd_drops = nn.ModuleList([nn.Dropout(p) for p in (0.1, 0.2, 0.3, 0.4, 0.5)])
            self.head = nn.Linear(d, NUM_CLASSES)
        else:
            self.drop = nn.Dropout(0.1)
            self.head = nn.Linear(d, NUM_CLASSES)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=self.multidepth_attn,
        )
        mask = attention_mask.unsqueeze(-1)
        if not self.multidepth_attn:
            h = out.last_hidden_state
            m = mask.type_as(h)
            return ((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)).float()

        # Learned softmax layer mixing over the top n_mix_layers
        hs = out.hidden_states[-self.n_mix_layers :]
        w = F.softmax(self.layer_logits, dim=0)
        h = sum(w[i] * hs[i] for i in range(self.n_mix_layers)).float()
        m = mask.float()

        mean_p = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)
        neg_inf = torch.where(attention_mask.bool(), 0.0, -1e4).unsqueeze(-1)
        max_p = (h + neg_inf).max(dim=1).values
        attn_scores = self.attn_vec(h).squeeze(-1)
        attn_scores = attn_scores.masked_fill(~attention_mask.bool(), -1e4)
        attn_w = F.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_p = (h * attn_w).sum(dim=1)

        return self.proj(torch.cat([attn_p, mean_p, max_p], dim=-1))

    def classify_from_emb(self, emb: torch.Tensor) -> torch.Tensor:
        if not self.multidepth_attn:
            return self.head(self.drop(emb))
        if self.training:
            return sum(self.head(dp(emb)) for dp in self.msd_drops) / len(self.msd_drops)
        return self.head(emb)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(input_ids, attention_mask)
        return self.classify_from_emb(emb), emb


def ce_brier_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, reduction="none", label_smoothing=0.05)
    probs = F.softmax(logits, dim=-1)
    oh = F.one_hot(labels, num_classes=NUM_CLASSES).type_as(probs)
    brier = ((probs - oh) ** 2).sum(dim=-1)
    return ((ce + 0.5 * brier) * weights).sum() / weights.sum().clamp(min=1e-6)


def panel_c1_loss(
    logits: torch.Tensor,
    emb: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    panel_ids: np.ndarray,
    model: PillarModernBert,
    col_weight: float = 0.25,
    ctr_weight: float = 0.35,
) -> torch.Tensor:
    """Pillar 2a: Per-passage CE + CLIP-style within-prompt column softmax + topic-subtracted embedding CE."""
    base = ce_brier_loss(logits, labels, weights)
    col_losses = []
    ctr_losses = []
    for pid in np.unique(panel_ids):
        idx = np.flatnonzero(panel_ids == pid)
        if len(idx) < 4:
            continue
        t_idx = torch.as_tensor(idx, device=logits.device, dtype=torch.long)
        p_logits = logits[t_idx]  # (K, 18)
        p_labels = labels[t_idx]  # (K,) — distinct models inside same prompt!
        p_emb = emb[t_idx]        # (K, D)

        # 1) Column-wise softmax across passages in the same prompt: for each present model c,
        #    maximize the score of the passage actually generated by model c over its K-1 siblings!
        #    p_logits[:, p_labels] is (K, K) whose diagonal is the true (passage_i, model_i) match!
        sim_mat = p_logits[:, p_labels]  # (K, K)
        targets = torch.arange(len(idx), device=logits.device)
        col_losses.append(F.cross_entropy(sim_mat.T, targets))

        # 2) Topic-subtracted embedding loss: subtract prompt mean embedding so head learns pure style!
        emb_centered = p_emb - p_emb.mean(dim=0, keepdim=True)
        ctr_logits = model.classify_from_emb(emb_centered)
        ctr_losses.append(F.cross_entropy(ctr_logits, p_labels, label_smoothing=0.05))

    total = base
    if col_losses:
        total = total + col_weight * torch.stack(col_losses).mean()
    if ctr_losses:
        total = total + ctr_weight * torch.stack(ctr_losses).mean()
    return total


@torch.no_grad()
def predict_probs_and_emb(
    model: PillarModernBert,
    ids_list: list[list[int]],
    pad_id: int,
    device: torch.device,
    max_tokens: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(ids_list)
    probs = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    embs = np.zeros((n, model.hidden_size), dtype=np.float32)
    orig_idx = np.arange(n, dtype=np.int64)
    dummy_w = np.ones(n, dtype=np.float32)
    batcher = TokenBudgetBatcher(ids_list, orig_idx, dummy_w, pad_id=pad_id, max_tokens=max_tokens, shuffle=False, max_bs=64)
    for batch in batcher:
        inp = batch["input_ids"].to(device, non_blocking=True)
        mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits, emb = model(inp, mask)
        idx = batch["labels"].numpy()
        probs[idx] = F.softmax(logits.float(), dim=-1).cpu().numpy()
        embs[idx] = emb.float().cpu().numpy()
    return _normalize_probs(probs), embs


def make_panel_batches(
    ids_list: list[list[int]],
    labels: np.ndarray,
    weights: np.ndarray,
    panel_ids: np.ndarray,
    pad_id: int,
    max_tokens: int = 4608,
    seed: int = 42,
):
    """Yield whole-prompt batches (1-2 complete panels per batch) for Pillar 2a C1 training."""
    rng = np.random.default_rng(seed)
    by_p: dict[Any, list[int]] = {}
    for i, p in enumerate(panel_ids):
        by_p.setdefault(p, []).append(i)
    prompts = list(by_p.keys())
    rng.shuffle(prompts)

    cur_idx: list[int] = []
    cur_max_len = 0
    for p in prompts:
        p_idx = by_p[p]
        p_max = max(len(ids_list[i]) for i in p_idx)
        new_max = max(cur_max_len, p_max)
        if cur_idx and (len(cur_idx) + len(p_idx)) * new_max > max_tokens:
            yield _collate(cur_idx, ids_list, labels, weights, panel_ids, pad_id)
            cur_idx = list(p_idx)
            cur_max_len = p_max
        else:
            cur_idx.extend(p_idx)
            cur_max_len = new_max
    if cur_idx:
        yield _collate(cur_idx, ids_list, labels, weights, panel_ids, pad_id)


def _collate(indices: list[int], ids_list, labels, weights, panel_ids, pad_id: int) -> dict[str, Any]:
    max_l = max(len(ids_list[i]) for i in indices)
    max_l = ((max_l + 7) // 8) * 8
    bs = len(indices)
    inp = torch.full((bs, max_l), pad_id, dtype=torch.long)
    mask = torch.zeros((bs, max_l), dtype=torch.long)
    for r, idx in enumerate(indices):
        seq = ids_list[idx]
        inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[r, : len(seq)] = 1
    return {
        "input_ids": inp,
        "attention_mask": mask,
        "labels": torch.tensor([labels[i] for i in indices], dtype=torch.long),
        "weights": torch.tensor([weights[i] for i in indices], dtype=torch.float32),
        "panel_ids": np.array([panel_ids[i] for i in indices]),
    }


def train_stage1(
    model: PillarModernBert,
    ids_pool: list[list[int]],
    y_pool: np.ndarray,
    w_pool: np.ndarray,
    panel_pool: np.ndarray,
    ids_pv: list[list[int]],
    y_pv: np.ndarray,
    pad_id: int,
    device: torch.device,
    epochs: int = 2,
    lr: float = 4e-5,
    use_panel_c1: bool = False,
    seed: int = 42,
    tag: str = "",
) -> dict[str, Any]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    steps_per_ep = max(1, len(ids_pool) // 32)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps_per_ep * epochs), steps_per_ep * epochs)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot_loss, n_rows = 0.0, 0
        opt.zero_grad(set_to_none=True)
        accum = 0
        if use_panel_c1:
            batches = list(make_panel_batches(ids_pool, y_pool, w_pool, panel_pool, pad_id=pad_id, max_tokens=3840, seed=seed + ep))
        else:
            mt = 4096 if model.multidepth_attn else 5120
            batches = TokenBudgetBatcher(ids_pool, y_pool, w_pool, pad_id=pad_id, max_tokens=mt, shuffle=True, seed=seed + ep, max_bs=64)
        for batch in batches:
            inp = batch["input_ids"].to(device, non_blocking=True)
            mask = batch["attention_mask"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            w = batch["weights"].to(device, non_blocking=True)
            bs = inp.size(0)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, emb = model(inp, mask)
                if use_panel_c1:
                    loss = panel_c1_loss(logits, emb, lbl, w, batch["panel_ids"], model)
                else:
                    loss = ce_brier_loss(logits, lbl, w)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                accum = 0
                continue
            (loss * (bs / 32.0)).backward()
            tot_loss += float(loss.item()) * bs
            n_rows += bs
            accum += bs
            if accum >= 32:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
        if accum > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        pv_p, _ = predict_probs_and_emb(model, ids_pv, pad_id, device)
        pv_bacc = float(balanced_accuracy_score(y_pv, pv_p.argmax(1)))
        pv_ll = float(log_loss(y_pv, pv_p, labels=list(range(NUM_CLASSES))))
        print(f"  [{tag}:S1] ep {ep+1}/{epochs} loss={tot_loss/max(n_rows,1):.4f} elapsed={time.time()-t0:.1f}s | PV_bacc={pv_bacc:.5f} PV_ll={pv_ll:.4f}", flush=True)
    return {"s1_time_s": round(time.time() - t0, 1), "s1_pv_bacc": round(pv_bacc, 5), "s1_pv_ll": round(pv_ll, 4)}


def run_stage2_5fold(
    s1_state: dict[str, torch.Tensor],
    model_name: str,
    multidepth_attn: bool,
    ids_train: list[list[int]],
    y_train: np.ndarray,
    folds: np.ndarray,
    ids_pv: list[list[int]],
    y_pv: np.ndarray,
    ids_pool: list[list[int]],
    y_pool: np.ndarray,
    w_pool: np.ndarray,
    pad_id: int,
    device: torch.device,
    replay_swa: bool = False,
    epochs: int = 4,
    lr: float = 2e-5,
    tag: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tr = len(ids_train)
    oof_probs = np.zeros((n_tr, NUM_CLASSES), dtype=np.float64)
    oof_embs = np.zeros((n_tr, 768), dtype=np.float32)
    pv_probs_sum = np.zeros((len(ids_pv), NUM_CLASSES), dtype=np.float64)
    pv_embs_sum = np.zeros((len(ids_pv), 768), dtype=np.float32)

    for f in range(5):
        model = PillarModernBert(model_name, multidepth_attn=multidepth_attn).to(device)
        model.load_state_dict(s1_state, strict=True)
        trn_idx = np.flatnonzero(folds != f)
        val_idx = np.flatnonzero(folds == f)

        if replay_swa:
            # Mix 50% host fold + 50% random clean pool replay rows per epoch + fast epoch-end SWA!
            swa_state = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
            swa_n = 1
            eff_lr = lr * 0.75
            eff_epochs = epochs
        else:
            eff_lr = lr
            eff_epochs = epochs

        opt = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=0.01, fused=True)
        n_ep_rows = len(trn_idx) * (2 if replay_swa else 1)
        tot_steps = max(1, (n_ep_rows // 32) * eff_epochs)
        sched = get_cosine_schedule_with_warmup(opt, max(1, int(0.1 * tot_steps)), tot_steps)

        best_ll = 999.0
        best_val_p = None
        best_val_e = None
        best_state = None
        rng = np.random.default_rng(1000 + f)

        for ep in range(eff_epochs):
            model.train()
            if replay_swa:
                rep_idx = rng.choice(len(ids_pool), size=len(trn_idx), replace=False)
                ep_ids = [ids_train[i] for i in trn_idx] + [ids_pool[i] for i in rep_idx]
                ep_y = np.concatenate([y_train[trn_idx], y_pool[rep_idx]])
                ep_w = np.concatenate([np.ones(len(trn_idx), dtype=np.float32), np.full(len(rep_idx), 0.75, dtype=np.float32)])
            else:
                ep_ids = [ids_train[i] for i in trn_idx]
                ep_y = y_train[trn_idx]
                ep_w = np.ones(len(trn_idx), dtype=np.float32)

            mt_s2 = 4096 if multidepth_attn else 5120
            batcher = TokenBudgetBatcher(ep_ids, ep_y, ep_w, pad_id=pad_id, max_tokens=mt_s2, shuffle=True, seed=42 + f * 10 + ep, max_bs=64)
            opt.zero_grad(set_to_none=True)
            accum = 0
            for batch in batcher:
                inp = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                lbl = batch["labels"].to(device, non_blocking=True)
                w = batch["weights"].to(device, non_blocking=True)
                bs = inp.size(0)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, _ = model(inp, mask)
                    loss = ce_brier_loss(logits, lbl, w)
                (loss * (bs / 32.0)).backward()
                accum += bs
                if accum >= 32:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                    accum = 0
            if accum > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

            # Evaluate (using fast epoch-end SWA running average if replay_swa!)
            if replay_swa:
                swa_n += 1
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        vc = v.detach().cpu()
                        if vc.is_floating_point():
                            swa_state[k].add_((vc.float() - swa_state[k]) / swa_n)
                        else:
                            swa_state[k].copy_(vc)
                cur_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(device) for k, v in swa_state.items()}, strict=True)
            vp, ve = predict_probs_and_emb(model, [ids_train[i] for i in val_idx], pad_id, device)
            vll = float(log_loss(y_train[val_idx], vp, labels=list(range(NUM_CLASSES))))
            if vll < best_ll:
                best_ll = vll
                best_val_p = vp
                best_val_e = ve
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if replay_swa:
                model.load_state_dict({k: v.to(device) for k, v in cur_state.items()}, strict=True)
                del cur_state

        oof_probs[val_idx] = best_val_p
        oof_embs[val_idx] = best_val_e
        # Also evaluate best fold checkpoint on Panel-Val!
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)
        pvp, pve = predict_probs_and_emb(model, ids_pv, pad_id, device)
        pv_probs_sum += pvp / 5.0
        pv_embs_sum += pve / 5.0
        del model, best_state
        gc.collect()
        torch.cuda.empty_cache()

    return _normalize_probs(oof_probs), oof_embs, _normalize_probs(pv_probs_sum), pv_embs_sum


def eval_neural_centred_twin(
    host_probs: np.ndarray,
    host_embs: np.ndarray,
    folds_df: pd.DataFrame,
    pv_probs: np.ndarray,
    pv_embs: np.ndarray,
    pv_df: pd.DataFrame,
) -> dict[str, Any]:
    """Pillar 3 on fine-tuned neural embeddings: [logits, h_i - mean_C(h)] with 30% cluster-dropout."""
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    pids = folds_df["prompt_id"].to_numpy()
    texts = folds_df["text"].astype(str).tolist()
    p_cal, _ = calibrate_probs_nested(host_probs, y, folds)
    z = np.log(p_cal)

    # Compute high-purity plain-tfidf dt=0.72 cluster residuals strictly per fold
    emb_diff = np.zeros_like(host_embs)
    z_diff = np.zeros_like(z)
    for f in range(5):
        idx = np.flatnonzero(folds == f)
        cids, _ = cluster_passages_unsupervised([texts[i] for i in idx], distance_threshold=0.72, sim_mode="tfidf")
        for c in np.unique(cids):
            m = np.flatnonzero(cids == c)
            if len(m) >= 2:
                rows = idx[m]
                emb_diff[rows] = host_embs[rows] - host_embs[rows].mean(axis=0, keepdims=True)
                z_diff[rows] = z[rows] - z[rows].mean(axis=0, keepdims=True)

    # Fit 5-fold LogisticRegression on [z, z_diff, emb_diff] with 30% singleton dropout
    oof_twin_cl = np.zeros_like(p_cal)
    oof_twin_sg = np.zeros_like(p_cal)
    for f in range(5):
        trn = folds != f
        val = folds == f
        rng = np.random.default_rng(42 + f)
        drop = rng.random(trn.sum()) < 0.30
        zd_tr = z_diff[trn].copy()
        ed_tr = emb_diff[trn].copy()
        zd_tr[drop] = 0.0
        ed_tr[drop] = 0.0

        sc = StandardScaler()
        X_tr = sc.fit_transform(np.hstack([z[trn], zd_tr, ed_tr]))
        X_va_cl = sc.transform(np.hstack([z[val], z_diff[val], emb_diff[val]]))
        X_va_sg = sc.transform(np.hstack([z[val], np.zeros_like(z_diff[val]), np.zeros_like(emb_diff[val])]))
        clf = LogisticRegression(C=0.05, max_iter=500)
        clf.fit(X_tr, y[trn])
        oof_twin_cl[val] = clf.predict_proba(X_va_cl)
        oof_twin_sg[val] = clf.predict_proba(X_va_sg)

    boot_cl = paired_prompt_bootstrap(y, pids, p_cal.argmax(1), oof_twin_cl.argmax(1), p_cal, oof_twin_cl, n_boot=3000)
    boot_sg = paired_prompt_bootstrap(y, pids, p_cal.argmax(1), oof_twin_sg.argmax(1), p_cal, oof_twin_sg, n_boot=3000)
    print(f"  [2F_neural_twin] Clustered vs Base: Δ={boot_cl['delta']:+.5f} (p={boot_cl['p_two_sided']:.4f}, LLΔ={boot_cl['ll_delta']:+.4f})", flush=True)
    print(f"  [2F_neural_twin] Singleton vs Base: Δ={boot_sg['delta']:+.5f} (p={boot_sg['p_two_sided']:.4f}, LLΔ={boot_sg['ll_delta']:+.4f})", flush=True)
    return {"clustered": boot_cl, "singleton_fallback": boot_sg}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="2A_base,2B_multidepth_attn,2C_panel_c1,2D_replay_swa,2E_quote_masked,2F_neural_twin")
    ap.add_argument("--model_name", default="answerdotai/ModernBERT-base")
    ap.add_argument("--max_len", type=int, default=384)
    args = ap.parse_args()

    ABL_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    folds_df = load_folds()
    pv_df = load_panel_val()
    pool_df = pd.read_parquet(POOL_54K)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    raw_pool_ids = pretokenize_texts(pool_df["text"].astype(str).tolist(), tok, args.max_len)
    raw_train_ids = pretokenize_texts(folds_df["text"].astype(str).tolist(), tok, args.max_len)
    raw_pv_ids = pretokenize_texts(pv_df["text"].astype(str).tolist(), tok, args.max_len)

    y_pool = pool_df["label"].to_numpy(dtype=np.int64)
    w_pool = pool_df["sample_weight"].to_numpy(dtype=np.float32)
    p_pool = pool_df["prompt_canon"].astype(str).to_numpy()
    y_tr = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    pids_tr = folds_df["prompt_id"].to_numpy()
    y_pv = pv_df["label"].to_numpy(dtype=np.int64)
    pids_pv = pv_df["prompt_id"].to_numpy()

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    summary_path = ABL_DIR / "step2_summary.json"
    results: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    base_host_p = np.load(ABL_DIR / "2A_base_host_probs.npy") if (ABL_DIR / "2A_base_host_probs.npy").exists() else None
    base_pv_p = np.load(ABL_DIR / "2A_base_pv_probs.npy") if (ABL_DIR / "2A_base_pv_probs.npy").exists() else None
    base_host_e = np.load(ABL_DIR / "2A_base_host_embs.npy") if (ABL_DIR / "2A_base_host_embs.npy").exists() else None
    base_pv_e = np.load(ABL_DIR / "2A_base_pv_embs.npy") if (ABL_DIR / "2A_base_pv_embs.npy").exists() else None
    base_s1_state = torch.load(ABL_DIR / "2A_base_s1.pt", map_location="cpu", weights_only=True) if (ABL_DIR / "2A_base_s1.pt").exists() else None

    for v in variants:
        if v in results and v != "2F_neural_twin":
            print(f"\n==================== VARIANT: {v} (already done — skipping) ====================", flush=True)
            continue
        print(f"\n==================== VARIANT: {v} ====================", flush=True)
        tv = time.time()
        if v == "2F_neural_twin":
            assert base_host_p is not None and base_host_e is not None, "Run 2A_base first!"
            results[v] = eval_neural_centred_twin(base_host_p, base_host_e, folds_df, base_pv_p, base_pv_e, pv_df)
            with open(summary_path, "w") as f:
                json.dump(results, f, indent=2)
            continue

        if v == "2D_replay_swa":
            if base_s1_state is None:
                print("  [2D_replay_swa] Re-training 2A_base Stage-1 once and caching 2A_base_s1.pt...", flush=True)
                torch.manual_seed(42)
                m0 = PillarModernBert(args.model_name, multidepth_attn=False).to(device)
                train_stage1(m0, raw_pool_ids, y_pool, w_pool, p_pool, raw_pv_ids, y_pv, pad_id, device, epochs=2, lr=4e-5, use_panel_c1=False, seed=42, tag="2A_s1_cache")
                base_s1_state = {k: val.detach().cpu().clone() for k, val in m0.state_dict().items()}
                torch.save(base_s1_state, ABL_DIR / "2A_base_s1.pt")
                del m0
                gc.collect()
                torch.cuda.empty_cache()
            hp, he, pvp, pve = run_stage2_5fold(
                {k: val.to(device) for k, val in base_s1_state.items()},
                args.model_name, False,
                raw_train_ids, y_tr, folds, raw_pv_ids, y_pv,
                raw_pool_ids, y_pool, w_pool, pad_id, device,
                replay_swa=True, epochs=4, lr=2e-5, tag=v,
            )
            s1_meta = {"reused_2A_s1": True}
        else:
            multidepth = v == "2B_multidepth_attn"
            use_c1 = v == "2C_panel_c1"
            if v == "2E_quote_masked":
                ids_p = pretokenize_texts([_RE_QUOTES.sub(" <Q> ", t) for t in pool_df["text"].astype(str)], tok, args.max_len)
                ids_t = pretokenize_texts([_RE_QUOTES.sub(" <Q> ", t) for t in folds_df["text"].astype(str)], tok, args.max_len)
                ids_v = pretokenize_texts([_RE_QUOTES.sub(" <Q> ", t) for t in pv_df["text"].astype(str)], tok, args.max_len)
            else:
                ids_p, ids_t, ids_v = raw_pool_ids, raw_train_ids, raw_pv_ids

            torch.manual_seed(42)
            model = PillarModernBert(args.model_name, multidepth_attn=multidepth).to(device)
            s1_meta = train_stage1(
                model, ids_p, y_pool, w_pool, p_pool, ids_v, y_pv, pad_id, device,
                epochs=2, lr=4e-5, use_panel_c1=use_c1, seed=42, tag=v,
            )
            s1_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            torch.save(s1_state, ABL_DIR / f"{v}_s1.pt")
            if v == "2A_base":
                base_s1_state = s1_state
            del model
            gc.collect()
            torch.cuda.empty_cache()

            hp, he, pvp, pve = run_stage2_5fold(
                {k: val.to(device) for k, val in s1_state.items()},
                args.model_name, multidepth,
                ids_t, y_tr, folds, ids_v, y_pv,
                ids_p, y_pool, w_pool, pad_id, device,
                replay_swa=False, epochs=4, lr=2e-5, tag=v,
            )

        hp_cal, _ = calibrate_probs_nested(hp, y_tr, folds)
        pvp_cal, _ = calibrate_probs_nested(pvp, y_pv, pv_df["fold"].to_numpy())
        np.save(ABL_DIR / f"{v}_host_probs.npy", hp_cal)
        np.save(ABL_DIR / f"{v}_pv_probs.npy", pvp_cal)
        np.save(ABL_DIR / f"{v}_host_embs.npy", he)
        np.save(ABL_DIR / f"{v}_pv_embs.npy", pve)

        ev_h = evaluate_oof(hp_cal, folds_df)
        pv_bacc = float(balanced_accuracy_score(y_pv, pvp_cal.argmax(1)))
        pv_ll = float(log_loss(y_pv, pvp_cal, labels=list(range(NUM_CLASSES))))

        entry: dict[str, Any] = {
            "elapsed_s": round(time.time() - tv, 1),
            "stage1": s1_meta,
            "host_bacc": ev_h["balanced_accuracy"],
            "host_cal_ll": ev_h["calibrated_log_loss"],
            "host_fam": ev_h["family_balanced_accuracy"],
            "host_sibs": ev_h["sibling_recall"],
            "pv_bacc": round(pv_bacc, 5),
            "pv_cal_ll": round(pv_ll, 5),
        }
        if base_host_p is None:
            base_host_p, base_pv_p, base_host_e, base_pv_e = hp_cal, pvp_cal, he, pve
        else:
            entry["host_paired_vs_2A"] = paired_prompt_bootstrap(y_tr, pids_tr, base_host_p.argmax(1), hp_cal.argmax(1), base_host_p, hp_cal, n_boot=3000)
            entry["pv_paired_vs_2A"] = paired_prompt_bootstrap(y_pv, pids_pv, base_pv_p.argmax(1), pvp_cal.argmax(1), base_pv_p, pvp_cal, n_boot=3000)
            bh = entry["host_paired_vs_2A"]
            bp = entry["pv_paired_vs_2A"]
            print(
                f"  [{v}] DONE ({entry['elapsed_s']}s) | Host={entry['host_bacc']:.5f} (Δ={bh['delta']:+.5f}, p={bh['p_two_sided']:.4f}, LLΔ={bh['ll_delta']:+.4f}) | "
                f"PV={entry['pv_bacc']:.5f} (Δ={bp['delta']:+.5f}, p={bp['p_two_sided']:.4f}, LLΔ={bp['ll_delta']:+.4f})",
                flush=True,
            )
        if v == "2A_base":
            print(f"  [{v}] BASELINE ({entry['elapsed_s']}s) | Host={entry['host_bacc']:.5f} (LL {entry['host_cal_ll']:.4f}) | PV={entry['pv_bacc']:.5f} (LL {entry['pv_cal_ll']:.4f})", flush=True)
        results[v] = entry

        with open(ABL_DIR / "step2_summary.json", "w") as f:
            json.dump(results, f, indent=2)

    print(f"\n=== ALL STEP 2 PILLAR ABLATIONS COMPLETE -> {ABL_DIR / 'step2_summary.json'} ===", flush=True)


if __name__ == "__main__":
    main()
