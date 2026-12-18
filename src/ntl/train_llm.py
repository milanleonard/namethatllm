"""High-throughput QLoRA/LoRA LLM fine-tuner for Name That LLM.

Optimized for RTX 3060 Ti (8 GB), RTX 5080 (16 GB), and 80-96 GB A100 / H100 / RTX PRO 6000 GPUs:
  1. AutoModel loading (drops unused ~0.6-2 GB lm_head when --readout != letter).
  2. Parallel pre-tokenization + cached pool_tokens.npz + vectorized async pinned TokenBudgetBatcher.
  3. Zero per-step CPU<->GPU sync (GPU tensor loss accumulator; .item() only at log/ckpt steps).
  4. Pure FlashAttention SDPA / FA2 fast path (attention_mask=None for right-padded causal models).
  5. Optional Liger-Kernel fused Triton kernels (--liger) or torch.compile (--compile).
  6. Optimal LoRA AdamW: betas=(0.9, 0.95), asymmetric cls_head LR (--head_lr_mult), optional LoRA+ & rsLoRA.
  7. Proven accuracy upgrades: within-prompt topic-erasure (--panel_c1), lightweight multi-layer mix
     (--layer_mix_k), Replay+SWA Stage 2 (--stage2_replay_ratio, --stage2_swa), cloud Stage-1-only mode
     (--skip_stage2), frozen Panel-Val scoring (--eval_panel_val), and single full-data refit (--final_full_fit).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from ntl.config import MODELS, MODELS_DIR, NUM_CLASSES, PROCESSED_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    get_cosine_schedule_with_warmup,
)

from ntl.eval import _normalize_probs, evaluate_oof, save_oof
from ntl.fast_batch import (
    PanelBudgetBatcher,
    TokenBudgetBatcher,
    apply_selective_gc,
    maybe_apply_liger,
    pretokenize_texts,
)
from ntl.folds import load_folds

LETTERS = [chr(ord("A") + i) for i in range(NUM_CLASSES)]
DECISION_SUFFIX = "\nModel letter (A-R):"


def _prefix_chunk(texts: list[str]) -> list[str]:
    from ntl.features_stylo import format_stats_prefix

    return [f"{format_stats_prefix(t)}\n{t}" for t in texts]


def _format_texts(texts: list[str], use_stats_prefix: bool, readout: str) -> list[str]:
    if use_stats_prefix:
        if len(texts) >= 4000 and os.name != "nt":
            n_workers = min(8, os.cpu_count() or 4)
            chunk = max(500, (len(texts) + n_workers - 1) // n_workers)
            chunks = [texts[i : i + chunk] for i in range(0, len(texts), chunk)]
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                parts = list(ex.map(_prefix_chunk, chunks))
            texts = [t for p in parts for t in p]
        else:
            texts = _prefix_chunk(texts)
    if readout == "letter":
        texts = [f"{t}{DECISION_SUFFIX}" for t in texts]
    return texts


def disable_causal_flags(model: nn.Module) -> int:
    changed = 0
    for mod in model.modules():
        if hasattr(mod, "is_causal") and getattr(mod, "is_causal") is True:
            mod.is_causal = False
            changed += 1
    return changed


def make_bidirectional_4d_mask(attention_mask_2d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    bsz, seqlen = attention_mask_2d.shape
    key_ok = attention_mask_2d[:, None, None, :].to(dtype=torch.bool)
    mask_4d = torch.zeros((bsz, 1, seqlen, seqlen), device=attention_mask_2d.device, dtype=dtype)
    mask_4d = mask_4d.masked_fill(~key_ok, torch.finfo(dtype).min)
    return mask_4d


class LLMClassifier(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        letter_token_ids: list[int],
        readout: str = "cls_last",
        attention_mode: str = "causal",
        is_automodel: bool = True,
        dropout: float = 0.05,
        layer_mix_k: int = 0,
    ):
        super().__init__()
        self.lm = base_model
        self.readout = readout
        self.attention_mode = attention_mode
        self.is_automodel = is_automodel
        self.layer_mix_k = int(layer_mix_k)
        self.register_buffer("letter_ids", torch.tensor(letter_token_ids, dtype=torch.long), persistent=False)

        hidden_size = getattr(base_model.config, "hidden_size", None)
        if hidden_size is None and hasattr(base_model.config, "text_config"):
            hidden_size = base_model.config.text_config.hidden_size
        self.hidden_size = int(hidden_size)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(self.hidden_size, NUM_CLASSES) if readout != "letter" else None
        self.layer_logits = nn.Parameter(torch.zeros(self.layer_mix_k)) if self.layer_mix_k > 1 else None

        if attention_mode == "bidirectional":
            n_changed = disable_causal_flags(self.lm)
            print(f"[LLMClassifier] Enabled bidirectional attention (is_causal=False on {n_changed} modules)", flush=True)

    def _get_backbone(self):
        if self.is_automodel:
            return self.lm
        m = self.lm
        if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
            m = m.base_model.model
        if hasattr(m, "model"):
            return m.model
        return m

    def encode_pooled(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz_idx = torch.arange(input_ids.size(0), device=input_ids.device)
        if last_pos is None:
            seq_idx = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
            last_pos = (attention_mask.long() * seq_idx).argmax(dim=1)

        if self.attention_mode == "bidirectional":
            mask_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            attn_arg = {"full_attention": make_bidirectional_4d_mask(attention_mask, dtype=mask_dtype)}
        else:
            attn_arg = None

        backbone = self._get_backbone()
        want_hs = self.layer_logits is not None
        out = backbone(input_ids=input_ids, attention_mask=attn_arg, use_cache=False, output_hidden_states=want_hs)

        if want_hs:
            hs = out.hidden_states[-self.layer_mix_k :]
            w = F.softmax(self.layer_logits, dim=0)
            if self.readout == "cls_mean":
                m = attention_mask.unsqueeze(-1).float()
                denom = m.sum(dim=1).clamp(min=1e-6)
                pooled = sum(w[i] * ((hs[i].float() * m).sum(dim=1) / denom) for i in range(self.layer_mix_k))
            else:
                pooled = sum(w[i] * hs[i][bsz_idx, last_pos, :].float() for i in range(self.layer_mix_k))
            return pooled

        h = out.last_hidden_state
        if self.readout == "cls_mean":
            m = attention_mask.unsqueeze(-1).type_as(h)
            return ((h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-6)).float()
        return h[bsz_idx, last_pos, :].float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        last_pos: torch.Tensor | None = None,
        return_emb: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if self.readout == "letter":
            bsz_idx = torch.arange(input_ids.size(0), device=input_ids.device)
            if last_pos is None:
                seq_idx = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
                last_pos = (attention_mask.long() * seq_idx).argmax(dim=1)
            attn_arg = None
            if self.attention_mode == "bidirectional":
                mask_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                attn_arg = {"full_attention": make_bidirectional_4d_mask(attention_mask, dtype=mask_dtype)}
            out = self.lm(input_ids=input_ids, attention_mask=attn_arg, use_cache=False)
            logits = out.logits[bsz_idx, last_pos, :][:, self.letter_ids]
            return (logits, logits) if return_emb else logits

        pooled = self.encode_pooled(input_ids=input_ids, attention_mask=attention_mask, last_pos=last_pos)
        logits = self.cls_head(self.drop(pooled))
        return (logits, pooled) if return_emb else logits


def compute_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    loss_type: str = "ce_brier",
    label_smoothing: float = 0.03,
) -> torch.Tensor:
    logits_f = logits.float()
    ce = F.cross_entropy(logits_f, labels, reduction="none", label_smoothing=label_smoothing)
    if loss_type == "ce_brier":
        probs = F.softmax(logits_f, dim=-1)
        one_hot = F.one_hot(labels, num_classes=NUM_CLASSES).type_as(probs)
        brier = ((probs - one_hot) ** 2).sum(dim=-1)
        loss = ce + 0.5 * brier
    else:
        loss = ce
    return (loss * weights).sum() / weights.sum().clamp(min=1e-6)


def compute_panel_c1_loss(
    logits: torch.Tensor,
    emb: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    panel_ids: np.ndarray,
    clf: LLMClassifier,
    loss_type: str = "ce_brier",
    label_smoothing: float = 0.03,
    col_weight: float = 0.25,
    ctr_weight: float = 0.35,
) -> torch.Tensor:
    """Pillar 2a: Per-passage CE + CLIP within-prompt column softmax + topic-subtracted embedding CE."""
    base = compute_loss(logits, labels, weights, loss_type=loss_type, label_smoothing=label_smoothing)
    col_losses = []
    ctr_losses = []
    logits_f = logits.float()
    for pid in np.unique(panel_ids):
        if pid is None or str(pid) == "" or str(pid) == "nan":
            continue
        idx = np.flatnonzero(panel_ids == pid)
        if len(idx) < 4:
            continue
        t_idx = torch.as_tensor(idx, device=logits.device, dtype=torch.long)
        p_logits = logits_f[t_idx]
        p_labels = labels[t_idx]
        p_emb = emb[t_idx]

        # Column softmax across passages of the same prompt (skip if duplicate labels exist in panel)
        if len(torch.unique(p_labels)) == len(idx):
            sim_mat = p_logits[:, p_labels]
            targets = torch.arange(len(idx), device=logits.device)
            col_losses.append(F.cross_entropy(sim_mat.T, targets))

        # Topic-subtracted embedding CE (pure stylistic contrast)
        if clf.cls_head is not None:
            emb_centered = p_emb - p_emb.mean(dim=0, keepdim=True)
            ctr_logits = clf.cls_head(clf.drop(emb_centered))
            ctr_losses.append(F.cross_entropy(ctr_logits.float(), p_labels, label_smoothing=label_smoothing))

    total = base
    if col_losses:
        total = total + col_weight * torch.stack(col_losses).mean()
    if ctr_losses:
        total = total + ctr_weight * torch.stack(ctr_losses).mean()
    return total


def resolve_letter_token_ids(tokenizer) -> list[int]:
    ids = []
    for ch in LETTERS:
        toks = tokenizer.encode(" " + ch, add_special_tokens=False)
        if len(toks) != 1:
            toks = tokenizer.encode(ch, add_special_tokens=False)
        assert len(toks) == 1, f"Letter {ch} did not encode to single token: {toks}"
        ids.append(toks[0])
    assert len(set(ids)) == NUM_CLASSES, "Duplicate letter token IDs!"
    return ids


def resolve_attn_impl(requested: str, attention_mode: str) -> str:
    if attention_mode == "bidirectional":
        return "sdpa"
    if requested == "flash_attention_2":
        return "flash_attention_2"
    if requested == "auto":
        try:
            import flash_attn  # noqa: F401
            return "flash_attention_2"
        except Exception:
            return "sdpa"
    return "sdpa"


def build_base_and_lora(
    model_name: str,
    quant: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    adapter_dir: Path | None,
    readout: str,
    attention_mode: str,
    letter_ids: list[int],
    amp_dtype: torch.dtype,
    gc_stride: int = 1,
    use_rslora: bool = False,
    attn_impl: str = "sdpa",
    layer_mix_k: int = 0,
    compile_model: bool = False,
) -> LLMClassifier:
    use_automodel = readout != "letter"
    eff_attn = resolve_attn_impl(attn_impl, attention_mode)
    load_kwargs: dict[str, Any] = {"device_map": {"": 0}, "attn_implementation": eff_attn}
    if quant == "4bit":
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=amp_dtype,
        )
    else:
        load_kwargs["dtype"] = amp_dtype

    cls = AutoModel if use_automodel else AutoModelForCausalLM
    base = cls.from_pretrained(model_name, **load_kwargs)
    # Multimodal VLM checkpoints (Gemma-3 4B/12B/27B, Qwen3.5 / elephant-1 / mammoth-1):
    # unwrap pure text backbone so we drop unused vision_tower VRAM and never attach LoRA to ViT layers.
    if use_automodel and hasattr(base, "language_model"):
        wrapper = base
        base = wrapper.language_model
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[build_base_and_lora] Unwrapped text backbone: {type(base).__name__}", flush=True)
    base.config.use_cache = False

    if quant == "4bit":
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=(gc_stride > 0))
    elif gc_stride > 0:
        apply_selective_gc(base if use_automodel else base.model, gc_stride)

    if adapter_dir is not None and (adapter_dir / "adapter_config.json").exists():
        lm = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=True)
    else:
        base_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        # Include Gated DeltaNet linear-attention projections when present (e.g. Qwen3.5 / elephant-1 / mammoth-1)
        linear_names = {name.split(".")[-1] for name, mod in base.named_modules() if isinstance(mod, nn.Linear)}
        extra_targets = [t for t in ("in_proj_qkv", "in_proj_z", "out_proj") if t in linear_names]
        target_modules = [t for t in base_targets if t in linear_names] + extra_targets
        if not target_modules:
            target_modules = base_targets
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            use_rslora=use_rslora,
            bias="none",
            target_modules=target_modules,
        )
        lm = get_peft_model(base, lcfg)

    clf = LLMClassifier(
        lm,
        letter_ids,
        readout=readout,
        attention_mode=attention_mode,
        is_automodel=use_automodel,
        layer_mix_k=layer_mix_k,
    ).cuda()
    if adapter_dir is not None:
        if (adapter_dir / "cls_head.pt").exists() and clf.cls_head is not None:
            clf.cls_head.load_state_dict(torch.load(adapter_dir / "cls_head.pt", map_location="cuda", weights_only=True))
        if (adapter_dir / "layer_mix.pt").exists() and clf.layer_logits is not None:
            with torch.no_grad():
                clf.layer_logits.copy_(torch.load(adapter_dir / "layer_mix.pt", map_location="cuda", weights_only=True))
    if compile_model:
        clf.lm = torch.compile(clf.lm)
    return clf


def save_adapter(clf: LLMClassifier, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    lm_to_save = getattr(clf.lm, "_orig_mod", clf.lm)
    lm_to_save.save_pretrained(str(out_dir))
    if clf.cls_head is not None:
        torch.save(clf.cls_head.state_dict(), out_dir / "cls_head.pt")
    if clf.layer_logits is not None:
        torch.save(clf.layer_logits.detach().cpu(), out_dir / "layer_mix.pt")


def build_optimizer(
    clf: LLMClassifier,
    lr: float,
    weight_decay: float = 0.01,
    beta2: float = 0.95,
    head_lr_mult: float = 5.0,
    loraplus_lr_ratio: float = 1.0,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    """Optimal LoRA AdamW with separate cls_head LR, optional LoRA+ B-matrix scaling, and 0 WD on biases/1D."""
    head_decay, head_nodecay = [], []
    lora_b_params = []
    lora_a_decay, lora_a_nodecay = [], []

    for name, p in clf.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = p.ndim <= 1 or name.endswith(".bias")
        if name.startswith("cls_head.") or name == "layer_logits":
            (head_nodecay if is_no_decay else head_decay).append(p)
        elif "lora_B" in name and loraplus_lr_ratio != 1.0:
            lora_b_params.append(p)
        else:
            (lora_a_nodecay if is_no_decay else lora_a_decay).append(p)

    groups = []
    if lora_a_decay:
        groups.append({"params": lora_a_decay, "lr": lr, "weight_decay": weight_decay})
    if lora_a_nodecay:
        groups.append({"params": lora_a_nodecay, "lr": lr, "weight_decay": 0.0})
    if lora_b_params:
        groups.append({"params": lora_b_params, "lr": lr * loraplus_lr_ratio, "weight_decay": weight_decay})
    if head_decay:
        groups.append({"params": head_decay, "lr": lr * head_lr_mult, "weight_decay": weight_decay})
    if head_nodecay:
        groups.append({"params": head_nodecay, "lr": lr * head_lr_mult, "weight_decay": 0.0})

    trainable = [p for g in groups for p in g["params"]]
    opt = torch.optim.AdamW(groups, betas=(0.9, beta2), eps=1e-8, fused=True)
    return opt, trainable


@torch.no_grad()
def predict_probs_ordered(
    clf: LLMClassifier,
    ids_list: list[np.ndarray] | list[list[int]],
    pad_id: int,
    max_tokens: int,
    amp_dtype: torch.dtype,
    max_bs: int = 256,
    pad_mult: int = 16,
    prefetch: int = 2,
) -> np.ndarray:
    """Order-guaranteed fast evaluation via index scattering."""
    clf.eval()
    n = len(ids_list)
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    batcher = TokenBudgetBatcher(
        ids_list,
        np.arange(n, dtype=np.int64),
        np.ones(n, dtype=np.float32),
        pad_id=pad_id,
        max_tokens=max_tokens,
        pad_mult=pad_mult,
        max_bs=max_bs,
        shuffle=False,
        prefetch=prefetch,
    )
    for batch in batcher:
        input_ids = batch["input_ids"].cuda(non_blocking=True)
        attention_mask = batch["attention_mask"].cuda(non_blocking=True)
        last_pos = batch["last_pos"].cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = clf(input_ids=input_ids, attention_mask=attention_mask, last_pos=last_pos)
        idx = batch["labels"].numpy()
        out[idx] = F.softmax(logits.float(), dim=-1).cpu().numpy()
    return _normalize_probs(out)


def train_loop(
    clf: LLMClassifier,
    train_batcher: TokenBudgetBatcher | PanelBudgetBatcher,
    val_ids: list[np.ndarray] | None,
    val_labels: np.ndarray | None,
    pad_id: int,
    eval_max_tokens: int,
    amp_dtype: torch.dtype,
    epochs: int,
    lr: float,
    target_eff_bs: int,
    loss_type: str,
    label_smoothing: float,
    tag: str,
    save_best_dir: Path | None = None,
    epoch_select: str = "last",
    ckpt_dir: Path | None = None,
    ckpt_every: int = 0,
    beta2: float = 0.95,
    head_lr_mult: float = 5.0,
    loraplus_lr_ratio: float = 1.0,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    use_panel_c1: bool = False,
    c1_col_weight: float = 0.25,
    c1_ctr_weight: float = 0.35,
    use_swa: bool = False,
    log_every: int = 250,
    max_bs: int = 256,
    pad_mult: int = 16,
    prefetch: int = 2,
    replay_fn=None,
) -> np.ndarray | None:
    """High-throughput training loop with zero per-step CUDA sync, checkpointing, optional C1 & epoch SWA."""
    opt, trainable = build_optimizer(
        clf,
        lr=lr,
        weight_decay=weight_decay,
        beta2=beta2,
        head_lr_mult=head_lr_mult,
        loraplus_lr_ratio=loraplus_lr_ratio,
    )
    n_rows_ep = len(train_batcher.ids_list)
    total_opt_steps = max(1, math.ceil(n_rows_ep / target_eff_bs) * epochs)
    sched = get_cosine_schedule_with_warmup(
        opt,
        num_warmup_steps=max(1, int(0.06 * total_opt_steps)),
        num_training_steps=total_opt_steps,
    )

    best_score = -1e9
    best_probs = None
    resume = None
    ckpt_file = ckpt_dir / "train_state.pt" if ckpt_dir is not None else None
    if ckpt_file is not None and ckpt_file.exists():
        resume = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        named = dict(clf.named_parameters())
        with torch.no_grad():
            for n, t in resume["weights"].items():
                if n in named:
                    named[n].copy_(t.to(named[n].device, named[n].dtype))
        opt.load_state_dict(resume["opt"])
        sched.load_state_dict(resume["sched"])
        print(f"[{tag}] resumed from {ckpt_file}: ep {resume['ep']} batch {resume['step']} rows {resume['rows_seen']}", flush=True)

    swa_state: dict[str, torch.Tensor] | None = None
    swa_n = 0
    if use_swa:
        swa_state = {n: p.detach().cpu().float().clone() for n, p in clf.named_parameters() if p.requires_grad}
        swa_n = 1

    def save_ckpt(ep: int, step: int, running_loss_val: float, rows_seen_val: int, opt_steps_ep_val: int) -> None:
        assert ckpt_dir is not None and ckpt_file is not None
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "weights": {n: p.detach().cpu() for n, p in clf.named_parameters() if p.requires_grad},
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "ep": ep,
            "step": step,
            "running_loss": running_loss_val,
            "rows_seen": rows_seen_val,
        }
        tmp = ckpt_file.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, ckpt_file)
        if step > 0 and ckpt_every > 0 and (opt_steps_ep_val // ckpt_every) % 5 == 0:
            shutil.copyfile(ckpt_file, ckpt_dir / f"train_state_ep{ep}_b{step}.pt")
            for old in sorted(ckpt_dir.glob("train_state_ep*_b*.pt"), key=os.path.getmtime)[:-4]:
                old.unlink()

    for ep in range(1, epochs + 1):
        if resume is not None and ep < resume["ep"]:
            continue
        t0 = time.time()
        active_batcher = replay_fn(ep) if replay_fn is not None else train_batcher
        active_batcher.set_epoch(ep)
        n_rows_ep = len(active_batcher.ids_list)

        clf.train()
        opt.zero_grad(set_to_none=True)
        running_loss_t = torch.zeros((), device="cuda", dtype=torch.float32)
        rows_seen = 0
        acc_rows = 0
        opt_steps_ep = 0
        skip_to = 0
        if resume is not None and ep == resume["ep"]:
            skip_to = int(resume["step"])
            running_loss_t.fill_(float(resume["running_loss"]))
            rows_seen = int(resume["rows_seen"])
            resume = None
        rows_at_start = rows_seen

        for step, batch in enumerate(active_batcher, 1):
            if step <= skip_to:
                continue
            bsz = batch["input_ids"].size(0)
            input_ids = batch["input_ids"].cuda(non_blocking=True)
            attention_mask = batch["attention_mask"].cuda(non_blocking=True)
            last_pos = batch["last_pos"].cuda(non_blocking=True)
            labels = batch["labels"].cuda(non_blocking=True)
            weights = batch["weights"].cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                if use_panel_c1 and "panel_ids" in batch:
                    logits, emb = clf(input_ids=input_ids, attention_mask=attention_mask, last_pos=last_pos, return_emb=True)
                    raw_loss = compute_panel_c1_loss(
                        logits, emb, labels, weights, batch["panel_ids"], clf,
                        loss_type=loss_type, label_smoothing=label_smoothing,
                        col_weight=c1_col_weight, ctr_weight=c1_ctr_weight,
                    )
                else:
                    logits = clf(input_ids=input_ids, attention_mask=attention_mask, last_pos=last_pos)
                    raw_loss = compute_loss(logits, labels, weights, loss_type=loss_type, label_smoothing=label_smoothing)
                loss = raw_loss * (bsz / target_eff_bs)

            loss.backward()
            running_loss_t.add_(raw_loss.detach().float() * bsz)
            rows_seen += bsz
            acc_rows += bsz

            if acc_rows >= target_eff_bs:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                acc_rows = 0
                opt_steps_ep += 1
                if ckpt_file is not None and ckpt_every > 0 and opt_steps_ep % ckpt_every == 0:
                    save_ckpt(ep, step, float(running_loss_t.item()), rows_seen, opt_steps_ep)

            if log_every > 0 and step % log_every == 0:
                dt = time.time() - t0
                loss_val = float(running_loss_t.item()) / max(rows_seen, 1)
                print(
                    f"  [{tag}] ep {ep} batch {step}/{len(active_batcher)} rows={rows_seen}/{n_rows_ep} "
                    f"loss={loss_val:.4f} speed={(rows_seen - rows_at_start)/max(dt, 1e-6):.1f} row/s "
                    f"elapsed={dt:.0f}s peak={torch.cuda.max_memory_allocated()/1e9:.2f}G",
                    flush=True,
                )

        if acc_rows > 0:
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()

        # Fast epoch-end CPU SWA over trainable parameters (zero extra GPU VRAM!)
        saved_cur = None
        if use_swa and swa_state is not None:
            swa_n += 1
            named_p = dict(clf.named_parameters())
            saved_cur = {}
            with torch.no_grad():
                for n, swa_t in swa_state.items():
                    p = named_p[n]
                    saved_cur[n] = p.detach().cpu().clone()
                    swa_t.add_((p.detach().cpu().float() - swa_t) / swa_n)
                    p.copy_(swa_t.to(p.device, p.dtype))

        dt = time.time() - t0
        ep_loss = float(running_loss_t.item()) / max(rows_seen, 1)
        msg = (
            f"[{tag}] ep {ep}/{epochs} loss={ep_loss:.4f} "
            f"time={dt:.1f}s ({(rows_seen - rows_at_start)/max(dt, 1e-6):.1f} row/s, "
            f"peak={torch.cuda.max_memory_allocated()/1e9:.2f}G)"
        )
        if val_ids is not None and val_labels is not None:
            probs = predict_probs_ordered(
                clf, val_ids, pad_id=pad_id, max_tokens=eval_max_tokens, amp_dtype=amp_dtype,
                max_bs=max_bs, pad_mult=pad_mult, prefetch=prefetch,
            )
            bacc = float(balanced_accuracy_score(val_labels, probs.argmax(1)))
            ll = float(log_loss(val_labels, np.clip(probs, 1e-12, 1.0), labels=list(range(NUM_CLASSES))))
            msg += f" val_bacc={bacc:.4f} val_ll={ll:.4f}"
            score = float(ep) if epoch_select == "last" else (bacc - 0.02 * ll)
            if score > best_score:
                best_score = score
                best_probs = probs
                if save_best_dir is not None:
                    save_adapter(clf, save_best_dir)
        elif save_best_dir is not None and ep == epochs:
            save_adapter(clf, save_best_dir)

        print(msg, flush=True)

        # Restore live weights for next epoch if SWA was swapped in for eval
        if saved_cur is not None and ep < epochs:
            named_p = dict(clf.named_parameters())
            with torch.no_grad():
                for n, orig_t in saved_cur.items():
                    named_p[n].copy_(orig_t.to(named_p[n].device, named_p[n].dtype))

        if ckpt_file is not None and ckpt_every > 0:
            save_ckpt(ep + 1, 0, 0.0, 0, 0)

    return best_probs


def _load_or_build_pool_tokens(
    pool_path: str,
    exp_dir: Path,
    tokenizer,
    max_len: int,
    use_stats_prefix: bool,
    readout: str,
    max_pool_rows: int,
    need_panels: bool,
    seed: int,
    shared_token_cache: str = "",
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray | None, np.ndarray | None]:
    t0 = time.time()
    tok_cache = Path(shared_token_cache) if shared_token_cache else (exp_dir / "pool_tokens.npz")
    need_cols = None
    if tok_cache.exists() and max_pool_rows == 0:
        avail = pd.read_parquet(pool_path, columns=["label"]).columns
        # Read only lightweight columns when token cache already exists
        import pyarrow.parquet as pq
        schema_cols = set(pq.read_schema(pool_path).names)
        need_cols = [c for c in ["label", "sample_weight", "prompt_canon"] if c in schema_cols]
    pool_df = pd.read_parquet(pool_path, columns=need_cols)

    if max_pool_rows > 0 and len(pool_df) > max_pool_rows:
        per_cls = max(1, max_pool_rows // NUM_CLASSES)
        pool_df = pd.concat(
            [g.sample(min(len(g), per_cls), random_state=seed) for _, g in pool_df.groupby("label")],
            ignore_index=True,
        ).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if tok_cache.exists() and max_pool_rows == 0:
        z = np.load(tok_cache)
        assert int(z["n"]) == len(pool_df), f"{tok_cache} row mismatch ({int(z['n'])} vs {len(pool_df)})"
        pool_ids = np.split(z["flat"], z["offsets"][1:-1])
    else:
        pool_texts = _format_texts(pool_df["text"].tolist(), use_stats_prefix, readout)
        pool_ids = pretokenize_texts(pool_texts, tokenizer, max_len)
        if max_pool_rows == 0:
            offsets = np.concatenate([[0], np.cumsum([len(x) for x in pool_ids])]).astype(np.int64)
            tok_cache.parent.mkdir(parents=True, exist_ok=True)
            tmp_npz = tok_cache.with_suffix(".tmp.npz")
            np.savez(tmp_npz, flat=np.concatenate(pool_ids).astype(np.int32), offsets=offsets, n=len(pool_ids))
            os.replace(tmp_npz, tok_cache)

    pool_labels = pool_df["label"].to_numpy(dtype=np.int64)
    pool_weights = pool_df["sample_weight"].to_numpy(dtype=np.float32) if "sample_weight" in pool_df.columns else None
    pool_panels = pool_df["prompt_canon"].astype(str).to_numpy() if (need_panels and "prompt_canon" in pool_df.columns) else None
    print(f"Pool tokens ready: rows={len(pool_labels)} panels={pool_panels is not None} in {time.time() - t0:.1f}s", flush=True)
    return pool_ids, pool_labels, pool_weights, pool_panels


def main() -> None:
    setup_hf_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--pool_path", default=str(PROCESSED_DIR / "pool_combined_noval.parquet"))
    ap.add_argument("--token_cache", default="", help="Optional shared pool_tokens.npz path to reuse across runs")
    ap.add_argument("--max_pool_rows", type=int, default=0, help="0 = use all rows in pool_path")
    ap.add_argument("--skip_stage1", action="store_true")
    ap.add_argument("--skip_stage2", action="store_true", help="Cloud mode: finish after Stage 1 (+ Host/PV eval)")
    ap.add_argument("--stage1_dir", default="")
    ap.add_argument("--quant", choices=["4bit", "bf16", "fp16"], default="bf16")
    ap.add_argument("--readout", choices=["letter", "cls_last", "cls_mean"], default="cls_last")
    ap.add_argument("--attention", choices=["causal", "bidirectional"], default="causal")
    ap.add_argument("--attn_impl", choices=["sdpa", "flash_attention_2", "auto"], default="sdpa")
    ap.add_argument("--loss_type", choices=["ce", "ce_brier"], default="ce_brier")
    ap.add_argument("--label_smoothing", type=float, default=0.03)
    ap.add_argument("--use_stats_prefix", action="store_true")
    ap.add_argument("--liger", action="store_true", help="Apply Liger fused Triton kernels")
    ap.add_argument("--compile", action="store_true", help="torch.compile backbone (ignored if --liger)")
    ap.add_argument("--gc_stride", type=int, default=0, help="0=no grad ckpt, 1=all layers, k=every k-th layer")
    ap.add_argument("--max_tokens", type=int, default=2048, help="Dynamic token budget per microbatch")
    ap.add_argument("--eval_max_tokens", type=int, default=4096)
    ap.add_argument("--max_bs", type=int, default=256)
    ap.add_argument("--pad_mult", type=int, default=16)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--target_eff_bs", type=int, default=32, help="Effective rows per optimizer step")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--use_rslora", action="store_true")
    ap.add_argument("--layer_mix_k", type=int, default=0, help="0=last layer, >1=learned scalar mix over last K layers")
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--loraplus_lr_ratio", type=float, default=1.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--panel_c1", action="store_true", help="Pillar 2a: within-prompt CLIP col-softmax + topic-sub CE")
    ap.add_argument("--c1_col_weight", type=float, default=0.25)
    ap.add_argument("--c1_ctr_weight", type=float, default=0.35)
    ap.add_argument("--stage1_epochs", type=int, default=1)
    ap.add_argument("--stage2_epochs", type=int, default=2)
    ap.add_argument("--stage1_lr", type=float, default=1e-4)
    ap.add_argument("--stage2_lr", type=float, default=3e-5)
    ap.add_argument("--stage2_replay_ratio", type=float, default=0.0, help="Clean pool replay ratio in Stage 2 (e.g. 0.5)")
    ap.add_argument("--stage2_swa", action="store_true", help="Fast epoch-end CPU SWA in Stage 2")
    ap.add_argument("--final_full_fit", action="store_true", help="Also train 1 single full-data model on all 2,699 host rows")
    ap.add_argument("--eval_panel_val", action="store_true", help="Also evaluate Stage 1 & Stage 2 on frozen Panel-Val")
    ap.add_argument("--max_len", type=int, default=352)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epoch_select", choices=["last", "best"], default="last")
    ap.add_argument("--ckpt_every", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=250)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    liger_applied = maybe_apply_liger(args.model_name) if (args.liger and args.quant != "4bit") else None
    use_compile = bool(args.compile and liger_applied is None)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(
        f"Exp={args.exp_name} gpu='{gpu_name}' model={args.model_name} quant={args.quant} "
        f"attn={args.attention}/{resolve_attn_impl(args.attn_impl, args.attention)} prefix={args.use_stats_prefix} "
        f"liger={liger_applied} compile={use_compile} gc={args.gc_stride} max_tok={args.max_tokens} "
        f"eff_bs={args.target_eff_bs} r={args.lora_r} rslora={args.use_rslora} beta2={args.beta2} "
        f"head_mult={args.head_lr_mult} loraplus={args.loraplus_lr_ratio} c1={args.panel_c1} layer_mix={args.layer_mix_k}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    pad_id = int(tokenizer.pad_token_id)
    letter_ids = resolve_letter_token_ids(tokenizer) if args.readout == "letter" else list(range(NUM_CLASSES))

    exp_dir = MODELS_DIR / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "run_meta.json").write_text(
        json.dumps(
            {
                **vars(args),
                "backbone_class": ("AutoModel" if args.readout != "letter" else "AutoModelForCausalLM"),
                "liger_applied": liger_applied,
                "gpu_name": gpu_name,
            },
            indent=2,
        )
    )
    stage1_dir = Path(args.stage1_dir) if args.stage1_dir else (exp_dir / "stage1")

    folds_df = load_folds()
    all_train_texts = _format_texts(folds_df["text"].tolist(), args.use_stats_prefix, args.readout)
    all_train_ids = pretokenize_texts(all_train_texts, tokenizer, args.max_len)
    all_train_labels = folds_df["label"].to_numpy(dtype=np.int64)

    pv_ids = None
    pv_labels = None
    pv_path = PROCESSED_DIR / "panel_val.parquet"
    if args.eval_panel_val and pv_path.exists():
        pv_df = pd.read_parquet(pv_path)
        pv_texts = _format_texts(pv_df["text"].tolist(), args.use_stats_prefix, args.readout)
        pv_ids = pretokenize_texts(pv_texts, tokenizer, args.max_len)
        pv_labels = pv_df["label"].to_numpy(dtype=np.int64)

    pool_ids = pool_labels = pool_weights = pool_panels = None
    need_pool_for_s1 = (not args.skip_stage1) and (not (stage1_dir / "adapter_config.json").exists())
    need_pool_for_replay = (not args.skip_stage2) and (args.stage2_replay_ratio > 0.0)
    if need_pool_for_s1 or need_pool_for_replay:
        pool_ids, pool_labels, pool_weights, pool_panels = _load_or_build_pool_tokens(
            args.pool_path,
            exp_dir,
            tokenizer,
            args.max_len,
            args.use_stats_prefix,
            args.readout,
            args.max_pool_rows,
            need_panels=args.panel_c1,
            seed=args.seed,
            shared_token_cache=args.token_cache,
        )

    # ---------------- Stage 1: Pool pre-finetuning ----------------
    if need_pool_for_s1:
        assert pool_ids is not None and pool_labels is not None
        f0_idx = np.where(folds_df["fold"].to_numpy() == 0)[0]
        f0_ids = [all_train_ids[i] for i in f0_idx]

        if args.panel_c1 and pool_panels is not None:
            pool_batcher: TokenBudgetBatcher | PanelBudgetBatcher = PanelBudgetBatcher(
                pool_ids, pool_labels, pool_weights, pool_panels,
                pad_id=pad_id, max_tokens=args.max_tokens, pad_mult=args.pad_mult,
                max_bs=args.max_bs, seed=args.seed, prefetch=args.prefetch,
            )
        else:
            if args.panel_c1 and pool_panels is None:
                print("[WARN] --panel_c1 requested but pool_path has no prompt_canon column; falling back to standard batcher.", flush=True)
            pool_batcher = TokenBudgetBatcher(
                pool_ids, pool_labels, pool_weights,
                pad_id=pad_id, max_tokens=args.max_tokens, pad_mult=args.pad_mult,
                max_bs=args.max_bs, shuffle=True, seed=args.seed, prefetch=args.prefetch,
            )

        torch.cuda.reset_peak_memory_stats()
        clf = build_base_and_lora(
            args.model_name, args.quant, args.lora_r, args.lora_alpha, args.lora_dropout,
            adapter_dir=None, readout=args.readout, attention_mode=args.attention,
            letter_ids=letter_ids, amp_dtype=amp_dtype, gc_stride=args.gc_stride,
            use_rslora=args.use_rslora, attn_impl=args.attn_impl,
            layer_mix_k=args.layer_mix_k, compile_model=use_compile,
        )
        train_loop(
            clf=clf,
            train_batcher=pool_batcher,
            val_ids=f0_ids,
            val_labels=all_train_labels[f0_idx],
            pad_id=pad_id,
            eval_max_tokens=args.eval_max_tokens,
            amp_dtype=amp_dtype,
            epochs=args.stage1_epochs,
            lr=args.stage1_lr,
            target_eff_bs=args.target_eff_bs,
            loss_type=args.loss_type,
            label_smoothing=args.label_smoothing,
            tag=f"{args.exp_name}:stage1",
            ckpt_dir=(exp_dir / "stage1_ckpt") if args.ckpt_every > 0 else None,
            ckpt_every=args.ckpt_every,
            beta2=args.beta2,
            head_lr_mult=args.head_lr_mult,
            loraplus_lr_ratio=args.loraplus_lr_ratio,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            use_panel_c1=(args.panel_c1 and pool_panels is not None),
            c1_col_weight=args.c1_col_weight,
            c1_ctr_weight=args.c1_ctr_weight,
            log_every=args.log_every,
            max_bs=args.max_bs,
            pad_mult=args.pad_mult,
            prefetch=args.prefetch,
        )
        save_adapter(clf, stage1_dir)
        print(f"Saved Stage 1 adapter -> {stage1_dir}", flush=True)

        # Evaluate Stage 1 zero-shot on full Host & Panel-Val when requested or in cloud Stage-1-only mode
        if args.skip_stage2 or args.eval_panel_val:
            s1_host = predict_probs_ordered(clf, all_train_ids, pad_id, args.eval_max_tokens, amp_dtype, args.max_bs, args.pad_mult, args.prefetch)
            np.save(exp_dir / "s1_host_probs.npy", s1_host.astype(np.float32))
            s1_res: dict[str, Any] = {
                "host_s1_bacc": round(float(balanced_accuracy_score(all_train_labels, s1_host.argmax(1))), 5),
                "host_s1_ll": round(float(log_loss(all_train_labels, s1_host, labels=list(range(NUM_CLASSES)))), 5),
            }
            if pv_ids is not None and pv_labels is not None:
                s1_pv = predict_probs_ordered(clf, pv_ids, pad_id, args.eval_max_tokens, amp_dtype, args.max_bs, args.pad_mult, args.prefetch)
                np.save(exp_dir / "s1_pv_probs.npy", s1_pv.astype(np.float32))
                s1_res["pv_s1_bacc"] = round(float(balanced_accuracy_score(pv_labels, s1_pv.argmax(1))), 5)
                s1_res["pv_s1_ll"] = round(float(log_loss(pv_labels, s1_pv, labels=list(range(NUM_CLASSES)))), 5)
            (exp_dir / "s1_metrics.json").write_text(json.dumps(s1_res, indent=2))
            print(f"[Stage-1 Zero-Shot Eval] {json.dumps(s1_res)}", flush=True)

        del clf
        if not need_pool_for_replay:
            del pool_ids, pool_labels, pool_weights, pool_panels
            pool_ids = pool_labels = pool_weights = pool_panels = None
        gc.collect()
        torch.cuda.empty_cache()

    if args.skip_stage2:
        print(f"Stage-1-only complete (--skip_stage2). Adapter at {stage1_dir}", flush=True)
        return

    # ---------------- Stage 2: 5-fold fine-tuning on train.csv (+ optional Replay & SWA) ----------------
    fold_ids = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    oof_probs = np.zeros((len(folds_df), NUM_CLASSES), dtype=np.float32)
    filled = np.zeros(len(folds_df), dtype=bool)
    pv_probs_sum = np.zeros((len(pv_ids), NUM_CLASSES), dtype=np.float64) if pv_ids is not None else None
    pv_folds_done = 0

    def _make_replay_builder(trn_idx: np.ndarray, fold_seed: int):
        if args.stage2_replay_ratio <= 0.0 or pool_ids is None or pool_labels is None:
            return None
        n_rep = max(1, int(round(len(trn_idx) * args.stage2_replay_ratio)))

        def _build_for_ep(ep: int) -> TokenBudgetBatcher:
            rng = np.random.default_rng(fold_seed + ep * 97)
            rep_idx = rng.choice(len(pool_ids), size=min(n_rep, len(pool_ids)), replace=False)
            ep_ids = [all_train_ids[i] for i in trn_idx] + [pool_ids[i] for i in rep_idx]
            ep_y = np.concatenate([all_train_labels[trn_idx], pool_labels[rep_idx]])
            rep_w = pool_weights[rep_idx] * 0.75 if pool_weights is not None else np.full(len(rep_idx), 0.75, dtype=np.float32)
            ep_w = np.concatenate([np.ones(len(trn_idx), dtype=np.float32), rep_w.astype(np.float32)])
            return TokenBudgetBatcher(
                ep_ids, ep_y, ep_w,
                pad_id=pad_id, max_tokens=args.max_tokens, pad_mult=args.pad_mult,
                max_bs=args.max_bs, shuffle=True, seed=fold_seed + ep * 13, prefetch=args.prefetch,
            )

        return _build_for_ep

    for f in fold_ids:
        trn_idx = np.where(folds_df["fold"].to_numpy() != f)[0]
        val_idx = np.where(folds_df["fold"].to_numpy() == f)[0]
        done_file = exp_dir / f"fold{f}" / "val_probs.npy"
        if done_file.exists():
            oof_probs[val_idx] = np.load(done_file)
            filled[val_idx] = True
            pv_f_file = exp_dir / f"fold{f}" / "pv_probs.npy"
            if pv_probs_sum is not None and pv_f_file.exists():
                pv_probs_sum += np.load(pv_f_file)
                pv_folds_done += 1
            print(f"fold {f}: done earlier ({done_file})", flush=True)
            continue

        trn_batcher = TokenBudgetBatcher(
            [all_train_ids[i] for i in trn_idx],
            all_train_labels[trn_idx],
            None,
            pad_id=pad_id,
            max_tokens=args.max_tokens,
            pad_mult=args.pad_mult,
            max_bs=args.max_bs,
            shuffle=True,
            seed=args.seed + f * 31,
            prefetch=args.prefetch,
        )
        val_ids_f = [all_train_ids[i] for i in val_idx]

        torch.cuda.reset_peak_memory_stats()
        s2_init_adapter = stage1_dir if ((not args.skip_stage1) or bool(args.stage1_dir)) and (stage1_dir / "adapter_config.json").exists() else None
        clf = build_base_and_lora(
            args.model_name, args.quant, args.lora_r, args.lora_alpha, args.lora_dropout,
            adapter_dir=s2_init_adapter,
            readout=args.readout, attention_mode=args.attention,
            letter_ids=letter_ids, amp_dtype=amp_dtype, gc_stride=args.gc_stride,
            use_rslora=args.use_rslora, attn_impl=args.attn_impl,
            layer_mix_k=args.layer_mix_k, compile_model=use_compile,
        )
        best_probs = train_loop(
            clf=clf,
            train_batcher=trn_batcher,
            val_ids=val_ids_f,
            val_labels=all_train_labels[val_idx],
            pad_id=pad_id,
            eval_max_tokens=args.eval_max_tokens,
            amp_dtype=amp_dtype,
            epochs=args.stage2_epochs,
            lr=args.stage2_lr,
            target_eff_bs=args.target_eff_bs,
            loss_type=args.loss_type,
            label_smoothing=args.label_smoothing,
            tag=f"{args.exp_name}:fold{f}",
            save_best_dir=(exp_dir / f"fold{f}"),
            epoch_select=args.epoch_select,
            beta2=args.beta2,
            head_lr_mult=1.0,  # cls_head is already trained after Stage 1!
            loraplus_lr_ratio=args.loraplus_lr_ratio,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            use_swa=args.stage2_swa,
            log_every=args.log_every,
            max_bs=args.max_bs,
            pad_mult=args.pad_mult,
            prefetch=args.prefetch,
            replay_fn=_make_replay_builder(trn_idx, args.seed + f * 101),
        )
        assert best_probs is not None
        oof_probs[val_idx] = best_probs.astype(np.float32)
        np.save(done_file, oof_probs[val_idx])
        filled[val_idx] = True

        if pv_ids is not None and pv_probs_sum is not None:
            # Reload best saved adapter for fold f to evaluate Panel-Val cleanly
            pv_p = predict_probs_ordered(clf, pv_ids, pad_id, args.eval_max_tokens, amp_dtype, args.max_bs, args.pad_mult, args.prefetch)
            np.save(exp_dir / f"fold{f}" / "pv_probs.npy", pv_p.astype(np.float32))
            pv_probs_sum += pv_p
            pv_folds_done += 1

        del clf
        gc.collect()
        torch.cuda.empty_cache()

    if filled.all():
        metrics = save_oof(args.exp_name, oof_probs, meta=vars(args), df=folds_df)
        out_print = {k: metrics[k] for k in ["name", "balanced_accuracy", "fold_std", "log_loss", "calibrated_log_loss", "family_balanced_accuracy", "short_acc_le60", "long_acc_gt150", "sibling_recall"]}
        if pv_probs_sum is not None and pv_labels is not None and pv_folds_done > 0:
            pv_avg = _normalize_probs(pv_probs_sum / pv_folds_done)
            np.save(exp_dir / "s2_pv_probs.npy", pv_avg.astype(np.float32))
            out_print["pv_s2_bacc"] = round(float(balanced_accuracy_score(pv_labels, pv_avg.argmax(1))), 5)
            out_print["pv_s2_ll"] = round(float(log_loss(pv_labels, pv_avg, labels=list(range(NUM_CLASSES)))), 5)
        print("\n=== SAVED FULL 5-FOLD OOF ===")
        print(json.dumps(out_print, indent=2))
    elif filled.any():
        sub_df = folds_df[filled].reset_index(drop=True)
        metrics = evaluate_oof(oof_probs[filled], df=sub_df)
        (exp_dir / "partial_metrics.json").write_text(json.dumps({"folds": fold_ids, "metrics": metrics}, indent=2))
        print(f"\n=== PARTIAL FOLDS {fold_ids} METRICS ===")
        print(json.dumps({k: metrics[k] for k in ["balanced_accuracy", "log_loss", "family_balanced_accuracy", "sibling_recall"]}, indent=2))

    # ---------------- Optional Single Full-Data Refit (for 5x faster Kaggle T4 inference!) ----------------
    if args.final_full_fit:
        full_dir = exp_dir / "final_full"
        if not (full_dir / "adapter_config.json").exists():
            print(f"\n=== Training Single Full-Data Model on ALL {len(all_train_ids)} Host Rows -> {full_dir} ===", flush=True)
            all_idx = np.arange(len(all_train_ids), dtype=np.int64)
            trn_batcher = TokenBudgetBatcher(
                all_train_ids, all_train_labels, None,
                pad_id=pad_id, max_tokens=args.max_tokens, pad_mult=args.pad_mult,
                max_bs=args.max_bs, shuffle=True, seed=args.seed + 999, prefetch=args.prefetch,
            )
            s2_init_adapter = stage1_dir if ((not args.skip_stage1) or bool(args.stage1_dir)) and (stage1_dir / "adapter_config.json").exists() else None
            clf = build_base_and_lora(
                args.model_name, args.quant, args.lora_r, args.lora_alpha, args.lora_dropout,
                adapter_dir=s2_init_adapter,
                readout=args.readout, attention_mode=args.attention,
                letter_ids=letter_ids, amp_dtype=amp_dtype, gc_stride=args.gc_stride,
                use_rslora=args.use_rslora, attn_impl=args.attn_impl,
                layer_mix_k=args.layer_mix_k, compile_model=use_compile,
            )
            train_loop(
                clf=clf,
                train_batcher=trn_batcher,
                val_ids=None,
                val_labels=None,
                pad_id=pad_id,
                eval_max_tokens=args.eval_max_tokens,
                amp_dtype=amp_dtype,
                epochs=args.stage2_epochs,
                lr=args.stage2_lr,
                target_eff_bs=args.target_eff_bs,
                loss_type=args.loss_type,
                label_smoothing=args.label_smoothing,
                tag=f"{args.exp_name}:final_full",
                save_best_dir=full_dir,
                epoch_select="last",
                beta2=args.beta2,
                head_lr_mult=1.0,
                loraplus_lr_ratio=args.loraplus_lr_ratio,
                weight_decay=args.weight_decay,
                grad_clip=args.grad_clip,
                use_swa=args.stage2_swa,
                log_every=args.log_every,
                max_bs=args.max_bs,
                pad_mult=args.pad_mult,
                prefetch=args.prefetch,
                replay_fn=_make_replay_builder(all_idx, args.seed + 999),
            )
            if pv_ids is not None and pv_labels is not None:
                pv_full = predict_probs_ordered(clf, pv_ids, pad_id, args.eval_max_tokens, amp_dtype, args.max_bs, args.pad_mult, args.prefetch)
                print(
                    f"[{args.exp_name}:final_full] Panel-Val: bacc={balanced_accuracy_score(pv_labels, pv_full.argmax(1)):.5f} "
                    f"ll={log_loss(pv_labels, pv_full, labels=list(range(NUM_CLASSES))):.4f}",
                    flush=True,
                )
            del clf
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
