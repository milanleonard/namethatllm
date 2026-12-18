"""Systematic GPU training throughput benchmark on RTX 3060 Ti (unlocked BF16).

Tests and verifies:
1. Mathematical identity of attention_mask=None for right-padded causal models at last_real_pos.
2. Exact rows/s, real tok/s, peak VRAM, and projected full-307k Stage-1 hours across:
   - Baseline (old train_llm.py: bs=4, random, 2D mask, AutoModelForCausalLM, grad_ckpt)
   - Length-bucketed dynamic token-budget batching + AutoModel (no lm_head) + Flash SDPA (mask=None) + fused AdamW
   - + Liger-Kernel (fused Triton RMSNorm/RoPE/SwiGLU)
   - + Selective / Disabled Gradient Checkpointing
   - + torch.compile (bucketed pad_to_multiple_of=32)
   - Across Qwen3-1.7B, Llama-3.2-1B-Instruct, Gemma-3-1B-IT, ModernBERT-base
"""
from __future__ import annotations

import gc
import time
from typing import Any

from ntl.config import setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def check_liger() -> dict[str, Any]:
    import liger_kernel.transformers.monkey_patch as mp

    avail = [x for x in dir(mp) if "apply_liger" in x]
    print("Liger patchers:", avail, flush=True)
    return {x: getattr(mp, x) for x in avail}


def verify_causal_mask_none_identity() -> None:
    print("\n=== 1. Verifying right-padded causal attention_mask=None mathematical identity ===", flush=True)
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModel.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
    m.eval()
    texts = [
        "Short sentence here.",
        "This is a much longer passage with multiple clauses, punctuation — including an em dash — and many more tokens to force heavy right padding on the shorter sequences in the same batch.",
        "Medium length passage about language model attribution and stylometry.",
    ]
    enc = tok(texts, padding=True, return_tensors="pt").to("cuda")
    last_pos = enc["attention_mask"].sum(dim=1) - 1
    bsz_idx = torch.arange(len(texts), device="cuda")

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        h_masked = m(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False).last_hidden_state
        h_nomask = m(input_ids=enc["input_ids"], attention_mask=None, use_cache=False).last_hidden_state

    cos = F.cosine_similarity(h_masked[bsz_idx, last_pos].float(), h_nomask[bsz_idx, last_pos].float()).min().item()
    print(f"  Min cosine sim at last_real_pos (2D mask vs None/Flash, BF16): {cos:.6f}", flush=True)
    assert cos > 0.9995, f"Cosine sim too low: {cos}"
    del m
    gc.collect()
    torch.cuda.empty_cache()


def pretokenize(texts: list[str], tokenizer, max_len: int = 352) -> list[list[int]]:
    enc = tokenizer(texts, truncation=True, max_length=max_len, add_special_tokens=True, padding=False)
    return enc["input_ids"]


def make_dynamic_batches(
    ids_list: list[list[int]],
    labels: np.ndarray,
    max_tokens: int,
    pad_id: int,
    pad_mult: int = 8,
    max_bs: int = 64,
    seed: int = 42,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Length-bucketed megabatch sampler: near-zero padding waste while preserving stochasticity."""
    rng = np.random.default_rng(seed)
    n = len(ids_list)
    lens = np.array([len(x) for x in ids_list])
    # Shuffle into megabatches of 1024, sort by length inside each megabatch
    perm = rng.permutation(n)
    batches_idx: list[list[int]] = []
    mega = 1024
    for start in range(0, n, mega):
        chunk = perm[start : start + mega]
        chunk = chunk[np.argsort(lens[chunk])]
        cur: list[int] = []
        cur_max = 0
        for idx in chunk:
            l = int(lens[idx])
            new_max = max(cur_max, l)
            padded_max = ((new_max + pad_mult - 1) // pad_mult) * pad_mult
            if cur and (padded_max * (len(cur) + 1) > max_tokens or len(cur) >= max_bs):
                batches_idx.append(cur)
                cur = [int(idx)]
                cur_max = l
            else:
                cur.append(int(idx))
                cur_max = new_max
        if cur:
            batches_idx.append(cur)

    rng.shuffle(batches_idx)
    out = []
    for b_idx in batches_idx:
        max_l = max(len(ids_list[i]) for i in b_idx)
        max_l = ((max_l + pad_mult - 1) // pad_mult) * pad_mult
        bsz = len(b_idx)
        x = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_l), dtype=torch.long)
        last_pos = torch.empty(bsz, dtype=torch.long)
        y = torch.empty(bsz, dtype=torch.long)
        for row, i in enumerate(b_idx):
            seq = ids_list[i]
            L = len(seq)
            x[row, :L] = torch.tensor(seq, dtype=torch.long)
            mask[row, :L] = 1
            last_pos[row] = L - 1
            y[row] = int(labels[i])
        out.append((x, mask, last_pos, y))
    return out


def make_random_batches(ids_list: list[list[int]], labels: np.ndarray, bs: int, pad_id: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids_list))
    out = []
    for start in range(0, len(perm), bs):
        b_idx = perm[start : start + bs]
        max_l = max(len(ids_list[i]) for i in b_idx)
        bsz = len(b_idx)
        x = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_l), dtype=torch.long)
        last_pos = torch.empty(bsz, dtype=torch.long)
        y = torch.empty(bsz, dtype=torch.long)
        for row, i in enumerate(b_idx):
            seq = ids_list[i]
            L = len(seq)
            x[row, :L] = torch.tensor(seq, dtype=torch.long)
            mask[row, :L] = 1
            last_pos[row] = L - 1
            y[row] = int(labels[i])
        out.append((x, mask, last_pos, y))
    return out


def apply_selective_gc(backbone: nn.Module, stride: int) -> None:
    """Enable gradient checkpointing only on every `stride`-th decoder layer (0 = off, 1 = all)."""
    if stride <= 0:
        return
    if stride == 1:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        return
    # Selective checkpointing: wrap every stride-th layer in torch.utils.checkpoint
    from torch.utils.checkpoint import checkpoint

    layers = getattr(backbone, "layers", None)
    if layers is None and hasattr(backbone, "model"):
        layers = getattr(backbone.model, "layers", None)
    assert layers is not None, "Could not locate layers for selective checkpointing"
    for i, layer in enumerate(layers):
        if i % stride == 0:
            orig_fwd = layer.forward

            def make_wrapped(fn):
                def wrapped(*args, **kwargs):
                    if torch.is_grad_enabled():
                        return checkpoint(lambda *a: fn(*a, **kwargs), *args, use_reentrant=False)
                    return fn(*args, **kwargs)
                return wrapped

            layer.forward = make_wrapped(orig_fwd)


def bench_llm(
    tag: str,
    model_name: str,
    ids_list: list[list[int]],
    labels: np.ndarray,
    pad_id: int,
    *,
    use_automodel: bool = True,
    use_flash_nomask: bool = True,
    use_liger: bool = False,
    liger_fn: Any = None,
    gc_stride: int = 1,
    max_tokens: int = 3072,
    fixed_bs: int = 0,
    pad_mult: int = 8,
    use_compile: bool = False,
    fused_adam: bool = True,
    target_eff_bs: int = 32,
) -> dict[str, Any]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        if use_liger and liger_fn is not None:
            liger_fn()

        if use_automodel:
            base = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        else:
            base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": 0})
        base.config.use_cache = False

        if gc_stride > 0:
            apply_selective_gc(base if use_automodel else base.model, gc_stride)

        lcfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_m = get_peft_model(base, lcfg)
        hs = getattr(base.config, "hidden_size", None) or base.config.text_config.hidden_size
        head = nn.Linear(hs, 18, dtype=torch.bfloat16).cuda()

        if use_compile:
            peft_m = torch.compile(peft_m, dynamic=True)

        trainable = [p for p in peft_m.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01, fused=fused_adam)

        if fixed_bs > 0:
            batches = make_random_batches(ids_list, labels, bs=fixed_bs, pad_id=pad_id)
        else:
            batches = make_dynamic_batches(ids_list, labels, max_tokens=max_tokens, pad_id=pad_id, pad_mult=pad_mult)

        # Warmup 3 batches (excluded from timing, triggers compile/autotune)
        warmup_n = min(4, len(batches))
        peft_m.train()
        head.train()
        for x, mask, lp, y in batches[:warmup_n]:
            x = x.cuda(non_blocking=True)
            lp = lp.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            attn_arg = None if use_flash_nomask else mask.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                backbone = peft_m if use_automodel else peft_m.base_model.model.model
                h = backbone(input_ids=x, attention_mask=attn_arg, use_cache=False).last_hidden_state
                pooled = h[torch.arange(x.size(0), device="cuda"), lp]
                logits = head(pooled).float()
                loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        n_rows = 0
        n_real_tok = 0
        n_pad_tok = 0
        acc_rows = 0

        for x, mask, lp, y in batches[warmup_n:]:
            bsz = x.size(0)
            n_rows += bsz
            n_real_tok += int(mask.sum().item())
            n_pad_tok += int(x.numel())
            x = x.cuda(non_blocking=True)
            lp = lp.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            attn_arg = None if use_flash_nomask else mask.cuda(non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                backbone = peft_m if use_automodel else peft_m.base_model.model.model
                h = backbone(input_ids=x, attention_mask=attn_arg, use_cache=False).last_hidden_state
                pooled = h[torch.arange(bsz, device="cuda"), lp]
                logits = head(pooled).float()
                loss = F.cross_entropy(logits, y) * (bsz / target_eff_bs)
            loss.backward()
            acc_rows += bsz
            if acc_rows >= target_eff_bs:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc_rows = 0

        if acc_rows > 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        rps = n_rows / dt
        tps = n_real_tok / dt
        hrs_307k = 307_283 / rps / 3600.0
        waste = 1.0 - (n_real_tok / max(n_pad_tok, 1))
        print(f"  {tag:44s} | {rps:6.2f} row/s | {tps:7.0f} tok/s | pad={waste:4.1%} | VRAM={peak_gb:4.2f}G | 307k={hrs_307k:5.2f}h", flush=True)
        res = {"tag": tag, "rps": rps, "tps": tps, "peak_gb": peak_gb, "hrs_307k": hrs_307k}
    except torch.OutOfMemoryError:
        print(f"  {tag:44s} | OOM (>8 GB VRAM)", flush=True)
        res = {"tag": tag, "oom": True}
    except Exception as e:
        print(f"  {tag:44s} | ERR: {type(e).__name__}: {e}", flush=True)
        res = {"tag": tag, "err": str(e)}
    finally:
        for v in ["peft_m", "base", "head", "opt"]:
            if v in locals():
                del locals()[v]
        gc.collect()
        torch.cuda.empty_cache()
    return res


def bench_modernbert(texts: list[str], labels: np.ndarray) -> None:
    print("\n=== 4. ModernBERT-base Throughput Benchmark ===", flush=True)
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    ids = pretokenize(texts, tok, max_len=384)
    pad_id = tok.pad_token_id

    for tag, fixed_bs, max_tok, use_compile, ref_compile in [
        ("ModernBERT baseline (rand bs=16)", 16, 0, False, False),
        ("ModernBERT bucket max_tok=4096 fused", 0, 4096, False, False),
        ("ModernBERT bucket max_tok=6144 fused", 0, 6144, False, False),
        ("ModernBERT bucket max_tok=6144 compile", 0, 6144, True, False),
    ]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            cfg = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
            cfg.reference_compile = ref_compile
            m = AutoModel.from_pretrained("answerdotai/ModernBERT-base", config=cfg, dtype=torch.float32).cuda()
            head = nn.Linear(cfg.hidden_size, 18).cuda()
            if use_compile:
                m = torch.compile(m, dynamic=True)
            params = list(m.parameters()) + list(head.parameters())
            opt = torch.optim.AdamW(params, lr=4e-5, weight_decay=0.01, fused=True)
            batches = make_random_batches(ids, labels, fixed_bs, pad_id) if fixed_bs > 0 else make_dynamic_batches(ids, labels, max_tok, pad_id, pad_mult=16, max_bs=64)
            warmup_n = min(4, len(batches))
            m.train()
            for x, mask, _, y in batches[:warmup_n]:
                x, mask, y = x.cuda(), mask.cuda(), y.cuda()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = m(input_ids=x, attention_mask=mask).last_hidden_state
                    mf = mask.unsqueeze(-1).type_as(h)
                    pooled = (h * mf).sum(1) / mf.sum(1).clamp(min=1e-6)
                    loss = F.cross_entropy(head(pooled.float()), y)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            n_rows = 0; n_real = 0; n_pad = 0
            for x, mask, _, y in batches[warmup_n:]:
                n_rows += x.size(0); n_real += int(mask.sum().item()); n_pad += int(x.numel())
                x, mask, y = x.cuda(non_blocking=True), mask.cuda(non_blocking=True), y.cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = m(input_ids=x, attention_mask=mask).last_hidden_state
                    mf = mask.unsqueeze(-1).type_as(h)
                    pooled = (h * mf).sum(1) / mf.sum(1).clamp(min=1e-6)
                    loss = F.cross_entropy(head(pooled.float()), y)
                loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            dt = time.time() - t0
            rps = n_rows / dt
            print(f"  {tag:44s} | {rps:6.2f} row/s | {n_real/dt:7.0f} tok/s | pad={1-n_real/n_pad:4.1%} | VRAM={torch.cuda.max_memory_allocated()/1e9:4.2f}G | 307k={307283/rps/3600:5.2f}h", flush=True)
        except Exception as e:
            print(f"  {tag:44s} | ERR: {type(e).__name__}: {e}", flush=True)
        finally:
            for v in ["m", "head", "opt"]:
                if v in locals(): del locals()[v]
            gc.collect(); torch.cuda.empty_cache()


def main() -> None:
    ligers = check_liger()
    verify_causal_mask_none_identity()

    df = pd.read_parquet("/data/namethatllm/processed/pool_dev10_clean_plus_t1.parquet").head(1200)
    texts = df["text"].tolist()
    labels = df["label"].to_numpy(dtype=np.int64)

    # 2. Qwen3-1.7B ladder
    print("\n=== 2. Qwen3-1.7B BF16 LoRA Optimization Ladder (n=1200) ===", flush=True)
    tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    ids_q = pretokenize(texts, tok_q, max_len=352)
    pad_q = tok_q.pad_token_id if tok_q.pad_token_id is not None else tok_q.eos_token_id
    liger_q = ligers.get("apply_liger_kernel_to_qwen3")

    bench_llm("0. Baseline (rand bs=4, 2Dmask, CausalLM)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=False, use_flash_nomask=False, gc_stride=1, fixed_bs=4, fused_adam=False)
    bench_llm("1. AutoModel + bucket(3072) + Flash + fused", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, gc_stride=1, max_tokens=3072)
    bench_llm("2. AutoModel + bucket(6144) + Flash + fused", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, gc_stride=1, max_tokens=6144)
    bench_llm("3. + Liger-Kernel (bucket 6144, gc=1)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, use_liger=True, liger_fn=liger_q, gc_stride=1, max_tokens=6144)
    bench_llm("4. + Liger + selective gc=2 (bucket 3072)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, use_liger=True, liger_fn=liger_q, gc_stride=2, max_tokens=3072)
    bench_llm("5. + Liger + NO gc (bucket 1536)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, use_liger=True, liger_fn=liger_q, gc_stride=0, max_tokens=1536)
    bench_llm("6. + Liger + gc=1 + compile (bucket 4096)", "Qwen/Qwen3-1.7B", ids_q, labels, pad_q, use_automodel=True, use_flash_nomask=True, use_liger=True, liger_fn=liger_q, gc_stride=1, max_tokens=4096, pad_mult=32, use_compile=True)

    # 3. Llama-3.2-1B & Gemma-3-1B with best tricks
    print("\n=== 3. Llama-3.2-1B & Gemma-3-1B Optimized ===", flush=True)
    tok_l = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B-Instruct")
    ids_l = pretokenize(texts, tok_l, max_len=320)
    pad_l = tok_l.pad_token_id if tok_l.pad_token_id is not None else tok_l.eos_token_id
    liger_l = ligers.get("apply_liger_kernel_to_llama")
    bench_llm("Llama3.2-1B Liger + gc=1 (bucket 6144)", "unsloth/Llama-3.2-1B-Instruct", ids_l, labels, pad_l, use_liger=True, liger_fn=liger_l, gc_stride=1, max_tokens=6144)
    bench_llm("Llama3.2-1B Liger + NO gc (bucket 2048)", "unsloth/Llama-3.2-1B-Instruct", ids_l, labels, pad_l, use_liger=True, liger_fn=liger_l, gc_stride=0, max_tokens=2048)

    tok_g = AutoTokenizer.from_pretrained("unsloth/gemma-3-1b-it")
    ids_g = pretokenize(texts, tok_g, max_len=352)
    pad_g = tok_g.pad_token_id if tok_g.pad_token_id is not None else tok_g.eos_token_id
    liger_g = ligers.get("apply_liger_kernel_to_gemma3_text") or ligers.get("apply_liger_kernel_to_gemma3")
    bench_llm("Gemma3-1B Liger + gc=1 (bucket 6144)", "unsloth/gemma-3-1b-it", ids_g, labels, pad_g, use_liger=(liger_g is not None), liger_fn=liger_g, gc_stride=1, max_tokens=6144)
    bench_llm("Gemma3-1B Liger + NO gc (bucket 2048)", "unsloth/gemma-3-1b-it", ids_g, labels, pad_g, use_liger=(liger_g is not None), liger_fn=liger_g, gc_stride=0, max_tokens=2048)

    bench_modernbert(texts, labels)


if __name__ == "__main__":
    main()
