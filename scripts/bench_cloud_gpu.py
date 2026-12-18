"""60-second live GPU auto-tuner for Vast.ai / RunPod (or local 3060 Ti / 5080).

Benchmarks combinations of (max_tokens, gc_stride, liger, attn_impl, quant) on real pool
length distributions and prints exact row/s, peak VRAM, projected 438k wall time, and
the exact optimal `python -m ntl.train_llm` flags for the current GPU.
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from ntl.config import NUM_CLASSES, PROCESSED_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from ntl.fast_batch import TokenBudgetBatcher, maybe_apply_liger, pretokenize_texts
from ntl.train_llm import build_base_and_lora, build_optimizer, compute_loss


def bench_one(
    model_name: str,
    ids_sample: list[np.ndarray],
    pad_id: int,
    quant: str,
    gc_stride: int,
    max_tokens: int,
    use_liger: bool,
    attn_impl: str,
    lora_r: int,
    lora_dropout: float,
    target_eff_bs: int,
    readout: str = "cls_last",
    compile_model: bool = False,
    warmup_steps: int = 3,
    meas_steps: int = 12,
) -> dict | None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    try:
        clf = build_base_and_lora(
            model_name=model_name,
            quant=quant,
            lora_r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=lora_dropout,
            adapter_dir=None,
            readout=readout,
            attention_mode="causal",
            letter_ids=list(range(NUM_CLASSES)),
            amp_dtype=amp_dtype,
            gc_stride=gc_stride,
            attn_impl=attn_impl,
            compile_model=compile_model,
        )
        opt, trainable = build_optimizer(clf, lr=1e-4, beta2=0.95, head_lr_mult=5.0)
        y = np.arange(len(ids_sample), dtype=np.int64) % NUM_CLASSES
        w = np.ones(len(ids_sample), dtype=np.float32)
        batcher = TokenBudgetBatcher(
            ids_sample, y, w, pad_id=pad_id,
            max_tokens=max_tokens, pad_mult=16, max_bs=256,
            shuffle=True, seed=42, prefetch=2,
        )
        clf.train()
        opt.zero_grad(set_to_none=True)
        acc = 0
        steps_done = 0
        t_start = None
        meas_rows = 0
        meas_toks = 0

        for ep in range(1, 20):
            batcher.set_epoch(ep)
            for batch in batcher:
                bsz = batch["input_ids"].size(0)
                ntoks = int(batch["input_ids"].numel())
                inp = batch["input_ids"].cuda(non_blocking=True)
                mask = batch["attention_mask"].cuda(non_blocking=True)
                last_pos = batch["last_pos"].cuda(non_blocking=True)
                lbl = batch["labels"].cuda(non_blocking=True)
                wt = batch["weights"].cuda(non_blocking=True)

                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = clf(input_ids=inp, attention_mask=mask, last_pos=last_pos)
                    loss = compute_loss(logits, lbl, wt) * (bsz / target_eff_bs)
                loss.backward()
                acc += bsz
                if acc >= target_eff_bs:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    acc = 0

                steps_done += 1
                if steps_done == warmup_steps:
                    torch.cuda.synchronize()
                    t_start = time.time()
                    meas_rows = 0
                    meas_toks = 0
                elif steps_done > warmup_steps:
                    meas_rows += bsz
                    meas_toks += ntoks
                    if steps_done >= warmup_steps + meas_steps:
                        torch.cuda.synchronize()
                        dt = time.time() - t_start
                        peak_gb = torch.cuda.max_memory_allocated() / 1e9
                        row_s = meas_rows / dt
                        tok_s = meas_toks / dt
                        hrs_438k = 437884.0 / max(row_s, 1e-6) / 3600.0
                        del clf, opt, trainable
                        gc.collect()
                        torch.cuda.empty_cache()
                        return {
                            "quant": quant,
                            "gc_stride": gc_stride,
                            "max_tokens": max_tokens,
                            "liger": use_liger,
                            "attn_impl": attn_impl,
                            "lora_dropout": lora_dropout,
                            "row_s": round(row_s, 2),
                            "tok_s": int(tok_s),
                            "peak_gb": round(peak_gb, 2),
                            "hrs_438k": round(hrs_438k, 2),
                        }
    except torch.cuda.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return None
    except Exception as exc:
        print(f"  SKIP ({quant} gc={gc_stride} mt={max_tokens} attn={attn_impl}): {type(exc).__name__}: {str(exc)[:100]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        return None
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--quant", default="bf16", choices=["bf16", "4bit"])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=352)
    ap.add_argument("--target_eff_bs", type=int, default=64)
    ap.add_argument("--liger", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--readout", default="cls_last", choices=["cls_last", "cls_mean"])
    ap.add_argument("--max_tokens_list", default="")
    ap.add_argument("--gc_list", default="0,1")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"=== Cloud GPU Auto-Tuner: {gpu_name} ({vram_gb:.1f} GB) | model={args.model_name} quant={args.quant} ===", flush=True)

    liger_fn = maybe_apply_liger(args.model_name) if (args.liger and args.quant != "4bit") else None
    print(f"Liger applied: {liger_fn}", flush=True)

    # Load 1,500 realistic passages (from folds.parquet) so length distribution matches real training
    df = pd.read_parquet(PROCESSED_DIR / "folds.parquet").head(1500)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    ids = pretokenize_texts(df["text"].astype(str).tolist(), tok, args.max_len)

    if args.max_tokens_list:
        mt_list = [int(x) for x in args.max_tokens_list.split(",")]
    elif vram_gb >= 70:
        mt_list = [8192, 12288, 16384]
    elif vram_gb >= 14:
        mt_list = [2048, 3072, 4096]
    else:
        mt_list = [1024, 1536, 2048]

    gc_list = [int(x) for x in args.gc_list.split(",")]
    attn_list = ["sdpa"]
    try:
        import flash_attn  # noqa: F401
        attn_list.append("flash_attention_2")
    except Exception:
        pass

    results = []
    for attn_impl in attn_list:
        for gc_s in gc_list:
            for mt in mt_list:
                r = bench_one(
                    args.model_name, ids, pad_id, args.quant, gc_s, mt,
                    bool(liger_fn), attn_impl, args.lora_r, 0.0, args.target_eff_bs,
                    readout=args.readout, compile_model=args.compile,
                )
                if r is None:
                    print(f"  OOM  | attn={attn_impl:16s} gc={gc_s} max_tokens={mt:5d}", flush=True)
                    break  # larger max_tokens will also OOM for this gc_stride
                results.append(r)
                print(
                    f"  OK   | attn={r['attn_impl']:16s} gc={r['gc_stride']} max_tokens={r['max_tokens']:5d} "
                    f"| {r['row_s']:6.2f} row/s ({r['tok_s']:6d} tok/s) | peak={r['peak_gb']:5.2f}G "
                    f"| 438k est = {r['hrs_438k']:5.2f} h",
                    flush=True,
                )

    if not results:
        print("NO VALID CONFIG FOUND (try --quant 4bit or smaller --max_tokens_list)")
        return

    # Pick fastest config with at least 10% VRAM safety margin (for worst-case 352-token batches)
    safe = [r for r in results if r["peak_gb"] <= vram_gb * 0.88]
    best = max(safe or results, key=lambda x: x["row_s"])
    print("\n=== RECOMMENDED OPTIMAL CONFIG (12%+ VRAM safety margin) ===")
    print(best)
    liger_flag = "--liger " if best["liger"] else ""
    print(
        f"\nCommand:\n  python -m ntl.train_llm --exp_name <EXP> --model_name {args.model_name} "
        f"--quant {best['quant']} {liger_flag}--attn_impl {best['attn_impl']} --gc_stride {best['gc_stride']} "
        f"--max_tokens {best['max_tokens']} --eval_max_tokens {min(best['max_tokens']*2, 24576)} "
        f"--target_eff_bs {args.target_eff_bs} --lora_r {args.lora_r} --lora_alpha {args.lora_r*2} "
        f"--lora_dropout 0.0 --beta2 0.95 --head_lr_mult 5.0 --use_stats_prefix "
        f"--skip_stage2 --eval_panel_val --ckpt_every 200"
    )


if __name__ == "__main__":
    main()
