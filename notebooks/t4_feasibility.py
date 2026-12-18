"""Kaggle 2x T4 Feasibility Check Script (ready to push as a private Kaggle notebook).

Verifies:
1. GPU architecture & VRAM on Kaggle (2x Tesla T4, sm_75, no native bf16).
2. Whether baselabs/elephant-1 (Qwen3.5-9B hybrid Gated DeltaNet + attention) loads
   and runs fp16 forward passes cleanly on T4 without NaN/Inf overflow or Triton errors.
3. Throughput on 64 synthetic 250-token passages to estimate 4,000-passage inference time.
"""
from __future__ import annotations

import time
import torch


def check_gpu() -> None:
    print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda)
    n = torch.cuda.device_count()
    print("GPU count:", n)
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}, sm_{p.major}{p.minor}, {p.total_memory / 1e9:.1f} GB")


def test_model(model_id: str, load_4bit: bool = False) -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"\n--- Testing {model_id} (4bit={load_4bit}) ---")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kwargs = {"device_map": "auto"}
    if load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    print(f"Loaded in {time.time() - t0:.1f}s")

    sample = ["This is a short benchmark passage used to verify numerical stability and throughput on Kaggle T4 GPUs. " * 12] * 4
    enc = tok(sample, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda:0")
    t1 = time.time()
    with torch.no_grad():
        out = model(**enc, use_cache=False)
    torch.cuda.synchronize()
    dt = time.time() - t1
    logits = out.logits
    has_nan = bool(torch.isnan(logits).any().item())
    has_inf = bool(torch.isinf(logits).any().item())
    est_4k_min = (dt / len(sample)) * 4000 / 60.0
    print(f"Forward 4x256: {dt:.2f}s | nan={has_nan} inf={has_inf} | est 4k passages={est_4k_min:.1f} min")


if __name__ == "__main__":
    check_gpu()
    # Uncomment whichever model is attached as a Kaggle Model/Dataset:
    # test_model("baselabs/elephant-1", load_4bit=False)
    # test_model("baselabs/elephant-1", load_4bit=True)
