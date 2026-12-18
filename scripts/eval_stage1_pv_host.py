"""Evaluate any saved Stage-1 LLM checkpoint on BOTH Host train.csv (zero-shot) and frozen Panel-Val."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ntl.config import MODELS_DIR, NUM_CLASSES, PROCESSED_DIR, setup_hf_env

setup_hf_env()

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoTokenizer

from ntl.eval import _normalize_probs
from ntl.fast_batch import TokenBudgetBatcher, pretokenize_texts
from ntl.features_stylo import format_stats_prefix
from ntl.train_llm import build_base_and_lora


@torch.no_grad()
def infer_ordered(clf, ids_list: list[list[int]], pad_id: int, max_tokens: int, amp_dtype: torch.dtype) -> np.ndarray:
    clf.eval()
    n = len(ids_list)
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    batcher = TokenBudgetBatcher(
        ids_list,
        np.arange(n, dtype=np.int64),
        np.ones(n, dtype=np.float32),
        pad_id=pad_id,
        max_tokens=max_tokens,
        shuffle=False,
        max_bs=64,
    )
    for batch in batcher:
        inp = batch["input_ids"].cuda(non_blocking=True)
        mask = batch["attention_mask"].cuda(non_blocking=True)
        last_pos = batch["last_pos"].cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits = clf(input_ids=inp, attention_mask=mask, last_pos=last_pos)
        idx = batch["labels"].numpy()
        out[idx] = F.softmax(logits.float(), dim=-1).cpu().numpy()
    return _normalize_probs(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--models_dir", default=str(MODELS_DIR))
    ap.add_argument("--processed_dir", default=str(PROCESSED_DIR))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--eval_max_tokens", type=int, default=4096)
    args = ap.parse_args()

    t0 = time.time()
    mdir = Path(args.models_dir) / args.exp_name
    meta = json.loads((mdir / "run_meta.json").read_text())
    stage1_dir = mdir / "stage1"
    pdir = Path(args.processed_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_parquet(pdir / "folds.parquet")
    pv_df = pd.read_parquet(pdir / "panel_val.parquet")

    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)

    def prep(df: pd.DataFrame) -> list[list[int]]:
        texts = df["text"].astype(str).tolist()
        if meta.get("use_stats_prefix", False):
            texts = [f"{format_stats_prefix(t)}\n{t}" for t in texts]
        return pretokenize_texts(texts, tok, int(meta.get("max_len", 352)))

    host_ids = prep(folds_df)
    pv_ids = prep(pv_df)

    amp_dtype = torch.bfloat16
    clf = build_base_and_lora(
        model_name=meta["model_name"],
        quant=meta.get("quant", "bf16"),
        lora_r=int(meta.get("lora_r", 16)),
        lora_alpha=int(meta.get("lora_alpha", 32)),
        lora_dropout=float(meta.get("lora_dropout", 0.05)),
        adapter_dir=stage1_dir,
        readout=meta.get("readout", "cls_last"),
        attention_mode=meta.get("attention", "causal"),
        letter_ids=[],
        amp_dtype=amp_dtype,
        gc_stride=0,
    )

    p_host = infer_ordered(clf, host_ids, pad_id, args.eval_max_tokens, amp_dtype)
    p_pv = infer_ordered(clf, pv_ids, pad_id, args.eval_max_tokens, amp_dtype)

    np.save(out_dir / f"{args.exp_name}_s1_host.npy", p_host)
    np.save(out_dir / f"{args.exp_name}_s1_pv.npy", p_pv)

    y_h = folds_df["label"].to_numpy(dtype=np.int64)
    y_pv = pv_df["label"].to_numpy(dtype=np.int64)
    res = {
        "exp_name": args.exp_name,
        "model_name": meta["model_name"],
        "host_s1_bacc": round(float(balanced_accuracy_score(y_h, p_host.argmax(1))), 5),
        "host_s1_ll": round(float(log_loss(y_h, p_host, labels=list(range(NUM_CLASSES)))), 5),
        "pv_s1_bacc": round(float(balanced_accuracy_score(y_pv, p_pv.argmax(1))), 5),
        "pv_s1_ll": round(float(log_loss(y_pv, p_pv, labels=list(range(NUM_CLASSES)))), 5),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / f"{args.exp_name}_s1_metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
