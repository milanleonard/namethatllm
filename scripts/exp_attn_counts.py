"""Attention-mask x count-feature ablation on Qwen3-1.7B (3060 Ti).

Every variant trains on the same 54k pool rows (no host rows, no Panel-Val prompts), same seed/batches/LR,
one epoch, last step kept (no best-epoch picking). Scored on all 2,699 host rows + 5,400 Panel-Val rows,
both fully unseen, with a paired prompt bootstrap.

  pt-q -t 8 -m 20 -n ntl-attn-counts -- /data/namethatllm/venv/bin/python -u scripts/exp_attn_counts.py
"""
from __future__ import annotations
import argparse, gc, json, math, time
from ntl.config import NUM_CLASSES, PROCESSED_DIR, setup_hf_env
setup_hf_env()
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from ntl.eval_pa import load_panel_val, paired_prompt_bootstrap
from ntl.fast_batch import TokenBudgetBatcher, maybe_apply_liger, pretokenize_texts
from ntl.features_stylo import extract_stylo_df
from ntl.folds import load_folds
from ntl.train_llm import _format_texts, build_base_and_lora, compute_loss

OUT = PROCESSED_DIR / "exp_attn_counts"
MODEL = "Qwen/Qwen3-1.7B"
# name: (attention, readout, 133 counts into head, stats prefix in text)
VARIANTS = {
    "causal_last": ("causal", "cls_last", False, False),
    "bidir_mean": ("bidirectional", "cls_mean", False, False),
    "causal_last_counts": ("causal", "cls_last", True, False),
    "bidir_mean_counts": ("bidirectional", "cls_mean", True, False),
    "causal_mean": ("causal", "cls_mean", False, False),
    "causal_last_prefix": ("causal", "cls_last", False, True),
}


def feats(name, texts):
    p = OUT / f"feats_{name}.npy"
    if not p.exists():
        np.save(p, np.nan_to_num(extract_stylo_df(texts).to_numpy(np.float32)))
    x = np.load(p)
    assert len(x) == len(texts)
    return x


def batcher(ids, weights, pad, max_tokens, shuffle):
    # "labels" carries the row index, so labels and count features can be looked up per batch
    return TokenBudgetBatcher(ids, np.arange(len(ids)), weights, pad_id=pad, max_tokens=max_tokens, shuffle=shuffle, seed=42)


def forward(clf, side, b, fx):
    mask = b["attention_mask"].cuda()
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = clf(input_ids=b["input_ids"].cuda(), attention_mask=mask, last_pos=b["last_pos"].cuda())
    out = out.float()
    return out if side is None else out + side(fx[b["labels"]].cuda())


@torch.no_grad()
def predict(clf, side, ids, fx, pad):
    clf.eval(); side is not None and side.eval()
    order = np.argsort([len(i) for i in ids], kind="stable")
    probs = np.zeros((len(ids), NUM_CLASSES), np.float32)
    for b in batcher([ids[i] for i in order], None, pad, 3072, False):
        rows = order[b["labels"].numpy()]
        b["labels"] = torch.as_tensor(rows)
        probs[rows] = F.softmax(forward(clf, side, b, fx), -1).cpu().numpy()
    return probs


@torch.no_grad()
def check_mask(clf, attention):
    """Changing the last token must move the first token's state only when attention is bidirectional."""
    clf.eval()
    x = torch.arange(1000, 1024, device="cuda")[None]; y = x.clone(); y[0, -1] = 5000
    m = torch.ones_like(x); saved = clf.readout; clf.readout = "cls_last"
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        d = (clf(x, m, torch.tensor([3]).cuda()) - clf(y, m, torch.tensor([3]).cuda())).abs().max().item()
    clf.readout = saved
    print(f"  mask check [{attention}]: future-token effect = {d:.5f}", flush=True)
    assert (d > 1e-3) == (attention == "bidirectional")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print("liger:", maybe_apply_liger(MODEL))
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "right"; pad = int(tok.pad_token_id)
    pool = pd.read_parquet(PROCESSED_DIR / "pool_ablation_54k.parquet"); host = load_folds(); pv = load_panel_val()
    texts = {"pool": pool.text.tolist(), "host": host.text.tolist(), "pv": pv.text.tolist()}
    fx = {k: feats(k, t) for k, t in texts.items()}
    mu, sd = fx["pool"].mean(0), fx["pool"].std(0) + 1e-6
    fx = {k: torch.from_numpy(np.clip((v - mu) / sd, -4, 4)) for k, v in fx.items()}
    y = torch.as_tensor(pool.label.to_numpy(np.int64)); w = pool.sample_weight.to_numpy(np.float32)
    ev = {"host": host, "pv": pv}
    n = a.smoke or len(pool); summary = {}
    for name, (attn, readout, counts, prefix) in VARIANTS.items():
        if a.only and name not in a.only.split(","):
            continue
        done = OUT / f"{name}_pv.npy"
        if a.smoke or not done.exists():
            ids = {k: pretokenize_texts(_format_texts(t, prefix, readout), tok, 448) for k, t in texts.items()}
            torch.manual_seed(42); torch.cuda.reset_peak_memory_stats()
            clf = build_base_and_lora(MODEL, "bf16", 16, 32, 0.05, None, readout, attn, list(range(NUM_CLASSES)), torch.bfloat16, 0)
            check_mask(clf, attn)
            side = nn.Sequential(nn.Linear(fx["pool"].shape[1], 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, NUM_CLASSES)).cuda() if counts else None
            params = [p for p in clf.parameters() if p.requires_grad]
            groups = [{"params": params, "lr": 2e-4}] + ([{"params": list(side.parameters()), "lr": 1e-3}] if counts else [])
            opt = torch.optim.AdamW(groups, weight_decay=0.01, fused=True)
            allp = [p for g in groups for p in g["params"]]
            steps = math.ceil(n / 32); sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps) + 1, steps)
            clf.train(); side is not None and side.train()
            t0 = time.time(); seen = acc = 0; run = 0.0
            for i, b in enumerate(batcher(ids["pool"][:n], w[:n], pad, 1024, True), 1):
                bs = len(b["labels"])
                loss = compute_loss(forward(clf, side, b, fx["pool"]), y[b["labels"]].cuda(), b["weights"].cuda())
                (loss * bs / 32).backward(); run += loss.item() * bs; seen += bs; acc += bs
                if acc >= 32:
                    nn.utils.clip_grad_norm_(allp, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); acc = 0
                if i % 1000 == 0:
                    print(f"  {name} {seen}/{n} loss={run/seen:.3f} {seen/(time.time()-t0):.1f} row/s", flush=True)
            print(f"{name}: trained {seen} rows in {time.time()-t0:.0f}s, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
            res = {k: predict(clf, side, ids[k], fx[k], pad) for k in ev}
            if a.smoke:
                print({k: round(balanced_accuracy_score(ev[k].label, r.argmax(1)), 4) for k, r in res.items()}, flush=True)
            else:
                for k in ("host", "pv"):
                    np.save(OUT / f"{name}_{k}.npy", res[k])
            del clf, side, opt, params, allp, groups; gc.collect(); torch.cuda.empty_cache()
        if a.smoke:
            continue
        summary[name] = {}
        for k, df in ev.items():
            P = np.load(OUT / f"{name}_{k}.npy"); B = np.load(OUT / f"causal_last_{k}.npy")
            r = paired_prompt_bootstrap(df.label.to_numpy(), df.prompt_id.to_numpy(), B.argmax(1), P.argmax(1), B, P)
            summary[name][k] = {q: r[q] for q in ("bacc_b", "delta", "ci95_lo", "ci95_hi", "p_two_sided", "ll_b", "ll_delta", "ll_ci95")}
            print("RESULT", name, k, json.dumps(summary[name][k]), flush=True)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
