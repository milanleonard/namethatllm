"""Compare Scale Ladder & ablation runs on BOTH Host (2,699) and Panel-Val (5,400)
with nested temperature calibration, paired prompt-level bootstrap, and warzone recall.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss

from ntl.config import MODELS, MODELS_DIR, PROCESSED_DIR
from ntl.eval import _normalize_probs
from ntl.eval_pa import calibrate_probs_nested, paired_prompt_bootstrap

WARZONES = {
    "glm": ["glm-5.3", "glm-5.3-flash"],
    "gem_fl": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
}
M2I = {m: i for i, m in enumerate(MODELS)}


def summarize(name: str, probs: np.ndarray, y: np.ndarray, folds: np.ndarray) -> dict:
    p = _normalize_probs(probs)
    p_cal, _ = calibrate_probs_nested(p, y, folds)
    pred = p_cal.argmax(axis=1)
    out = {
        "name": name,
        "bacc": float(balanced_accuracy_score(y, pred)),
        "raw_ll": float(log_loss(y, p, labels=list(range(len(MODELS))))),
        "cal_ll": float(log_loss(y, p_cal, labels=list(range(len(MODELS))))),
    }
    for wz, ms in WARZONES.items():
        idxs = [M2I[m] for m in ms]
        mask = np.isin(y, idxs)
        # mean per-class recall over the warzone's classes
        recalls = [float((pred[y == i] == i).mean()) for i in idxs if (y == i).any()]
        out[wz] = float(np.mean(recalls)) if recalls else 0.0
    out["p_cal"] = p_cal
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="+", help="Experiment directory names under MODELS_DIR")
    ap.add_argument("--baseline", default="", help="Baseline exp name for paired bootstrap (default: first exp)")
    args = ap.parse_args()

    folds_df = pd.read_parquet(PROCESSED_DIR / "folds.parquet")
    pv_df = pd.read_parquet(PROCESSED_DIR / "panel_val.parquet")

    for split_name, df, fname, pcol in [
        ("HOST (2,699)", folds_df, "s1_host_probs.npy", "prompt_id"),
        ("PANEL-VAL (5,400)", pv_df, "s1_pv_probs.npy", "prompt_id"),
    ]:
        y = df["label"].to_numpy()
        folds = df["fold"].to_numpy()
        pids = df[pcol].to_numpy()
        rows = []
        for exp in args.exps:
            fp = MODELS_DIR / exp / fname
            if not fp.exists():
                continue
            rows.append(summarize(exp, np.load(fp), y, folds))
        if not rows:
            continue
        base_name = args.baseline or rows[0]["name"]
        base_row = next((r for r in rows if r["name"] == base_name), rows[0])

        print(f"\n=== {split_name} (baseline={base_row['name']}) ===")
        print(f"{'Exp':28s} | {'BAcc':>7s} | {'ΔBAcc':>7s} {'(p)':>7s} | {'CalLL':>7s} | {'ΔLL':>7s} | {'glm':>6s} {'gem_fl':>6s} {'gpt56':>6s} {'claude':>6s}")
        print("-" * 110)
        for r in rows:
            if r["name"] == base_row["name"]:
                db, pb, dl = 0.0, 1.0, 0.0
            else:
                res = paired_prompt_bootstrap(
                    y_true=y,
                    prompt_ids=pids,
                    pred_a=base_row["p_cal"].argmax(1),
                    pred_b=r["p_cal"].argmax(1),
                    probs_a=base_row["p_cal"],
                    probs_b=r["p_cal"],
                    n_boot=2000,
                    seed=42,
                )
                db = res["delta"]
                pb = res.get("p_one_sided", res.get("p_value", 0.0))
                dl = r["cal_ll"] - base_row["cal_ll"]
            print(
                f"{r['name']:28s} | {r['bacc']:7.4f} | {db:+7.4f} {pb:7.4f} | {r['cal_ll']:7.4f} | {dl:+7.4f} "
                f"| {r['glm']:6.3f} {r['gem_fl']:6.3f} {r['gpt56']:6.3f} {r['claude']:6.3f}"
            )


if __name__ == "__main__":
    main()
