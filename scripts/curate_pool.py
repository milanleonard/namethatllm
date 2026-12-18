"""Build deduplicated, adversarially scored, and curated Open Pool datasets.

Outputs under /data/namethatllm/processed/:
  - pool_scored.parquet
  - pool_dev10.parquet (1,200/class x 18 = 21,600 curated rows)
  - pool_dev10_random.parquet (1,200/class x 18 = 21,600 uniform random control rows)
  - pool_curation_report.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ntl.config import MODELS, OPENPOOL_DIR, PROCESSED_DIR
from ntl.folds import load_folds
from ntl.pool import (
    POOL_DEV10_PATH,
    POOL_DEV10_RANDOM_PATH,
    POOL_REPORT_PATH,
    POOL_SCORED_PATH,
    assign_curation_flags,
    deduplicate_pool,
    run_adversarial_validation,
    sample_dev_pool,
    sample_random_pool,
)

KEEP_COLS_ORDER = [
    "text",
    "model",
    "label",
    "source",
    "words",
    "host_sim",
    "is_clean_v1",
    "is_high_fidelity",
    # Key adversarial & openpool metadata
    "adv_prob",
    "adv_logit",
    "id",
    "lab",
    "prompt_canon",
    "panel_labels",
    "source_dataset",
    "source_license",
    "n_sources",
    "gen_reasoning",
    "gen_reasoning_evidence",
    "gen_reasoning_raw",
    "gen_route",
    "gen_served_model",
    "gen_date",
    "flag_kb_proxy",
    "flag_kb_proxy_after_ruling",
    "flag_gemini37_routing_risk",
    "flag_near_train_prompt",
    "flag_train_prompt_regen",
    "style_score",
    "match_weight",
    "max_cos_train",
    "max_sim_train_prompt",
]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Curate and score NTL Open Pool.")
    ap.add_argument("--n_jobs", type=int, default=6, help="Parallel workers for 18-model adv validation.")
    ap.add_argument("--adv_C", type=float, default=1.0, help="L2 C for adversarial LogisticRegression.")
    ap.add_argument("--per_class", type=int, default=1200, help="Rows per class for dev10 pools.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean_cell_min_sim", type=float, default=0.65)
    ap.add_argument("--clean_row_min_sim", type=float, default=0.40)
    ap.add_argument("--hf_cell_min_sim", type=float, default=0.85)
    ap.add_argument("--hf_row_min_sim", type=float, default=0.85)
    ap.add_argument("--hf_min_per_class", type=int, default=1800)
    ap.add_argument("--max_source_share", type=float, default=0.35)
    ap.add_argument("--no_match_weight", action="store_true")
    ap.add_argument(
        "--reuse_scored",
        action="store_true",
        help="Reuse existing adv_prob/adv_logit/host_sim from pool_scored.parquet (skip re-running adv CV).",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_folds()
    print(f"Loaded frozen train folds: {train_df.shape}", flush=True)

    if args.reuse_scored and POOL_SCORED_PATH.exists() and POOL_REPORT_PATH.exists():
        print(f"Reusing adversarial scores from {POOL_SCORED_PATH} ...", flush=True)
        scored_df = pd.read_parquet(POOL_SCORED_PATH)
        prev_report = json.loads(POOL_REPORT_PATH.read_text())
        dedup_stats = prev_report["dedup"]
        adv_report = prev_report["adversarial_validation"]
    else:
        raw_path = OPENPOOL_DIR / "ntl_open_pool.parquet"
        raw_df = pd.read_parquet(raw_path)
        print(f"Loaded raw open pool: {raw_df.shape} from {raw_path}", flush=True)

        dedup_df, dedup_stats = deduplicate_pool(raw_df, train_df=train_df)
        print(f"Dedup stats: {dedup_stats}", flush=True)

        print(f"Running 18-model 5-fold adversarial validation (n_jobs={args.n_jobs}, C={args.adv_C})...", flush=True)
        t_adv = time.time()
        scored_df, adv_report = run_adversarial_validation(
            dedup_df,
            train_df=train_df,
            C=args.adv_C,
            n_jobs=args.n_jobs,
        )
        print(
            f"Adversarial validation finished in {time.time() - t_adv:.1f}s | "
            f"mean model AUC = {adv_report['mean_model_auc']:.4f}",
            flush=True,
        )

    # Assign curation flags
    scored_df, curation_summary = assign_curation_flags(
        scored_df,
        clean_cell_min_sim=args.clean_cell_min_sim,
        clean_row_min_sim=args.clean_row_min_sim,
        hf_cell_min_sim=args.hf_cell_min_sim,
        hf_row_min_sim=args.hf_row_min_sim,
        hf_min_per_class=args.hf_min_per_class,
    )

    # Order columns cleanly (keep any extra columns at the end just in case)
    ordered_cols = [c for c in KEEP_COLS_ORDER if c in scored_df.columns]
    scored_df = scored_df[ordered_cols].reset_index(drop=True)

    # Sample dev10 curated and dev10 random control
    dev10_df = sample_dev_pool(
        scored_df,
        per_class=args.per_class,
        max_source_share=args.max_source_share,
        use_match_weight=not args.no_match_weight,
        seed=args.seed,
    )
    dev10_rand_df = sample_random_pool(
        scored_df,
        per_class=args.per_class,
        seed=args.seed,
    )

    # Save parquet outputs
    scored_df.to_parquet(POOL_SCORED_PATH, index=False)
    dev10_df.to_parquet(POOL_DEV10_PATH, index=False)
    dev10_rand_df.to_parquet(POOL_DEV10_RANDOM_PATH, index=False)

    # Compute sampling diagnostics
    def _dev_stats(d: pd.DataFrame) -> dict:
        per_cls_src = d.groupby("model")["source"].nunique().to_dict()
        per_cls_prompt = d.groupby("model")["prompt_canon"].nunique().to_dict()
        max_src_share = {
            m: round(float(g["source"].value_counts().iloc[0] / len(g)), 3)
            for m, g in d.groupby("model")
        }
        return {
            "total_rows": int(len(d)),
            "rows_per_class": d["model"].value_counts().reindex(MODELS).to_dict(),
            "mean_host_sim": round(float(d["host_sim"].mean()), 4),
            "median_host_sim": round(float(d["host_sim"].median()), 4),
            "mean_style_score": round(float(d["style_score"].mean()), 4),
            "mean_panel_labels": round(float(d["panel_labels"].mean()), 2),
            "pct_is_clean_v1": round(float(d["is_clean_v1"].mean()), 4),
            "pct_is_high_fidelity": round(float(d["is_high_fidelity"].mean()), 4),
            "unique_sources_total": int(d["source"].nunique()),
            "unique_sources_per_class": per_cls_src,
            "unique_prompts_per_class": per_cls_prompt,
            "max_source_share_per_class": max_src_share,
        }

    # Highlight best & worst sources (n >= 200) and reasoning settings
    per_src_big = [r for r in adv_report["per_source"] if r["passages"] >= 200]
    best_sources = sorted(per_src_big, key=lambda r: -r["mean_host_sim"])[:15]
    worst_sources = sorted(per_src_big, key=lambda r: r["mean_host_sim"])[:15]

    msr_big = [r for r in adv_report["per_model_source_reasoning"] if r["passages"] >= 100]
    best_msr = sorted(msr_big, key=lambda r: -r["mean_host_sim"])[:15]
    worst_msr = sorted(msr_big, key=lambda r: r["mean_host_sim"])[:15]

    report = {
        "dedup": dedup_stats,
        "curation": curation_summary,
        "dev10_curated": _dev_stats(dev10_df),
        "dev10_random": _dev_stats(dev10_rand_df),
        "best_sources_ge200": best_sources,
        "worst_sources_ge200": worst_sources,
        "best_model_source_reasoning_ge100": best_msr,
        "worst_model_source_reasoning_ge100": worst_msr,
        "adversarial_validation": adv_report,
    }
    POOL_REPORT_PATH.write_text(json.dumps(report, indent=2))

    # Print concise readable summary
    print("\n=== PER-MODEL ADVERSARIAL AUC & CLASS COUNTS ===")
    print(f"{'model':24s} {'total':>6s} {'AUC':>7s} {'ESS':>6s} {'clean':>6s} {'hi_fid':>6s} {'dev_sim':>7s}")
    for m in MODELS:
        pm = adv_report["per_model"][m]
        c_cnt = curation_summary["is_clean_v1_per_class"][m]
        hf_cnt = curation_summary["is_high_fidelity_per_class"][m]
        d_sim = float(dev10_df.loc[dev10_df["model"] == m, "host_sim"].mean())
        print(
            f"{m:24s} {pm['n_pool']:6d} {pm['auc_cal']:7.4f} {pm['ess_share']:6.3f} "
            f"{c_cnt:6d} {hf_cnt:6d} {d_sim:7.3f}"
        )

    print(
        f"\nTotals: raw={dedup_stats['rows_before_dedup']} -> dedup={dedup_stats['rows_after_dedup']} "
        f"-> clean_v1={curation_summary['is_clean_v1_total']} "
        f"-> high_fidelity={curation_summary['is_high_fidelity_total']}"
    )
    print(
        f"dev10 curated: rows={len(dev10_df)}, mean_host_sim={report['dev10_curated']['mean_host_sim']}, "
        f"mean_panel={report['dev10_curated']['mean_panel_labels']}, sources={report['dev10_curated']['unique_sources_total']}"
    )
    print(
        f"dev10 random:  rows={len(dev10_rand_df)}, mean_host_sim={report['dev10_random']['mean_host_sim']}, "
        f"mean_panel={report['dev10_random']['mean_panel_labels']}, sources={report['dev10_random']['unique_sources_total']}"
    )

    print("\n=== WORST 10 SOURCES (n>=200) BY MEAN HOST_SIM ===")
    for r in worst_sources[:10]:
        print(f"  {r['source']:55s} n={r['passages']:6d} sim={r['mean_host_sim']:.3f} auc={r['mean_adv_auc']:.3f}")

    print("\n=== BEST 10 SOURCES (n>=200) BY MEAN HOST_SIM ===")
    for r in best_sources[:10]:
        print(f"  {r['source']:55s} n={r['passages']:6d} sim={r['mean_host_sim']:.3f} auc={r['mean_adv_auc']:.3f}")

    print(f"\nSaved files in {PROCESSED_DIR} in {time.time() - t0:.1f}s:")
    for p in (POOL_SCORED_PATH, POOL_DEV10_PATH, POOL_DEV10_RANDOM_PATH, POOL_REPORT_PATH):
        print(f"  {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
