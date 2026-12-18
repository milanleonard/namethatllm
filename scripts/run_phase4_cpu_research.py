"""Phase 4 Meta-Stacking, Unsupervised Prompt-Clustering & Post-Processing Research Runner.

Automatically discovers all non-`ens_*` OOFs in /data/namethatllm/oof/ and runs a
100% leak-free nested 5-fold CV benchmark covering:
  1. Simple Nested Log-Odds Blend
  2. Structured Length-Conditioned (+ Family-Aware) Blend
  3. Sibling-Specialist Fusion on top of the full Neural+CPU Ensemble
  4. Per-Class Shared-Parameter Meta Rerankers (Conditional Logit, Residual MLP, Softmax LGBM)
  5. Unsupervised Prompt Clustering Diagnostics (ARI / V-measure / purity / cluster sizes)
  6. Soft Cluster Re-Scoring (Methods A, B-1side, B-eq, C-linear, C-MLP + Oracle upper bound)
  7. Method D Regularized Balanced-Accuracy Class Multipliers
  8. Imbalanced-Split Robustness Stress Tests (30% drop on 6 classes, 50% drop on 9 classes)

Usage:
    CUDA_VISIBLE_DEVICES="" pt-q -t 32 -m 48 -n phase4-meta-stack -- \
        /data/namethatllm/venv/bin/python scripts/run_phase4_cpu_research.py --save
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

# Enforce CPU-only execution (never touch the 3060 Ti GPU!)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd

from ntl.config import PROCESSED_DIR
from ntl.eval import evaluate_oof, save_oof
from ntl.folds import load_folds
from ntl.meta_stacker import (
    discover_base_oofs,
    fit_shared_class_meta_rerankers,
    fit_simple_log_odds_blend,
    fit_structured_blend,
    fuse_sibling_specialists,
    load_specialist_oofs,
    nested_blend_two_probs,
)
from ntl.postprocess import (
    _precompute_fold_similarities,
    cluster_passages_unsupervised,
    evaluate_clustering_diagnostics,
    nested_cv_class_multipliers,
    nested_cv_cluster_context_reranker,
    nested_cv_damped_sinkhorn,
    nested_cv_soft_repulsion,
    stress_test_imbalanced_splits,
    stress_test_mixed_skew_splits,
)

REPORT_PATH = PROCESSED_DIR / "phase4_cpu_research_report.json"


def _fmt_row(label: str, m: dict[str, Any], base_bacc: float | None = None) -> str:
    delta = "" if base_bacc is None else f" ({m['balanced_accuracy'] - base_bacc:+.5f})"
    sib = m.get("sibling_recall", {})
    return (
        f"{label:<44s} | bacc={m['balanced_accuracy']:.5f}{delta:<11s} "
        f"std={m['fold_std']:.4f} | LL={m['log_loss']:.4f} | fam={m['family_balanced_accuracy']:.4f} "
        f"| sh={m['short_acc_le60']:.4f} lg={m['long_acc_gt150']:.4f} "
        f"| g56={sib.get('gpt56', 0):.3f} gf={sib.get('gemini_flash', 0):.3f} cl={sib.get('claude', 0):.3f} glm={sib.get('glm', 0):.3f}"
    )


def run_clustering_diagnostics(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate unsupervised clustering quality strictly per held-out fold (diagnostic only)."""
    folds = df["fold"].to_numpy()
    texts = df["text"].astype(str).tolist()
    pids = df["prompt_id"].to_numpy()
    unique_folds = sorted(np.unique(folds))

    configs = [
        ("tfidf_agg_0.92", "tfidf", "agglomerative", 0.92),
        ("tfidf_svd_agg_0.80", "tfidf_svd", "agglomerative", 0.80),
        ("tfidf_snn2_agg_0.75", "tfidf_snn2", "agglomerative", 0.75),
        ("tfidf_snn2_agg_0.78", "tfidf_snn2", "agglomerative", 0.78),
        ("tfidf_snn2_agg_0.80", "tfidf_snn2", "agglomerative", 0.80),
        ("tfidf_snn2_mknn_0.75", "tfidf_snn2", "mutual_knn", 0.75),
        ("word_prefix_snn2_agg_0.70", "word_prefix_snn2", "agglomerative", 0.70),
    ]
    sim_cache: dict[str, dict[int, np.ndarray]] = {}
    results: dict[str, Any] = {}
    for label, smode, method, dt in configs:
        if smode not in sim_cache:
            sim_cache[smode] = _precompute_fold_similarities(df, sim_mode=smode)
        fold_diags = []
        for f in unique_folds:
            idx = np.flatnonzero(folds == f)
            ftexts = [texts[i] for i in idx]
            cl, _ = cluster_passages_unsupervised(
                ftexts,
                distance_threshold=dt,
                sim_mode=smode,
                method=method,
                sim_matrix=sim_cache[smode][int(f)],
            )
            fold_diags.append(evaluate_clustering_diagnostics(cl, pids[idx]))
        results[label] = {
            "ari": round(float(np.mean([d["ari"] for d in fold_diags])), 5),
            "v_measure": round(float(np.mean([d["v_measure"] for d in fold_diags])), 5),
            "purity": round(float(np.mean([d["purity"] for d in fold_diags])), 5),
            "mean_n_clusters": round(float(np.mean([d["n_clusters"] for d in fold_diags])), 2),
            "mean_cluster_size": round(float(np.mean([d["mean_size"] for d in fold_diags])), 2),
            "min_cluster_size": int(min(d["min_size"] for d in fold_diags)),
            "max_cluster_size": int(max(d["max_size"] for d in fold_diags)),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 Meta-Stacking & Post-Processing Research")
    parser.add_argument("--save", action="store_true", help="Save best leak-free ensemble OOFs (ens_*)")
    parser.add_argument("--fast", action="store_true", help="Fast re-run mode (skips slower family/MLP/coord_ascent ablations)")
    parser.add_argument("--skip-stress", action="store_true", help="Skip Stage 8 imbalanced stress tests for ~55s re-runs")
    parser.add_argument("--n-jobs", type=int, default=16, help="CPU threads for LightGBM")
    parser.add_argument("--stress-seeds", type=int, default=10, help="Seeds for imbalanced stress test")
    args = parser.parse_args()

    t0 = time.time()
    df = load_folds()
    names, probs_list, meta_dict = discover_base_oofs(exclude_prefixes=("ens_",))
    specialists = load_specialist_oofs()
    print(f"Loaded {len(names)} base OOFs and {len(specialists)} sibling specialists (folds={len(df)}).", flush=True)
    print(f"Top 8 base OOFs: {[(n, meta_dict[n]['balanced_accuracy']) for n in names[:8]]}", flush=True)

    best_single_name = names[0]
    best_single_m = meta_dict[best_single_name]
    report: dict[str, Any] = {
        "n_base_oofs": len(names),
        "base_oofs": names,
        "specialists": list(specialists.keys()),
        "stages": {},
    }

    print("\n" + "=" * 120, flush=True)
    print("STAGE 1-4: META-STACKING & SIBLING-SPECIALIST FUSION (STRICT NESTED 5-FOLD CV)", flush=True)
    print("=" * 120, flush=True)
    print(_fmt_row(f"0. Best Single ({best_single_name})", best_single_m), flush=True)
    report["stages"]["0_best_single"] = {"name": best_single_name, "metrics": best_single_m}

    # Stage 1: Simple Nested Log-Odds Blend (analytic-gradient reproduction of ntl.stacker)
    t1 = time.time()
    p_simple, w_simple, m_simple = fit_simple_log_odds_blend(names, probs_list, df, l2_theta=0.0)
    print(_fmt_row("1. Simple Nested Log-Odds Blend", m_simple, m_simple["balanced_accuracy"]), flush=True)
    print(
        f"   ({time.time() - t1:.1f}s) Top weights: "
        f"{ {k: v for k, v in sorted(w_simple.items(), key=lambda kv: -kv[1]) if v >= 0.015} }",
        flush=True,
    )
    report["stages"]["1_simple_log_odds"] = {"weights": w_simple, "metrics": m_simple}
    ref_bacc = m_simple["balanced_accuracy"]

    # Stage 2A: Structured Length-Conditioned Blend (length-only)
    t2 = time.time()
    p_struct_len, info_struct_len = fit_structured_blend(names, probs_list, df, allow_family=False)
    print(_fmt_row("2a. Structured Length-Aware Blend", info_struct_len["metrics"], ref_bacc), flush=True)
    print(f"   ({time.time() - t2:.1f}s) cfgs={info_struct_len['chosen_cfgs_per_fold']}", flush=True)
    report["stages"]["2a_structured_length"] = info_struct_len

    # Stage 2B: Structured Length + Per-Family Blend (skipped in --fast mode since 2a already dominates)
    if not args.fast:
        t2b = time.time()
        p_struct_fam, info_struct_fam = fit_structured_blend(names, probs_list, df, allow_family=True)
        print(_fmt_row("2b. Structured Length+Family Blend", info_struct_fam["metrics"], ref_bacc), flush=True)
        print(f"   ({time.time() - t2b:.1f}s) cfgs={info_struct_fam['chosen_cfgs_per_fold']}", flush=True)
        report["stages"]["2b_structured_length_family"] = info_struct_fam
        if info_struct_fam["metrics"]["log_loss"] <= info_struct_len["metrics"]["log_loss"]:
            p_struct_best, info_struct_best, struct_tag = p_struct_fam, info_struct_fam, "2b_length_family"
        else:
            p_struct_best, info_struct_best, struct_tag = p_struct_len, info_struct_len, "2a_length_only"
    else:
        p_struct_best, info_struct_best, struct_tag = p_struct_len, info_struct_len, "2a_length_only"

    # Stage 3: Sibling-Specialist Fusion on top of full Neural+CPU Structured Blend
    t3 = time.time()
    p_spec_full, info_spec_full = fuse_sibling_specialists(p_struct_best, df, specialists=specialists, use_components=True)
    print(_fmt_row("3a. + Sibling Specialists (on Full Blend)", info_spec_full["metrics"], ref_bacc), flush=True)
    print(f"   ({time.time() - t3:.1f}s) mean_alphas={info_spec_full['mean_alphas']}", flush=True)
    report["stages"]["3a_plus_specialists_on_full"] = info_spec_full

    # Ablation 3b: Structured blend EXCLUDING cls_specialist_refined_t1 + raw specialist fusion
    names_nospec = [n for n in names if n != "cls_specialist_refined_t1"]
    probs_nospec = [p for n, p in zip(names, probs_list) if n != "cls_specialist_refined_t1"]
    p_struct_nospec, info_struct_nospec = fit_structured_blend(names_nospec, probs_nospec, df, allow_family=False)
    p_spec_clean, info_spec_clean = fuse_sibling_specialists(p_struct_nospec, df, specialists=specialists, use_components=True)
    print(_fmt_row("3b. Ablation: No-RefinedBase + Specialists", info_spec_clean["metrics"], ref_bacc), flush=True)
    report["stages"]["3b_ablation_nospec_plus_specialists"] = {
        "base_struct_metrics": info_struct_nospec["metrics"],
        "fused_info": info_spec_clean,
    }

    # Pick stronger specialist-fused ensemble by log-loss (or bacc if close)
    if info_spec_clean["metrics"]["balanced_accuracy"] > info_spec_full["metrics"]["balanced_accuracy"] and (
        info_spec_clean["metrics"]["log_loss"] <= info_spec_full["metrics"]["log_loss"] + 0.005
    ):
        p_ens_spec, info_ens_spec, spec_tag = p_spec_clean, info_spec_clean, "3b_clean_plus_spec"
    else:
        p_ens_spec, info_ens_spec, spec_tag = p_spec_full, info_spec_full, "3a_full_plus_spec"

    # Stage 4: Per-Class Shared-Parameter Meta Rerankers on (N, 18, F)
    t4 = time.time()
    rerank_res = fit_shared_class_meta_rerankers(
        names, probs_list, p_ens_spec, df, specialists=specialists, n_jobs=args.n_jobs, run_mlp=(not args.fast)
    )
    for rname, (rp, rinfo) in rerank_res.items():
        print(_fmt_row(f"4. Shared-Param Reranker ({rname})", rinfo["metrics"], ref_bacc), flush=True)
        report["stages"][f"4_{rname}"] = rinfo

    # Check leak-free blend of Stage 3 + best shared reranker (by log-loss)
    best_rr_name = min(rerank_res.keys(), key=lambda k: rerank_res[k][1]["metrics"]["log_loss"])
    p_rr_best = rerank_res[best_rr_name][0]
    p_stage4_blend, rr_alphas, m_stage4_blend = nested_blend_two_probs(p_ens_spec, p_rr_best, df)
    print(
        _fmt_row(f"4+. Blend(Stage3 + {best_rr_name})", m_stage4_blend, ref_bacc),
        flush=True,
    )
    print(f"   ({time.time() - t4:.1f}s) reranker_blend_alphas={rr_alphas}", flush=True)
    report["stages"]["4_blend_with_best_reranker"] = {
        "best_reranker": best_rr_name,
        "alphas": rr_alphas,
        "metrics": m_stage4_blend,
    }

    # Select best pre-cluster ensemble strictly on CV (compare Stage 3 vs Stage 4 blend)
    candidates_pre = [
        ("stage3_spec", p_ens_spec, info_ens_spec["metrics"]),
        ("stage4_blend", p_stage4_blend, m_stage4_blend),
    ] + [(f"stage4_{k}", v[0], v[1]["metrics"]) for k, v in rerank_res.items()]
    pre_best_name, p_pre_cluster, m_pre_cluster = max(
        candidates_pre,
        key=lambda x: x[2]["balanced_accuracy"] - 0.01 * x[2]["log_loss"],
    )
    print(f"\n>>> Selected Pre-Cluster Ensemble: {pre_best_name} (bacc={m_pre_cluster['balanced_accuracy']:.5f}, LL={m_pre_cluster['log_loss']:.4f})", flush=True)
    report["selected_pre_cluster"] = {"name": pre_best_name, "metrics": m_pre_cluster}

    # Stage 5: Unsupervised Prompt Clustering Diagnostics
    print("\n" + "=" * 120, flush=True)
    print("STAGE 5: UNSUPERVISED PROMPT-CLUSTERING DIAGNOSTICS (STRICTLY PER HELD-OUT FOLD)", flush=True)
    print("=" * 120, flush=True)
    cl_diag = run_clustering_diagnostics(df)
    for k, v in cl_diag.items():
        print(
            f"  {k:<28s} | ARI={v['ari']:.4f}  V={v['v_measure']:.4f}  purity={v['purity']:.4f} "
            f"| n_cl={v['mean_n_clusters']:.1f}  mean_sz={v['mean_cluster_size']:.1f} (min={v['min_cluster_size']}, max={v['max_cluster_size']})",
            flush=True,
        )
    report["clustering_diagnostics"] = cl_diag

    # Stage 6: Soft Cluster-Aware Re-Scoring (Methods A, B, C + Oracle Upper Bound)
    print("\n" + "=" * 120, flush=True)
    print("STAGE 6: SOFT CLUSTER-AWARE RE-SCORING (STRICT NESTED 5-FOLD CV, UNSUPERVISED PER FOLD)", flush=True)
    print("=" * 120, flush=True)
    sim_by_fold = _precompute_fold_similarities(df, sim_mode="tfidf_snn2")
    pre_bacc = m_pre_cluster["balanced_accuracy"]
    print(_fmt_row(f"Base Pre-Cluster ({pre_best_name})", m_pre_cluster, pre_bacc), flush=True)

    # Method A: Soft Neighbor Repulsion
    p_mA, info_mA = nested_cv_soft_repulsion(p_pre_cluster, df, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold)
    print(_fmt_row("Method A: Soft Neighbor Repulsion", info_mA["metrics"], pre_bacc), flush=True)
    report["stages"]["6A_soft_repulsion"] = info_mA

    # Method B1: Damped One-Sided Upper-Cap Sinkhorn (imbalance-safe!)
    p_mB1, info_mB1 = nested_cv_damped_sinkhorn(
        p_pre_cluster, df, one_sided=True, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold
    )
    print(_fmt_row("Method B1: Damped Sinkhorn (One-Sided Cap)", info_mB1["metrics"], pre_bacc), flush=True)
    report["stages"]["6B1_damped_sinkhorn_1side"] = info_mB1

    # Method B2: Damped Equality Sinkhorn
    p_mB2, info_mB2 = nested_cv_damped_sinkhorn(
        p_pre_cluster, df, one_sided=False, sim_mode="tfidf_snn2", sim_by_fold=sim_by_fold
    )
    print(_fmt_row("Method B2: Damped Sinkhorn (Equality)", info_mB2["metrics"], pre_bacc), flush=True)
    report["stages"]["6B2_damped_sinkhorn_eq"] = info_mB2

    # Diagnostic Oracle Upper Bound (ground-truth prompt_id — NEVER saved!)
    _, info_oracle_1s = nested_cv_damped_sinkhorn(p_pre_cluster, df, one_sided=True, oracle_clusters=True)
    _, info_oracle_eq = nested_cv_damped_sinkhorn(p_pre_cluster, df, one_sided=False, oracle_clusters=True)
    print(_fmt_row("[ORACLE DIAG] True Prompts + 1-Side Sinkhorn", info_oracle_1s["metrics"], pre_bacc), flush=True)
    print(_fmt_row("[ORACLE DIAG] True Prompts + Eq Sinkhorn", info_oracle_eq["metrics"], pre_bacc), flush=True)
    report["oracle_diagnostics"] = {
        "oracle_1side": info_oracle_1s["metrics"],
        "oracle_equality": info_oracle_eq["metrics"],
    }

    # Method C1: Learned Cluster-Context Reranker (Linear, full vs imbalance-safe no-eq)
    p_mC_lin, mdls_C_lin, info_mC_lin = nested_cv_cluster_context_reranker(
        p_pre_cluster, df, model_type="linear", sim_mode="tfidf_snn2", distance_threshold=0.78, sim_by_fold=sim_by_fold, drop_sinkhorn_eq=False
    )
    print(_fmt_row("Method C1: Cluster-Context Logit (Full)", info_mC_lin["metrics"], pre_bacc), flush=True)
    report["stages"]["6C1_context_logit_full"] = info_mC_lin

    p_mC_noeq, mdls_C_noeq, info_mC_noeq = nested_cv_cluster_context_reranker(
        p_pre_cluster, df, model_type="linear", sim_mode="tfidf_snn2", distance_threshold=0.78, sim_by_fold=sim_by_fold, drop_sinkhorn_eq=True
    )
    print(_fmt_row("Method C1b: Cluster-Context Logit (No-Eq)", info_mC_noeq["metrics"], pre_bacc), flush=True)
    print(f"   Feature weights (No-Eq): {info_mC_noeq.get('mean_feature_weights', {})}", flush=True)
    report["stages"]["6C1b_context_logit_no_eq"] = info_mC_noeq

    # Method C2: Learned Cluster-Context Residual MLP (No-Eq) — skipped in --fast mode
    if not args.fast:
        p_mC_mlp, mdls_C_mlp, info_mC_mlp = nested_cv_cluster_context_reranker(
            p_pre_cluster, df, model_type="mlp", sim_mode="tfidf_snn2", distance_threshold=0.78, sim_by_fold=sim_by_fold, drop_sinkhorn_eq=True
        )
        print(_fmt_row("Method C2: Cluster-Context MLP (No-Eq)", info_mC_mlp["metrics"], pre_bacc), flush=True)
        report["stages"]["6C2_context_mlp_no_eq"] = info_mC_mlp

    # Stage 7: Method D — Regularized Balanced-Accuracy Class Multipliers
    print("\n" + "=" * 120, flush=True)
    print("STAGE 7: METHOD D — REGULARIZED BALANCED-ACCURACY CLASS MULTIPLIERS (NESTED CV)", flush=True)
    print("=" * 120, flush=True)
    p_mD_pre_sb, params_D_pre, info_D_pre_sb = nested_cv_class_multipliers(p_pre_cluster, df, method="smooth_bacc")
    p_mD_pre_ce, _, info_D_pre_ce = nested_cv_class_multipliers(p_pre_cluster, df, method="balanced_ce")
    print(_fmt_row("Method D (smooth_bacc) on Pre-Cluster", info_D_pre_sb["metrics"], pre_bacc), flush=True)
    print(_fmt_row("Method D (balanced_ce) on Pre-Cluster", info_D_pre_ce["metrics"], pre_bacc), flush=True)
    method_d_report: dict[str, Any] = {
        "smooth_bacc_pre": info_D_pre_sb,
        "balanced_ce_pre": info_D_pre_ce,
    }
    if not args.fast:
        p_mD_pre_ca, _, info_D_pre_ca = nested_cv_class_multipliers(p_pre_cluster, df, method="coord_ascent")
        print(_fmt_row("Method D (coord_ascent) on Pre-Cluster", info_D_pre_ca["metrics"], pre_bacc), flush=True)
        method_d_report["coord_ascent_pre"] = info_D_pre_ca

    # Also test Method D on top of best imbalance-safe cluster method (Method C1b)
    p_mD_post_sb, params_D_post, info_D_post_sb = nested_cv_class_multipliers(p_mC_noeq, df, method="smooth_bacc")
    print(_fmt_row("Method D (smooth_bacc) on C1b (No-Eq)", info_D_post_sb["metrics"], info_mC_noeq["metrics"]["balanced_accuracy"]), flush=True)
    method_d_report["smooth_bacc_post_C1b"] = info_D_post_sb
    report["stages"]["7_method_D"] = method_d_report

    # Stage 8: Imbalanced-Split Robustness Stress Tests
    if not args.skip_stress:
        print("\n" + "=" * 120, flush=True)
        print("STAGE 8: IMBALANCED-SPLIT ROBUSTNESS STRESS TEST (RE-CLUSTERING INCOMPLETE/SKEWED FOLDS)", flush=True)
        print("=" * 120, flush=True)
        stress_30 = stress_test_imbalanced_splits(
            base_probs=p_pre_cluster,
            df=df,
            repulsion_cfgs=info_mA["chosen_cfgs_per_fold"],
            sinkhorn_1side_cfgs=info_mB1["chosen_cfgs_per_fold"],
            sinkhorn_eq_cfgs=info_mB2["chosen_cfgs_per_fold"],
            reranker_models=mdls_C_lin,
            reranker_no_eq_models=mdls_C_noeq,
            multiplier_params=params_D_pre,
            sim_mode="tfidf_snn2",
            reranker_dthresh=0.78,
            n_seeds=args.stress_seeds,
            n_drop_classes=6,
            drop_frac=0.30,
        )
        print(
            f"--- Regime 1: 30% drop on 6/18 random classes/fold ({args.stress_seeds} seeds) "
            f"| Clust ARI={stress_30['imbalanced_clustering_ari_mean']:.4f}, mean_sz={stress_30['imbalanced_cluster_size_mean']:.1f} ---",
            flush=True,
        )
        for mname, mv in stress_30["methods"].items():
            print(
                f"  {mname:<28s} | bacc={mv['bacc_mean']:.5f} +/- {mv['bacc_std']:.5f} "
                f"| delta={mv['delta_bacc_mean']:+.5f} [min={mv['delta_bacc_min']:+.5f}, max={mv['delta_bacc_max']:+.5f}] "
                f"| win={mv['win_rate']*100:5.1f}% | LL={mv['ll_mean']:.4f}",
                flush=True,
            )

        stress_50 = stress_test_imbalanced_splits(
            base_probs=p_pre_cluster,
            df=df,
            repulsion_cfgs=info_mA["chosen_cfgs_per_fold"],
            sinkhorn_1side_cfgs=info_mB1["chosen_cfgs_per_fold"],
            sinkhorn_eq_cfgs=info_mB2["chosen_cfgs_per_fold"],
            reranker_models=mdls_C_lin,
            reranker_no_eq_models=mdls_C_noeq,
            multiplier_params=params_D_pre,
            sim_mode="tfidf_snn2",
            reranker_dthresh=0.78,
            n_seeds=args.stress_seeds,
            n_drop_classes=9,
            drop_frac=0.50,
        )
        print(
            f"\n--- Regime 2 (Harsh): 50% drop on 9/18 random classes/fold ({args.stress_seeds} seeds) "
            f"| Clust ARI={stress_50['imbalanced_clustering_ari_mean']:.4f}, mean_sz={stress_50['imbalanced_cluster_size_mean']:.1f} ---",
            flush=True,
        )
        for mname, mv in stress_50["methods"].items():
            print(
                f"  {mname:<28s} | bacc={mv['bacc_mean']:.5f} +/- {mv['bacc_std']:.5f} "
                f"| delta={mv['delta_bacc_mean']:+.5f} [min={mv['delta_bacc_min']:+.5f}, max={mv['delta_bacc_max']:+.5f}] "
                f"| win={mv['win_rate']*100:5.1f}% | LL={mv['ll_mean']:.4f}",
                flush=True,
            )
        stress_mixed = stress_test_mixed_skew_splits(
            base_probs=p_pre_cluster,
            df=df,
            repulsion_cfgs=info_mA["chosen_cfgs_per_fold"],
            sinkhorn_1side_cfgs=info_mB1["chosen_cfgs_per_fold"],
            sinkhorn_eq_cfgs=info_mB2["chosen_cfgs_per_fold"],
            reranker_no_eq_models=mdls_C_noeq,
            sim_mode="tfidf_snn2",
            reranker_dthresh=0.78,
            n_seeds=args.stress_seeds,
            n_drop_classes=4,
            n_dup_classes=4,
            dup_frac=0.35,
        )
        print(
            f"\n--- Regime 3 (Mixed Drop+Duplicate Models): 35% drop on 4 cls + 35% dup on 4 cls ({args.stress_seeds} seeds) ---",
            flush=True,
        )
        for mname, mv in stress_mixed["methods"].items():
            print(
                f"  {mname:<28s} | bacc={mv['bacc_mean']:.5f} +/- {mv['bacc_std']:.5f} "
                f"| delta={mv['delta_bacc_mean']:+.5f} [min={mv['delta_bacc_min']:+.5f}, max={mv['delta_bacc_max']:+.5f}] "
                f"| win={mv['win_rate']*100:5.1f}% | LL={mv['ll_mean']:.4f}",
                flush=True,
            )
        report["imbalanced_stress_tests"] = {
            "drop30_6cls": stress_30,
            "drop50_9cls": stress_50,
            "mixed_drop_dup": stress_mixed,
        }

        safe_cluster_candidates = [
            ("A_soft_repulsion", p_mA, info_mA["metrics"], stress_30["methods"]["A_soft_repulsion"], stress_50["methods"]["A_soft_repulsion"]),
            ("B_sinkhorn_1side", p_mB1, info_mB1["metrics"], stress_30["methods"]["B_sinkhorn_1side"], stress_50["methods"]["B_sinkhorn_1side"]),
            ("C_context_reranker_no_eq", p_mC_noeq, info_mC_noeq["metrics"], stress_30["methods"]["C_context_reranker_no_eq"], stress_50["methods"]["C_context_reranker_no_eq"]),
        ]
        best_safe_name, p_best_cluster, m_best_cluster, _, _ = max(
            safe_cluster_candidates,
            key=lambda x: 0.5 * x[2]["balanced_accuracy"] + 0.3 * x[3]["bacc_mean"] + 0.2 * x[4]["bacc_mean"],
        )
        stress_meta = {
            "imbalanced_stress_30_delta": stress_30["methods"][best_safe_name]["delta_bacc_mean"],
            "imbalanced_stress_50_delta": stress_50["methods"][best_safe_name]["delta_bacc_mean"],
        }
    else:
        best_safe_name, p_best_cluster, m_best_cluster = "B_sinkhorn_1side", p_mB1, info_mB1["metrics"]
        stress_meta = {}

    report["selected_safe_soft_cluster"] = {"name": best_safe_name, "metrics": m_best_cluster}
    print(f"\n>>> Selected Imbalance-Safe Soft Cluster Method: {best_safe_name} (CV bacc={m_best_cluster['balanced_accuracy']:.5f}, LL={m_best_cluster['log_loss']:.4f})", flush=True)

    # Save best leak-free ensemble OOFs
    if args.save:
        m1 = save_oof(
            "ens_structured_blend",
            p_struct_best,
            meta={"variant": struct_tag, "base_models": names, "cfgs": info_struct_best["chosen_cfgs_per_fold"]},
            df=df,
        )
        m2 = save_oof(
            "ens_plus_specialists",
            p_pre_cluster,
            meta={"variant": f"{spec_tag} -> {pre_best_name}", "base_models": names, "specialists": list(specialists.keys())},
            df=df,
        )
        m3 = save_oof(
            "ens_plus_soft_cluster",
            p_best_cluster,
            meta={
                "pre_cluster_variant": pre_best_name,
                "postprocess_method": best_safe_name,
                "base_models": names,
                **stress_meta,
            },
            df=df,
        )
        print(
            f"\nSaved OOFs:\n"
            f"  - ens_structured_blend  : bacc={m1['balanced_accuracy']:.5f} LL={m1['log_loss']:.4f}\n"
            f"  - ens_plus_specialists  : bacc={m2['balanced_accuracy']:.5f} LL={m2['log_loss']:.4f}\n"
            f"  - ens_plus_soft_cluster : bacc={m3['balanced_accuracy']:.5f} LL={m3['log_loss']:.4f}",
            flush=True,
        )

    report["elapsed_sec"] = round(time.time() - t0, 1)
    REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full report to {REPORT_PATH} in {report['elapsed_sec']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
