"""Phase A CPU Audit Suite (A1 + A3 + A5 + A4 + D2).

Strictly CPU-only (never touches GPU). Run via:
  pt-q -t 24 -m 32 -n phase-a-audits -- /data/namethatllm/venv/bin/python scripts/run_phase_a_audits.py

Outputs:
  - /data/namethatllm/processed/panel_val.parquet (frozen 300 complete panels = 5,400 rows)
  - /data/namethatllm/processed/pool_full_clean_t1t2_noval.parquet
  - /data/namethatllm/processed/stylo_pool_noval.parquet (cached stylometrics for A4)
  - /data/namethatllm/processed/phase_a_audit_report.json
  - /data/namethatllm/processed/phase_a_audit_report.md
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "20")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "20")
os.environ.setdefault("MKL_NUM_THREADS", "20")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "20")

import gc
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from scipy.special import softmax
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from ntl.config import MODELS, NUM_CLASSES, OOF_DIR, PROCESSED_DIR
from ntl.eval import _normalize_probs
from ntl.eval_pa import (
    PANEL_VAL_PATH,
    POOL_NOVAL_PATH,
    build_panel_val,
    calibrate_probs_nested,
    decode_hungarian_eq,
    decode_sinkhorn_1side,
    evaluate_pa_full,
    get_fold_unsupervised_clusters,
    paired_prompt_bootstrap,
    text_sha1,
)
from ntl.features_stylo import extract_stylo_df
from ntl.folds import load_folds

REPORT_JSON = PROCESSED_DIR / "phase_a_audit_report.json"
REPORT_MD = PROCESSED_DIR / "phase_a_audit_report.md"
STYLO_NOVAL_CACHE = PROCESSED_DIR / "stylo_pool_noval.parquet"

TIER1_SOURCES = {
    "prvsiyan/name-that-llm-claude-paragraphs:new",
    "markbarney/ntl-matched-passages-five-models-1k",
    "adisak/kimi-k3-reasoning-passages:high",
    "colajia/ntllm-vertex-gemini-aug:v2",
}
CODEX_SRC = "ystsuji/ntl-stage1-pool-union-meta:openai_codex_gen"
CLAUDE_CODE_SRC = "ystsuji/ntl-stage1-pool-union-meta:claude_code_gen"

_DEAD_LENGTH_FEATS = {
    "char_count",
    "word_count",
    "sent_count",
    "log_char_count",
    "log_word_count",
    "char_count_no_space",
}


def _stylo_chunk_worker(args: tuple[list[str], list[str]]) -> np.ndarray:
    texts, cols = args
    df = extract_stylo_df(texts)
    return df[cols].to_numpy(dtype=np.float32)


def get_or_extract_stylo(texts: list[str], cols: list[str], cache_path: Path, n_workers: int = 20) -> np.ndarray:
    if cache_path.exists():
        cached = pd.read_parquet(cache_path)
        if len(cached) == len(texts) and list(cached.columns) == cols:
            print(f"  Loaded cached stylo {cache_path.name}: {cached.shape}", flush=True)
            return cached.to_numpy(dtype=np.float32)
    t0 = time.time()
    chunk_size = 2048
    chunks = [(texts[i : i + chunk_size], cols) for i in range(0, len(texts), chunk_size)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
        mats = list(ex.map(_stylo_chunk_worker, chunks))
    X = np.vstack(mats).astype(np.float32, copy=False)
    del mats
    gc.collect()
    pd.DataFrame(X, columns=cols).to_parquet(cache_path, index=False)
    print(f"  Extracted stylo {cache_path.name}: {X.shape} in {time.time() - t0:.1f}s", flush=True)
    return X


def load_all_oofs() -> dict[str, np.ndarray]:
    oofs: dict[str, np.ndarray] = {}
    for d in sorted(OOF_DIR.iterdir()):
        p = d / "oof_probs.npy"
        if d.is_dir() and p.exists():
            arr = np.load(p)
            if arr.shape == (2699, NUM_CLASSES):
                oofs[d.name] = _normalize_probs(arr)
    return oofs


def run_a1_a3_a5(folds_df: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PHASE A1: PANEL-VAL & PA HARNESS ================", flush=True)
    pv_df, pv_meta = build_panel_val(n_panels=300, seed=42, force=False)
    print(
        f"  Panel-Val ready: {pv_meta['n_panels']} panels ({pv_meta['n_rows']} rows), "
        f"excluded {pv_meta['total_excluded_pool_rows']} scored rows + {pv_meta['extra_rows_excluded_by_hash']} extra rows -> "
        f"pool_noval={pv_meta['pool_noval_rows']} rows",
        flush=True,
    )

    host_clusters, host_cl_diag = get_fold_unsupervised_clusters(folds_df, sim_mode="tfidf_snn2")
    pv_clusters, pv_cl_diag = get_fold_unsupervised_clusters(pv_df, sim_mode="tfidf_snn2")
    print(f"  Host tfidf_snn2 diag: {host_cl_diag}", flush=True)
    print(f"  Panel-Val tfidf_snn2 diag: {pv_cl_diag}", flush=True)

    print("\n================ PHASE A3: ALL OOFs PRE vs POST-ASSIGNMENT (PA) ================", flush=True)
    oofs = load_all_oofs()
    y = folds_df["label"].to_numpy(dtype=np.int64)
    prompt_ids = folds_df["prompt_id"].to_numpy()
    folds = folds_df["fold"].to_numpy()

    # Also build a quick updated logit blend adding enc_modernbert_full307k to top diverse models
    updated_blend_members = [
        "enc_modernbert_full307k",
        "llm_qwen3_17b_dev10_clean",
        "llm_llama32_1b_dev10_clean",
        "llm_gemma3_1b_dev10_clean",
        "cls_tfidf_sgd_fullpool_t1t2",
        "cls_tfidf_char6_fullpool_t1",
        "cls_stylo_zstd_mlp_fullpool_t1",
    ]
    if all(m in oofs for m in updated_blend_members):
        # Nested temperature-calibrated simple logit average (2x weight on full307k modernbert + fullpool sgd)
        weights = {
            "enc_modernbert_full307k": 2.5,
            "llm_qwen3_17b_dev10_clean": 1.2,
            "llm_llama32_1b_dev10_clean": 1.0,
            "llm_gemma3_1b_dev10_clean": 0.9,
            "cls_tfidf_sgd_fullpool_t1t2": 1.3,
            "cls_tfidf_char6_fullpool_t1": 0.7,
            "cls_stylo_zstd_mlp_fullpool_t1": 0.5,
        }
        logits_sum = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
        w_tot = 0.0
        for m, w in weights.items():
            p_cal, _ = calibrate_probs_nested(oofs[m], y, folds)
            logits_sum += w * np.log(p_cal)
            w_tot += w
        oofs["_diag_blend_plus_modernbert307k"] = _normalize_probs(softmax(logits_sum / w_tot, axis=1))

    rows: list[dict[str, Any]] = []
    cal_cache: dict[str, np.ndarray] = {}
    pred_cache: dict[str, dict[str, np.ndarray]] = {}

    for name, probs in oofs.items():
        # Skip already-clustered OOF from PA-on-PA double decoding, still record its pre score
        p_cal, _ = calibrate_probs_nested(probs, y, folds)
        cal_cache[name] = p_cal
        if name == "ens_plus_soft_cluster":
            pre_preds = np.argmax(p_cal, axis=1)
            m = {
                "name": name,
                "pre_bacc": round(float(balanced_accuracy_score(y, pre_preds)), 5),
                "pre_se": 0.015,
                "raw_ll": round(float(log_loss(y, probs, labels=list(range(NUM_CLASSES)))), 5),
                "cal_ll": round(float(log_loss(y, p_cal, labels=list(range(NUM_CLASSES)))), 5),
                "pa_sinkhorn_bacc": round(float(balanced_accuracy_score(y, pre_preds)), 5),
                "pa_hungarian_bacc": round(float(balanced_accuracy_score(y, decode_hungarian_eq(p_cal, host_clusters))), 5),
                "pa_hungarian_oracle": round(float(balanced_accuracy_score(y, decode_hungarian_eq(p_cal, prompt_ids))), 5),
                "already_postprocessed": True,
            }
            rows.append(m)
            continue

        ev = evaluate_pa_full(probs, folds_df, unsup_clusters=host_clusters, calibrate_nested=True, n_boot=1500)
        ev["name"] = name
        ev["already_postprocessed"] = False
        rows.append(ev)

        _, sp = decode_sinkhorn_1side(p_cal, host_clusters)
        hp = decode_hungarian_eq(p_cal, host_clusters)
        pred_cache[name] = {"pre": np.argmax(p_cal, axis=1), "sink": sp, "hung": hp}

    rows_sorted = sorted(rows, key=lambda r: r["pa_hungarian_bacc"], reverse=True)

    # Fit correlation curve (pre_bacc, cal_ll, raw_ll) -> pa_hungarian_bacc across non-postprocessed OOFs
    base_rows = [r for r in rows if not r.get("already_postprocessed", False) and not r["name"].startswith("_diag_")]
    arr_pre = np.array([r["pre_bacc"] for r in base_rows])
    arr_cll = np.array([r["cal_ll"] for r in base_rows])
    arr_rll = np.array([r["raw_ll"] for r in base_rows])
    arr_pah = np.array([r["pa_hungarian_bacc"] for r in base_rows])
    arr_pas = np.array([r["pa_sinkhorn_bacc"] for r in base_rows])

    # Linear fit PA_hung = a * pre_bacc + b * (-cal_ll) + c (standardized partial effects)
    X_reg = np.column_stack([
        (arr_pre - arr_pre.mean()) / max(arr_pre.std(), 1e-9),
        -(arr_cll - arr_cll.mean()) / max(arr_cll.std(), 1e-9),
        np.ones(len(arr_pre)),
    ])
    beta, *_ = np.linalg.lstsq(X_reg, arr_pah, rcond=None)
    # Also slope on strong models (pre_bacc >= 0.44)
    strong = [r for r in base_rows if r["pre_bacc"] >= 0.44]
    s_pre = np.array([r["pre_bacc"] for r in strong])
    s_cll = np.array([r["cal_ll"] for r in strong])
    s_pah = np.array([r["pa_hungarian_bacc"] for r in strong])
    curve_stats = {
        "n_models": len(base_rows),
        "pearson_pre_vs_pa_hung": round(float(pearsonr(arr_pre, arr_pah)[0]), 4),
        "pearson_neg_cal_ll_vs_pa_hung": round(float(pearsonr(-arr_cll, arr_pah)[0]), 4),
        "pearson_neg_raw_ll_vs_pa_hung": round(float(pearsonr(-arr_rll, arr_pah)[0]), 4),
        "spearman_pre_vs_pa_hung": round(float(spearmanr(arr_pre, arr_pah)[0]), 4),
        "spearman_neg_cal_ll_vs_pa_hung": round(float(spearmanr(-arr_cll, arr_pah)[0]), 4),
        "std_reg_beta_pre_bacc": round(float(beta[0]), 4),
        "std_reg_beta_neg_cal_ll": round(float(beta[1]), 4),
        "strong_models_n": len(strong),
        "strong_pearson_pre_vs_pa_hung": round(float(pearsonr(s_pre, s_pah)[0]), 4) if len(strong) >= 4 else None,
        "strong_pearson_neg_cal_ll_vs_pa_hung": round(float(pearsonr(-s_cll, s_pah)[0]), 4) if len(strong) >= 4 else None,
        "mean_hungarian_minus_sinkhorn_strong": round(float(np.mean([r["pa_hungarian_bacc"] - r["pa_sinkhorn_bacc"] for r in strong])), 5),
    }

    print(f"  A3 Curve Stats: {json.dumps(curve_stats)}", flush=True)
    print("  Top 12 OOFs by PA_Hungarian:", flush=True)
    for r in rows_sorted[:12]:
        print(
            f"    {r['name']:36s} | pre={r['pre_bacc']:.5f} cal_ll={r['cal_ll']:.4f} | "
            f"PA_sink={r['pa_sinkhorn_bacc']:.5f} PA_hung={r['pa_hungarian_bacc']:.5f} (orac={r['pa_hungarian_oracle']:.5f})",
            flush=True,
        )

    print("\n================ PHASE A5: SIBLING SPECIALISTS & KEY PAIRED BOOTSTRAPS UNDER PA ================", flush=True)
    pairs_to_test = [
        ("A5_specialist_vs_sgd_t1", "cls_tfidf_sgd_fullpool_t1", "cls_specialist_refined_t1"),
        ("A5_ens_specialists_vs_blend", "ens_structured_blend", "ens_plus_specialists"),
        ("A1_modernbert307k_vs_sgd_t1t2", "cls_tfidf_sgd_fullpool_t1t2", "enc_modernbert_full307k"),
        ("A1_modernbert307k_vs_ens_p2", "ens_plus_specialists", "enc_modernbert_full307k"),
        ("A1_updated_blend_vs_ens_p2", "ens_plus_specialists", "_diag_blend_plus_modernbert307k"),
        ("A1_sgd_t1t2_vs_sgd_t1", "cls_tfidf_sgd_fullpool_t1", "cls_tfidf_sgd_fullpool_t1t2"),
        ("A1_modernbert307k_vs_modernbert_dev10", "enc_modernbert_dev10_clean", "enc_modernbert_full307k"),
    ]
    paired_results: dict[str, Any] = {}
    for label, a_name, b_name in pairs_to_test:
        if a_name not in pred_cache or b_name not in pred_cache:
            continue
        res_pre = paired_prompt_bootstrap(
            y, prompt_ids, pred_cache[a_name]["pre"], pred_cache[b_name]["pre"],
            probs_a=cal_cache[a_name], probs_b=cal_cache[b_name], n_boot=4000,
        )
        res_sink = paired_prompt_bootstrap(
            y, prompt_ids, pred_cache[a_name]["sink"], pred_cache[b_name]["sink"], n_boot=4000,
        )
        res_hung = paired_prompt_bootstrap(
            y, prompt_ids, pred_cache[a_name]["hung"], pred_cache[b_name]["hung"], n_boot=4000,
        )
        paired_results[label] = {
            "model_a": a_name,
            "model_b": b_name,
            "pre": res_pre,
            "pa_sinkhorn": res_sink,
            "pa_hungarian": res_hung,
        }
        print(
            f"  {label:38s} | pre Δ={res_pre['delta']:+.5f} (p={res_pre['p_two_sided']:.4f}, LLΔ={res_pre['ll_delta']:+.4f}) | "
            f"PA_sink Δ={res_sink['delta']:+.5f} (CI [{res_sink['ci95_lo']:+.4f},{res_sink['ci95_hi']:+.4f}], p={res_sink['p_two_sided']:.4f}) | "
            f"PA_hung Δ={res_hung['delta']:+.5f} (CI [{res_hung['ci95_lo']:+.4f},{res_hung['ci95_hi']:+.4f}], p={res_hung['p_two_sided']:.4f})",
            flush=True,
        )

    # Also test Hungarian vs One-Sided Sinkhorn paired on our strongest models
    hung_vs_sink = {}
    for mname in ["enc_modernbert_full307k", "ens_plus_specialists", "_diag_blend_plus_modernbert307k"]:
        if mname in pred_cache:
            hung_vs_sink[mname] = paired_prompt_bootstrap(
                y, prompt_ids, pred_cache[mname]["sink"], pred_cache[mname]["hung"], n_boot=4000,
            )
            r = hung_vs_sink[mname]
            print(
                f"  Hung_minus_Sink ({mname:30s}): Δ={r['delta']:+.5f} SE={r['se_delta']:.5f} "
                f"CI=[{r['ci95_lo']:+.4f},{r['ci95_hi']:+.4f}] p={r['p_two_sided']:.4f}",
                flush=True,
            )

    print(f"  Phase A1/A3/A5 finished in {time.time() - t0:.1f}s", flush=True)
    return {
        "panel_val_meta": {k: v for k, v in pv_meta.items() if k != "excluded_prompts"},
        "host_clustering": host_cl_diag,
        "panel_val_clustering": pv_cl_diag,
        "oof_pa_table": rows_sorted,
        "a3_curve_stats": curve_stats,
        "paired_bootstraps": paired_results,
        "hungarian_vs_sinkhorn_paired": hung_vs_sink,
        "_host_clusters": host_clusters,
        "_pv_clusters": pv_clusters,
        "_pv_df": pv_df,
    }


def run_a4_smd_audit(folds_df: pd.DataFrame, pool_noval: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ PHASE A4 (PART 1): PER-SOURCE STYLO SMD AUDIT ================", flush=True)
    stylo_train = pd.read_parquet(PROCESSED_DIR / "stylo_train.parquet")
    stylo_cols = [c for c in stylo_train.columns if c != "id"]
    X_tr = stylo_train[stylo_cols].to_numpy(dtype=np.float64)
    y_tr = folds_df["label"].to_numpy(dtype=np.int64)

    # Rank stylo features by between-class ANOVA F-stat on train.csv (excluding dead length features!)
    f_scores = []
    for j, col in enumerate(stylo_cols):
        if col in _DEAD_LENGTH_FEATS:
            continue
        x = np.nan_to_num(X_tr[:, j], nan=0.0, posinf=0.0, neginf=0.0)
        grand = x.mean()
        ss_b = 0.0
        ss_w = 0.0
        for c in range(NUM_CLASSES):
            xc = x[y_tr == c]
            if len(xc) == 0:
                continue
            mc = xc.mean()
            ss_b += len(xc) * (mc - grand) ** 2
            ss_w += ((xc - mc) ** 2).sum()
        f_val = (ss_b / (NUM_CLASSES - 1)) / max(ss_w / (len(x) - NUM_CLASSES), 1e-12)
        f_scores.append((float(f_val), j, col))
    f_scores.sort(reverse=True)
    top20 = f_scores[:20]
    top20_idx = [t[1] for t in top20]
    top20_names = [t[2] for t in top20]
    print("  Top 20 non-length stylometric features (by host F-stat):", top20_names[:10], "...", flush=True)

    # Extract or load stylometrics for pool_noval
    X_pool_all = get_or_extract_stylo(
        pool_noval["text"].astype(str).tolist(), stylo_cols, STYLO_NOVAL_CACHE, n_workers=20,
    )
    X_tr20 = np.nan_to_num(X_tr[:, top20_idx], nan=0.0, posinf=0.0, neginf=0.0)
    X_pl20 = np.nan_to_num(X_pool_all[:, top20_idx].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # Host per-class mean & std on top20
    host_mu = np.zeros((NUM_CLASSES, 20), dtype=np.float64)
    host_sd = np.ones((NUM_CLASSES, 20), dtype=np.float64)
    for c in range(NUM_CLASSES):
        sub = X_tr20[y_tr == c]
        host_mu[c] = sub.mean(axis=0)
        host_sd[c] = np.maximum(sub.std(axis=0), 1e-6)

    # Compute per-(model, source) SMD for every slice with >= 100 rows
    p_y = pool_noval["label"].to_numpy(dtype=np.int64)
    p_src = pool_noval["source"].astype(str).to_numpy()

    slice_rows = []
    for c in range(NUM_CLASSES):
        c_mask = p_y == c
        c_total = int(c_mask.sum())
        c_srcs = pd.Series(p_src[c_mask]).value_counts()
        for src, cnt in c_srcs.items():
            if cnt < 100:
                continue
            idx = np.flatnonzero(c_mask & (p_src == src))
            src_mu = X_pl20[idx].mean(axis=0)
            src_sd = np.maximum(X_pl20[idx].std(axis=0), 1e-6)
            pooled_sd = np.sqrt(0.5 * (host_sd[c] ** 2 + src_sd ** 2))
            smd = (src_mu - host_mu[c]) / np.maximum(pooled_sd, 1e-6)
            abs_smd = np.abs(smd)
            worst_j = int(np.argmax(abs_smd))
            slice_rows.append({
                "model": MODELS[c],
                "label": int(c),
                "source": str(src),
                "n_rows": int(cnt),
                "share_of_class": round(float(cnt / max(c_total, 1)), 4),
                "mean_abs_smd_top20": round(float(abs_smd.mean()), 4),
                "max_abs_smd_top20": round(float(abs_smd.max()), 4),
                "n_feats_gt_030": int((abs_smd > 0.30).sum()),
                "worst_feat": top20_names[worst_j],
                "worst_smd": round(float(smd[worst_j]), 3),
            })

    slice_rows.sort(key=lambda r: r["mean_abs_smd_top20"], reverse=True)

    # Source-level weighted average SMD across classes
    src_agg: dict[str, list[dict[str, Any]]] = {}
    for r in slice_rows:
        src_agg.setdefault(r["source"], []).append(r)
    source_summary = []
    for src, items in src_agg.items():
        tot_n = sum(x["n_rows"] for x in items)
        w_smd = sum(x["mean_abs_smd_top20"] * x["n_rows"] for x in items) / max(tot_n, 1)
        source_summary.append({
            "source": src,
            "total_rows": int(tot_n),
            "n_classes": len(items),
            "weighted_mean_abs_smd": round(float(w_smd), 4),
            "max_slice_mean_smd": round(float(max(x["mean_abs_smd_top20"] for x in items)), 4),
        })
    source_summary.sort(key=lambda r: r["weighted_mean_abs_smd"], reverse=True)

    print(f"  Top 12 highest-SMD sources (weighted across classes):", flush=True)
    for r in source_summary[:12]:
        print(f"    {r['source']:54s} | rows={r['total_rows']:6d} | w_SMD={r['weighted_mean_abs_smd']:.4f} | max_slice={r['max_slice_mean_smd']:.4f}", flush=True)

    codex_slices = [r for r in slice_rows if r["source"] == CODEX_SRC]
    cc_slices = [r for r in slice_rows if r["source"] == CLAUDE_CODE_SRC]
    print(f"  Codex slices ({len(codex_slices)}):", [(x["model"], x["share_of_class"], x["mean_abs_smd_top20"], x["worst_feat"], x["worst_smd"]) for x in codex_slices], flush=True)
    print(f"  ClaudeCode slices ({len(cc_slices)}):", [(x["model"], x["share_of_class"], x["mean_abs_smd_top20"], x["worst_feat"], x["worst_smd"]) for x in cc_slices], flush=True)
    print(f"  A4 SMD audit done in {time.time() - t0:.1f}s", flush=True)

    return {
        "top20_features": [{"feature": name, "f_stat": round(f, 2)} for f, _, name in top20],
        "source_summary_top25": source_summary[:25],
        "worst_slices_top40": slice_rows[:40],
        "codex_slices": codex_slices,
        "claude_code_slices": cc_slices,
        "high_smd_slices_gt035": [(r["label"], r["source"]) for r in slice_rows if r["mean_abs_smd_top20"] > 0.35],
    }


def run_d2_and_a4_lso(
    folds_df: pd.DataFrame,
    pv_df: pd.DataFrame,
    pool_noval: pd.DataFrame,
    host_clusters: np.ndarray,
    pv_clusters: np.ndarray,
    high_smd_slices: list[tuple[int, str]],
) -> dict[str, Any]:
    t0 = time.time()
    print("\n================ VECTORIZING 4-VIEW TF-IDF ONCE (POOL_NOVAL + HOST + PANEL-VAL) ================", flush=True)
    p_texts = pool_noval["text"].astype(str).tolist()
    p_y = pool_noval["label"].to_numpy(dtype=np.int64)
    p_src = pool_noval["source"].astype(str).to_numpy()
    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)
    t_folds = folds_df["fold"].to_numpy(dtype=np.int64)
    t_prompts = folds_df["prompt_id"].to_numpy()
    pv_texts = pv_df["text"].astype(str).tolist()
    pv_y = pv_df["label"].to_numpy(dtype=np.int64)
    pv_prompts = pv_df["prompt_id"].to_numpy()

    v_char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=350_000, sublinear_tf=True, lowercase=False, min_df=3, dtype=np.float32)
    v_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=250_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32)
    v_wlc = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=150_000, sublinear_tf=True, lowercase=True, min_df=3, dtype=np.float32)
    v_punc = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), max_features=30_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=None, preprocessor=lambda s: "".join(ch if not ch.isalnum() else " " for ch in s), dtype=np.float32)

    X_pool = hstack([v_char.fit_transform(p_texts), v_word.fit_transform(p_texts), v_wlc.fit_transform(p_texts), v_punc.fit_transform(p_texts)]).tocsr()
    X_train = hstack([v_char.transform(t_texts), v_word.transform(t_texts), v_wlc.transform(t_texts), v_punc.transform(t_texts)]).tocsr()
    X_pv = hstack([v_char.transform(pv_texts), v_word.transform(pv_texts), v_wlc.transform(pv_texts), v_punc.transform(pv_texts)]).tocsr()
    print(f"  Vectorized in {time.time() - t0:.1f}s: X_pool={X_pool.shape}, X_train={X_train.shape}, X_pv={X_pv.shape}", flush=True)

    # ---------------- PHASE D2: 2-FOLD OOF OVER POOL_NOVAL FOR LABEL-NOISE / SOURCE-FLIP AUDIT ----------------
    t_d2 = time.time()
    print("\n================ PHASE D2: 2-FOLD POOL OOF LABEL-NOISE / SOURCE-FLIP AUDIT ================", flush=True)
    # Map prompt_canon from pool_scored by text SHA1 so same-prompt passages never leak across D2 folds
    scored_pc = pd.read_parquet(PROCESSED_DIR / "pool_scored.parquet", columns=["text", "prompt_canon"])
    h_to_pc = dict(zip([text_sha1(s) for s in scored_pc["text"].astype(str)], scored_pc["prompt_canon"].astype(str)))
    del scored_pc
    pool_groups = np.array(
        [h_to_pc.get(text_sha1(t), f"uniq_{i}") for i, t in enumerate(p_texts)],
        dtype=object,
    )
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    oof_pool_pred = np.zeros(len(p_y), dtype=np.int64)
    oof_pool_maxp = np.zeros(len(p_y), dtype=np.float32)
    oof_pool_truep = np.zeros(len(p_y), dtype=np.float32)

    for fi, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(p_y)), p_y, pool_groups)):
        y_tr = p_y[tr_idx]
        cls_cnt = np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float64)
        w_tr = (len(y_tr) / NUM_CLASSES) / np.maximum(cls_cnt[y_tr], 1.0)
        w_tr = w_tr * (len(w_tr) / w_tr.sum())
        clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-6, max_iter=50, tol=1e-4, n_jobs=20, random_state=42 + fi)
        clf.fit(X_pool[tr_idx], y_tr, sample_weight=w_tr)
        # Predict in chunks to avoid huge dense float64 spikes
        for s in range(0, len(va_idx), 16384):
            sub_idx = va_idx[s : s + 16384]
            pr = clf.predict_proba(X_pool[sub_idx]).astype(np.float32)
            oof_pool_pred[sub_idx] = np.argmax(pr, axis=1)
            oof_pool_maxp[sub_idx] = np.max(pr, axis=1)
            oof_pool_truep[sub_idx] = pr[np.arange(len(sub_idx)), p_y[sub_idx]]
        print(f"  D2 pool fold {fi}: val_bacc={balanced_accuracy_score(p_y[va_idx], oof_pool_pred[va_idx]):.4f}", flush=True)

    d2_overall_bacc = float(balanced_accuracy_score(p_y, oof_pool_pred))
    print(f"  D2 overall 2-fold pool OOF bacc={d2_overall_bacc:.4f} in {time.time() - t_d2:.1f}s", flush=True)

    # Analyze per-(model, source) confident flips (p_pred >= 0.70 and pred != true)
    d2_slices = []
    for c in range(NUM_CLASSES):
        c_mask = p_y == c
        c_srcs = pd.Series(p_src[c_mask]).value_counts()
        for src, cnt in c_srcs.items():
            if cnt < 50:
                continue
            idx = np.flatnonzero(c_mask & (p_src == src))
            pr_c = oof_pool_pred[idx]
            mp_c = oof_pool_maxp[idx]
            tp_c = oof_pool_truep[idx]
            acc = float((pr_c == c).mean())
            wrong = pr_c != c
            conf_flip_70 = wrong & (mp_c >= 0.70)
            conf_flip_50 = wrong & (mp_c >= 0.50)
            flip_rate_70 = float(conf_flip_70.mean())
            flip_rate_50 = float(conf_flip_50.mean())
            top_flip_model = ""
            top_flip_share = 0.0
            if wrong.any():
                vc = pd.Series(pr_c[wrong]).value_counts()
                top_flip_model = MODELS[int(vc.index[0])]
                top_flip_share = float(vc.iloc[0] / len(idx))
            d2_slices.append({
                "model": MODELS[c],
                "label": int(c),
                "source": str(src),
                "n_rows": int(cnt),
                "acc": round(acc, 4),
                "mean_true_p": round(float(tp_c.mean()), 4),
                "conf_flip_rate_70": round(flip_rate_70, 4),
                "conf_flip_rate_50": round(flip_rate_50, 4),
                "top_wrong_model": top_flip_model,
                "top_wrong_rate": round(top_flip_share, 4),
            })

    d2_slices.sort(key=lambda r: (r["conf_flip_rate_70"], r["conf_flip_rate_50"]), reverse=True)
    glm_d2 = [r for r in d2_slices if r["model"].startswith("glm-")]
    glm_d2.sort(key=lambda r: r["conf_flip_rate_50"], reverse=True)

    print("  Top 15 suspect (model, source) slices by confident flip rate (p>=0.70):", flush=True)
    for r in d2_slices[:15]:
        print(
            f"    {r['model']:26s} | {r['source']:45s} | n={r['n_rows']:5d} | acc={r['acc']:.3f} | "
            f"flip70={r['conf_flip_rate_70']:.3f} flip50={r['conf_flip_rate_50']:.3f} -> {r['top_wrong_model']} ({r['top_wrong_rate']:.2f})",
            flush=True,
        )
    print("  GLM-5.3 / GLM-5.3-flash per-source audit (top 12 by flip50):", flush=True)
    for r in glm_d2[:12]:
        print(
            f"    {r['model']:16s} | {r['source']:48s} | n={r['n_rows']:5d} | acc={r['acc']:.3f} | "
            f"flip50={r['conf_flip_rate_50']:.3f} -> {r['top_wrong_model']} ({r['top_wrong_rate']:.2f})",
            flush=True,
        )

    noisy_d2_25 = {(r["label"], r["source"]) for r in d2_slices if r["conf_flip_rate_50"] >= 0.25 or r["conf_flip_rate_70"] >= 0.15}
    noisy_d2_30 = {(r["label"], r["source"]) for r in d2_slices if r["conf_flip_rate_70"] >= 0.20 or (r["acc"] < 0.25 and r["conf_flip_rate_50"] >= 0.20)}

    # ---------------- PHASE A4 (PART 2): LEAVE-SOURCE-OUT TF-IDF-SGD ON HOST CV + PANEL-VAL ----------------
    print("\n================ PHASE A4 (PART 2): LEAVE-SOURCE-OUT ABLATIONS (HOST CV + PANEL-VAL) ================", flush=True)
    extra_sources = set(pd.read_parquet(PROCESSED_DIR / "extra_clean.parquet", columns=["source"])["source"].unique())
    tier2_sources = extra_sources - TIER1_SOURCES
    high_smd_set = set(high_smd_slices)

    def _mask_from_slice_set(bad_set: set[tuple[int, str]]) -> np.ndarray:
        return np.array([(int(lbl), str(s)) not in bad_set for lbl, s in zip(p_y, p_src)], dtype=bool)

    ablations: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        ("base_full_t1t2_noval", np.ones(len(p_y), dtype=bool), None),
        ("drop_codex", p_src != CODEX_SRC, None),
        ("drop_claude_code", p_src != CLAUDE_CODE_SRC, None),
        ("drop_both_cli", ~np.isin(p_src, [CODEX_SRC, CLAUDE_CODE_SRC]), None),
        ("downweight_cli_025", np.ones(len(p_y), dtype=bool), np.where(np.isin(p_src, [CODEX_SRC, CLAUDE_CODE_SRC]), 0.25, 1.0)),
        ("drop_all_tier2", ~np.isin(p_src, list(tier2_sources)), None),
        ("drop_d2_noisy_slices", _mask_from_slice_set(noisy_d2_25), None),
        ("drop_cli_plus_d2_noisy", (~np.isin(p_src, [CODEX_SRC, CLAUDE_CODE_SRC])) & _mask_from_slice_set(noisy_d2_25), None),
        ("drop_high_smd_gt035", _mask_from_slice_set(high_smd_set), None),
    ]

    lso_results: dict[str, Any] = {}
    base_host_preds = None
    base_host_probs = None
    base_pv_preds = None
    base_pv_probs = None

    for name, keep_mask, src_mult in ablations:
        ta = time.time()
        idx_keep = np.flatnonzero(keep_mask)
        Xp = X_pool[idx_keep]
        yp = p_y[idx_keep]
        mult = src_mult[idx_keep] if src_mult is not None else np.ones(len(idx_keep), dtype=np.float64)

        # Balanced per-class pool weights (preserving relative source downweighting inside each class)
        raw_w = mult.copy()
        p_w_base = np.zeros(len(yp), dtype=np.float64)
        for c in range(NUM_CLASSES):
            cm = yp == c
            s = raw_w[cm].sum()
            if s > 0:
                p_w_base[cm] = raw_w[cm] / s
        train_share = 0.35
        p_w_base *= (1.0 - train_share) / max(p_w_base.sum(), 1e-12)

        # 5-fold CV on Host
        oof_host = np.zeros((len(t_y), NUM_CLASSES), dtype=np.float64)
        for f in range(5):
            trn = np.where(t_folds != f)[0]
            val = np.where(t_folds == f)[0]
            X_f = vstack([Xp, X_train[trn]]).tocsr()
            y_f = np.concatenate([yp, t_y[trn]])
            t_cnt = np.bincount(t_y[trn], minlength=NUM_CLASSES).astype(np.float64)
            t_w = (len(trn) / NUM_CLASSES) / np.maximum(t_cnt[t_y[trn]], 1.0)
            t_w *= train_share / t_w.sum()
            w_f = np.concatenate([p_w_base, t_w])
            w_f *= len(w_f) / w_f.sum()
            fp = np.zeros((len(val), NUM_CLASSES), dtype=np.float64)
            for seed in (42, 1337):
                clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-6, max_iter=55, tol=1e-4, n_jobs=20, random_state=seed)
                clf.fit(X_f, y_f, sample_weight=w_f)
                fp += clf.predict_proba(X_train[val]) / 2.0
            oof_host[val] = fp

        # Also evaluate on frozen Panel-Val (trained strictly on Xp only, zero host train leak!)
        w_pv_fit = p_w_base * (len(p_w_base) / p_w_base.sum())
        pv_probs = np.zeros((len(pv_y), NUM_CLASSES), dtype=np.float64)
        for seed in (42, 1337):
            clf_pv = SGDClassifier(loss="log_loss", penalty="l2", alpha=1.5e-6, max_iter=55, tol=1e-4, n_jobs=20, random_state=seed)
            clf_pv.fit(Xp, yp, sample_weight=w_pv_fit)
            pv_probs += clf_pv.predict_proba(X_pv) / 2.0

        host_ev = evaluate_pa_full(oof_host, folds_df, unsup_clusters=host_clusters, calibrate_nested=True, n_boot=1500)
        pv_ev = evaluate_pa_full(pv_probs, pv_df, unsup_clusters=pv_clusters, calibrate_nested=True, n_boot=1500)

        h_cal, _ = calibrate_probs_nested(oof_host, t_y, t_folds)
        pv_cal, _ = calibrate_probs_nested(pv_probs, pv_y, pv_df["fold"].to_numpy())
        _, h_sink = decode_sinkhorn_1side(h_cal, host_clusters)
        h_hung = decode_hungarian_eq(h_cal, host_clusters)
        _, pv_sink = decode_sinkhorn_1side(pv_cal, pv_clusters)
        pv_hung = decode_hungarian_eq(pv_cal, pv_clusters)

        entry: dict[str, Any] = {
            "pool_rows": int(len(idx_keep)),
            "rows_dropped": int(len(p_y) - len(idx_keep)),
            "elapsed_s": round(time.time() - ta, 1),
            "host": host_ev,
            "panel_val": pv_ev,
        }

        if base_host_preds is None:
            base_host_preds = {"pre": np.argmax(h_cal, axis=1), "sink": h_sink, "hung": h_hung}
            base_host_probs = h_cal
            base_pv_preds = {"pre": np.argmax(pv_cal, axis=1), "sink": pv_sink, "hung": pv_hung}
            base_pv_probs = pv_cal
        else:
            entry["host_paired_vs_base"] = {
                "pre": paired_prompt_bootstrap(t_y, t_prompts, base_host_preds["pre"], np.argmax(h_cal, axis=1), base_host_probs, h_cal, n_boot=3000),
                "pa_sinkhorn": paired_prompt_bootstrap(t_y, t_prompts, base_host_preds["sink"], h_sink, n_boot=3000),
                "pa_hungarian": paired_prompt_bootstrap(t_y, t_prompts, base_host_preds["hung"], h_hung, n_boot=3000),
            }
            entry["panel_val_paired_vs_base"] = {
                "pre": paired_prompt_bootstrap(pv_y, pv_prompts, base_pv_preds["pre"], np.argmax(pv_cal, axis=1), base_pv_probs, pv_cal, n_boot=3000),
                "pa_sinkhorn": paired_prompt_bootstrap(pv_y, pv_prompts, base_pv_preds["sink"], pv_sink, n_boot=3000),
                "pa_hungarian": paired_prompt_bootstrap(pv_y, pv_prompts, base_pv_preds["hung"], pv_hung, n_boot=3000),
            }

        lso_results[name] = entry
        d_str = ""
        if "host_paired_vs_base" in entry:
            hp = entry["host_paired_vs_base"]["pa_hungarian"]
            pp = entry["panel_val_paired_vs_base"]["pa_hungarian"]
            d_str = f" | ΔHost_PA={hp['delta']:+.4f} (p={hp['p_two_sided']:.3f}) ΔPV_PA={pp['delta']:+.4f} (p={pp['p_two_sided']:.3f})"
        print(
            f"  {name:24s} (n={len(idx_keep):6d}, {entry['elapsed_s']:4.1f}s) | "
            f"Host pre={host_ev['pre_bacc']:.4f} PA_hung={host_ev['pa_hungarian_bacc']:.4f} gpt56={host_ev['pa_hungarian_siblings']['gpt56']:.3f} glm={host_ev['pa_hungarian_siblings']['glm']:.3f} | "
            f"PV PA_hung={pv_ev['pa_hungarian_bacc']:.4f}{d_str}",
            flush=True,
        )

    return {
        "d2_overall_pool_oof_bacc": round(d2_overall_bacc, 5),
        "d2_top30_suspect_slices": d2_slices[:30],
        "d2_glm_audit": glm_d2[:20],
        "d2_noisy_slices_25_count": len(noisy_d2_25),
        "d2_noisy_slices_30_count": len(noisy_d2_30),
        "lso_ablations": lso_results,
    }


def write_markdown_summary(report: dict[str, Any]) -> None:
    lines = ["# Phase A CPU Audit Report (A1 + A3 + A5 + A4 + D2)", ""]
    a135 = report["a1_a3_a5"]
    lines.append("## 1. Frozen Panel-Val & Unsupervised Clustering (A1)")
    lines.append(f"- Panel-Val: `{a135['panel_val_meta']['n_panels']}` complete 18-model panels (`{a135['panel_val_meta']['n_rows']}` rows); `pool_full_clean_t1t2_noval.parquet` = `{a135['panel_val_meta']['pool_noval_rows']}` rows.")
    lines.append(f"- Host `tfidf_snn2`: {a135['host_clustering']}")
    lines.append(f"- Panel-Val `tfidf_snn2`: {a135['panel_val_clustering']}")
    lines.append("")

    lines.append("## 2. Pre-Assignment vs Post-Assignment (PA) Leaderboard (A3)")
    lines.append("| OOF Model | Pre BAcc | Cal LL | PA Sinkhorn | PA Hungarian | Oracle Hung | gpt56 PA | glm PA |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in a135["oof_pa_table"][:15]:
        sib = r.get("pa_hungarian_siblings", {})
        lines.append(
            f"| `{r['name']}` | {r['pre_bacc']:.5f} | {r['cal_ll']:.4f} | {r['pa_sinkhorn_bacc']:.5f} | "
            f"**{r['pa_hungarian_bacc']:.5f}** | {r['pa_hungarian_oracle']:.5f} | {sib.get('gpt56', 0):.3f} | {sib.get('glm', 0):.3f} |"
        )
    lines.append("")
    lines.append(f"- **Curve stats:** `{json.dumps(a135['a3_curve_stats'])}`")
    lines.append("")

    lines.append("## 3. Key Paired Prompt-Level Bootstraps (A1 & A5)")
    lines.append("| Comparison (B − A) | Pre Δ (p) | LL Δ | PA Sinkhorn Δ (95% CI, p) | PA Hungarian Δ (95% CI, p) |")
    lines.append("|---|---:|---:|---:|---:|")
    for k, v in a135["paired_bootstraps"].items():
        pr, sk, hg = v["pre"], v["pa_sinkhorn"], v["pa_hungarian"]
        lines.append(
            f"| `{k}` | {pr['delta']:+.4f} ({pr['p_two_sided']:.3f}) | {pr.get('ll_delta', 0):+.4f} | "
            f"{sk['delta']:+.4f} ([{sk['ci95_lo']:+.4f},{sk['ci95_hi']:+.4f}], p={sk['p_two_sided']:.3f}) | "
            f"{hg['delta']:+.4f} ([{hg['ci95_lo']:+.4f},{hg['ci95_hi']:+.4f}], p={hg['p_two_sided']:.3f}) |"
        )
    lines.append("")

    lines.append("## 4. Leave-Source-Out Ablations on Host CV & Panel-Val (A4 + D2)")
    lines.append("| Ablation | Pool Rows | Host Pre | Host PA_Hung | ΔHost PA (p) | Host gpt56 PA | Host glm PA | PV PA_Hung | ΔPV PA (p) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, e in report["d2_a4_lso"]["lso_ablations"].items():
        h = e["host"]
        pv = e["panel_val"]
        dh = e.get("host_paired_vs_base", {}).get("pa_hungarian")
        dp = e.get("panel_val_paired_vs_base", {}).get("pa_hungarian")
        dh_s = f"{dh['delta']:+.4f} ({dh['p_two_sided']:.3f})" if dh else "baseline"
        dp_s = f"{dp['delta']:+.4f} ({dp['p_two_sided']:.3f})" if dp else "baseline"
        lines.append(
            f"| `{name}` | {e['pool_rows']} | {h['pre_bacc']:.4f} | {h['pa_hungarian_bacc']:.4f} | {dh_s} | "
            f"{h['pa_hungarian_siblings']['gpt56']:.3f} | {h['pa_hungarian_siblings']['glm']:.3f} | {pv['pa_hungarian_bacc']:.4f} | {dp_s} |"
        )
    REPORT_MD.write_text("\n".join(lines) + "\n")


def main() -> None:
    t_all = time.time()
    folds_df = load_folds()
    a135 = run_a1_a3_a5(folds_df)
    host_clusters = a135.pop("_host_clusters")
    pv_clusters = a135.pop("_pv_clusters")
    pv_df = a135.pop("_pv_df")

    pool_noval = pd.read_parquet(POOL_NOVAL_PATH)
    a4_smd = run_a4_smd_audit(folds_df, pool_noval)
    d2_a4_lso = run_d2_and_a4_lso(
        folds_df, pv_df, pool_noval, host_clusters, pv_clusters, a4_smd["high_smd_slices_gt035"],
    )

    report = {
        "total_elapsed_s": round(time.time() - t_all, 1),
        "a1_a3_a5": a135,
        "a4_smd": {k: v for k, v in a4_smd.items() if k != "high_smd_slices_gt035"},
        "d2_a4_lso": d2_a4_lso,
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    write_markdown_summary(report)
    print(f"\n=== ALL PHASE A AUDITS COMPLETE in {time.time() - t_all:.1f}s ===", flush=True)
    print(f"Saved: {REPORT_JSON}", flush=True)
    print(f"Saved: {REPORT_MD}", flush=True)


if __name__ == "__main__":
    main()
