"""Step 1 Verifiable CPU Experiments:
  - Exp 1A: High-Purity Plain-TFIDF 'Centred Twin' Logit Residual vs Broken SNN2 Sinkhorn
            across 5 realistic test regimes (18-panel, partial 2-12, sparse 1-5, duplicates, singletons)
  - Exp 1B: Centred Twin on Stylometric Feature Residuals ([X_i, X_i - mean_C(X)])
  - Exp 1C: Delexicalized & Quote-Masked TF-IDF Views (standalone + blend with 3-model Full307k Neural)

CPU-only (never touches GPU). Run via:
  pt-q -t 24 -m 24 -n step1-twin-delex -- /data/namethatllm/venv/bin/python scripts/exp_step1_centred_twin_and_delex.py
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "20")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "20")
os.environ.setdefault("MKL_NUM_THREADS", "20")

import json
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import hstack, vstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from ntl.config import MODELS, NUM_CLASSES, OOF_DIR, PROCESSED_DIR
from ntl.eval import _normalize_probs
from ntl.eval_pa import calibrate_probs_nested, load_panel_val, paired_prompt_bootstrap
from ntl.postprocess import apply_damped_sinkhorn, cluster_passages_unsupervised

OUT_JSON = PROCESSED_DIR / "exp_step1_twin_delex.json"

# Common English function words kept intact during delexicalization
_FUNC_WORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on", "with",
    "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "an", "will", "my", "one", "all", "would", "there", "their", "what", "so", "up",
    "out", "if", "about", "who", "get", "which", "go", "me", "when", "make", "can", "like", "time",
    "no", "just", "him", "know", "take", "into", "year", "your", "some", "could", "them", "see",
    "other", "than", "then", "now", "only", "come", "its", "over", "also", "back", "after", "use",
    "two", "how", "our", "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "most", "us", "is", "are", "was", "were", "been", "being", "has", "had", "does",
    "did", "doing", "am", "may", "might", "must", "shall", "should", "such", "very", "more", "through",
    "between", "under", "while", "where", "both", "each", "few", "own", "same", "too", "without",
    "within", "during", "before", "above", "below", "however", "yet", "whereas", "although", "though",
    "rather", "instead", "nevertheless", "nonetheless", "still", "moreover", "furthermore", "indeed",
    "notably", "specifically", "particularly", "especially", "ultimately", "essentially", "therefore",
    "thus", "hence", "consequently", "finally", "perhaps", "maybe", "often", "always", "never",
    "sometimes", "usually", "simply", "merely", "truly", "actually", "really", "quite", "almost",
    "nearly", "already", "still", "whether", "either", "neither", "nor", "unless", "until", "since",
    "while", "against", "across", "around", "behind", "beyond", "toward", "towards", "upon", "onto",
    "despite", "among", "amongst", "along", "throughout", "per", "via", "yet", "much", "many",
    "little", "less", "least", "every", "another", "others", "someone", "something", "nothing",
    "everything", "anyone", "anything", "everyone", "here", "why", "whose", "whom", "itself",
    "themselves", "ourselves", "yourself", "himself", "herself", "myself", "cannot", "don't",
    "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't", "aren't",
    "wasn't", "weren't", "haven't", "hasn't", "hadn't", "it's", "that's", "there's", "what's",
    "they're", "we're", "you're", "i'm", "i've", "we've", "they've", "you've", "i'll", "we'll",
    "they'll", "you'll", "don’t", "doesn’t", "didn’t", "won’t", "wouldn’t", "can’t", "couldn’t",
    "shouldn’t", "isn’t", "aren’t", "wasn’t", "weren’t", "it’s", "that’s", "there’s",
})


def apply_centred_logit_residual(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    gamma: float = 0.60,
    kappa: float = 3.0,
    min_cluster_size: int = 2,
) -> np.ndarray:
    """Subtract cluster mean log-odds with cluster-size shrinkage (NO duplicate assumption!).

    z_new = z_i - shrink(K) * mean_{j in C}(z_j)
    where shrink(K) = gamma * (K - 1) / (K - 1 + kappa) for K >= min_cluster_size, else 0.
    For singletons (K=1), output is 100% identical to input probs.
    """
    p = _normalize_probs(probs)
    z = np.log(p)
    z_out = z.copy()
    cl = np.asarray(cluster_ids)
    for cid in np.unique(cl):
        idx = np.flatnonzero(cl == cid)
        K = len(idx)
        if K < min_cluster_size:
            continue
        w = gamma * ((K - 1.0) / (K - 1.0 + kappa))
        mu = z[idx].mean(axis=0, keepdims=True)
        z_out[idx] = z[idx] - w * mu
    return _normalize_probs(softmax(z_out, axis=1))


def evaluate_decoder_on_batch(
    probs: np.ndarray,
    y: np.ndarray,
    texts: list[str],
    prompt_ids: np.ndarray,
    decoder_name: str,
) -> dict[str, float]:
    p0 = _normalize_probs(probs)
    if decoder_name == "base_none":
        pf = p0
        purity = 1.0
    elif decoder_name == "v4_snn2_sinkhorn":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.80, sim_mode="tfidf_snn2")
        pf = apply_damped_sinkhorn(p0, cids, alpha=1.0, tau=0.75, slack=1.0, one_sided=True, n_iters=25, min_cluster_size=3)
        purity = _purity(cids, prompt_ids)
    elif decoder_name == "plain_dt72_centred_g05":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.72, sim_mode="tfidf")
        pf = apply_centred_logit_residual(p0, cids, gamma=0.50, kappa=3.0, min_cluster_size=2)
        purity = _purity(cids, prompt_ids)
    elif decoder_name == "plain_dt72_centred_g08":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.72, sim_mode="tfidf")
        pf = apply_centred_logit_residual(p0, cids, gamma=0.80, kappa=2.0, min_cluster_size=2)
        purity = _purity(cids, prompt_ids)
    elif decoder_name == "plain_dt78_centred_g08":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.78, sim_mode="tfidf")
        pf = apply_centred_logit_residual(p0, cids, gamma=0.80, kappa=2.0, min_cluster_size=2)
        purity = _purity(cids, prompt_ids)
    elif decoder_name == "plain_dt72_soft_sink35":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.72, sim_mode="tfidf")
        pf = apply_damped_sinkhorn(p0, cids, alpha=0.35, tau=0.85, slack=1.15, one_sided=True, n_iters=20, min_cluster_size=2)
        purity = _purity(cids, prompt_ids)
    elif decoder_name == "plain_dt72_sink_full":
        cids, _ = cluster_passages_unsupervised(texts, distance_threshold=0.72, sim_mode="tfidf")
        pf = apply_damped_sinkhorn(p0, cids, alpha=0.85, tau=0.80, slack=1.02, one_sided=True, n_iters=25, min_cluster_size=2)
        purity = _purity(cids, prompt_ids)
    else:
        raise ValueError(decoder_name)

    return {
        "bacc": float(balanced_accuracy_score(y, pf.argmax(1))),
        "ll": float(log_loss(y, pf, labels=list(range(NUM_CLASSES)))),
        "purity": float(purity),
    }


def _purity(cids: np.ndarray, true_pids: np.ndarray) -> float:
    tot_maj = 0
    for c in np.unique(cids):
        m = cids == c
        _, cnts = np.unique(true_pids[m], return_counts=True)
        tot_maj += int(cnts.max())
    return tot_maj / max(len(cids), 1)


def run_exp_1a(folds_df: pd.DataFrame, base_probs: np.ndarray) -> dict[str, Any]:
    print("\n================ EXP 1A: HIGH-PURITY CENTRED TWIN LOGITS ACROSS 5 TEST REGIMES ================", flush=True)
    decoders = [
        "base_none",
        "v4_snn2_sinkhorn",
        "plain_dt72_centred_g05",
        "plain_dt72_centred_g08",
        "plain_dt78_centred_g08",
        "plain_dt72_soft_sink35",
        "plain_dt72_sink_full",
    ]
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    pids = folds_df["prompt_id"].to_numpy()
    texts = folds_df["text"].astype(str).tolist()

    # Regime 1: Full 5-fold complete 18-panels (per fold, paired bootstrap vs base)
    r1: dict[str, Any] = {}
    base_pred_r1 = base_probs.argmax(1)
    for dec in decoders:
        pf_all = np.zeros_like(base_probs)
        purities = []
        for f in range(5):
            idx = np.flatnonzero(folds == f)
            sub_t = [texts[i] for i in idx]
            sub_p = pids[idx]
            if dec == "base_none":
                pf_all[idx] = base_probs[idx]
                purities.append(1.0)
            elif dec == "v4_snn2_sinkhorn":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.80, sim_mode="tfidf_snn2")
                pf_all[idx] = apply_damped_sinkhorn(base_probs[idx], cids, alpha=1.0, tau=0.75, slack=1.0, one_sided=True, n_iters=25, min_cluster_size=3)
                purities.append(_purity(cids, sub_p))
            elif dec == "plain_dt72_centred_g05":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.72, sim_mode="tfidf")
                pf_all[idx] = apply_centred_logit_residual(base_probs[idx], cids, gamma=0.50, kappa=3.0)
                purities.append(_purity(cids, sub_p))
            elif dec == "plain_dt72_centred_g08":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.72, sim_mode="tfidf")
                pf_all[idx] = apply_centred_logit_residual(base_probs[idx], cids, gamma=0.80, kappa=2.0)
                purities.append(_purity(cids, sub_p))
            elif dec == "plain_dt78_centred_g08":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.78, sim_mode="tfidf")
                pf_all[idx] = apply_centred_logit_residual(base_probs[idx], cids, gamma=0.80, kappa=2.0)
                purities.append(_purity(cids, sub_p))
            elif dec == "plain_dt72_soft_sink35":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.72, sim_mode="tfidf")
                pf_all[idx] = apply_damped_sinkhorn(base_probs[idx], cids, alpha=0.35, tau=0.85, slack=1.15, one_sided=True, n_iters=20, min_cluster_size=2)
                purities.append(_purity(cids, sub_p))
            elif dec == "plain_dt72_sink_full":
                cids, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.72, sim_mode="tfidf")
                pf_all[idx] = apply_damped_sinkhorn(base_probs[idx], cids, alpha=0.85, tau=0.80, slack=1.02, one_sided=True, n_iters=25, min_cluster_size=2)
                purities.append(_purity(cids, sub_p))
        boot = paired_prompt_bootstrap(y, pids, base_pred_r1, pf_all.argmax(1), base_probs, pf_all, n_boot=3000)
        r1[dec] = {
            "bacc": boot["bacc_b"],
            "delta": boot["delta"],
            "p": boot["p_two_sided"],
            "ll": boot["ll_b"],
            "ll_delta": boot["ll_delta"],
            "purity": round(float(np.mean(purities)), 4),
        }

    # Regimes 2-5: Realistic unseen-test simulations (using all 150 prompts in one batch, 8 seeds each!)
    regimes = {
        "R2_partial_2_to_12": ("partial", 2, 12, 0.0),
        "R3_sparse_1_to_5": ("partial", 1, 5, 0.0),
        "R4_partial_plus_35pct_dupes": ("dupes", 2, 10, 0.35),
        "R5_pure_singletons_all_1": ("singletons", 1, 1, 0.0),
    }
    sim_out: dict[str, dict[str, Any]] = {}
    uniq_prompts = np.unique(pids)
    prompt_to_rows = {p: np.flatnonzero(pids == p) for p in uniq_prompts}

    for rname, (mode, lo, hi, dupe_rate) in regimes.items():
        per_dec_deltas = {d: [] for d in decoders}
        per_dec_lls = {d: [] for d in decoders}
        per_dec_pur = {d: [] for d in decoders}
        for seed in range(8):
            rng = np.random.default_rng(100 + seed)
            chosen_idx = []
            for p in uniq_prompts:
                rows = prompt_to_rows[p]
                k = int(rng.integers(lo, hi + 1)) if hi > lo else lo
                take = rng.choice(rows, size=min(k, len(rows)), replace=False).tolist()
                if mode == "dupes" and len(take) >= 2:
                    # Simulate repeated same-model responses on same topic (draw extra copies of existing classes in cluster)
                    n_extra = int(round(len(take) * dupe_rate))
                    for _ in range(n_extra):
                        take.append(int(rng.choice(take)))
                chosen_idx.extend(take)
            idx = np.array(chosen_idx, dtype=np.int64)
            sub_t = [texts[i] for i in idx]
            sub_y = y[idx]
            sub_p = pids[idx]
            sub_pr = base_probs[idx]
            # Precompute clusters once per sim_mode/dt for speed
            c_snn2, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.80, sim_mode="tfidf_snn2")
            c_p72, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.72, sim_mode="tfidf")
            c_p78, _ = cluster_passages_unsupervised(sub_t, distance_threshold=0.78, sim_mode="tfidf")

            b0 = float(balanced_accuracy_score(sub_y, sub_pr.argmax(1)))
            for dec in decoders:
                if dec == "base_none":
                    pf, pur = sub_pr, 1.0
                elif dec == "v4_snn2_sinkhorn":
                    pf = apply_damped_sinkhorn(sub_pr, c_snn2, alpha=1.0, tau=0.75, slack=1.0, one_sided=True, n_iters=25, min_cluster_size=3)
                    pur = _purity(c_snn2, sub_p)
                elif dec == "plain_dt72_centred_g05":
                    pf = apply_centred_logit_residual(sub_pr, c_p72, gamma=0.50, kappa=3.0)
                    pur = _purity(c_p72, sub_p)
                elif dec == "plain_dt72_centred_g08":
                    pf = apply_centred_logit_residual(sub_pr, c_p72, gamma=0.80, kappa=2.0)
                    pur = _purity(c_p72, sub_p)
                elif dec == "plain_dt78_centred_g08":
                    pf = apply_centred_logit_residual(sub_pr, c_p78, gamma=0.80, kappa=2.0)
                    pur = _purity(c_p78, sub_p)
                elif dec == "plain_dt72_soft_sink35":
                    pf = apply_damped_sinkhorn(sub_pr, c_p72, alpha=0.35, tau=0.85, slack=1.15, one_sided=True, n_iters=20, min_cluster_size=2)
                    pur = _purity(c_p72, sub_p)
                elif dec == "plain_dt72_sink_full":
                    pf = apply_damped_sinkhorn(sub_pr, c_p72, alpha=0.85, tau=0.80, slack=1.02, one_sided=True, n_iters=25, min_cluster_size=2)
                    pur = _purity(c_p72, sub_p)
                per_dec_deltas[dec].append(float(balanced_accuracy_score(sub_y, pf.argmax(1))) - b0)
                per_dec_lls[dec].append(float(log_loss(sub_y, pf, labels=list(range(NUM_CLASSES)))))
                per_dec_pur[dec].append(float(pur))
        sim_out[rname] = {
            dec: {
                "mean_delta": round(float(np.mean(per_dec_deltas[dec])), 5),
                "min_delta": round(float(np.min(per_dec_deltas[dec])), 5),
                "win_rate": round(float(np.mean([d > 0 for d in per_dec_deltas[dec]])), 2),
                "mean_ll": round(float(np.mean(per_dec_lls[dec])), 4),
                "mean_purity": round(float(np.mean(per_dec_pur[dec])), 4),
            }
            for dec in decoders
        }

    print(f"  {'Decoder':26s} | {'R1(18-pan) Δ':>12s} | {'R2(2-12) Δ':>10s} | {'R3(1-5) Δ':>10s} | {'R4(dupes) Δ':>11s} | {'R5(singl) Δ':>11s}", flush=True)
    for dec in decoders:
        print(
            f"  {dec:26s} | {r1[dec]['delta']:+12.4f} | "
            f"{sim_out['R2_partial_2_to_12'][dec]['mean_delta']:+10.4f} | "
            f"{sim_out['R3_sparse_1_to_5'][dec]['mean_delta']:+10.4f} | "
            f"{sim_out['R4_partial_plus_35pct_dupes'][dec]['mean_delta']:+11.4f} | "
            f"{sim_out['R5_pure_singletons_all_1'][dec]['mean_delta']:+11.4f}",
            flush=True,
        )
    return {"R1_complete_18": r1, "simulated_regimes": sim_out}


def run_exp_1b_stylo_centred_twin(folds_df: pd.DataFrame) -> dict[str, Any]:
    print("\n================ EXP 1B: CENTRED TWIN ON STYLOMETRIC FEATURES ([X, X - mean_C]) ================", flush=True)
    stylo_df = pd.read_parquet(PROCESSED_DIR / "stylo_train.parquet")
    cols = [c for c in stylo_df.columns if c != "id"]
    X = np.nan_to_num(stylo_df[cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()
    pids = folds_df["prompt_id"].to_numpy()
    texts = folds_df["text"].astype(str).tolist()

    # Build unsupervised plain-tfidf dt=0.72 clusters strictly per fold
    X_diff = np.zeros_like(X)
    for f in range(5):
        idx = np.flatnonzero(folds == f)
        cids, _ = cluster_passages_unsupervised([texts[i] for i in idx], distance_threshold=0.72, sim_mode="tfidf")
        for c in np.unique(cids):
            m = np.flatnonzero(cids == c)
            if len(m) >= 2:
                rows = idx[m]
                X_diff[rows] = X[rows] - X[rows].mean(axis=0, keepdims=True)

    # Train 5-fold LogisticRegression: (a) raw X, (b) [X, X_diff] evaluated on clustered test AND singleton test (X_diff=0!)
    oof_raw = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
    oof_twin_clustered = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)
    oof_twin_singleton = np.zeros((len(y), NUM_CLASSES), dtype=np.float64)

    for f in range(5):
        trn = folds != f
        val = folds == f
        sc1 = StandardScaler()
        Xtr1 = sc1.fit_transform(X[trn])
        Xva1 = sc1.transform(X[val])
        clf1 = LogisticRegression(C=0.25, max_iter=500)
        clf1.fit(Xtr1, y[trn])
        oof_raw[val] = clf1.predict_proba(Xva1)

        # Train twin head with 30% cluster-dropout so it handles singletons gracefully!
        rng = np.random.default_rng(42 + f)
        drop_mask = rng.random(trn.sum()) < 0.30
        Xtr_d = X_diff[trn].copy()
        Xtr_d[drop_mask] = 0.0
        sc2 = StandardScaler()
        Xtr2 = sc2.fit_transform(np.hstack([X[trn], Xtr_d]))
        Xva2_cl = sc2.transform(np.hstack([X[val], X_diff[val]]))
        Xva2_sg = sc2.transform(np.hstack([X[val], np.zeros_like(X_diff[val])]))
        clf2 = LogisticRegression(C=0.15, max_iter=500)
        clf2.fit(Xtr2, y[trn])
        oof_twin_clustered[val] = clf2.predict_proba(Xva2_cl)
        oof_twin_singleton[val] = clf2.predict_proba(Xva2_sg)

    boot_cl = paired_prompt_bootstrap(y, pids, oof_raw.argmax(1), oof_twin_clustered.argmax(1), oof_raw, oof_twin_clustered, n_boot=3000)
    boot_sg = paired_prompt_bootstrap(y, pids, oof_raw.argmax(1), oof_twin_singleton.argmax(1), oof_raw, oof_twin_singleton, n_boot=3000)
    print(f"  Stylo Raw vs Centred-Twin (clustered):  {boot_cl['bacc_a']:.5f} -> {boot_cl['bacc_b']:.5f} (Δ={boot_cl['delta']:+.5f}, p={boot_cl['p_two_sided']:.4f}, LLΔ={boot_cl['ll_delta']:+.4f})", flush=True)
    print(f"  Stylo Raw vs Centred-Twin (singletons): {boot_sg['bacc_a']:.5f} -> {boot_sg['bacc_b']:.5f} (Δ={boot_sg['delta']:+.5f}, p={boot_sg['p_two_sided']:.4f}, LLΔ={boot_sg['ll_delta']:+.4f})", flush=True)
    return {"clustered": boot_cl, "singleton_fallback": boot_sg}


_RE_QUOTES = re.compile(r'["“][^"”]{2,160}["”]')
_RE_TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|\d+(?:[.,:/-]\d+)*|[^\w\s]|\s+")


def quote_mask_text(text: str) -> str:
    return _RE_QUOTES.sub(" <Q> ", str(text))


def delexicalize_text(text: str) -> str:
    """Mask quoted spans, numbers, and non-function content words while preserving ALL punctuation,
    casing pattern, function words, and word-length buckets!"""
    s = _RE_QUOTES.sub(" <Q> ", str(text))
    toks = _RE_TOKEN.findall(s)
    out = []
    sent_start = True
    for tok in toks:
        if tok.isspace():
            out.append(" ")
            continue
        if tok[0].isdigit():
            out.append("<NUM>")
            sent_start = False
            continue
        if not tok[0].isalpha():
            out.append(tok)
            if tok in ".!?":
                sent_start = True
            continue
        low = tok.lower()
        if low in _FUNC_WORDS:
            out.append(tok)
        else:
            # Preserve capitalization type + length bucket + common suffix (pure syntax/morphology, zero topic!)
            cap = "C" if (tok[0].isupper() and not sent_start) else ("S" if tok[0].isupper() else "l")
            lb = "1" if len(tok) <= 4 else ("2" if len(tok) <= 8 else "3")
            suf = ""
            for end in ("ing", "ed", "ly", "tion", "ment", "ness", "ity", "ous", "ive", "al", "er", "s"):
                if len(low) > len(end) + 2 and low.endswith(end):
                    suf = "_" + end
                    break
            out.append(f"W{cap}{lb}{suf}")
        sent_start = False
    return "".join(out)


def run_exp_1c_delex(folds_df: pd.DataFrame, pv_df: pd.DataFrame, neural3_probs: np.ndarray) -> dict[str, Any]:
    print("\n================ EXP 1C: DELEXICALIZED & QUOTE-MASKED TF-IDF (21.6k CLEAN DEV10) ================", flush=True)
    dev10 = pd.read_parquet(PROCESSED_DIR / "pool_clean_v2_dev10.parquet")
    p_texts = dev10["text"].astype(str).tolist()
    p_y = dev10["label"].to_numpy(dtype=np.int64)
    t_texts = folds_df["text"].astype(str).tolist()
    t_y = folds_df["label"].to_numpy(dtype=np.int64)
    t_folds = folds_df["fold"].to_numpy()
    t_pids = folds_df["prompt_id"].to_numpy()
    pv_texts = pv_df["text"].astype(str).tolist()
    pv_y = pv_df["label"].to_numpy(dtype=np.int64)
    pv_pids = pv_df["prompt_id"].to_numpy()

    variants = {
        "raw": lambda xs: xs,
        "quote_masked": lambda xs: [quote_mask_text(x) for x in xs],
        "delex_syntax": lambda xs: [delexicalize_text(x) for x in xs],
    }

    oofs_host: dict[str, np.ndarray] = {}
    oofs_pv: dict[str, np.ndarray] = {}
    summary: dict[str, Any] = {}

    for vname, fn in variants.items():
        t0 = time.time()
        pt = fn(p_texts)
        tt = fn(t_texts)
        vt = fn(pv_texts)

        v_char = TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=200_000, sublinear_tf=True, lowercase=False, min_df=3, dtype=np.float32)
        v_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), max_features=180_000, sublinear_tf=True, lowercase=False, min_df=3, token_pattern=r"(?u)\b\w+\b|[^\w\s]", dtype=np.float32)
        Xp = hstack([v_char.fit_transform(pt), v_word.fit_transform(pt)]).tocsr()
        Xt = hstack([v_char.transform(tt), v_word.transform(tt)]).tocsr()
        Xv = hstack([v_char.transform(vt), v_word.transform(vt)]).tocsr()

        oof_h = np.zeros((len(t_y), NUM_CLASSES), dtype=np.float64)
        for f in range(5):
            trn = np.where(t_folds != f)[0]
            val = np.where(t_folds == f)[0]
            Xf = vstack([Xp, Xt[trn]]).tocsr()
            yf = np.concatenate([p_y, t_y[trn]])
            w_p = np.full(len(p_y), 0.70 / len(p_y))
            w_t = np.full(len(trn), 0.30 / len(trn))
            wf = np.concatenate([w_p, w_t])
            wf *= len(wf) / wf.sum()
            clf = SGDClassifier(loss="log_loss", penalty="l2", alpha=2e-6, max_iter=60, tol=1e-4, n_jobs=20, random_state=42)
            clf.fit(Xf, yf, sample_weight=wf)
            oof_h[val] = clf.predict_proba(Xt[val])

        clf_pv = SGDClassifier(loss="log_loss", penalty="l2", alpha=2e-6, max_iter=60, tol=1e-4, n_jobs=20, random_state=42)
        clf_pv.fit(Xp, p_y)
        pv_p = clf_pv.predict_proba(Xv)

        h_cal, _ = calibrate_probs_nested(oof_h, t_y, t_folds)
        pv_cal, _ = calibrate_probs_nested(pv_p, pv_y, pv_df["fold"].to_numpy())
        oofs_host[vname] = h_cal
        oofs_pv[vname] = pv_cal

        # Check blend lift when added (weight 0.15) to our 3-model Full-307k Neural ensemble!
        blend_p = _normalize_probs(softmax(0.85 * np.log(neural3_probs) + 0.15 * np.log(h_cal), axis=1))
        boot_blend = paired_prompt_bootstrap(t_y, t_pids, neural3_probs.argmax(1), blend_p.argmax(1), neural3_probs, blend_p, n_boot=3000)

        summary[vname] = {
            "elapsed_s": round(time.time() - t0, 1),
            "host_bacc": round(float(balanced_accuracy_score(t_y, h_cal.argmax(1))), 5),
            "host_cal_ll": round(float(log_loss(t_y, h_cal, labels=list(range(NUM_CLASSES)))), 5),
            "pv_bacc": round(float(balanced_accuracy_score(pv_y, pv_cal.argmax(1))), 5),
            "pv_cal_ll": round(float(log_loss(pv_y, pv_cal, labels=list(range(NUM_CLASSES)))), 5),
            "blend_on_neural3_delta": boot_blend["delta"],
            "blend_on_neural3_p": boot_blend["p_two_sided"],
            "blend_on_neural3_ll_delta": boot_blend["ll_delta"],
        }
        print(
            f"  {vname:14s} ({summary[vname]['elapsed_s']:4.1f}s) | Host={summary[vname]['host_bacc']:.5f} (LL {summary[vname]['host_cal_ll']:.4f}) | "
            f"PV={summary[vname]['pv_bacc']:.5f} (LL {summary[vname]['pv_cal_ll']:.4f}) | "
            f"+15% on Neural3: Δ={boot_blend['delta']:+.5f} (p={boot_blend['p_two_sided']:.3f}, LLΔ={boot_blend['ll_delta']:+.4f})",
            flush=True,
        )

    # Also test Raw + Delex combo
    combo_h = _normalize_probs(softmax(0.65 * np.log(oofs_host["raw"]) + 0.35 * np.log(oofs_host["delex_syntax"]), axis=1))
    combo_pv = _normalize_probs(softmax(0.65 * np.log(oofs_pv["raw"]) + 0.35 * np.log(oofs_pv["delex_syntax"]), axis=1))
    b_h = paired_prompt_bootstrap(t_y, t_pids, oofs_host["raw"].argmax(1), combo_h.argmax(1), oofs_host["raw"], combo_h, n_boot=3000)
    b_pv = paired_prompt_bootstrap(pv_y, pv_pids, oofs_pv["raw"].argmax(1), combo_pv.argmax(1), oofs_pv["raw"], combo_pv, n_boot=3000)
    summary["raw_plus_delex_vs_raw"] = {"host": b_h, "panel_val": b_pv}
    print(
        f"  Raw+Delex vs Raw | Host Δ={b_h['delta']:+.5f} (p={b_h['p_two_sided']:.4f}, LLΔ={b_h['ll_delta']:+.4f}) | "
        f"PV Δ={b_pv['delta']:+.5f} (p={b_pv['p_two_sided']:.4f}, LLΔ={b_pv['ll_delta']:+.4f})",
        flush=True,
    )
    return summary


def main() -> None:
    t0 = time.time()
    from ntl.folds import load_folds

    folds_df = load_folds()
    pv_df = load_panel_val()
    y = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy()

    # Load our 3 completed Full-307k neural models (pure per-passage baseline = 0.62903)
    cal = {}
    for k, n in [("mb", "enc_modernbert_full307k"), ("llama", "llm_llama32_1b_full307k"), ("gemma", "llm_gemma3_1b_full307k")]:
        p = np.load(OOF_DIR / n / "oof_probs.npy")
        cal[k], _ = calibrate_probs_nested(p, y, folds)
    neural3 = _normalize_probs(softmax((np.log(cal["mb"]) + 1.2 * np.log(cal["llama"]) + 1.2 * np.log(cal["gemma"])) / 3.4, axis=1))
    print(f"Base 3-Model Full307k Neural OOF: bacc={balanced_accuracy_score(y, neural3.argmax(1)):.5f} ll={log_loss(y, neural3, labels=list(range(NUM_CLASSES))):.4f}", flush=True)

    res = {
        "exp_1a_centred_twin_logits": run_exp_1a(folds_df, neural3),
        "exp_1b_stylo_centred_twin": run_exp_1b_stylo_centred_twin(folds_df),
        "exp_1c_delex_tfidf": run_exp_1c_delex(folds_df, pv_df, neural3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n=== STEP 1 COMPLETE in {time.time() - t0:.1f}s -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
