"""Upgraded structured meta-stacker, sibling-specialist fusion, and shared-parameter rerankers.

Automatically discovers all non-ensemble (non-``ens_*``) OOFs in ``OOF_DIR`` so it can be
re-run in seconds whenever new base models (e.g., Gemma-3-1B, Llama-3.2-1B, 27B LLMs) finish.
All calibration, weight fitting, hyperparameter tuning, and evaluation are strictly nested 5-fold CV.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from .config import FAMILY_MAP, MODELS, NUM_CLASSES, OOF_DIR, PROCESSED_DIR
from .eval import MODEL_IDX_TO_FAM_IDX, _normalize_probs, evaluate_oof, load_all_oofs
from .folds import load_folds
from .postprocess import SharedConditionalLogit, SharedResidualMLP, _fit_temperature

SPECIALISTS_DIR = PROCESSED_DIR / "specialists"
NUM_FAMILIES = int(MODEL_IDX_TO_FAM_IDX.max()) + 1

DEFAULT_SPECIALIST_CLUSTERS: dict[str, list[str]] = {
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "gemflash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "claude_glm": [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
        "glm-5.3",
        "glm-5.3-flash",
    ],
}


# ---------------------------------------------------------------------------
# OOF Loading & Fast Nested Calibration
# ---------------------------------------------------------------------------

def discover_base_oofs(
    exclude_prefixes: tuple[str, ...] = ("ens_",),
    exclude_names: set[str] | None = None,
) -> tuple[list[str], list[np.ndarray], dict[str, dict[str, Any]]]:
    """Load all base OOF probability matrices from OOF_DIR, sorted by balanced accuracy."""
    all_oofs = load_all_oofs()
    excl = exclude_names or set()
    items = []
    for name, (probs, metrics) in all_oofs.items():
        if any(name.startswith(p) for p in exclude_prefixes):
            continue
        if name in excl:
            continue
        items.append((float(metrics.get("balanced_accuracy", 0.0)), name, _normalize_probs(probs), metrics))
    items.sort(key=lambda x: -x[0])
    names = [x[1] for x in items]
    probs_list = [x[2] for x in items]
    meta_dict = {x[1]: x[3] for x in items}
    return names, probs_list, meta_dict


def load_specialist_oofs(
    specialists_dir: Path = SPECIALISTS_DIR,
) -> dict[str, dict[str, Any]]:
    """Load per-cluster sibling specialist OOFs and optional component OOFs."""
    out: dict[str, dict[str, Any]] = {}
    if not specialists_dir.exists():
        return out
    for cname, mnames in DEFAULT_SPECIALIST_CLUSTERS.items():
        pfile = specialists_dir / f"{cname}_oof.npy"
        if not pfile.exists():
            continue
        g_ids = [MODELS.index(m) for m in mnames]
        entry: dict[str, Any] = {
            "oof": _normalize_probs_k(np.load(pfile), len(g_ids)),
            "global_ids": g_ids,
            "models": mnames,
            "components": {},
        }
        cfile = specialists_dir / f"{cname}_components.npz"
        if cfile.exists():
            data = np.load(cfile)
            for k in ("sgd", "nbsvm", "lgbm"):
                if k in data:
                    entry["components"][k] = _normalize_probs_k(data[k], len(g_ids))
        out[cname] = entry
    return out


def _normalize_probs_k(probs: np.ndarray, k: int) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    assert p.ndim == 2 and p.shape[1] == k, f"Expected (N, {k}), got {p.shape}"
    p = np.clip(p, 1e-12, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _fit_temp_k(logits: np.ndarray, y: np.ndarray) -> float:
    """Fast analytic-gradient temperature calibration for arbitrary K classes."""
    n = len(y)
    rows = np.arange(n)

    def obj(u: np.ndarray) -> tuple[float, np.ndarray]:
        inv_t = float(np.exp(-u[0]))
        z = logits * inv_t
        lsm = log_softmax(z, axis=1)
        p = np.exp(lsm)
        nll = -float(lsm[rows, y].mean())
        exp_l = (p * logits).sum(axis=1)
        grad = -inv_t * float((exp_l - logits[rows, y]).mean())
        return nll, np.array([grad], dtype=np.float64)

    res = minimize(obj, x0=np.array([0.0]), jac=True, method="L-BFGS-B", bounds=[(-2.5, 2.5)])
    return float(np.exp(res.x[0]))


def _calibrate_log_stack(
    probs_list: list[np.ndarray],
    trn_mask: np.ndarray,
    val_mask: np.ndarray,
    y: np.ndarray,
    prob_floor: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-model temperature strictly on trn_mask, return centered log-probs (M, N, C)."""
    m_cnt = len(probs_list)
    n_trn = int(trn_mask.sum())
    n_val = int(val_mask.sum())
    L_trn = np.empty((m_cnt, n_trn, NUM_CLASSES), dtype=np.float64)
    L_val = np.empty((m_cnt, n_val, NUM_CLASSES), dtype=np.float64)
    temps = np.empty(m_cnt, dtype=np.float64)

    for i, p in enumerate(probs_list):
        t = _fit_temperature(p[trn_mask], y[trn_mask])
        temps[i] = t
        pt = softmax(np.log(p[trn_mask]) / t, axis=1)
        pv = softmax(np.log(p[val_mask]) / t, axis=1)
        if prob_floor > 0.0:
            pt = (1.0 - prob_floor) * pt + (prob_floor / NUM_CLASSES)
            pv = (1.0 - prob_floor) * pv + (prob_floor / NUM_CLASSES)
        lt = np.log(np.clip(pt, 1e-12, 1.0))
        lv = np.log(np.clip(pv, 1e-12, 1.0))
        L_trn[i] = lt - lt.mean(axis=1, keepdims=True)
        L_val[i] = lv - lv.mean(axis=1, keepdims=True)
    return L_trn, L_val, temps


# ---------------------------------------------------------------------------
# 1. Fast Analytic-Gradient Simple Nested Log-Odds Blend
# ---------------------------------------------------------------------------

def _solve_simplex_log_blend(L: np.ndarray, y: np.ndarray, l2_theta: float = 0.0) -> np.ndarray:
    """Exact L-BFGS-B simplex log-odds blend matching ntl.eval.fit_nested_blend(mode='log')."""
    M, N, C = L.shape
    rows = np.arange(N)
    L_flat = np.ascontiguousarray(L.reshape(M, N * C))

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = softmax(theta)
        logits = (w @ L_flat).reshape(N, C)
        lsm = log_softmax(logits, axis=1)
        p = np.exp(lsm)
        nll = -float(lsm[rows, y].mean())
        reg = 0.5 * l2_theta * float(np.dot(theta, theta)) / N
        diff = p
        diff[rows, y] -= 1.0
        diff /= N
        gw = L_flat @ diff.ravel()
        gtheta = w * (gw - float(np.dot(w, gw))) + (l2_theta / N) * theta
        return nll + reg, gtheta

    res = minimize(loss_and_grad, x0=np.zeros(M), jac=True, method="L-BFGS-B")
    return softmax(res.x)


def fit_simple_log_odds_blend(
    names: list[str],
    probs_list: list[np.ndarray],
    df: pd.DataFrame,
    l2_theta: float = 0.0,
) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    """Fast exact-gradient nested 5-fold simplex log-odds blend."""
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    fold_w = []

    for f in sorted(np.unique(folds)):
        trn = folds != f
        val = folds == f
        L_trn, L_val, _ = _calibrate_log_stack(probs_list, trn, val, y, prob_floor=0.0)
        w = _solve_simplex_log_blend(L_trn, y[trn], l2_theta=l2_theta)
        fold_w.append(w)
        oof[val] = _normalize_probs(softmax(np.tensordot(w, L_val, axes=([0], [0])), axis=1))

    mean_w = np.mean(fold_w, axis=0)
    w_dict = {n: round(float(w), 4) for n, w in zip(names, mean_w)}
    return oof, w_dict, evaluate_oof(oof, df=df)


# ---------------------------------------------------------------------------
# 2. Structured Length-Conditioned & Family-Aware Log-Odds Blend
# ---------------------------------------------------------------------------

def _solve_structured_blend(
    L: np.ndarray,
    z_len: np.ndarray,
    y: np.ndarray,
    reg_w0: float = 1.0,
    reg_len: float = 10.0,
    reg_fam: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fit non-negative w0_m + length slope w1_m*z_len + optional per-family offset w_fam[m, fam].

    Uses BLAS matrix-vector products (@) with exact analytic gradients via L-BFGS-B.
    """
    M, N, C = L.shape
    rows = np.arange(N)
    use_fam = reg_fam is not None
    L_flat = np.ascontiguousarray(L.reshape(M, N * C))
    L_len_flat = np.ascontiguousarray((L * z_len[None, :, None]).reshape(M, N * C))

    n_params = 2 * M + (M * NUM_FAMILIES if use_fam else 0)
    x0 = np.zeros(n_params, dtype=np.float64)
    x0[:M] = 1.0 / M
    bounds = [(0.0, 5.0)] * M + [(-2.0, 2.0)] * M + ([(-1.5, 1.5)] * (M * NUM_FAMILIES) if use_fam else [])

    # Pre-slice per-family contiguous (M, N * C_f) blocks for fast BLAS dgemv
    fam_class_idx = [np.flatnonzero(MODEL_IDX_TO_FAM_IDX == fi) for fi in range(NUM_FAMILIES)]
    L_fam_flats = [np.ascontiguousarray(L[:, :, cidx].reshape(M, N * len(cidx))) for cidx in fam_class_idx] if use_fam else []

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w0 = theta[:M]
        w1 = theta[M : 2 * M]
        logits = (w0 @ L_flat + w1 @ L_len_flat).reshape(N, C)
        if use_fam:
            wf = theta[2 * M :].reshape(M, NUM_FAMILIES)
            for fi, cidx in enumerate(fam_class_idx):
                logits[:, cidx] += (wf[:, fi] @ L_fam_flats[fi]).reshape(N, len(cidx))

        lsm = log_softmax(logits, axis=1)
        p = np.exp(lsm)
        nll = -float(lsm[rows, y].mean())
        reg = (0.5 * reg_w0 * float(np.dot(w0, w0)) + 0.5 * reg_len * float(np.dot(w1, w1))) / N
        if use_fam:
            reg += 0.5 * float(reg_fam) * float(np.sum(wf * wf)) / N

        diff = p
        diff[rows, y] -= 1.0
        diff /= N
        diff_flat = diff.ravel()

        gw0 = L_flat @ diff_flat + (reg_w0 / N) * w0
        gw1 = L_len_flat @ diff_flat + (reg_len / N) * w1
        if use_fam:
            gwf = np.empty((M, NUM_FAMILIES), dtype=np.float64)
            for fi, cidx in enumerate(fam_class_idx):
                gwf[:, fi] = L_fam_flats[fi] @ diff[:, cidx].ravel()
            gwf += (float(reg_fam) / N) * wf
            grad = np.concatenate([gw0, gw1, gwf.ravel()])
        else:
            grad = np.concatenate([gw0, gw1])
        return nll + reg, grad

    res = minimize(
        loss_and_grad,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 150, "ftol": 1e-7},
    )
    w0 = res.x[:M]
    w1 = res.x[M : 2 * M]
    wf = res.x[2 * M :].reshape(M, NUM_FAMILIES) if use_fam else None
    return w0, w1, wf


def _predict_structured_blend(
    L: np.ndarray,
    z_len: np.ndarray,
    w0: np.ndarray,
    w1: np.ndarray,
    wf: np.ndarray | None,
) -> np.ndarray:
    M, N, C = L.shape
    L_flat = L.reshape(M, N * C)
    logits = (w0 @ L_flat + (w1 @ (L * z_len[None, :, None]).reshape(M, N * C))).reshape(N, C)
    if wf is not None:
        for fi in range(NUM_FAMILIES):
            cidx = np.flatnonzero(MODEL_IDX_TO_FAM_IDX == fi)
            logits[:, cidx] += (wf[:, fi] @ L[:, :, cidx].reshape(M, N * len(cidx))).reshape(N, len(cidx))
    return _normalize_probs(softmax(logits, axis=1))


def fit_structured_blend(
    names: list[str],
    probs_list: list[np.ndarray],
    df: pd.DataFrame,
    allow_family: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Nested 5-fold CV for length-conditioned + optional family-aware L2-regularized log-odds blend.

    Hyperparameters (reg_w0, reg_len, reg_fam, prob_floor) are tuned strictly via inner 4-fold CV.
    """
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    log_words = np.log1p(df["words"].to_numpy(dtype=np.float64))
    unique_folds = sorted(np.unique(folds))
    fold_idx = {int(f): np.flatnonzero(folds == f) for f in unique_folds}

    # Compact, well-motivated grid (inner 4-fold CV selects best log-loss)
    reg_w0_grid = [0.5, 2.0, 8.0]
    reg_len_grid = [15.0, 60.0, 250.0]
    reg_fam_grid: list[float | None] = [None, 25.0, 80.0] if allow_family else [None]
    floor_grid = [0.0, 0.006]

    oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    chosen_cfgs: list[dict[str, Any]] = []
    w0_list: list[np.ndarray] = []
    w1_list: list[np.ndarray] = []
    wf_list: list[np.ndarray] = []

    for f in unique_folds:
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]
        trn_mask = folds != f
        val_mask = folds == f

        # Precompute inner-fold calibrated stacks for each prob_floor
        inner_cache: dict[float, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for pf in floor_grid:
            splits = []
            for vf in trn_folds:
                it_mask = trn_mask & (folds != vf)
                iv_mask = folds == vf
                mu = float(log_words[it_mask].mean())
                sd = float(max(log_words[it_mask].std(), 1e-6))
                z_it = np.clip((log_words[it_mask] - mu) / sd, -2.5, 2.5)
                z_iv = np.clip((log_words[iv_mask] - mu) / sd, -2.5, 2.5)
                L_it, L_iv, _ = _calibrate_log_stack(probs_list, it_mask, iv_mask, y, prob_floor=pf)
                splits.append((L_it, L_iv, z_it, z_iv, y[it_mask], y[iv_mask]))
            inner_cache[pf] = splits

        best_ll = float("inf")
        best_cfg = (2.0, 60.0, None, 0.0)
        for pf in floor_grid:
            splits = inner_cache[pf]
            for rw in reg_w0_grid:
                for rl in reg_len_grid:
                    for rf in reg_fam_grid:
                        in_probs, in_y = [], []
                        for L_it, L_iv, z_it, z_iv, y_it, y_iv in splits:
                            w0, w1, wf = _solve_structured_blend(L_it, z_it, y_it, reg_w0=rw, reg_len=rl, reg_fam=rf)
                            in_probs.append(_predict_structured_blend(L_iv, z_iv, w0, w1, wf))
                            in_y.append(y_iv)
                        ll = float(log_loss(np.concatenate(in_y), np.vstack(in_probs), labels=list(range(NUM_CLASSES))))
                        if ll < best_ll:
                            best_ll = ll
                            best_cfg = (rw, rl, rf, pf)

        rw, rl, rf, pf = best_cfg
        chosen_cfgs.append({"reg_w0": rw, "reg_len": rl, "reg_fam": rf, "prob_floor": pf, "inner_ll": round(best_ll, 5)})

        mu = float(log_words[trn_mask].mean())
        sd = float(max(log_words[trn_mask].std(), 1e-6))
        z_tr = np.clip((log_words[trn_mask] - mu) / sd, -2.5, 2.5)
        z_va = np.clip((log_words[val_mask] - mu) / sd, -2.5, 2.5)
        L_tr, L_va, _ = _calibrate_log_stack(probs_list, trn_mask, val_mask, y, prob_floor=pf)
        w0, w1, wf = _solve_structured_blend(L_tr, z_tr, y[trn_mask], reg_w0=rw, reg_len=rl, reg_fam=rf)
        oof[val_mask] = _predict_structured_blend(L_va, z_va, w0, w1, wf)
        w0_list.append(w0)
        w1_list.append(w1)
        if wf is not None:
            wf_list.append(wf)

    mean_w0 = np.mean(w0_list, axis=0)
    mean_w1 = np.mean(w1_list, axis=0)
    info: dict[str, Any] = {
        "allow_family": allow_family,
        "chosen_cfgs_per_fold": chosen_cfgs,
        "mean_base_weights": {n: round(float(w), 4) for n, w in zip(names, mean_w0) if abs(w) >= 0.005},
        "mean_length_slopes": {n: round(float(w), 4) for n, w in zip(names, mean_w1) if abs(w) >= 0.005},
        "metrics": evaluate_oof(oof, df=df),
    }
    return oof, info


# ---------------------------------------------------------------------------
# 3. Sibling-Specialist Fusion on Top of the Full Neural+CPU Ensemble
# ---------------------------------------------------------------------------

def fuse_sibling_specialists(
    base_probs: np.ndarray,
    df: pd.DataFrame,
    specialists: dict[str, dict[str, Any]] | None = None,
    use_components: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fuse per-cluster sibling specialists onto the full Neural+CPU ensemble strictly out-of-fold.

    Preserves the full ensemble's between-cluster probability mass while sharpening within-cluster
    sibling discrimination via temperature-calibrated log-odds fusion (tuned strictly on training folds).
    """
    if specialists is None:
        specialists = load_specialist_oofs()
    base_p = _normalize_probs(base_probs)
    if not specialists:
        return base_p, {"warning": "No specialists found", "metrics": evaluate_oof(base_p, df=df)}

    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    oof_out = base_p.copy()
    alpha_grid = np.linspace(0.0, 1.0, 41)
    fold_info: dict[str, list[dict[str, Any]]] = {c: [] for c in specialists}

    for f in sorted(np.unique(folds)):
        trn_all = np.flatnonzero(folds != f)
        val_all = np.flatnonzero(folds == f)
        p_val = base_p[val_all].copy()

        for cname, sdata in specialists.items():
            g_ids = sdata["global_ids"]
            K = len(g_ids)
            id_to_loc = {g: i for i, g in enumerate(g_ids)}

            trn_c = trn_all[np.isin(y[trn_all], g_ids)]
            y_loc = np.array([id_to_loc[int(g)] for g in y[trn_c]], dtype=np.int64)

            q_base_trn = _normalize_probs_k(base_p[trn_c][:, g_ids], K)
            lp_base_trn = np.log(q_base_trn)
            t_base = _fit_temp_k(lp_base_trn, y_loc)
            cal_base_trn = lp_base_trn / t_base

            q_base_val = _normalize_probs_k(p_val[:, g_ids], K)
            cal_base_val = np.log(q_base_val) / t_base

            # Candidate 1: saved specialist blend
            spec_p = sdata["oof"]
            lp_spec_trn = np.log(_normalize_probs_k(spec_p[trn_c], K))
            t_spec = _fit_temp_k(lp_spec_trn, y_loc)
            cal_spec_trn = lp_spec_trn / t_spec
            cal_spec_val = np.log(_normalize_probs_k(spec_p[val_all], K)) / t_spec

            best_alpha = 0.0
            best_ll = float("inf")
            for alpha in alpha_grid:
                comb = (1.0 - alpha) * cal_base_trn + alpha * cal_spec_trn
                ll = float(log_loss(y_loc, softmax(comb, axis=1), labels=list(range(K))))
                if ll < best_ll:
                    best_ll = ll
                    best_alpha = float(alpha)

            # Candidate 2 (optional): L2-regularized convex blend of [base, sgd, nbsvm, lgbm]
            chosen_mode = "blend"
            q_ref_val = softmax((1.0 - best_alpha) * cal_base_val + best_alpha * cal_spec_val, axis=1)
            comp_weights_dict: dict[str, float] | None = None

            if use_components and sdata.get("components"):
                comp_names = sorted(sdata["components"].keys())
                comp_trns = [cal_base_trn]
                comp_vals = [cal_base_val]
                for cn in comp_names:
                    cp = sdata["components"][cn]
                    lp_ct = np.log(_normalize_probs_k(cp[trn_c], K))
                    tc = _fit_temp_k(lp_ct, y_loc)
                    comp_trns.append(lp_ct / tc)
                    comp_vals.append(np.log(_normalize_probs_k(cp[val_all], K)) / tc)
                L_c_trn = np.stack(comp_trns, axis=0)
                L_c_val = np.stack(comp_vals, axis=0)
                # Inner 4-fold check on trn_c so we only use component fusion if it beats scalar alpha
                inner_folds_c = folds[trn_c]
                u_if = sorted(np.unique(inner_folds_c))
                ll_scalar_in, ll_comp_in = [], []
                for vf in u_if:
                    im = inner_folds_c != vf
                    vm = inner_folds_c == vf
                    # scalar alpha inner
                    ba, bl = 0.0, float("inf")
                    for a in alpha_grid:
                        ll_a = float(log_loss(y_loc[im], softmax((1.0 - a) * cal_base_trn[im] + a * cal_spec_trn[im], axis=1), labels=list(range(K))))
                        if ll_a < bl:
                            bl, ba = ll_a, float(a)
                    ll_scalar_in.append(float(log_loss(y_loc[vm], softmax((1.0 - ba) * cal_base_trn[vm] + ba * cal_spec_trn[vm], axis=1), labels=list(range(K)))))
                    # component simplex inner
                    wc_in = _solve_simplex_log_blend(L_c_trn[:, im, :], y_loc[im], l2_theta=2.0)
                    ll_comp_in.append(float(log_loss(y_loc[vm], softmax(np.tensordot(wc_in, L_c_trn[:, vm, :], axes=([0], [0])), axis=1), labels=list(range(K)))))
                if float(np.mean(ll_comp_in)) + 1e-4 < float(np.mean(ll_scalar_in)):
                    wc = _solve_simplex_log_blend(L_c_trn, y_loc, l2_theta=2.0)
                    q_ref_val = softmax(np.tensordot(wc, L_c_val, axes=([0], [0])), axis=1)
                    chosen_mode = "components"
                    comp_weights_dict = {nm: round(float(v), 4) for nm, v in zip(["base"] + comp_names, wc)}

            mass = p_val[:, g_ids].sum(axis=1, keepdims=True)
            p_val[:, g_ids] = mass * q_ref_val
            fold_info[cname].append(
                {
                    "fold": int(f),
                    "mode": chosen_mode,
                    "alpha": round(best_alpha, 4),
                    "t_base": round(t_base, 4),
                    "t_spec": round(t_spec, 4),
                    "comp_weights": comp_weights_dict,
                }
            )

        oof_out[val_all] = _normalize_probs(p_val)

    summary = {
        "per_cluster_folds": fold_info,
        "mean_alphas": {c: round(float(np.mean([x["alpha"] for x in v])), 4) for c, v in fold_info.items()},
        "metrics": evaluate_oof(oof_out, df=df),
    }
    return oof_out, summary


# ---------------------------------------------------------------------------
# 4. Per-Class Shared-Parameter Meta Rerankers (Logit, Residual MLP, Softmax LGBM)
# ---------------------------------------------------------------------------

def _classify_model_group(name: str) -> str:
    if name.startswith("llm_"):
        return "neural_llm"
    if name.startswith("enc_"):
        return "neural_enc"
    if name.startswith("cls_specialist"):
        return "specialist"
    if name.startswith("cls_tfidf_") and ("fullpool" in name):
        return "tfidf_fullpool"
    if name.startswith("cls_stylo_") and ("fullpool" in name):
        return "stylo_fullpool"
    if name.startswith("ppl_"):
        return "ppl"
    return "other_classical"


def _load_compact_passage_context(df: pd.DataFrame) -> np.ndarray:
    """Load a tiny set of high-signal passage-level scalar context features (length + stylo/ppl)."""
    cols: list[np.ndarray] = [
        np.log1p(df["words"].to_numpy(dtype=np.float64)),
    ]
    ids = df["id"].to_numpy()

    stylo_path = PROCESSED_DIR / "stylo_train.parquet"
    if stylo_path.exists():
        st = pd.read_parquet(stylo_path)
        if len(st) == len(df) and (st["id"].to_numpy() == ids).all():
            for cname in ("em_dash_per100w", "punct_per100c", "commas_per_sent", "words_per_sent_mean"):
                if cname in st.columns:
                    vals = np.nan_to_num(st[cname].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                    cols.append(np.log1p(np.maximum(vals, 0.0)))

    ppl_path = PROCESSED_DIR / "ppl_train.parquet"
    if ppl_path.exists():
        pp = pd.read_parquet(ppl_path)
        if len(pp) == len(df) and (pp["id"].to_numpy() == ids).all():
            for cname in ("gemma3_it_bpb_ent", "qwen3_base_nll_mean", "llama32_inst_ent_std"):
                if cname in pp.columns:
                    vals = np.nan_to_num(pp[cname].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
                    cols.append(vals)

    return np.column_stack(cols)  # (N, K_ctx)


def _row_margins_and_ranks(L: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n, C = L.shape
    top2 = np.argpartition(-L, kth=1, axis=1)[:, :2]
    rows = np.arange(n)
    best_c = np.where(L[rows, top2[:, 0]] >= L[rows, top2[:, 1]], top2[:, 0], top2[:, 1])
    sec_c = np.where(best_c == top2[:, 0], top2[:, 1], top2[:, 0])
    max_v = L[rows, best_c][:, None]
    sec_v = L[rows, sec_c][:, None]
    is_best = np.zeros((n, C), dtype=bool)
    is_best[rows, best_c] = True
    margin = L - np.where(is_best, sec_v, max_v)
    order = np.argsort(L, axis=1)
    ranks = np.empty_like(L)
    ranks[rows[:, None], order] = np.linspace(-0.5, 0.5, C)[None, :]
    return margin, ranks


def _build_shared_meta_features_for_split(
    names: list[str],
    probs_list: list[np.ndarray],
    ens_probs: np.ndarray,
    specialists: dict[str, dict[str, Any]],
    ctx_raw: np.ndarray,
    trn_mask: np.ndarray,
    val_mask: np.ndarray,
    y: np.ndarray,
    top_k_models: int = 10,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (N_trn, 18, F) and (N_val, 18, F) shared-parameter candidate features strictly from trn_mask."""
    L_trn, L_val, _ = _calibrate_log_stack(probs_list, trn_mask, val_mask, y, prob_floor=0.005)
    P_trn = softmax(L_trn, axis=2)
    P_val = softmax(L_val, axis=2)

    # Calibrate ensemble probs on trn_mask
    t_ens = _fit_temperature(ens_probs[trn_mask], y[trn_mask])
    p_ens_tr = softmax(np.log(_normalize_probs(ens_probs[trn_mask])) / t_ens, axis=1)
    p_ens_va = softmax(np.log(_normalize_probs(ens_probs[val_mask])) / t_ens, axis=1)
    l_ens_tr = np.log(np.clip(p_ens_tr, 1e-12, 1.0))
    l_ens_tr -= l_ens_tr.mean(axis=1, keepdims=True)
    l_ens_va = np.log(np.clip(p_ens_va, 1e-12, 1.0))
    l_ens_va -= l_ens_va.mean(axis=1, keepdims=True)

    # Rank base models strictly on trn_mask log-loss (zero validation peeking!)
    model_lls = [
        float(log_loss(y[trn_mask], P_trn[m], labels=list(range(NUM_CLASSES))))
        for m in range(len(names))
    ]
    top_idx = np.argsort(model_lls)[: min(top_k_models, len(names))]

    # Standardize passage context scalars strictly on trn_mask
    mu_c = ctx_raw[trn_mask].mean(axis=0)
    sd_c = np.maximum(ctx_raw[trn_mask].std(axis=0), 1e-6)
    ctx_tr = np.clip((ctx_raw[trn_mask] - mu_c) / sd_c, -3.0, 3.0)
    ctx_va = np.clip((ctx_raw[val_mask] - mu_c) / sd_c, -3.0, 3.0)

    # Pre-calibrate specialist conditional log-probs on trn_mask
    spec_tr = np.zeros((int(trn_mask.sum()), NUM_CLASSES), dtype=np.float64)
    spec_va = np.zeros((int(val_mask.sum()), NUM_CLASSES), dtype=np.float64)
    in_spec_mask = np.zeros(NUM_CLASSES, dtype=np.float64)
    cluster_mass_tr = np.zeros_like(spec_tr)
    cluster_mass_va = np.zeros_like(spec_va)

    trn_indices = np.flatnonzero(trn_mask)
    val_indices = np.flatnonzero(val_mask)
    for cname, sdata in specialists.items():
        g_ids = sdata["global_ids"]
        K = len(g_ids)
        id_to_loc = {g: i for i, g in enumerate(g_ids)}
        trn_c_rel = np.flatnonzero(np.isin(y[trn_mask], g_ids))
        y_loc = np.array([id_to_loc[int(y[trn_indices[i]])] for i in trn_c_rel], dtype=np.int64)
        sp_all = sdata["oof"]
        lp_tr = np.log(_normalize_probs_k(sp_all[trn_indices], K))
        lp_va = np.log(_normalize_probs_k(sp_all[val_indices], K))
        ts = _fit_temp_k(lp_tr[trn_c_rel], y_loc)
        c_tr = lp_tr / ts
        c_tr -= c_tr.mean(axis=1, keepdims=True)
        c_va = lp_va / ts
        c_va -= c_va.mean(axis=1, keepdims=True)
        spec_tr[:, g_ids] = c_tr
        spec_va[:, g_ids] = c_va
        in_spec_mask[g_ids] = 1.0
        m_tr = p_ens_tr[:, g_ids].sum(axis=1, keepdims=True)
        m_va = p_ens_va[:, g_ids].sum(axis=1, keepdims=True)
        cluster_mass_tr[:, g_ids] = m_tr
        cluster_mass_va[:, g_ids] = m_va

    # Group indices
    groups_map: dict[str, list[int]] = {}
    for i, nm in enumerate(names):
        g = _classify_model_group(nm)
        groups_map.setdefault(g, []).append(i)
    # Merge neural_llm + neural_enc into a combined neural group too
    neural_ids = groups_map.get("neural_llm", []) + groups_map.get("neural_enc", [])
    if neural_ids:
        groups_map["neural_all"] = neural_ids

    def assemble(
        L_m: np.ndarray,
        P_m: np.ndarray,
        l_ens: np.ndarray,
        p_ens: np.ndarray,
        spec_l: np.ndarray,
        cl_mass: np.ndarray,
        ctx: np.ndarray,
    ) -> tuple[np.ndarray, list[str]]:
        n = l_ens.shape[0]
        feats: list[np.ndarray] = []
        fnames: list[str] = []

        # 0: residual anchor (ens centered log-prob)
        ens_margin, ens_rank = _row_margins_and_ranks(l_ens)
        ent_ens = -(p_ens * np.log(np.clip(p_ens, 1e-12, 1.0))).sum(axis=1, keepdims=True)
        feats.extend([l_ens, p_ens, ens_margin, ens_rank])
        fnames.extend(["ens_logp", "ens_prob", "ens_margin", "ens_rank"])

        # Group averages (sorted for deterministic order)
        grp_logs: dict[str, np.ndarray] = {}
        for gname in sorted(groups_map.keys()):
            gidx = groups_map[gname]
            gl = L_m[gidx].mean(axis=0)
            gp = softmax(gl, axis=1)
            gm, _ = _row_margins_and_ranks(gl)
            grp_logs[gname] = gl
            feats.extend([gl, gp, gm])
            fnames.extend([f"grp_{gname}_logp", f"grp_{gname}_prob", f"grp_{gname}_margin"])

        # Top-K individual models (centered log-probs)
        for rank_i, midx in enumerate(top_idx):
            feats.append(L_m[midx])
            fnames.append(f"top{rank_i:02d}_logp")

        # Cross-model agreement / dispersion across top models
        L_top = L_m[top_idx]  # (K, N, 18)
        top_std = L_top.std(axis=0)
        top_max = L_top.max(axis=0)
        top_min = L_top.min(axis=0)
        top_votes = np.zeros((n, NUM_CLASSES), dtype=np.float64)
        for k_i in range(len(top_idx)):
            am = L_top[k_i].argmax(axis=1)
            top_votes[np.arange(n), am] += 1.0 / len(top_idx)
        feats.extend([top_std, top_max, top_min, top_votes])
        fnames.extend(["top_logp_std", "top_logp_max", "top_logp_min", "top_vote_frac"])

        # Neural vs TF-IDF & Stylo contrasts
        l_neu = grp_logs.get("neural_all", l_ens)
        l_tf = grp_logs.get("tfidf_fullpool", l_ens)
        l_st = grp_logs.get("stylo_fullpool", l_ens)
        l_pp = grp_logs.get("ppl", l_ens)
        feats.extend([l_neu - l_tf, l_neu - l_st, l_tf - l_st])
        fnames.extend(["diff_neural_tfidf", "diff_neural_stylo", "diff_tfidf_stylo"])

        # Sibling specialist features
        feats.extend([spec_l, cl_mass, cl_mass * spec_l, np.broadcast_to(in_spec_mask[None, :], (n, NUM_CLASSES))])
        fnames.extend(["spec_cond_logp", "spec_cluster_mass", "spec_mass_x_logp", "in_spec_cluster"])

        # Length & entropy & compact stylo/ppl context interactions
        z_len = ctx[:, 0:1]
        feats.extend([
            z_len * l_neu,
            z_len * l_tf,
            z_len * l_st,
            z_len * l_pp,
            ent_ens * l_neu,
            ent_ens * l_tf,
            ent_ens * spec_l,
        ])
        fnames.extend([
            "len_x_neural",
            "len_x_tfidf",
            "len_x_stylo",
            "len_x_ppl",
            "ent_x_neural",
            "ent_x_tfidf",
            "ent_x_spec",
        ])
        # Interact up to 4 additional stylo/ppl context signals with neural-vs-classical contrast
        for ci in range(1, min(ctx.shape[1], 5)):
            c_col = ctx[:, ci : ci + 1]
            feats.append(c_col * (l_neu - l_tf))
            fnames.append(f"ctx{ci}_x_neu_minus_tf")

        return np.stack(feats, axis=-1).astype(np.float64), fnames

    X_tr, fnames = assemble(L_trn, P_trn, l_ens_tr, p_ens_tr, spec_tr, cluster_mass_tr, ctx_tr)
    X_va, _ = assemble(L_val, P_val, l_ens_va, p_ens_va, spec_va, cluster_mass_va, ctx_va)
    return X_tr, X_va, fnames


def _fit_shared_lgbm_softmax(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_jobs: int = 16,
    seed: int = 42,
) -> tuple[lgb.Booster, int]:
    """Fit LightGBM on (N*18, F) candidate pairs with exact custom 18-way softmax objective + init_score."""
    n_tr, C, F = X_tr.shape
    n_va = X_va.shape[0]
    init_tr = X_tr[:, :, 0].reshape(n_tr * C)
    init_va = X_va[:, :, 0].reshape(n_va * C)

    y_oh_tr = np.zeros((n_tr, C), dtype=np.float64)
    y_oh_tr[np.arange(n_tr), y_tr] = 1.0
    rows_tr = np.arange(n_tr)
    rows_va = np.arange(n_va)

    def custom_obj(preds: np.ndarray, train_data: lgb.Dataset) -> tuple[np.ndarray, np.ndarray]:
        logits = preds.reshape(n_tr, C)
        p = softmax(logits, axis=1)
        grad = (p - y_oh_tr).reshape(n_tr * C)
        hess = np.maximum(p * (1.0 - p), 1e-5).reshape(n_tr * C)
        return grad, hess

    def custom_eval(preds: np.ndarray, eval_data: lgb.Dataset) -> tuple[str, float, bool]:
        logits = preds.reshape(n_va, C)
        lsm = log_softmax(logits, axis=1)
        nll = -float(lsm[rows_va, y_va].mean())
        return "softmax_ll", nll, False

    dtr = lgb.Dataset(
        np.ascontiguousarray(X_tr.reshape(n_tr * C, F)),
        label=y_oh_tr.ravel(),
        init_score=np.ascontiguousarray(init_tr),
        free_raw_data=False,
    )
    dva = lgb.Dataset(
        np.ascontiguousarray(X_va.reshape(n_va * C, F)),
        label=np.zeros(n_va * C),
        init_score=np.ascontiguousarray(init_va),
        reference=dtr,
        free_raw_data=False,
    )

    params = {
        "objective": custom_obj,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.7,
        "reg_alpha": 2.0,
        "reg_lambda": 15.0,
        "n_jobs": n_jobs,
        "seed": seed,
        "verbose": -1,
    }
    booster = lgb.train(
        params,
        dtr,
        num_boost_round=400,
        valid_sets=[dva],
        feval=custom_eval,
        callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    best_iter = max(int(booster.best_iteration), 1)
    return booster, best_iter


def _predict_shared_lgbm(booster: lgb.Booster, X: np.ndarray, num_iteration: int | None = None) -> np.ndarray:
    n, C, F = X.shape
    init_s = X[:, :, 0]
    delta = booster.predict(X.reshape(n * C, F), num_iteration=num_iteration).reshape(n, C)
    return _normalize_probs(softmax(init_s + delta, axis=1))


def fit_shared_class_meta_rerankers(
    names: list[str],
    probs_list: list[np.ndarray],
    ens_probs: np.ndarray,
    df: pd.DataFrame,
    specialists: dict[str, dict[str, Any]] | None = None,
    n_jobs: int = 16,
    run_mlp: bool = True,
) -> dict[str, tuple[np.ndarray, dict[str, Any]]]:
    """Train & evaluate shared-parameter per-class rerankers strictly nested out-of-fold:

    1. ``shared_logit``: L2-regularized conditional logit over (N, 18, F)
    2. ``shared_mlp`` (optional): tiny 1-hidden-layer residual MLP over (N, 18, F)
    3. ``shared_lgbm``: LightGBM with exact 18-way custom softmax objective over (N, 18, F)
    """
    if specialists is None:
        specialists = load_specialist_oofs()
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    unique_folds = sorted(np.unique(folds))
    ctx_raw = _load_compact_passage_context(df)

    oof_logit = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_mlp = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    oof_lgbm = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    logit_l2s, mlp_l2s, lgbm_iters = [], [], []
    fnames_final: list[str] = []

    for f in unique_folds:
        trn_mask = folds != f
        val_mask = folds == f
        trn_folds = [int(ff) for ff in unique_folds if int(ff) != int(f)]

        X_tr, X_va, fnames_final = _build_shared_meta_features_for_split(
            names, probs_list, ens_probs, specialists, ctx_raw, trn_mask, val_mask, y
        )
        y_tr = y[trn_mask]
        trn_f_arr = folds[trn_mask]

        # 1) Shared Conditional Logit (inner 4-fold L2 tuning)
        best_l2_lin, best_ll_lin = 10.0, float("inf")
        for l2 in (2.0, 10.0, 40.0, 150.0, 500.0):
            ip, iy = [], []
            for vf in trn_folds:
                im = trn_f_arr != vf
                vm = trn_f_arr == vf
                m = SharedConditionalLogit(l2=l2, residual_col=0).fit(X_tr[im], y_tr[im])
                ip.append(m.predict_proba(X_tr[vm]))
                iy.append(y_tr[vm])
            ll = float(log_loss(np.concatenate(iy), np.vstack(ip), labels=list(range(NUM_CLASSES))))
            if ll < best_ll_lin:
                best_ll_lin, best_l2_lin = ll, l2
        mdl_lin = SharedConditionalLogit(l2=best_l2_lin, residual_col=0).fit(X_tr, y_tr)
        oof_logit[val_mask] = mdl_lin.predict_proba(X_va)
        logit_l2s.append(best_l2_lin)

        # 2) Shared Residual MLP (optional — skipped in --fast mode)
        if run_mlp:
            best_l2_mlp, best_ll_mlp = 30.0, float("inf")
            for l2 in (15.0, 45.0, 120.0):
                ip, iy = [], []
                for vf in trn_folds:
                    im = trn_f_arr != vf
                    vm = trn_f_arr == vf
                    m = SharedResidualMLP(hidden=16, l2=l2, seeds=(42, 43), residual_col=0).fit(X_tr[im], y_tr[im])
                    ip.append(m.predict_proba(X_tr[vm]))
                    iy.append(y_tr[vm])
                ll = float(log_loss(np.concatenate(iy), np.vstack(ip), labels=list(range(NUM_CLASSES))))
                if ll < best_ll_mlp:
                    best_ll_mlp, best_l2_mlp = ll, l2
            mdl_mlp = SharedResidualMLP(hidden=16, l2=best_l2_mlp, seeds=(42, 43, 44), residual_col=0).fit(X_tr, y_tr)
            oof_mlp[val_mask] = mdl_mlp.predict_proba(X_va)
            mlp_l2s.append(best_l2_mlp)

        # 3) Shared 18-way Softmax LightGBM (bagged over the 4 inner splits -> early-stopped!)
        p_va_bag = np.zeros((int(val_mask.sum()), NUM_CLASSES), dtype=np.float64)
        fold_iters = []
        for si, vf in enumerate(trn_folds):
            im = trn_f_arr != vf
            vm = trn_f_arr == vf
            bst, bi = _fit_shared_lgbm_softmax(X_tr[im], y_tr[im], X_tr[vm], y_tr[vm], n_jobs=n_jobs, seed=42 + 10 * int(f) + si)
            p_va_bag += _predict_shared_lgbm(bst, X_va, num_iteration=bi) / len(trn_folds)
            fold_iters.append(bi)
        oof_lgbm[val_mask] = _normalize_probs(p_va_bag)
        lgbm_iters.append(round(float(np.mean(fold_iters)), 1))

    out: dict[str, tuple[np.ndarray, dict[str, Any]]] = {
        "shared_logit": (
            oof_logit,
            {"n_features": len(fnames_final), "chosen_l2s": logit_l2s, "metrics": evaluate_oof(oof_logit, df=df)},
        ),
        "shared_lgbm": (
            oof_lgbm,
            {"n_features": len(fnames_final), "mean_best_iters": lgbm_iters, "metrics": evaluate_oof(oof_lgbm, df=df)},
        ),
    }
    if run_mlp:
        out["shared_mlp"] = (
            oof_mlp,
            {"n_features": len(fnames_final), "chosen_l2s": mlp_l2s, "metrics": evaluate_oof(oof_mlp, df=df)},
        )
    return out


def nested_blend_two_probs(
    p_a: np.ndarray,
    p_b: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, list[float], dict[str, Any]]:
    """Leak-free nested log-odds interpolation between two calibrated probability arrays."""
    pa = _normalize_probs(p_a)
    pb = _normalize_probs(p_b)
    y = df["label"].to_numpy(dtype=np.int64)
    folds = df["fold"].to_numpy()
    oof = np.zeros_like(pa)
    alphas: list[float] = []
    grid = np.linspace(0.0, 1.0, 41)

    for f in sorted(np.unique(folds)):
        trn = folds != f
        val = folds == f
        ta = _fit_temperature(pa[trn], y[trn])
        tb = _fit_temperature(pb[trn], y[trn])
        la_tr = np.log(pa[trn]) / ta
        lb_tr = np.log(pb[trn]) / tb
        la_va = np.log(pa[val]) / ta
        lb_va = np.log(pb[val]) / tb
        best_a, best_ll = 0.0, float("inf")
        for a in grid:
            ll = float(log_loss(y[trn], softmax((1.0 - a) * la_tr + a * lb_tr, axis=1), labels=list(range(NUM_CLASSES))))
            if ll < best_ll:
                best_ll, best_a = ll, float(a)
        alphas.append(round(best_a, 4))
        oof[val] = _normalize_probs(softmax((1.0 - best_a) * la_va + best_a * lb_va, axis=1))

    return oof, alphas, evaluate_oof(oof, df=df)
