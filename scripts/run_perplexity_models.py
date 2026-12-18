"""Train and evaluate 5-fold CV tabular models on frozen cross-family perplexity features.

Saves OOF predictions via ntl.eval.save_oof(...) for:
  1. ppl_lgbm_train           (LightGBM, competition train only)
  2. ppl_catboost_train       (CatBoost, competition train only)
  3. ppl_lgbm_pool            (LightGBM, pool + upweighted train)
  4. ppl_catboost_pool        (CatBoost, pool + upweighted train)
  5. ppl_mlp_pool             (Scaled PyTorch Residual MLP + LogisticRegression check, pool + upweighted train)
  6. ppl_plus_stylo_lgbm_train (Bonus if /data/namethatllm/processed/stylo_train.parquet exists)
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ntl.config import NUM_CLASSES, PROCESSED_DIR
from ntl.eval import evaluate_oof, save_oof, summarize_oofs
from ntl.folds import load_folds

META_COLS = {
    "id", "prompt_id", "model", "label", "fold", "words", "text_hash",
    "text", "match_weight", "style_score", "host_sim", "n_words",
}


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS and pd.api.types.is_numeric_dtype(df[c])]


def sanitize_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    x = df[cols].to_numpy(dtype=np.float32, copy=True)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def build_pool_weights(pool_df: pd.DataFrame) -> np.ndarray:
    if "host_sim" in pool_df.columns:
        w = np.clip(pool_df["host_sim"].to_numpy(dtype=np.float32), 0.25, 4.0)
    elif "match_weight" in pool_df.columns:
        w = np.clip(pool_df["match_weight"].to_numpy(dtype=np.float32), 0.25, 3.0)
    else:
        w = np.ones(len(pool_df), dtype=np.float32)
    return (w / float(w.mean())).astype(np.float32)


def run_lgbm_cv(
    X_tr_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    feat_cols: list[str],
    X_pool: np.ndarray | None = None,
    y_pool: np.ndarray | None = None,
    w_pool: np.ndarray | None = None,
    train_weight: float = 5.0,
    seed: int = 42,
    n_jobs: int = 6,
    tag: str = "lgbm",
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    oof = np.zeros((len(y_all), NUM_CLASSES), dtype=np.float64)
    gain_imp = np.zeros(len(feat_cols), dtype=np.float64)
    best_iters = []
    t0 = time.perf_counter()

    for f in sorted(np.unique(folds)):
        trn = folds != f
        val = folds == f

        if X_pool is not None and y_pool is not None:
            X_fit = np.vstack([X_tr_all[trn], X_pool])
            y_fit = np.concatenate([y_all[trn], y_pool])
            w_tr = np.full(int(trn.sum()), train_weight, dtype=np.float32)
            wp = np.ones(len(y_pool), dtype=np.float32) if w_pool is None else w_pool
            w_fit = np.concatenate([w_tr, wp])
            params = dict(
                objective="multiclass",
                num_class=NUM_CLASSES,
                n_estimators=2500,
                learning_rate=0.03,
                num_leaves=31,
                max_depth=6,
                min_child_samples=35,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.55,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=seed + int(f),
                n_jobs=n_jobs,
                verbose=-1,
            )
        else:
            X_fit = X_tr_all[trn]
            y_fit = y_all[trn]
            w_fit = None
            params = dict(
                objective="multiclass",
                num_class=NUM_CLASSES,
                n_estimators=2000,
                learning_rate=0.03,
                num_leaves=23,
                max_depth=5,
                min_child_samples=20,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                reg_alpha=1.0,
                reg_lambda=8.0,
                random_state=seed + int(f),
                n_jobs=n_jobs,
                verbose=-1,
            )

        clf = lgb.LGBMClassifier(**params)
        clf.fit(
            X_fit,
            y_fit,
            sample_weight=w_fit,
            eval_set=[(X_tr_all[val], y_all[val])],
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )
        oof[val] = clf.predict_proba(X_tr_all[val])
        gain_imp += clf.booster_.feature_importance(importance_type="gain")
        best_iters.append(int(clf.best_iteration_ or params["n_estimators"]))

    gain_imp /= max(len(np.unique(folds)), 1)
    imp_df = pd.DataFrame({"feature": feat_cols, "gain": gain_imp}).sort_values("gain", ascending=False).reset_index(drop=True)
    elapsed = round(time.perf_counter() - t0, 1)
    info = {"elapsed_sec": elapsed, "best_iters": best_iters, "train_weight": train_weight if X_pool is not None else 1.0}
    print(f"[{tag}] done in {elapsed}s | best_iters={best_iters}", flush=True)
    return oof, imp_df, info


def run_catboost_cv(
    X_tr_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    feat_cols: list[str],
    X_pool: np.ndarray | None = None,
    y_pool: np.ndarray | None = None,
    w_pool: np.ndarray | None = None,
    train_weight: float = 5.0,
    seed: int = 42,
    n_jobs: int = 6,
    tag: str = "catboost",
) -> tuple[np.ndarray, pd.DataFrame, dict]:
    oof = np.zeros((len(y_all), NUM_CLASSES), dtype=np.float64)
    imp = np.zeros(len(feat_cols), dtype=np.float64)
    best_iters = []
    t0 = time.perf_counter()
    use_gpu = torch.cuda.is_available()

    for f in sorted(np.unique(folds)):
        trn = folds != f
        val = folds == f

        if X_pool is not None and y_pool is not None:
            X_fit = np.vstack([X_tr_all[trn], X_pool])
            y_fit = np.concatenate([y_all[trn], y_pool])
            w_tr = np.full(int(trn.sum()), train_weight, dtype=np.float32)
            wp = np.ones(len(y_pool), dtype=np.float32) if w_pool is None else w_pool
            w_fit = np.concatenate([w_tr, wp])
            iters = 3500
            depth = 6
            l2 = 6.0
            lr = 0.045
        else:
            X_fit = X_tr_all[trn]
            y_fit = y_all[trn]
            w_fit = None
            iters = 3000
            depth = 5
            l2 = 8.0
            lr = 0.04

        cb_kwargs = dict(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=iters,
            learning_rate=lr,
            depth=depth,
            l2_leaf_reg=l2,
            random_seed=seed + int(f),
            od_type="Iter",
            od_wait=150,
            allow_writing_files=False,
            verbose=False,
        )
        if use_gpu:
            cb_kwargs["task_type"] = "GPU"
        else:
            cb_kwargs["thread_count"] = n_jobs

        clf = CatBoostClassifier(**cb_kwargs)
        try:
            clf.fit(X_fit, y_fit, sample_weight=w_fit, eval_set=(X_tr_all[val], y_all[val]), use_best_model=True)
        except Exception as e:
            if use_gpu:
                print(f"[{tag}] GPU CatBoost fallback to CPU due to: {e}", flush=True)
                use_gpu = False
                cb_kwargs.pop("task_type", None)
                cb_kwargs["thread_count"] = n_jobs
                cb_kwargs["iterations"] = 1800
                clf = CatBoostClassifier(**cb_kwargs)
                clf.fit(X_fit, y_fit, sample_weight=w_fit, eval_set=(X_tr_all[val], y_all[val]), use_best_model=True)
            else:
                raise

        oof[val] = clf.predict_proba(X_tr_all[val])
        imp += np.asarray(clf.get_feature_importance(), dtype=np.float64)
        best_iters.append(int(clf.get_best_iteration() or iters))

    imp /= max(len(np.unique(folds)), 1)
    imp_df = pd.DataFrame({"feature": feat_cols, "importance": imp}).sort_values("importance", ascending=False).reset_index(drop=True)
    elapsed = round(time.perf_counter() - t0, 1)
    info = {"elapsed_sec": elapsed, "best_iters": best_iters, "task_type": "GPU" if use_gpu else "CPU", "train_weight": train_weight if X_pool is not None else 1.0}
    print(f"[{tag}] done in {elapsed}s | task_type={info['task_type']} | best_iters={best_iters}", flush=True)
    return oof, imp_df, info


class ResidualTabularMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = NUM_CLASSES, hidden: int = 384, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.8),
        )
        self.head = nn.Linear(hidden // 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        h = self.block2(h)
        return self.head(h)


def run_mlp_and_lr_pool_cv(
    X_tr_all: np.ndarray,
    y_all: np.ndarray,
    folds: np.ndarray,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    w_pool: np.ndarray,
    train_weight: float = 5.0,
    seeds: tuple[int, ...] = (42, 43, 44),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train both scaled LogisticRegression and multi-seed PyTorch Residual MLP on pool + upweighted train."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof_lr = np.zeros((len(y_all), NUM_CLASSES), dtype=np.float64)
    oof_mlp = np.zeros((len(y_all), NUM_CLASSES), dtype=np.float64)
    t0 = time.perf_counter()

    for f in sorted(np.unique(folds)):
        trn = folds != f
        val = folds == f

        X_fit = np.vstack([X_tr_all[trn], X_pool])
        y_fit = np.concatenate([y_all[trn], y_pool])
        w_tr = np.full(int(trn.sum()), train_weight, dtype=np.float32)
        w_fit = np.concatenate([w_tr, w_pool])
        # Normalize weights to mean 1.0 for stable optimizer step sizes
        w_fit_norm = (w_fit / float(w_fit.mean())).astype(np.float32)

        # Leak-free preprocessing fit on training fold + pool only
        qt = QuantileTransformer(n_quantiles=min(1000, len(X_fit)), output_distribution="normal", random_state=42 + int(f))
        sc = StandardScaler()
        X_fit_s = sc.fit_transform(qt.fit_transform(X_fit)).astype(np.float32)
        X_val_s = sc.transform(qt.transform(X_tr_all[val])).astype(np.float32)
        X_fit_s = np.clip(X_fit_s, -6.0, 6.0)
        X_val_s = np.clip(X_val_s, -6.0, 6.0)

        # 1. LogisticRegression baseline
        lr_clf = LogisticRegression(C=0.25, max_iter=1500)
        lr_clf.fit(X_fit_s, y_fit, sample_weight=w_fit_norm)
        oof_lr[val] = lr_clf.predict_proba(X_val_s)

        # 2. Multi-seed PyTorch Residual MLP with label smoothing + cosine schedule
        ds_tr = TensorDataset(
            torch.from_numpy(X_fit_s),
            torch.from_numpy(y_fit.astype(np.int64)),
            torch.from_numpy(w_fit_norm),
        )
        X_val_t = torch.from_numpy(X_val_s).to(device)
        y_val_np = y_all[val]

        fold_probs = np.zeros((int(val.sum()), NUM_CLASSES), dtype=np.float64)
        for s in seeds:
            torch.manual_seed(s + 100 * int(f))
            np.random.seed(s + 100 * int(f))
            loader = DataLoader(ds_tr, batch_size=256, shuffle=True, drop_last=False)
            net = ResidualTabularMLP(X_fit_s.shape[1], NUM_CLASSES, hidden=384, dropout=0.25).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
            epochs = 45
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            best_loss = float("inf")
            best_p = None
            for ep in range(epochs):
                net.train()
                for bx, by, bw in loader:
                    bx = bx.to(device)
                    by = by.to(device)
                    bw = bw.to(device)
                    # Mild Gaussian feature noise regularization during training
                    if ep < epochs - 5:
                        bx = bx + 0.03 * torch.randn_like(bx)
                    logits = net(bx)
                    loss_vec = F.cross_entropy(logits, by, reduction="none", label_smoothing=0.03)
                    loss = (loss_vec * bw).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

                net.eval()
                with torch.inference_mode():
                    val_logits = net(X_val_t)
                    val_loss = float(F.cross_entropy(val_logits, torch.from_numpy(y_val_np).to(device)).item())
                    if val_loss < best_loss:
                        best_loss = val_loss
                        best_p = torch.softmax(val_logits, dim=-1).cpu().numpy()

            assert best_p is not None
            fold_probs += best_p / len(seeds)

        oof_mlp[val] = fold_probs
        if device.type == "cuda":
            torch.cuda.empty_cache()

    elapsed = round(time.perf_counter() - t0, 1)
    m_lr = evaluate_oof(oof_lr)
    m_mlp = evaluate_oof(oof_mlp)
    print(f"[ppl_lr_pool ] bacc={m_lr['balanced_accuracy']:.5f} LL={m_lr['log_loss']:.4f} fam={m_lr['family_balanced_accuracy']:.4f}", flush=True)
    print(f"[ppl_mlp_pool] bacc={m_mlp['balanced_accuracy']:.5f} LL={m_mlp['log_loss']:.4f} fam={m_mlp['family_balanced_accuracy']:.4f} ({elapsed}s)", flush=True)
    info = {
        "elapsed_sec": elapsed,
        "train_weight": train_weight,
        "seeds": list(seeds),
        "lr_bacc": m_lr["balanced_accuracy"],
        "lr_ll": m_lr["log_loss"],
        "mlp_bacc": m_mlp["balanced_accuracy"],
        "mlp_ll": m_mlp["log_loss"],
    }
    return oof_mlp, oof_lr, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_weight", type=float, default=5.0, help="Upweight factor for competition train rows vs pool")
    ap.add_argument("--tune_weight", action="store_true", help="Quickly tune train_weight in [3.0, 5.0, 8.0] via LightGBM")
    ap.add_argument("--n_jobs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    folds_df = load_folds()
    ppl_train = pd.read_parquet(PROCESSED_DIR / "ppl_train.parquet")
    assert len(ppl_train) == len(folds_df) and (ppl_train["id"].to_numpy() == folds_df["id"].to_numpy()).all(), (
        "ppl_train.parquet row alignment mismatch with folds.parquet!"
    )

    feat_cols = get_feature_cols(ppl_train)
    print(f"Loaded ppl_train: shape={ppl_train.shape}, n_features={len(feat_cols)}", flush=True)

    X_tr = sanitize_matrix(ppl_train, feat_cols)
    y_tr = folds_df["label"].to_numpy(dtype=np.int64)
    folds = folds_df["fold"].to_numpy(dtype=np.int32)

    pool_path = PROCESSED_DIR / "ppl_pool.parquet"
    has_pool = pool_path.exists()
    if has_pool:
        ppl_pool = pd.read_parquet(pool_path)
        X_pool = sanitize_matrix(ppl_pool, feat_cols)
        y_pool = ppl_pool["label"].to_numpy(dtype=np.int64)
        w_pool = build_pool_weights(ppl_pool)
        print(f"Loaded ppl_pool: shape={ppl_pool.shape}, classes={len(np.unique(y_pool))}", flush=True)
    else:
        ppl_pool = None
        X_pool = y_pool = w_pool = None
        print("WARNING: ppl_pool.parquet not found; running train-only models.", flush=True)

    # 1. ppl_lgbm_train
    oof_lgb_tr, imp_lgb_tr, info_lgb_tr = run_lgbm_cv(
        X_tr, y_tr, folds, feat_cols, seed=args.seed, n_jobs=args.n_jobs, tag="ppl_lgbm_train"
    )
    m1 = save_oof("ppl_lgbm_train", oof_lgb_tr, meta={"n_features": len(feat_cols), **info_lgb_tr}, df=folds_df)
    print(f"  => ppl_lgbm_train: bacc={m1['balanced_accuracy']:.5f} LL={m1['log_loss']:.4f} fam={m1['family_balanced_accuracy']:.4f}", flush=True)

    # 2. ppl_catboost_train
    oof_cb_tr, imp_cb_tr, info_cb_tr = run_catboost_cv(
        X_tr, y_tr, folds, feat_cols, seed=args.seed, n_jobs=args.n_jobs, tag="ppl_catboost_train"
    )
    m2 = save_oof("ppl_catboost_train", oof_cb_tr, meta={"n_features": len(feat_cols), **info_cb_tr}, df=folds_df)
    print(f"  => ppl_catboost_train: bacc={m2['balanced_accuracy']:.5f} LL={m2['log_loss']:.4f} fam={m2['family_balanced_accuracy']:.4f}", flush=True)

    imp_lgb_pool = None
    if has_pool:
        best_tw = args.train_weight
        if args.tune_weight:
            print("Tuning train_weight on LightGBM CV in [3.0, 5.0, 8.0]...", flush=True)
            best_score = -1.0
            best_oof = None
            best_imp = None
            best_info = None
            for tw in [3.0, 5.0, 8.0]:
                oof_try, imp_try, info_try = run_lgbm_cv(
                    X_tr, y_tr, folds, feat_cols, X_pool=X_pool, y_pool=y_pool, w_pool=w_pool,
                    train_weight=tw, seed=args.seed, n_jobs=args.n_jobs, tag=f"ppl_lgbm_pool_tw{tw}"
                )
                mt = evaluate_oof(oof_try, df=folds_df)
                print(f"    tw={tw}: bacc={mt['balanced_accuracy']:.5f} LL={mt['log_loss']:.4f}", flush=True)
                if mt["balanced_accuracy"] > best_score:
                    best_score = mt["balanced_accuracy"]
                    best_tw = tw
                    best_oof, best_imp, best_info = oof_try, imp_try, info_try
            oof_lgb_pool, imp_lgb_pool, info_lgb_pool = best_oof, best_imp, best_info
            print(f"Selected train_weight={best_tw}", flush=True)
        else:
            oof_lgb_pool, imp_lgb_pool, info_lgb_pool = run_lgbm_cv(
                X_tr, y_tr, folds, feat_cols, X_pool=X_pool, y_pool=y_pool, w_pool=w_pool,
                train_weight=best_tw, seed=args.seed, n_jobs=args.n_jobs, tag="ppl_lgbm_pool"
            )

        # 3. ppl_lgbm_pool
        m3 = save_oof(
            "ppl_lgbm_pool",
            oof_lgb_pool,
            meta={"n_features": len(feat_cols), "pool_rows": len(y_pool), **info_lgb_pool},
            df=folds_df,
        )
        print(f"  => ppl_lgbm_pool: bacc={m3['balanced_accuracy']:.5f} LL={m3['log_loss']:.4f} fam={m3['family_balanced_accuracy']:.4f}", flush=True)

        # 4. ppl_catboost_pool
        oof_cb_pool, imp_cb_pool, info_cb_pool = run_catboost_cv(
            X_tr, y_tr, folds, feat_cols, X_pool=X_pool, y_pool=y_pool, w_pool=w_pool,
            train_weight=best_tw, seed=args.seed, n_jobs=args.n_jobs, tag="ppl_catboost_pool"
        )
        m4 = save_oof(
            "ppl_catboost_pool",
            oof_cb_pool,
            meta={"n_features": len(feat_cols), "pool_rows": len(y_pool), **info_cb_pool},
            df=folds_df,
        )
        print(f"  => ppl_catboost_pool: bacc={m4['balanced_accuracy']:.5f} LL={m4['log_loss']:.4f} fam={m4['family_balanced_accuracy']:.4f}", flush=True)

        # 5. ppl_mlp_pool (PyTorch Residual MLP; also compare LogisticRegression)
        oof_mlp_pool, oof_lr_pool, info_mlp = run_mlp_and_lr_pool_cv(
            X_tr, y_tr, folds, X_pool, y_pool, w_pool, train_weight=best_tw
        )
        # Save whichever of MLP vs LR is stronger (or MLP as primary if close/better; also save LR if helpful)
        m5 = save_oof(
            "ppl_mlp_pool",
            oof_mlp_pool,
            meta={"n_features": len(feat_cols), "pool_rows": len(y_pool), **info_mlp},
            df=folds_df,
        )
        print(f"  => ppl_mlp_pool: bacc={m5['balanced_accuracy']:.5f} LL={m5['log_loss']:.4f} fam={m5['family_balanced_accuracy']:.4f}", flush=True)
        if info_mlp["lr_bacc"] > info_mlp["mlp_bacc"]:
            m5b = save_oof(
                "ppl_lr_pool",
                oof_lr_pool,
                meta={"n_features": len(feat_cols), "pool_rows": len(y_pool), "train_weight": best_tw},
                df=folds_df,
            )
            print(f"  => ppl_lr_pool (stronger linear): bacc={m5b['balanced_accuracy']:.5f} LL={m5b['log_loss']:.4f}", flush=True)

    # 6. Bonus: ppl_plus_stylo_lgbm_train if stylo_train.parquet exists
    stylo_train_path = PROCESSED_DIR / "stylo_train.parquet"
    if stylo_train_path.exists():
        print(f"\nFound {stylo_train_path}! Training ppl_plus_stylo_lgbm_train...", flush=True)
        stylo_tr = pd.read_parquet(stylo_train_path)
        if "id" in stylo_tr.columns and len(stylo_tr) == len(folds_df):
            if not (stylo_tr["id"].to_numpy() == folds_df["id"].to_numpy()).all():
                stylo_tr = folds_df[["id"]].merge(stylo_tr, on="id", how="left")
        stylo_cols = [c for c in get_feature_cols(stylo_tr) if c not in set(feat_cols)]
        X_stylo = sanitize_matrix(stylo_tr, stylo_cols)
        X_comb = np.hstack([X_tr, X_stylo])
        comb_cols = feat_cols + [f"stylo__{c}" for c in stylo_cols]

        oof_comb, imp_comb, info_comb = run_lgbm_cv(
            X_comb, y_tr, folds, comb_cols, seed=args.seed, n_jobs=args.n_jobs, tag="ppl_plus_stylo_lgbm_train"
        )
        m6 = save_oof(
            "ppl_plus_stylo_lgbm_train",
            oof_comb,
            meta={"n_ppl_features": len(feat_cols), "n_stylo_features": len(stylo_cols), **info_comb},
            df=folds_df,
        )
        print(f"  => ppl_plus_stylo_lgbm_train: bacc={m6['balanced_accuracy']:.5f} LL={m6['log_loss']:.4f} fam={m6['family_balanced_accuracy']:.4f}", flush=True)
        print("\nTop 20 features (ppl_plus_stylo_lgbm_train):")
        print(imp_comb.head(20).to_string(index=False))

    # Print top feature importances & leaderboard summary
    top_imp = imp_lgb_pool if imp_lgb_pool is not None else imp_lgb_tr
    top_imp.to_csv(PROCESSED_DIR / "ppl_feature_importance.csv", index=False)
    print("\n=== TOP 25 PERPLEXITY FEATURES (LightGBM Gain) ===")
    print(top_imp.head(25).to_string(index=False))

    print("\n=== OOF SUMMARY (PERPLEXITY MODELS) ===")
    tbl = summarize_oofs()
    ppl_tbl = tbl[tbl["name"].str.startswith("ppl_")]
    print(ppl_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
