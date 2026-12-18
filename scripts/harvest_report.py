"""Harvest, audit, filter, and deduplicate genuinely new Name That LLM datasets.

Produces:
- /data/namethatllm/processed/extra_clean.parquet
  Columns: text, model, label, source, words, has_newline, has_markdown
- /data/namethatllm/processed/data_inventory.json
  Full machine-readable inventory of Open Pool v18, quarantined files,
  all discovered Kaggle & HF datasets, filtering funnels, and caveats.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ntl.config import (  # noqa: E402
    COMP_DIR,
    EXTRA_DIR,
    MODEL_TO_IDX,
    MODELS,
    OPENPOOL_DIR,
    PROCESSED_DIR,
)

GEMINI_MODELS = {m for m in MODELS if m.startswith("gemini-")}
CLAUDE_GLM_MODELS = {m for m in MODELS if m.startswith("claude-") or m.startswith("glm-")}

MD_REGEX = re.compile(r"\*\*|(?:^|\n)#{1,6}\s|```")
CURLY_REGEX = re.compile(r"[\u2018\u2019\u201c\u201d]")
NON_ALNUM_REGEX = re.compile(r"[^a-z0-9]+")


def exact_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def norm_hash(text: str) -> str:
    norm = NON_ALNUM_REGEX.sub(" ", text.lower()).strip()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def compute_max_train_cos(texts: list[str], vec: TfidfVectorizer, x_train: Any) -> np.ndarray:
    if not texts:
        return np.array([], dtype=np.float32)
    x = vec.transform(texts)
    out = np.zeros(x.shape[0], dtype=np.float32)
    for i in range(0, x.shape[0], 2000):
        sim = (x[i : i + 2000] @ x_train.T).toarray()
        out[i : i + 2000] = sim.max(axis=1)
    return out


def load_tier_a_sources() -> list[tuple[str, pd.DataFrame, dict[str, Any]]]:
    """Load genuinely new, unmerged, non-train-regen sources in priority order."""
    sources: list[tuple[str, pd.DataFrame, dict[str, Any]]] = []

    # 1. prvsiyan/name-that-llm-claude-paragraphs (new prompts only; exclude train_reconstructed)
    p = EXTRA_DIR / "prvsiyan__name-that-llm-claude-paragraphs" / "claude_paragraphs.csv"
    df = pd.read_csv(p)
    raw_total = len(df)
    train_recon_n = int((df["prompt_source"] != "new").sum())
    df = df[
        (df["prompt_source"] == "new")
        & (df["stop_reason"] == "end_turn")
        & (df["competition_style"] == True)  # noqa: E712
    ][["text", "model"]].copy()
    sources.append((
        "prvsiyan/name-that-llm-claude-paragraphs:new",
        df,
        {
            "tier": "tier1_pristine_api",
            "route": "Anthropic first-party Message Batches API (default settings)",
            "license": "CC BY 4.0",
            "raw_file_rows": raw_total,
            "pre_filter_dropped": {
                "train_reconstructed_prompts": train_recon_n,
                "non_end_turn_or_non_comp_style": raw_total - train_recon_n - len(df),
            },
            "caveats": "2,247 train_reconstructed rows excluded to prevent CV prompt leakage; 14,205 new-prompt rows retained.",
        },
    ))

    # 2. markbarney/ntl-matched-passages-five-models-1k
    p = EXTRA_DIR / "markbarney__ntl-matched-passages-five-models-1k" / "passages.csv"
    df = pd.read_csv(p)
    sources.append((
        "markbarney/ntl-matched-passages-five-models-1k",
        df[["text", "model"]].copy(),
        {
            "tier": "tier1_pristine_api",
            "route": "OpenRouter pinned first-party (Google Vertex, Z.AI, Moonshot AI, Alibaba 0902), fallbacks off",
            "license": "CC BY 4.0",
            "raw_file_rows": len(df),
            "caveats": "Targets the 5 scarcest/weakest Open Pool labels on 1,000 non-train Open Pool prompts. gemini-3.7-flash had 14.8% em-dash rows (filtered out below for typography consistency).",
        },
    ))

    # 3. adisak/kimi-k3-reasoning-passages (split by reasoning effort high vs low)
    p = EXTRA_DIR / "adisak__kimi-k3-reasoning-passages" / "kimi_k3_reasoning_passages.parquet"
    df = pd.read_parquet(p)
    for effort in ("high", "low"):
        sub = df[df["reasoning_effort"] == effort][["text", "model"]].copy()
        sources.append((
            f"adisak/kimi-k3-reasoning-passages:{effort}",
            sub,
            {
                "tier": "tier1_pristine_api",
                "route": f"OpenRouter pinned Moonshot AI first-party, reasoning_effort={effort}",
                "license": "CC BY 4.0",
                "raw_file_rows": len(sub),
                "caveats": (
                    "Paired synthetic prompts (screened against competition prompts). "
                    "High effort (40.7% straight apostrophes) matches train.csv kimi-k3 typography better than low effort (72.3% straight)."
                ),
            },
        ))

    # 4. colajia/ntllm-vertex-gemini-aug (v2 is strict superset of v1)
    p = EXTRA_DIR / "colajia__ntllm-vertex-gemini-aug" / "synth_gemini_aug_v2.parquet"
    df = pd.read_parquet(p)
    sources.append((
        "colajia/ntllm-vertex-gemini-aug:v2",
        df[["text", "model"]].copy(),
        {
            "tier": "tier1_pristine_api",
            "route": "Google Cloud Vertex AI Publisher endpoints (global); 3.7/3.8 thinkingBudget=0, 3.1-pro thinkingLevel=LOW",
            "license": "Kaggle public dataset (unspecified license field)",
            "raw_file_rows": len(df),
            "caveats": "v2 is strict superset of v1 (+2,099 rows). thinkingBudget=0 lowers curly-quote rate vs train.csv (6.5% vs 30.7% on 3.7-flash, 15.1% vs 26.0% on 3.8-flash).",
        },
    ))

    # 5. ystsuji/ntl-stage1-pool-union-meta (ONLY the two genuinely new CLI-generated subsets)
    p = EXTRA_DIR / "ystsuji__ntl-stage1-pool-union-meta" / "ntl_stage1_pool_union.parquet"
    ys = pd.read_parquet(p, columns=["text", "model", "pool_origin"])
    for orig, route_desc, caveat in [
        (
            "claude_code_gen",
            "Claude Code CLI (self/claude-code-cli), system prompt='You are Claude.'",
            "Generated with system prompt 'You are Claude.' on Open Pool prompt bank (0 bad train canons). Exact 0.000 curly-quote match and 0.57-0.72 em-dash match to train.",
        ),
        (
            "openai_codex_gen",
            "OpenAI Codex CLI (openai_codex_stage1_gap_fill_2026-11-20), anti-tool system+developer prompt",
            "Generated with anti-tool system/developer prompt on Open Pool prompt bank (0 bad train canons). Strong typography match to train (curly 51-55%, em-dash 11-26%). Recommend ablating with/without in CV.",
        ),
    ]:
        sub = ys[ys["pool_origin"] == orig][["text", "model"]].copy()
        sources.append((
            f"ystsuji/ntl-stage1-pool-union-meta:{orig}",
            sub,
            {
                "tier": "tier2_cli_system_prompt",
                "route": route_desc,
                "license": "Kaggle public dataset (stage1 union)",
                "raw_file_rows": len(sub),
                "caveats": caveat,
            },
        ))

    # 6. enaimaan/ntl-openai-generated-responses (split into gap vs new)
    p = EXTRA_DIR / "enaimaan__ntl-openai-generated-responses" / "train.parquet"
    en = pd.read_parquet(p, columns=["text", "model", "kind"])
    for kind, caveat in [
        (
            "gap",
            "OpenAI API (Luna/Sol/Terra reasoning=none, Astra reasoning=low) on rendered community prompt templates. response_license marked 'not independently established'. Raw unfiltered outputs.",
        ),
        (
            "new",
            "OpenAI API (Luna/Sol/Terra reasoning=none, Astra reasoning=low) using an autoresearch candidate system prompt. response_license marked 'not independently established'. Raw unfiltered outputs.",
        ),
    ]:
        sub = en[en["kind"] == kind][["text", "model"]].copy()
        sources.append((
            f"enaimaan/ntl-openai-generated-responses:{kind}",
            sub,
            {
                "tier": "tier2_raw_openai_mixed_license",
                "route": "OpenAI API (verified serving identity)",
                "license": "Other (mixed; response_license not independently established)",
                "raw_file_rows": len(sub),
                "caveats": caveat,
            },
        ))

    # 7. leotang09/name-that-llm-fleet-corpus
    p = EXTRA_DIR / "leotang09__name-that-llm-fleet-corpus" / "name_that_llm_corpus_20261029T160450Z_clean.csv"
    df = pd.read_csv(p)
    sources.append((
        "leotang09/name-that-llm-fleet-corpus",
        df[["text", "model"]].copy(),
        {
            "tier": "tier2_small_supplement",
            "route": "API fleet (gpt-5.6-luna/sol/terra, served_by matches label)",
            "license": "Kaggle public dataset",
            "raw_file_rows": len(df),
            "caveats": "Lower em-dash rate (4.6%) than train.csv (23-37%); 53 rows with train TF-IDF cos >= 0.30 removed.",
        },
    ))

    # 8. sambitpadhan/ntl-original-matched-regime-pilot
    p = EXTRA_DIR / "sambitpadhan__ntl-original-matched-regime-pilot" / "passages.csv"
    df = pd.read_csv(p)
    raw_n = len(df)
    df = df[df["quality_ok"] == True][["text", "model"]].copy()  # noqa: E712
    sources.append((
        "sambitpadhan/ntl-original-matched-regime-pilot",
        df,
        {
            "tier": "tier2_small_supplement",
            "route": "Kaggle Benchmarks proxy (12 models on 12 independently authored prompts)",
            "license": "Other (provider terms retained)",
            "raw_file_rows": raw_n,
            "pre_filter_dropped": {"quality_ok_false": raw_n - len(df)},
            "caveats": "Small protocol pilot (12 prompts, 120-160 word range); includes 60 GPT low-reasoning rows.",
        },
    ))

    return sources


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading competition train.csv and Open Pool v18 reference tables...")
    train_df = pd.read_csv(COMP_DIR / "train.csv")
    op_df = pd.read_parquet(
        OPENPOOL_DIR / "ntl_open_pool.parquet",
        columns=["id", "text", "model", "source_dataset", "also_in", "n_words", "flag_kb_proxy"],
    )
    g37_df = pd.read_parquet(
        OPENPOOL_DIR / "gemini37_unverified.parquet",
        columns=["id", "text", "model", "source_dataset", "flag_gemini37_routing_risk"],
    )
    sources_csv = pd.read_csv(OPENPOOL_DIR / "sources.csv")
    per_model_csv = pd.read_csv(OPENPOOL_DIR / "per_model.csv")
    removal_summary = pd.read_csv(OPENPOOL_DIR / "removal_summary.csv")

    # Build reference hash sets
    train_ex = {exact_hash(t) for t in train_df["text"].fillna("").astype(str)}
    train_nm = {norm_hash(t) for t in train_df["text"].fillna("").astype(str)}
    op_ex = {exact_hash(t) for t in op_df["text"].fillna("").astype(str)}
    op_nm = {norm_hash(t) for t in op_df["text"].fillna("").astype(str)}
    g37_ex = {exact_hash(t) for t in g37_df["text"].fillna("").astype(str)}
    g37_nm = {norm_hash(t) for t in g37_df["text"].fillna("").astype(str)}

    # Fit TF-IDF on train.csv for anti-leakage content similarity filter (matches Open Pool cos < 0.30)
    vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    x_train = vec.fit_transform(train_df["text"].fillna("").astype(str))

    # Train baseline formatting stats
    tr_texts = train_df["text"].fillna("").astype(str)
    tr_words = tr_texts.str.split().str.len()
    train_baseline = {
        "rows": int(len(train_df)),
        "words_min": int(tr_words.min()),
        "words_median": int(tr_words.median()),
        "words_max": int(tr_words.max()),
        "has_newline_rate": float(tr_texts.str.contains(r"\n", regex=True).mean()),
        "has_markdown_rate": float(tr_texts.str.contains(MD_REGEX).mean()),
    }

    # Process Tier-A sources with strict deduplication & filtering
    seen_extra_ex: dict[str, str] = {}  # hash -> model
    seen_extra_nm: dict[str, str] = {}  # hash -> model
    kept_frames: list[pd.DataFrame] = []
    source_reports: dict[str, Any] = {}

    for src_name, df, meta in load_tier_a_sources():
        texts_raw = df["text"].fillna("").astype(str).tolist()
        models_raw = df["model"].fillna("").astype(str).str.strip().tolist()

        # Precompute train cosine similarity on all candidate rows
        cos_scores = compute_max_train_cos(texts_raw, vec, x_train)

        funnel = {
            "rows_in": len(df),
            "dropped_unknown_label": 0,
            "dropped_dup_train": 0,
            "dropped_dup_openpool": 0,
            "dropped_dup_g37_unverified": 0,
            "dropped_dup_within_extra": 0,
            "dropped_label_conflict": 0,
            "dropped_newline": 0,
            "dropped_markdown": 0,
            "dropped_length_outside_36_275": 0,
            "dropped_gemini_em_dash": 0,
            "dropped_claude_glm_curly": 0,
            "dropped_near_train_cos_ge_030": 0,
            "kept": 0,
        }

        kept_rows = []
        raw_nl = 0
        raw_md = 0
        raw_words_list = []

        for text_raw, model, cos_val in zip(texts_raw, models_raw, cos_scores):
            text = text_raw.strip()
            has_nl = "\n" in text or "\r" in text
            has_md = bool(MD_REGEX.search(text))
            words = len(text.split())
            if has_nl:
                raw_nl += 1
            if has_md:
                raw_md += 1
            raw_words_list.append(words)

            if model not in MODEL_TO_IDX:
                funnel["dropped_unknown_label"] += 1
                continue

            eh = exact_hash(text)
            nh = norm_hash(text)

            if eh in train_ex or nh in train_nm:
                funnel["dropped_dup_train"] += 1
                continue
            if eh in op_ex or nh in op_nm:
                funnel["dropped_dup_openpool"] += 1
                continue
            if eh in g37_ex or nh in g37_nm:
                funnel["dropped_dup_g37_unverified"] += 1
                continue

            prev_m = seen_extra_ex.get(eh) or seen_extra_nm.get(nh)
            if prev_m is not None:
                if prev_m != model:
                    funnel["dropped_label_conflict"] += 1
                else:
                    funnel["dropped_dup_within_extra"] += 1
                continue

            if has_nl:
                funnel["dropped_newline"] += 1
                continue
            if has_md:
                funnel["dropped_markdown"] += 1
                continue
            if words < 36 or words > 275:
                funnel["dropped_length_outside_36_275"] += 1
                continue
            if model in GEMINI_MODELS and "\u2014" in text:
                funnel["dropped_gemini_em_dash"] += 1
                continue
            if model in CLAUDE_GLM_MODELS and CURLY_REGEX.search(text):
                funnel["dropped_claude_glm_curly"] += 1
                continue
            if float(cos_val) >= 0.30:
                funnel["dropped_near_train_cos_ge_030"] += 1
                continue

            seen_extra_ex[eh] = model
            seen_extra_nm[nh] = model
            kept_rows.append({
                "text": text,
                "model": model,
                "label": MODEL_TO_IDX[model],
                "source": src_name,
                "words": words,
                "has_newline": False,
                "has_markdown": False,
            })

        funnel["kept"] = len(kept_rows)
        sub_df = pd.DataFrame(kept_rows)
        if len(sub_df) > 0:
            kept_frames.append(sub_df)

        w_arr = np.array(raw_words_list, dtype=np.int32) if raw_words_list else np.array([0])
        source_reports[src_name] = {
            **meta,
            "raw_format_stats": {
                "words_min": int(w_arr.min()),
                "words_median": int(np.median(w_arr)),
                "words_max": int(w_arr.max()),
                "has_newline_count": int(raw_nl),
                "has_markdown_count": int(raw_md),
            },
            "funnel": funnel,
            "kept_per_model": sub_df["model"].value_counts().to_dict() if len(sub_df) else {},
        }
        print(f"  {src_name:55s} | in={funnel['rows_in']:6d} -> kept={funnel['kept']:6d}")

    extra_df = pd.concat(kept_frames, ignore_index=True)
    extra_df["label"] = extra_df["label"].astype("int64")
    extra_df["words"] = extra_df["words"].astype("int32")
    extra_df["has_newline"] = extra_df["has_newline"].astype("bool")
    extra_df["has_markdown"] = extra_df["has_markdown"].astype("bool")

    # Strict final verification assertions
    ex_hashes = extra_df["text"].map(exact_hash)
    nm_hashes = extra_df["text"].map(norm_hash)
    assert len(set(ex_hashes) & train_ex) == 0, "LEAKAGE: exact match with train.csv!"
    assert len(set(nm_hashes) & train_nm) == 0, "LEAKAGE: normalized match with train.csv!"
    assert len(set(ex_hashes) & op_ex) == 0, "DUP: exact match with Open Pool v18!"
    assert len(set(nm_hashes) & op_nm) == 0, "DUP: normalized match with Open Pool v18!"
    assert len(set(ex_hashes) & g37_ex) == 0, "LEAKAGE: match with gemini37_unverified!"
    assert ex_hashes.nunique() == len(extra_df), "DUP: duplicate exact hash within extra_clean!"
    assert nm_hashes.nunique() == len(extra_df), "DUP: duplicate norm hash within extra_clean!"
    assert set(extra_df["model"]).issubset(set(MODELS)), "Invalid model label!"
    assert not extra_df["has_newline"].any(), "Newline present!"
    assert not extra_df["has_markdown"].any(), "Markdown present!"
    assert extra_df["words"].between(36, 275).all(), "Words out of [36, 275]!"

    out_parquet = PROCESSED_DIR / "extra_clean.parquet"
    extra_df.to_parquet(out_parquet, index=False)
    print(f"\nSaved {out_parquet}: {len(extra_df):,} rows, cols={extra_df.columns.tolist()}")

    # Combined per-model comparison
    op_counts = op_df["model"].value_counts().to_dict()
    ex_counts = extra_df["model"].value_counts().to_dict()
    tier1_sources = {k for k, v in source_reports.items() if v["tier"] == "tier1_pristine_api"}
    ex_tier1_counts = extra_df[extra_df["source"].isin(tier1_sources)]["model"].value_counts().to_dict()

    per_model_summary = {}
    for m in MODELS:
        op_n = int(op_counts.get(m, 0))
        ex_n = int(ex_counts.get(m, 0))
        t1_n = int(ex_tier1_counts.get(m, 0))
        per_model_summary[m] = {
            "openpool_v18": op_n,
            "extra_clean_total": ex_n,
            "extra_clean_tier1": t1_n,
            "combined_total": op_n + ex_n,
            "pct_gain_total": round(100.0 * ex_n / max(op_n, 1), 1),
            "pct_gain_tier1": round(100.0 * t1_n / max(op_n, 1), 1),
        }

    # Build complete catalog of discovered Kaggle & HF datasets
    discovered_catalog = {
        "open_pool_canonical": {
            "crtproduction/name-that-llm-open-pool": {
                "platform": "kaggle",
                "last_updated": "2026-11-30",
                "status": "already_local_v18_latest",
                "notes": "Latest version IS v18 (245,586 rows across 71 primary source_dataset values; 78 datasets in also_in). No v19+ exists as of 2026-12-03.",
            },
            "ramblervirtual/name-that-llm-open-pool": {
                "platform": "kaggle",
                "last_updated": "2026-11-30",
                "status": "mirror_of_v18",
                "notes": "Exact byte-size mirror (113.25 MB) of crtproduction/name-that-llm-open-pool v18.",
            },
            "baroodstore/ntl-open-pool-v18-subset": {
                "platform": "kaggle",
                "last_updated": "2026-12-01",
                "status": "subset_of_v18",
                "notes": "Subset of Open Pool v18.",
            },
        },
        "included_in_extra_clean": list(source_reports.keys()),
        "excluded_or_already_merged": {
            "markbarney/ntl-matched-passages-four-models": {
                "platform": "kaggle",
                "status": "excluded_train_prompt_regen",
                "rows": 597,
                "reason": "Generated on 150 reconstructed competition train prompts (pjmathematician). Excluded from extra_clean.parquet to prevent CV prompt leakage unless strictly grouped by train prompt_id.",
            },
            "prvsiyan/the-paragraph-without-a-signature": {
                "platform": "kaggle",
                "status": "excluded_train_prompt_regen",
                "rows": 1726,
                "reason": "1,645 rows (+81 unverified gemini-3.7) generated on 135 reconstructed competition train prompts. Excluded from extra_clean.parquet to prevent CV prompt leakage.",
            },
            "prvsiyan/name-that-llm-claude-paragraphs (train_reconstructed split)": {
                "platform": "kaggle",
                "status": "excluded_train_prompt_regen",
                "rows": 2247,
                "reason": "Train-reconstructed split excluded; only prompt_source=='new' (14,205 rows) was kept.",
            },
            "coltondowning/ntl-panel-completion": {
                "platform": "kaggle",
                "status": "excluded_already_evaluated_v17_format_route_risk",
                "rows": 1745,
                "reason": "Evaluated in Open Pool v17: 78.9% newlines and 69.6% em-dash on unverified OpenRouter gemini-3.7-flash (163 moved to gemini37_unverified.parquet); 29.6% newlines and 67.6% em-dash on qwen3.8-max.",
            },
            "hark99/name-that-llm-datasets": {
                "platform": "kaggle",
                "status": "excluded_off_genre",
                "rows": 315004,
                "reason": "Contains FRA-v0-3.csv, ming9999_gpt_terra.csv (patents/stackexchange/academic, 0.2% em-dash vs 22.7% train), and ming9999_maabench.parquet (academic/wiki/news/comments; claude-opus-4-6 has 6.9% em-dash vs 75.3% train). Off-genre degrades CV.",
            },
            "olegzholobov/name-that-llm-response-corpus": {
                "platform": "kaggle",
                "status": "excluded_rejected_by_openpool_off_genre",
                "rows": 30992,
                "reason": "Already evaluated and purged by Open Pool v18 as off_genre_source (30,992 rows).",
            },
            "prvsiyan/prvsiyans-extended-name-that-llm-dataset": {
                "platform": "kaggle",
                "status": "excluded_rejected_by_openpool_tested_no_gain",
                "rows": 12548,
                "reason": "Open Pool v18 kept 266 verified Vertex gemini-3.7-flash rows and A/B-rejected the rest (dataq4_paired.csv: -0.0092 balanced_acc, -0.0130 prompt_centred; removal_summary: tested_no_gain=7,492).",
            },
            "dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18",
                "rows": 2103,
                "reason": "1,942/2,103 rows already in Open Pool v18; remaining 161 are exact rows rejected by v16 filters (121 em-dash, 31 cos>=0.3, 7 preamble, 2 prompt overlap).",
            },
            "c0nn1e/ntl-gemini-37-38-flash-matched-pairs": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18",
                "rows": 6836,
                "reason": "100% of clean_pair rows (6,836) merged in Open Pool v18.",
            },
            "sharipov7ar/ntl-same-prompt-passages-benchmarks-proxy": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18",
                "rows": 750,
                "reason": "715/750 rows already in Open Pool v18; remaining 35 are filter rejects (mostly Gemini em-dash).",
            },
            "zakirkhanaleemi/name-that-llm-benchmarks-proxy-generations": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18",
                "rows": 834,
                "reason": "724/834 rows already in Open Pool v18; remaining 110 are filter rejects (mostly Gemini em-dash).",
            },
            "ankiteshtiwari/ntl-exact-corpus-v2 & v3": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18",
                "rows": 17009,
                "reason": "Compiled from Open Pool sources (tells-v4, exact-gens-v3); 16,236/17,009 already in v18, remainder are v18 filter rejects.",
            },
            "arnabkarmakar/ntl-pinned-060": {
                "platform": "kaggle",
                "status": "already_in_openpool_v18_or_rejected",
                "reason": "Mirror of lucasboesen, abdullah1afify (in v18), and prvsiyan extended (tested_no_gain).",
            },
            "mercurydust/ntllm-chatgpt-a-b": {
                "platform": "kaggle",
                "status": "excluded_no_new_passages",
                "rows": 2699,
                "reason": "Auxiliary stylometric/semantic annotations of the 2,699 official train.csv passages only; no new passages.",
            },
            "liuyihuileo/ntl-external-training-candidates-18": {
                "platform": "kaggle",
                "status": "subset_of_v18",
                "rows": 32542,
                "reason": "Curated subset of Open Pool v15 (0 new rows in train_external.parquet; 180 prvsiyan qwen rows in balanced_20k).",
            },
            "joannaciesielski/ntllm-external-v1": {
                "platform": "kaggle",
                "status": "repackage_of_v18_and_rejected",
                "rows": 137990,
                "reason": "124,313 in v18; remainder are prvsiyan extended (tested_no_gain), willrice (gemini37_unverified), morginalium (v18 rejects).",
            },
            "cyx061124/ntl-pool-v2": {
                "platform": "kaggle",
                "status": "repackage_of_v18_and_rejected",
                "rows": 220161,
                "reason": "204,178 in v18; remainder are olegzholobov (off_genre), maniceet (source_unavailable), harshitkmr (gemini37_unverified), prvsiyan (tested_no_gain), bullshitbench (off_genre).",
            },
            "abrkclk/ntl-c1-havuzlar": {
                "platform": "kaggle",
                "status": "repackage_of_v18_and_rejected",
                "rows": 53673,
                "reason": "havuz_B is 100% in v18; havuz_A is 47,403 in v18 + 6,270 older-pool rejects/unverified g37.",
            },
            "lourenswalters/ntl-community-vetted-05": {
                "platform": "kaggle",
                "status": "repackage_of_v18_and_rejected",
                "rows": 20328,
                "reason": "10,518 in v18; remainder compiled from older pools (joannaciesielski, dominicjamil, jeevajoji, nuridudak, drjcfmd, etc.) already screened by v18 (except 329 sambitpadhan rows ingested directly above).",
            },
            "ystsuji/ntl-stage1-pool-union-meta (nlm_pool_v5 split)": {
                "platform": "kaggle",
                "status": "excluded_repackage_of_rejected",
                "rows": 22584,
                "reason": "nlm_pool_v5 consists of maniceet (source_unavailable), prvsiyan extended (tested_no_gain), and unverified gemini-3.7 (24.2% em-dash). Excluded; only openai_codex_gen and claude_code_gen splits were ingested.",
            },
            "HLDKNotFound/name-that-llm-dataset": {
                "platform": "huggingface",
                "last_updated": "2026-12-02",
                "status": "subset_of_v18_and_train",
                "rows": 49050,
                "reason": "100% of rows across all 6 splits are exact matches to train.csv or Open Pool v18 (0 new rows).",
            },
            "nguyenhuucongzz01/ntl-pool-nuri-v1": {
                "platform": "huggingface",
                "last_updated": "2026-11-21",
                "status": "repackage_of_v18_and_rejected",
                "rows": 121470,
                "reason": "Mirror of nuridudak/ntl-130k-clean-passages (96,668 in v18; 2,526 in gemini37_unverified; rest are v18-rejected rows like maniceet/prvsiyan/oleg).",
            },
            "rijal028/ntl-balanced-80-20-comp-priority": {
                "platform": "huggingface",
                "last_updated": "2026-10-21",
                "status": "repackage_of_early_pools_and_rejected",
                "rows": 28098,
                "reason": "Early Oct 21 balanced split mixing train.csv with early pools including deleted/rejected sources (maniceet/oleg/prvsiyan).",
            },
            "halley1812/name-that-llm-artifacts (pool_v2x.parquet)": {
                "platform": "huggingface",
                "last_updated": "2026-11-21",
                "status": "repackage_of_v18_and_rejected",
                "rows": 84335,
                "reason": "69,242 in v18; 1,431 in gemini37_unverified; remaining rows are maniceet (7,577), prvsiyan extended (5,223), drjcfmd (1,021), willrice (752).",
            },
        },
    }

    inventory = {
        "generated_utc": pd.Timestamp.utcnow().isoformat(),
        "train_baseline": train_baseline,
        "openpool_v18": {
            "total_rows": int(len(op_df)),
            "primary_sources_count": int(len(sources_csv)),
            "all_also_in_sources_count": int(
                len({x.strip() for s in op_df["also_in"].dropna() for x in str(s).split(";") if x.strip()})
            ),
            "per_model": {r["model"]: int(r["passages"]) for _, r in per_model_csv.iterrows()},
            "quarantined_and_removed": {
                "gemini37_unverified_rows": int(len(g37_df)),
                "gemini37_unverified_verdict": (
                    "KEEP EXCLUDED. Exact 1-to-1 match with removed_rows.csv reason='gemini37_route_unverified' (11,001 rows across 10 sources, led by harshitkmr 7,547). "
                    "Google AI Studio silently served gemini-3.8-flash under the gemini-3.7-flash name after 2026-10-08. "
                    "Open Pool dataq4_paired.csv Variant G proved Vertex-only gemini-3.7-flash improves balanced_acc by +0.0093 and prompt_centred by +0.0178 (CI [+0.0092, +0.0259])."
                ),
                "removed_rows_total": int(removal_summary[removal_summary["reason"] != "(kept in v18)"]["rows_removed"].sum()),
                "removed_rows_by_reason": {
                    r["reason"]: int(r["rows_removed"])
                    for _, r in removal_summary.iterrows()
                    if r["reason"] != "(kept in v18)"
                },
                "removed_rows_verdict": (
                    "KEEP EXCLUDED. removed_rows.csv contains only (id, reason) audit keys for 89,200 purged passages (no text column; zero overlap with ntl_open_pool.parquet). "
                    "Major reasons are off_genre_source (30,992), api_dump (13,114), gemini37_route_unverified (11,001), source_unavailable (9,815), tested_no_gain (7,492), refusal (6,939), licence_risk (4,289)."
                ),
            },
        },
        "extra_clean": {
            "output_path": str(out_parquet),
            "columns": extra_df.columns.tolist(),
            "total_rows": int(len(extra_df)),
            "tier1_pristine_api_rows": int(extra_df["source"].isin(tier1_sources).sum()),
            "tier2_cli_and_other_rows": int((~extra_df["source"].isin(tier1_sources)).sum()),
            "words_min": int(extra_df["words"].min()),
            "words_median": int(extra_df["words"].median()),
            "words_max": int(extra_df["words"].max()),
            "per_source": source_reports,
        },
        "per_model_comparison": per_model_summary,
        "discovered_catalog": discovered_catalog,
    }

    inv_path = PROCESSED_DIR / "data_inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2))
    print(f"Saved {inv_path}")

    print("\n=== PER-MODEL SUMMARY (Open Pool v18 vs Extra Clean) ===")
    print(f"{'model':24s} | {'openpool':>8s} | {'extra_T1':>8s} | {'extra_all':>9s} | {'combined':>8s} | {'gain_all':>8s}")
    print("-" * 78)
    for m in MODELS:
        s = per_model_summary[m]
        print(
            f"{m:24s} | {s['openpool_v18']:8d} | {s['extra_clean_tier1']:8d} | "
            f"{s['extra_clean_total']:9d} | {s['combined_total']:8d} | +{s['pct_gain_total']:6.1f}%"
        )
    print("-" * 78)
    print(
        f"{'TOTAL':24s} | {len(op_df):8d} | {inventory['extra_clean']['tier1_pristine_api_rows']:8d} | "
        f"{len(extra_df):9d} | {len(op_df)+len(extra_df):8d} | +{100.0*len(extra_df)/len(op_df):6.1f}%"
    )


if __name__ == "__main__":
    main()
