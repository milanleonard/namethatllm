"""Canonical paths, label mappings, and environment helpers."""
from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("NTL_DATA_ROOT", "/data/namethatllm"))
RAW_DIR = DATA_ROOT / "raw"
COMP_DIR = RAW_DIR / "comp"
OPENPOOL_DIR = RAW_DIR / "openpool"
EXTRA_DIR = RAW_DIR / "extra"
PROCESSED_DIR = DATA_ROOT / "processed"
HF_CACHE_DIR = DATA_ROOT / "hf_cache"
MODELS_DIR = DATA_ROOT / "models"
OOF_DIR = DATA_ROOT / "oof"
RUNS_DIR = DATA_ROOT / "runs"

MODELS: list[str] = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]

NUM_CLASSES = len(MODELS)
MODEL_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(MODELS)}
IDX_TO_MODEL: dict[int, str] = {i: m for i, m in enumerate(MODELS)}

FAMILY_MAP: dict[str, str] = {
    m: m.split("-")[0] for m in MODELS
}

SIBLING_GROUPS: dict[str, list[str]] = {
    "gpt56": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "claude": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "glm": ["glm-5.3", "glm-5.3-flash"],
}


def setup_hf_env() -> None:
    """Point Hugging Face caches to /data/namethatllm/hf_cache."""
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_DIR / "hub"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    token_path = HF_CACHE_DIR / "token"
    if token_path.exists() and "HF_TOKEN" not in os.environ:
        os.environ["HF_TOKEN"] = token_path.read_text().strip()
