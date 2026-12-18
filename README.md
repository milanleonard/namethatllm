<img src="assets/icon.svg" width="64" height="64" alt="">

# Name That LLM

Codebase for the Kaggle [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) 18-model authorship attribution competition.

## Cleaned External Pool Dataset
Hosted publicly on Hugging Face:
- **Repo:** https://huggingface.co/datasets/Milleo/namethatllm-combined-pool
- `pool_combined_panels.parquet` — 458,451 cleaned rows across 18 frontier LLMs and 78 sources, with recovered `prompt_canon` groups (~79.6% coverage) for within-prompt topic-erasure training (`--panel_c1`).
- `pool_combined_noval_panels.parquet` — 437,884 rows with `panel_val.parquet` topics strictly excluded.
- `panel_val.parquet` — 5,400 rows (300 complete 18-model holdout panels) for leak-free local validation.

## Key Modules (`src/ntl/`)
- `train_llm.py` & `fast_batch.py` — High-throughput LoRA/QLoRA LLM trainer with length-bucketed async pinned `TokenBudgetBatcher`, panel-sorted `PanelBudgetBatcher`, Liger fused Triton kernels, within-prompt CLIP/centering topic-erasure loss (`--panel_c1`), multimodal text-backbone unwrapping (`Gemma-3-12B/27B`), and Replay+SWA Stage 2.
- `train_encoder.py` — Encoder trainer (`ModernBERT-base/large`, `DeBERTa-v3`) with length bucketing and Stage-2 fine-tuning.
- `eval_pa.py` & `eval.py` — Paired prompt-level bootstrap significance tests, nested temperature calibration, and warzone breakdowns.
- `features_stylo.py` & `features_perplexity.py` — Stylometric, Zstd compression-dictionary, and perplexity feature extractors.
- `meta_stacker.py`, `stacker.py`, `postprocess.py` — Leak-free nested ensemble blending, shared-parameter meta rerankers, and prompt-clustering diagnostics.
- `kaggle_w8a16.py` & `kaggle_cpu.py` — Zero-dependency pure-PyTorch LoRA-merged per-channel `W8A16` (`int8` weight, `fp16` activation) exporter/loader and sklearn-version-agnostic CPU inference for offline Kaggle 2× Tesla T4 submissions.

## Key Scripts & Notebooks
- `scripts/cloud_run.sh`, `scripts/bench_cloud_gpu.py`, `scripts/vast_ctl.py` — Cloud GPU auto-tuning and Stage-1 training presets.
- `scripts/eval_ladder.py` — Paired prompt-bootstrap comparison across Host CV and frozen `Panel-Val`.
- `notebooks/kaggle_phase2_ensemble.py` & `notebooks/kaggle_phase3_ensemble.py` — Offline Kaggle 2× T4 submission scripts.
