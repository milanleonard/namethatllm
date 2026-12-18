@rem Qwen3-4B bf16 LoRA on the combined pool (438k rows, Panel-Val topics excluded): stage 1 then 5-fold stage 2.
@rem Resumable: rerun this file after a stop (stage-1 checkpoint every 200 steps; finished folds are skipped).
@rem 2026-12-09: stage-1 lr 2e-4 diverged at ~110k rows (window loss 1.62 -> 3.39); restarted at 1e-4.
@echo off
call C:\ntl-train\repo\scripts\win\run.cmd llm_qwen3_4b_combined -m ntl.train_llm --exp_name llm_qwen3_4b_combined --model_name Qwen/Qwen3-4B --pool_path C:\ntl-train\data\processed\pool_combined_noval.parquet --quant bf16 --readout cls_last --attention causal --use_stats_prefix --gc_stride 1 --max_tokens 2048 --eval_max_tokens 4096 --target_eff_bs 32 --stage1_epochs 1 --stage2_epochs 3 --stage1_lr 1e-4 --stage2_lr 1e-4 --max_len 352 --epoch_select last --ckpt_every 200
