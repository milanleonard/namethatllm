@rem Training speed/memory of candidate configurations on the 5080, one process each (logs\bench_*.log; BENCH lines).
@echo off
set R=C:\ntl-train\repo\scripts\win\run.cmd
call %R% bench_q4b_bf16_gc1_t2048 -m scripts.bench_train_speed --model_name Qwen/Qwen3-4B --quant bf16 --gc_stride 1 --max_tokens 2048 --rows 400
call %R% bench_q4b_4bit_gc1_t2048 -m scripts.bench_train_speed --model_name Qwen/Qwen3-4B --quant 4bit --gc_stride 1 --max_tokens 2048 --rows 400
call %R% bench_q8b_4bit_gc1_t2048 -m scripts.bench_train_speed --model_name Qwen/Qwen3-8B --quant 4bit --gc_stride 1 --max_tokens 2048 --rows 400
call %R% bench_q8b_4bit_gc1_t4096 -m scripts.bench_train_speed --model_name Qwen/Qwen3-8B --quant 4bit --gc_stride 1 --max_tokens 4096 --rows 400
echo ALLDONE > C:\ntl-train\logs\bench_done.txt
