@rem run.cmd LOGNAME ARGS...: runs "python -u ARGS" in C:\ntl-train\repo with the venv; data, models, OOF and the HF cache
@rem under C:\ntl-train\data (NTL_DATA_ROOT). Output to C:\ntl-train\logs\LOGNAME.log. Start it through detach.ps1.
@echo off
setlocal
set LOG=C:\ntl-train\logs\%1.log
set ARGS=%*
call set ARGS=%%ARGS:*%1 =%%
set PYTHONPATH=C:\ntl-train\repo\src
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set HF_HUB_DISABLE_PROGRESS_BARS=1
set NTL_DATA_ROOT=C:\ntl-train\data
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
@rem transformers loads fused kernels from the Hub by default (the P920 runs them through Triton); Windows has no Triton
set USE_HUB_KERNELS=0
cd /d C:\ntl-train\repo
echo START %DATE% %TIME% python -u %ARGS% > %LOG%
C:\ntl-train\venv\Scripts\python.exe -u %ARGS% >> %LOG% 2>&1
echo EXIT %ERRORLEVEL% %DATE% %TIME% >> %LOG%
