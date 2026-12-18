# Builds C:\ntl-train\venv (Python 3.12 + the P920's training packages); everything uv downloads stays under C:\ntl-train.
# Pattern from PolyTrader research/theo2/win/setup.ps1. Nothing is installed machine-wide.
$ErrorActionPreference = "Stop"
$env:UV_PYTHON_INSTALL_DIR = "C:\ntl-train\python"
$env:UV_CACHE_DIR = "C:\ntl-train\uv-cache"
$uv = "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe\uv.exe"
& $uv python install 3.12
& $uv venv --python 3.12 C:\ntl-train\venv
$py = "C:\ntl-train\venv\Scripts\python.exe"
& $uv pip install --python $py torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& $uv pip install --python $py transformers==5.25.1 peft==0.22.0 accelerate==1.16.0 bitsandbytes==0.50.2 safetensors==0.8.0 `
    tokenizers==0.23.3 numpy==2.5.4 pandas==3.1.2 pyarrow==26.0.1 scikit-learn==1.9.1 scipy==1.18.1 sentencepiece==0.2.3 `
    protobuf==7.36.2 huggingface-hub==2.5.0 einops==0.8.2 tqdm==4.70.1 zstandard==0.25.0
& $uv pip uninstall --python $py kernels  # hub kernels need Triton (absent on Windows); run.cmd also sets USE_HUB_KERNELS=0
& $py -c "import torch, bitsandbytes; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16); print((x @ x).float().abs().mean().item())"
