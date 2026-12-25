#!/usr/bin/env bash
set -e
export PATH="/root/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="/root/.local/bin:$PATH"
fi
if [ ! -d /root/wsl_cuda_venv ]; then
  uv venv /root/wsl_cuda_venv --python 3.12
fi
uv pip install --python /root/wsl_cuda_venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124
uv pip install --python /root/wsl_cuda_venv/bin/python numpy ninja setuptools matplotlib

cd /mnt/c/Users/kohei/.gemini/antigravity/scratch/mini-llama-inference-lab/cuda_kernels
/root/wsl_cuda_venv/bin/python setup.py build_ext --inplace
cp mini_llama_cuda_ext*.so /mnt/c/Users/kohei/.gemini/antigravity/scratch/mini-llama-inference-lab/
cd /mnt/c/Users/kohei/.gemini/antigravity/scratch/mini-llama-inference-lab
/root/wsl_cuda_venv/bin/python bench_e18_cuda_ext.py
