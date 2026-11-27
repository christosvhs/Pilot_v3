#!/bin/bash
# One-time setup for running the Pilot3 stack on a local GPU (no Docker, no BSC tunnel).
# Run it on a compute node, not the login node, e.g.:
#   srun --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 \
#        --mem=256G bash scripts/setup.sh
#
# Creates three uv virtualenvs (their dependency pins conflict, so they are kept apart):
#   .venv-vllm     vLLM, serves Salamandra and Krikri behind an OpenAI-compatible API
#   pilot3/.venv   the Pilot3 FastAPI pipeline (BGE-M3 retriever + Chroma)
#   .venv-ip       the Interactive Playground UI
# and downloads the LLMs into the HuggingFace cache ($PILOT3_HF_HOME, default ~/.cache/huggingface):
# Krikri always, Salamandra only with ENABLE_SALAMANDRA=1 (it is off by default in run_local_gpu.sh).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Shared HF cache; must match run_local_gpu.sh. Overrides the node-local HF_HOME that
# interactive shells on the GPU nodes get from /etc/profile.d/ml_caches.sh.
export HF_HOME="${PILOT3_HF_HOME:-$HOME/.cache/huggingface}"

VLLM_VERSION="${VLLM_VERSION:-0.31.0}"   # tested version; empty = latest
SALAMANDRA_HF_ID="${SALAMANDRA_HF_ID:-BSC-LT/salamandra-7b-instruct}"
KRIKRI_HF_ID="${KRIKRI_HF_ID:-ilsp/Llama-Krikri-8B-Instruct}"

# Run only where a GPU is visible: a Slurm GPU job or a dedicated GPU server, never the
# cluster's login node (which has none).
if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "No GPU visible on $(hostname). On the cluster, run this inside a GPU job (srun/sbatch)." >&2
    exit 1
fi

echo "== vLLM env (.venv-vllm)"
[ -x .venv-vllm/bin/python ] || uv venv --python 3.12 .venv-vllm
VIRTUAL_ENV="$REPO/.venv-vllm" uv pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}" "huggingface_hub[cli]"

echo "== Pilot3 pipeline env (pilot3/.venv)"
[ -x pilot3/.venv/bin/python ] || uv venv --python 3.11 pilot3/.venv
# Default PyPI torch wheels on Linux are CUDA builds, so the retrievers use the GPU too.
VIRTUAL_ENV="$REPO/pilot3/.venv" uv pip install torch==2.6.0 -r pilot3/requirements.txt

echo "== UI env (.venv-ip)"
[ -x .venv-ip/bin/python ] || uv venv --python 3.10 .venv-ip
# Same recipe as the UI Dockerfile: pinned deps without resolution, CPU torch, newer openai.
VIRTUAL_ENV="$REPO/.venv-ip" uv pip install --no-deps -r requirements.txt
VIRTUAL_ENV="$REPO/.venv-ip" uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV="$REPO/.venv-ip" uv pip install openai==1.102.0

echo "== Downloading LLM weights"
[ "${ENABLE_SALAMANDRA:-0}" = "1" ] && .venv-vllm/bin/hf download "$SALAMANDRA_HF_ID"
.venv-vllm/bin/hf download "$KRIKRI_HF_ID"

echo "Setup done. Start the stack with: bash scripts/run_local_gpu.sh"
