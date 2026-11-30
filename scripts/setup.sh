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
# and downloads the LLMs into the HuggingFace cache ($PILOT3_HF_HOME, default <repo>/storage/hf-cache):
# Krikri always, Salamandra only with ENABLE_SALAMANDRA=1 (it is off by default in run_local_gpu.sh).
# All uv, pip, Python, HF, and temporary files stay under $PILOT3_STORAGE_DIR (default <repo>/storage).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Shared storage/cache paths; must match run_local_gpu.sh. Overrides system-wide HF_HOME
# and keeps uv/pip/HF/tmp data inside the repo storage directory instead of $HOME or /tmp.
source "$REPO/scripts/storage_env.sh"
echo "== Storage root: $PILOT3_STORAGE_DIR (HF_HOME=$HF_HOME)"

VLLM_VERSION="${VLLM_VERSION:-0.19.1}"   # last release with CUDA 12.8 PyPI wheel (driver >= 570); empty = latest
SALAMANDRA_HF_ID="${SALAMANDRA_HF_ID:-BSC-LT/salamandra-7b-instruct}"
KRIKRI_HF_ID="${KRIKRI_HF_ID:-ilsp/Llama-Krikri-8B-Instruct}"

# Pin GPU visibility before touching CUDA/PyTorch. PCI_BUS_ID matches nvidia-smi indices.
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
gpu_index="${CUDA_VISIBLE_DEVICES%%,*}"

# Run only where the target GPU is visible: a Slurm GPU job or a dedicated GPU server,
# never a cluster login node (which has none).
if ! gpu_name="$(nvidia-smi -i "$gpu_index" --query-gpu=name --format=csv,noheader 2>/dev/null)"; then
    echo "GPU '$gpu_index' is not visible on $(hostname) (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)." >&2
    echo "Set CUDA_VISIBLE_DEVICES to an available GPU index/UUID, or run inside a GPU job." >&2
    exit 1
fi
echo "== Target GPU: index $gpu_index ($gpu_name, CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER)"

# Ensure uv is available; if missing, install it into $PILOT3_BIN_DIR without touching $HOME.
if ! command -v uv >/dev/null 2>&1; then
    echo "== Installing uv into $PILOT3_BIN_DIR"
    UV_UNMANAGED_INSTALL="$PILOT3_BIN_DIR" curl -LsSf https://astral.sh/uv/install.sh | sh
fi
# Ensure cloudflared is available in $PILOT3_BIN_DIR for the public URL quick tunnel.
if [ "${PUBLIC_URL:-1}" = "1" ] && ! command -v cloudflared >/dev/null 2>&1; then
    case "$(uname -m)" in
        x86_64|amd64) _cf_arch="amd64" ;;
        aarch64|arm64) _cf_arch="arm64" ;;
        *) _cf_arch="" ;;
    esac
    if [ -n "$_cf_arch" ]; then
        echo "== Installing cloudflared (linux-$_cf_arch) into $PILOT3_BIN_DIR"
        _cf_tmp="$PILOT3_BIN_DIR/cloudflared.tmp.$$"
        curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$_cf_arch" -o "$_cf_tmp"
        chmod +x "$_cf_tmp"
        mv "$_cf_tmp" "$PILOT3_BIN_DIR/cloudflared"
        unset _cf_tmp
    fi
    unset _cf_arch
fi
echo "== Tools: uv=$(command -v uv) nvcc=$(command -v nvcc || echo not-found) cloudflared=$(command -v cloudflared || echo not-found)"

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
