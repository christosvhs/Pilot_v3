#!/bin/bash
# Shared storage and cache layout for scripts/setup.sh and scripts/run_local_gpu.sh.
#
# Keeps all downloaded models/indexes, uv/pip caches, Python runtimes, vLLM/Triton/FlashInfer/
# PyTorch compilation caches, and temporary/upload files inside PILOT3_STORAGE_DIR (default:
# <repo>/storage) instead of $HOME or /tmp.
#
# Expects REPO to be set by the caller before sourcing; falls back to the parent of scripts/.
if [ -z "${REPO:-}" ]; then
    REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

export PILOT3_STORAGE_DIR="${PILOT3_STORAGE_DIR:-$REPO/storage}"
export PILOT3_BIN_DIR="$PILOT3_STORAGE_DIR/bin"

# Prepend repo-local bin dir (e.g. for uv installed under storage/bin) to PATH.
case ":$PATH:" in
    *":$PILOT3_BIN_DIR:"*) ;;
    *) export PATH="$PILOT3_BIN_DIR:$PATH" ;;
esac

# Expose system CUDA toolkit (nvcc) for FlashInfer/vLLM kernel JIT when it is installed
# under /usr/local/cuda* but not on the default login or systemd PATH.
if [ -z "${CUDA_HOME:-}" ]; then
    for _cuda_dir in /usr/local/cuda /usr/local/cuda-12.8 /usr/local/cuda-12; do
        if [ -x "$_cuda_dir/bin/nvcc" ]; then
            export CUDA_HOME="$_cuda_dir"
            break
        fi
    done
    unset _cuda_dir
fi
if [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/bin" ]; then
    case ":$PATH:" in
        *":$CUDA_HOME/bin:"*) ;;
        *) export PATH="$CUDA_HOME/bin:$PATH" ;;
    esac
fi

# HuggingFace models, Chroma indexes, and sentence-transformers cache.
# Overrides any system-wide HF_* variables (e.g. from /etc/profile.d).
export HF_HOME="${PILOT3_HF_HOME:-$PILOT3_STORAGE_DIR/hf-cache}"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_XET_CACHE="$HF_HOME/xet"
export SENTENCE_TRANSFORMERS_HOME="$HF_HOME/sentence_transformers"
unset TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE

# Standard XDG directories (covers libraries that respect XDG_* instead of writing to $HOME).
export XDG_CACHE_HOME="$PILOT3_STORAGE_DIR/cache"
export XDG_CONFIG_HOME="$PILOT3_STORAGE_DIR/config"
export XDG_DATA_HOME="$PILOT3_STORAGE_DIR/data"
export XDG_STATE_HOME="$PILOT3_STORAGE_DIR/state"

# uv / pip caches and uv-managed Python installations.
export UV_CACHE_DIR="$PILOT3_STORAGE_DIR/cache/uv"
export UV_PYTHON_INSTALL_DIR="$PILOT3_STORAGE_DIR/uv-python"
export UV_TOOL_DIR="$PILOT3_STORAGE_DIR/uv-tools"
export PIP_CACHE_DIR="$PILOT3_STORAGE_DIR/cache/pip"

# GPU runtime / kernel compiler caches (vLLM, Triton, FlashInfer, PyTorch, CUDA JIT, Numba).
export VLLM_CACHE_ROOT="$PILOT3_STORAGE_DIR/cache/vllm"
export VLLM_CONFIG_ROOT="$PILOT3_STORAGE_DIR/config/vllm"
export TRITON_CACHE_DIR="$PILOT3_STORAGE_DIR/cache/triton"
export FLASHINFER_WORKSPACE_DIR="$PILOT3_STORAGE_DIR/cache/flashinfer"
export TORCH_HOME="$PILOT3_STORAGE_DIR/cache/torch"
export TORCH_EXTENSIONS_DIR="$PILOT3_STORAGE_DIR/cache/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$PILOT3_STORAGE_DIR/cache/torchinductor"
export CUDA_CACHE_PATH="$PILOT3_STORAGE_DIR/cache/nv"
export NUMBA_CACHE_DIR="$PILOT3_STORAGE_DIR/cache/numba"
export MPLCONFIGDIR="$PILOT3_STORAGE_DIR/cache/matplotlib"

# Temporary files, Gradio cache, and app uploads.
export TMPDIR="$PILOT3_STORAGE_DIR/tmp"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export GRADIO_TEMP_DIR="$TMPDIR/gradio"
export UPLOAD_DIR="$TMPDIR/uploads"
export GENERIC_UPLOAD="$TMPDIR/uploads"

# Linux AF_UNIX socket paths are capped at 108 bytes. vLLM appends a 36-char UUID to
# VLLM_RPC_BASE_PATH (which defaults to TMPDIR), so fall back to /tmp for 0-byte IPC sockets
# only when TMPDIR is long enough to risk hitting the kernel limit.
if [ -z "${VLLM_RPC_BASE_PATH:-}" ] && [ "${#TMPDIR}" -gt 65 ] && [ -w /tmp ]; then
    export VLLM_RPC_BASE_PATH="/tmp"
fi

mkdir -p \
    "$PILOT3_BIN_DIR" \
    "$HF_HOME" \
    "$XDG_CACHE_HOME" \
    "$XDG_CONFIG_HOME" \
    "$XDG_DATA_HOME" \
    "$XDG_STATE_HOME" \
    "$UV_CACHE_DIR" \
    "$UV_PYTHON_INSTALL_DIR" \
    "$UV_TOOL_DIR" \
    "$PIP_CACHE_DIR" \
    "$VLLM_CACHE_ROOT" \
    "$VLLM_CONFIG_ROOT" \
    "$TRITON_CACHE_DIR" \
    "$FLASHINFER_WORKSPACE_DIR" \
    "$TORCH_HOME" \
    "$TORCH_EXTENSIONS_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" \
    "$CUDA_CACHE_PATH" \
    "$NUMBA_CACHE_DIR" \
    "$MPLCONFIGDIR" \
    "$TMPDIR" \
    "$GRADIO_TEMP_DIR" \
    "$UPLOAD_DIR"
