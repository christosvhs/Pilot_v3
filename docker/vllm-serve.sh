#!/bin/bash
# Entrypoint of the vLLM containers in docker-compose.gpu.yml: `vllm serve "$@"` with a fixed
# amount of GPU memory instead of a fraction, so one setting fits a 24 GB and an 80 GB GPU.
#
#   VLLM_GPU_GIB      GiB of GPU memory for vLLM (weights + CUDA graphs + KV cache).
#                     Krikri needs ~18.4 GiB before KV cache; 1 GiB of KV cache holds one
#                     8192-token context. The rest of the GPU is left to the retriever.
#   GPU_MEM_FRACTION  if set, used as --gpu-memory-utilization directly (VLLM_GPU_GIB ignored).
set -euo pipefail

if [ -n "${GPU_MEM_FRACTION:-}" ]; then
    frac="$GPU_MEM_FRACTION"
    echo "[vllm-serve] --gpu-memory-utilization $frac (GPU_MEM_FRACTION)"
else
    total_mib="$(python3 -c 'import torch; print(torch.cuda.mem_get_info()[1] // 2**20)')"
    frac="$(python3 -c "
gib, total = float('${VLLM_GPU_GIB:-19.5}'), ${total_mib} / 1024
if gib > 0.95 * total:
    raise SystemExit(f'[vllm-serve] VLLM_GPU_GIB={gib} does not fit this GPU ({total:.1f} GiB)')
print(f'{gib / total:.4f}')")"
    echo "[vllm-serve] GPU has ${total_mib} MiB; vLLM gets ${VLLM_GPU_GIB:-19.5} GiB" \
         "= --gpu-memory-utilization $frac"
fi

exec vllm serve "$@" --gpu-memory-utilization "$frac"
