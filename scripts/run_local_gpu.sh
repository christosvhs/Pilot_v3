#!/bin/bash
#SBATCH --job-name=pilot3-local-gpu
#SBATCH --partition=ml-cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=256G
#
# Runs the whole Pilot3 stack on the allocated GPU node, no Docker and no BSC tunnel:
#
#   vLLM  Llama-Krikri-8B-Instruct   127.0.0.1:$KRIKRI_PORT/v1
#   vLLM  salamandra-7b-instruct     127.0.0.1:$SALAMANDRA_PORT/v1  (only with ENABLE_SALAMANDRA=1)
#   Pilot3 pipeline (uvicorn)        127.0.0.1:$PILOT3_PORT
#   Playground UI (gradio)           0.0.0.0:$UI_PORT
#
# Use either from an interactive allocation:
#   srun --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --mem=256G --pty bash -i
#   bash scripts/run_local_gpu.sh
# or as a batch job (the cluster's sbatch wrapper needs the flags on the command line):
#   sbatch --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --mem=256G scripts/run_local_gpu.sh
# Run scripts/setup.sh once beforehand. Ctrl-C (or job end) stops all services.
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

# Pin GPU visibility for all child processes (vLLM and Pilot3 retriever).
# PCI_BUS_ID ensures CUDA indices match nvidia-smi ordering.
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
gpu_index="${CUDA_VISIBLE_DEVICES%%,*}"

# Run only where the target GPU is visible: a Slurm GPU job or a dedicated GPU server,
# never a cluster login node (which has none).
if ! nvidia-smi -i "$gpu_index" --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    echo "GPU '$gpu_index' is not visible on $(hostname) (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)." >&2
    echo "Set CUDA_VISIBLE_DEVICES to an available GPU index/UUID, or run inside a GPU job." >&2
    exit 1
fi

# Pin all caches, HF downloads, compiler artifacts, and temp/upload dirs under
# $PILOT3_STORAGE_DIR (default <repo>/storage) to match setup.sh and avoid writing to $HOME or /tmp.
source "$REPO/scripts/storage_env.sh"
echo "Storage root: $PILOT3_STORAGE_DIR (HF_HOME=$HF_HOME)"

SALAMANDRA_HF_ID="${SALAMANDRA_HF_ID:-BSC-LT/salamandra-7b-instruct}"
KRIKRI_HF_ID="${KRIKRI_HF_ID:-ilsp/Llama-Krikri-8B-Instruct}"
# Served names must match what pilot3/generator.py requests.
SALAMANDRA_NAME="${PILOT3_SALAMANDRA_MODEL:-salamandra-7b-instruct}"
KRIKRI_NAME="${PILOT3_KRIKRI_MODEL:-Llama-Krikri-8B-Instruct}"

SALAMANDRA_PORT_EXPLICIT="${SALAMANDRA_PORT:+1}"
KRIKRI_PORT_EXPLICIT="${KRIKRI_PORT:+1}"
PILOT3_PORT_EXPLICIT="${PILOT3_PORT:+1}"
SALAMANDRA_PORT="${SALAMANDRA_PORT:-9001}"
KRIKRI_PORT="${KRIKRI_PORT:-9002}"
PILOT3_PORT="${PILOT3_PORT:-8000}"
UI_PORT="${UI_PORT:-8086}"
# Start a Cloudflare quick tunnel for a global https://<random>.trycloudflare.com URL.
# Set PUBLIC_URL=0 to disable and use direct / SSH-forwarded access only.
PUBLIC_URL="${PUBLIC_URL:-1}"

# Salamandra's native window is 8192; Krikri supports more but we keep both equal so the
# pipeline's single PILOT3_MODEL_MAX_CONTEXT applies to whichever is selected.
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
# GPU memory for each vLLM instance, in GiB: Krikri with an 8192-token context needs 19.5.
# The rest of the GPU is left to the retriever (~1.8 GiB), so this fits a 24 GB GPU.
# Converted to vLLM's --gpu-memory-utilization below; GPU_MEM_FRACTION, if set, is used as is.
VLLM_GPU_GIB="${VLLM_GPU_GIB:-19.5}"
# The UI offers only Krikri (PILOT3_HIDDEN in gradio_app/app_handlers.py), so Salamandra is
# off by default. Enabling it needs its weights: ENABLE_SALAMANDRA=1 bash scripts/setup.sh.
ENABLE_SALAMANDRA="${ENABLE_SALAMANDRA:-0}"
ENABLE_KRIKRI="${ENABLE_KRIKRI:-1}"
if [ "$ENABLE_SALAMANDRA" != "1" ] && [ "$ENABLE_KRIKRI" != "1" ]; then
    echo "Both ENABLE_SALAMANDRA and ENABLE_KRIKRI are off; nothing to serve." >&2
    exit 1
fi

LOG_DIR="$REPO/logs/${SLURM_JOB_ID:-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$LOG_DIR"

for venv in .venv-vllm pilot3/.venv .venv-ip; do
    [ -x "$venv/bin/python" ] || { echo "Missing $venv — run scripts/setup.sh first." >&2; exit 1; }
done

port_in_use() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
RESERVED_PORTS=""
port_taken() { port_in_use "$1" || [[ " $RESERVED_PORTS " == *" $1 "* ]]; }
# Internal-only ports (vLLM and Pilot3 pipeline on 127.0.0.1) auto-select a free fallback
# port when not explicitly overridden, avoiding conflicts on shared GPU servers.
resolve_internal_port() {  # var_name, explicit_flag, fallback_start
    local var=$1 explicit=$2 fallback=$3
    local cur="${!var}"
    if ! port_taken "$cur"; then
        RESERVED_PORTS="$RESERVED_PORTS $cur"
        return 0
    fi
    if [ -n "$explicit" ]; then
        echo "Port $cur ($var) is already in use on $(hostname). Choose another value for $var." >&2
        exit 1
    fi
    local p=$fallback
    while port_taken "$p"; do
        p=$((p + 1))
        if [ "$p" -ge 65000 ]; then
            echo "Could not find a free port for $var." >&2
            exit 1
        fi
    done
    echo "Port $cur ($var) is already in use; using $p instead."
    printf -v "$var" '%s' "$p"
    RESERVED_PORTS="$RESERVED_PORTS $p"
}
check_port() {  # var_name, port
    if port_taken "$2"; then
        echo "Port $2 ($1) is already in use on $(hostname). Override it, e.g. $1=$(( $2 + 10000 ))." >&2
        exit 1
    fi
    RESERVED_PORTS="$RESERVED_PORTS $2"
}
check_port UI_PORT "$UI_PORT"
[ "$ENABLE_SALAMANDRA" = "1" ] && resolve_internal_port SALAMANDRA_PORT "$SALAMANDRA_PORT_EXPLICIT" 19001
[ "$ENABLE_KRIKRI" = "1" ] && resolve_internal_port KRIKRI_PORT "$KRIKRI_PORT_EXPLICIT" 19002
resolve_internal_port PILOT3_PORT "$PILOT3_PORT_EXPLICIT" 18000

# Processes outside Slurm (e.g. Docker containers on the node) can occupy the GPU we were
# given; vLLM would then fail on startup with a less obvious error.
n_vllm=$(( (ENABLE_SALAMANDRA == 1) + (ENABLE_KRIKRI == 1) ))
# nvidia-smi ignores CUDA_VISIBLE_DEVICES, so query the first visible GPU explicitly.
IFS=',' read -r gpu_name compute_cap used_mib total_mib < <(
    nvidia-smi -i "$gpu_index" \
        --query-gpu=name,compute_cap,memory.used,memory.total \
        --format=csv,noheader,nounits
)
gpu_name="${gpu_name#"${gpu_name%%[![:space:]]*}"}"
gpu_name="${gpu_name%"${gpu_name##*[![:space:]]}"}"
compute_cap="${compute_cap//[[:space:]]/}"
used_mib="${used_mib//[[:space:]]/}"
total_mib="${total_mib//[[:space:]]/}"

# bfloat16 requires Ampere+ (compute capability >= 8.0); older GPUs like Turing (SM 7.5,
# Quadro RTX 6000) must use float16. Override explicitly via VLLM_DTYPE if needed.
if [ -z "${VLLM_DTYPE:-}" ]; then
    if LC_ALL=C awk -v cc="$compute_cap" 'BEGIN { exit !(cc + 0 < 8.0) }'; then
        VLLM_DTYPE="float16"
    else
        VLLM_DTYPE="bfloat16"
    fi
fi

if [ -z "${GPU_MEM_FRACTION:-}" ]; then
    GPU_MEM_FRACTION=$(LC_ALL=C awk -v g="$VLLM_GPU_GIB" -v t="$total_mib" 'BEGIN { printf "%.4f", g * 1024 / t }')
fi
echo "Target GPU $gpu_index: $gpu_name (compute cap $compute_cap, CUDA_DEVICE_ORDER=$CUDA_DEVICE_ORDER, CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "vLLM gets --dtype $VLLM_DTYPE and --gpu-memory-utilization $GPU_MEM_FRACTION of $(( total_mib / 1024 )) GiB per instance."
need_mib=$(LC_ALL=C awk -v t="$total_mib" -v f="$GPU_MEM_FRACTION" -v n="$n_vllm" 'BEGIN { printf "%d", t * f * n }')
if [ $(( total_mib - used_mib )) -lt "$need_mib" ]; then
    echo "GPU on $(hostname) has $(( (total_mib - used_mib) / 1024 )) GiB free; vLLM needs ~$(( need_mib / 1024 )) GiB." >&2
    echo "It is used by other processes. On Slurm, resubmit with --exclude=$(hostname);" >&2
    echo "on a dedicated server, pick a free GPU with CUDA_VISIBLE_DEVICES." >&2
    exit 1
fi

PIDS=()
TUNNEL_PID=""
URL_FILE="$REPO/logs/pilot3-url-latest.txt"
cleanup() {
    trap - EXIT INT TERM
    echo "Stopping services..."
    [ -n "$TUNNEL_PID" ] && kill "$TUNNEL_PID" 2>/dev/null || true
    for pid in "${PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
    rm -f "$URL_FILE"
}
trap cleanup EXIT INT TERM

wait_http() {  # url, name, pid, timeout_s
    local url=$1 name=$2 pid=$3 timeout=$4 t=0
    echo -n "Waiting for $name"
    until curl -sf -o /dev/null "$url"; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo; echo "$name exited; see $LOG_DIR" >&2; exit 1
        fi
        if [ "$t" -ge "$timeout" ]; then
            echo; echo "$name not ready after ${timeout}s; see $LOG_DIR" >&2; exit 1
        fi
        sleep 5; t=$((t + 5)); echo -n "."
    done
    echo " ready"
}

start_vllm() {  # hf_id, served_name, port, log_name
    local extra_args=()
    if [ -n "${VLLM_ATTENTION_BACKEND:-}" ]; then
        extra_args+=(--attention-backend "$VLLM_ATTENTION_BACKEND")
    fi
    # The venv's bin must be on PATH: FlashInfer JIT-compiles kernels with its `ninja`.
    PATH="$REPO/.venv-vllm/bin:$PATH" .venv-vllm/bin/vllm serve "$1" \
        --served-model-name "$2" \
        --host 127.0.0.1 --port "$3" \
        --dtype "$VLLM_DTYPE" \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization "$GPU_MEM_FRACTION" \
        ${extra_args[@]+"${extra_args[@]}"} \
        > "$LOG_DIR/$4.log" 2>&1 &
    PIDS+=($!)
}

# Start the vLLM instances one after the other: each sizes its KV cache from the memory
# free at startup, so concurrent starts can race for the same memory.
if [ "$ENABLE_SALAMANDRA" = "1" ]; then
    start_vllm "$SALAMANDRA_HF_ID" "$SALAMANDRA_NAME" "$SALAMANDRA_PORT" vllm-salamandra
    wait_http "http://127.0.0.1:$SALAMANDRA_PORT/health" "vLLM Salamandra" "${PIDS[-1]}" 1200
fi

if [ "$ENABLE_KRIKRI" = "1" ]; then
    start_vllm "$KRIKRI_HF_ID" "$KRIKRI_NAME" "$KRIKRI_PORT" vllm-krikri
    wait_http "http://127.0.0.1:$KRIKRI_PORT/health" "vLLM Krikri" "${PIDS[-1]}" 1200
fi

# Pilot3 pipeline. These replace the tunnel endpoints from pilot3/.env.
(
    cd pilot3
    # Fallback endpoint for any model without its own base: whichever vLLM is running.
    if [ "$ENABLE_SALAMANDRA" = "1" ]; then fallback_port="$SALAMANDRA_PORT"; else fallback_port="$KRIKRI_PORT"; fi
    export LLM_API_BASE="http://127.0.0.1:$fallback_port/v1"
    export LLM_API_KEY=EMPTY
    if [ "$ENABLE_SALAMANDRA" = "1" ]; then
        export PILOT3_SALAMANDRA_API_BASE="http://127.0.0.1:$SALAMANDRA_PORT/v1"
    else
        unset PILOT3_SALAMANDRA_API_BASE
    fi
    if [ "$ENABLE_KRIKRI" = "1" ]; then
        export PILOT3_KRIKRI_API_BASE="http://127.0.0.1:$KRIKRI_PORT/v1"
    else
        unset PILOT3_KRIKRI_API_BASE
    fi
    export PILOT3_SALAMANDRA_MODEL="$SALAMANDRA_NAME"
    export PILOT3_KRIKRI_MODEL="$KRIKRI_NAME"
    export PILOT3_MODEL_MAX_CONTEXT="$MAX_MODEL_LEN"
    export PYTHONUNBUFFERED=1
    exec .venv/bin/uvicorn server:app --host 127.0.0.1 --port "$PILOT3_PORT"
) > "$LOG_DIR/pilot3-server.log" 2>&1 &
PIDS+=($!)
# First start downloads the BGE-M3 retriever and its Chroma index (~2.4 GB).
wait_http "http://127.0.0.1:$PILOT3_PORT/health" "Pilot3 pipeline" "${PIDS[-1]}" 1800

# Playground UI (same env as the UI Dockerfile / docker-compose, with local paths).
(
    export PERSISTENT_DATA="$REPO/playground-data"
    export PILOT3_ENDPOINT="http://127.0.0.1:$PILOT3_PORT"
    export ELOQ_PROBE_MODELS_ON_LOAD=false
    export LLM_BACKEND=bsc
    export GRADIO_SERVER_NAME=0.0.0.0
    export GRADIO_SERVER_PORT="$UI_PORT"
    export PYTHONUNBUFFERED=1
    .venv-ip/bin/python -m prep_scripts.prepare_users
    exec .venv-ip/bin/python -m gradio_app.app
) > "$LOG_DIR/ui.log" 2>&1 &
PIDS+=($!)
wait_http "http://127.0.0.1:$UI_PORT/" "Playground UI" "${PIDS[-1]}" 600

ensure_cloudflared() {
    if command -v cloudflared >/dev/null 2>&1; then
        return 0
    fi
    local arch tmp_bin
    case "$(uname -m)" in
        x86_64|amd64) arch="amd64" ;;
        aarch64|arm64) arch="arm64" ;;
        *) echo "Unsupported architecture $(uname -m) for cloudflared." >&2; return 1 ;;
    esac
    echo "Downloading cloudflared (linux-$arch) into $PILOT3_BIN_DIR..."
    tmp_bin="$PILOT3_BIN_DIR/cloudflared.tmp.$$"
    curl -fsSL "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$arch" -o "$tmp_bin" || {
        rm -f "$tmp_bin"
        return 1
    }
    chmod +x "$tmp_bin"
    mv "$tmp_bin" "$PILOT3_BIN_DIR/cloudflared"
}

PUBLIC_LINK=""
if [ "$PUBLIC_URL" = "1" ]; then
    if ensure_cloudflared; then
        cf_home="$PILOT3_STORAGE_DIR/config/cloudflared"
        mkdir -p "$cf_home"
        cf_args=(tunnel --no-autoupdate --url "http://127.0.0.1:$UI_PORT")
        if [ -n "${CLOUDFLARED_PROTOCOL:-}" ]; then
            cf_args+=(--protocol "$CLOUDFLARED_PROTOCOL")
        fi
        (
            export HOME="$cf_home"
            exec cloudflared "${cf_args[@]}"
        ) > "$LOG_DIR/cloudflared.log" 2>&1 &
        TUNNEL_PID=$!

        echo -n "Waiting for Cloudflare public link"
        for _ in $(seq 1 60); do
            if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then
                echo; echo "cloudflared exited early; see $LOG_DIR/cloudflared.log" >&2
                break
            fi
            PUBLIC_LINK="$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG_DIR/cloudflared.log" 2>/dev/null | head -1 || true)"
            if [ -n "$PUBLIC_LINK" ]; then
                echo " ready"
                printf '%s\n' "$PUBLIC_LINK" > "$LOG_DIR/public-url.txt"
                printf '%s\n' "$PUBLIC_LINK" > "$URL_FILE"
                break
            fi
            sleep 2; echo -n "."
        done
        if [ -z "$PUBLIC_LINK" ] && kill -0 "$TUNNEL_PID" 2>/dev/null; then
            echo
            echo "No public link after 2 minutes; see $LOG_DIR/cloudflared.log (try CLOUDFLARED_PROTOCOL=http2 if UDP 7844 is blocked)." >&2
        fi
    else
        echo "Could not install cloudflared; continuing without a public link." >&2
    fi
fi

NODE="$(hostname)"
echo
echo "All services are up on $NODE. Logs: $LOG_DIR"
if [ -n "$PUBLIC_LINK" ]; then
    echo
    echo "    Public link (anyone with it can open the login page):  $PUBLIC_LINK"
    echo "    Also saved in $URL_FILE"
    echo
fi
cat <<EOF
Local UI: http://$NODE:$UI_PORT
If that address is not reachable from your machine, forward the port over SSH, e.g.:
  ssh -N -L $UI_PORT:$NODE:$UI_PORT <user>@<host you can ssh to>
then open http://localhost:$UI_PORT  (Task configuration: "Pilot3 RAG (Call Center)").
Press Ctrl-C to stop everything.
EOF

# Exit (and clean up) as soon as any service dies.
wait -n "${PIDS[@]}"
echo "A service exited; see $LOG_DIR" >&2
