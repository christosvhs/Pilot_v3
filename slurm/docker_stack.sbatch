#!/bin/bash
#SBATCH --job-name=pilot3-docker
#SBATCH --partition=ml-cluster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/pilot3-docker-%j.log
# Get SIGTERM 2 minutes before the time limit, so the containers are stopped in time.
#SBATCH --signal=B:TERM@120
#
# Runs the Docker stack (docker-compose.gpu.yml) as a Slurm batch job. Docker containers are
# not part of the job, so Slurm cannot stop them; this script runs `docker compose down` when
# the job ends (scancel, time limit, or error). Do not start the stack by hand on the cluster.
#
# Submit from the repo folder (the cluster's sbatch wrapper needs the flags on the command line):
#   sbatch --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 \
#          --mem=64G --time=08:00:00 slurm/docker_stack.sbatch
# When the stack is up, the job log prints a public link (https://<random>.trycloudflare.com)
# that anyone can open, and writes it to logs/pilot3-url-<jobid>.txt. The link changes with
# every job. Users still log in. For no public link (SSH tunnel only), submit with PUBLIC_URL=0:
#   PUBLIC_URL=0 sbatch ... slurm/docker_stack.sbatch
# Stop:
#   scancel <jobid>
#
# The containers run as your user, so all files they write belong to you. The HF cache is on
# the node's local NVMe disk, not /workspace: it is kept for later jobs on the same node.
# Remove it with: rm -rf /opt/dlami/nvme/$USER/pilot3-hf-cache (inside a job on that node).
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

if [ -z "${SLURM_JOB_ID:-}" ] || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "Run this with sbatch, in a GPU job (see the header of this file)." >&2
    exit 1
fi

# Docker does not know which GPU Slurm allocated; pass its UUID.
export GPU_DEVICE="$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -1)"
export HF_CACHE_DIR="${HF_CACHE_DIR:-/opt/dlami/nvme/$USER/pilot3-hf-cache}"
export RUN_AS="$(id -u):$(id -g)"
# Never restart outside the job (e.g. when the Docker daemon restarts).
export RESTART_POLICY=no
UI_PORT="${UI_PORT:-8086}"
export UI_PORT
PUBLIC_URL="${PUBLIC_URL:-1}"
# The "public" profile adds the Cloudflare tunnel container. Exported, so that `down` in
# cleanup() removes the tunnel too.
if [ "$PUBLIC_URL" = "1" ]; then
    export COMPOSE_PROFILES=public
fi
URL_FILE="logs/pilot3-url-${SLURM_JOB_ID}.txt"

# Create the mounted folders as our user; Docker would create missing ones as root.
mkdir -p "$HF_CACHE_DIR" playground-data

COMPOSE=(docker compose -f docker-compose.gpu.yml)
LOGS_PID=""

STARTED=0

cleanup() {
    local status=$?
    trap - EXIT TERM INT
    echo "[$(date +%T)] Job ending: stopping the containers."
    [ -n "$LOGS_PID" ] && kill "$LOGS_PID" 2>/dev/null || true
    # If start-up failed, keep the cause in the job log: the containers are removed below.
    if [ "$STARTED" = 0 ] && [ "$status" != 0 ]; then
        echo "[$(date +%T)] Start-up failed. Last lines of each container log:"
        "${COMPOSE[@]}" logs --tail 200 --no-color || true
    fi
    "${COMPOSE[@]}" down --timeout 20 || true
    rm -f "$URL_FILE"
    echo "[$(date +%T)] Containers stopped."
}
trap cleanup EXIT TERM INT

echo "[$(date +%T)] Node $(hostname), GPU $GPU_DEVICE, HF cache $HF_CACHE_DIR"
# The first start on a node downloads ~16 GB of models and indexes; `up` waits until the UI is started.
"${COMPOSE[@]}" up -d --build
STARTED=1

echo
echo "[$(date +%T)] Stack is up."
if [ "$PUBLIC_URL" = "1" ]; then
    # The tunnel prints its random URL a few seconds after it starts.
    URL=""
    for _ in $(seq 1 60); do
        URL="$(docker logs pilot3-tunnel 2>&1 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' | head -1 || true)"
        [ -n "$URL" ] && break
        sleep 2
    done
    if [ -n "$URL" ]; then
        echo "$URL" > "$URL_FILE"
        echo
        echo "    Public link (anyone with it can open the login page):  $URL"
        echo "    Also saved in $URL_FILE"
        echo
    else
        echo "No public link after 2 minutes; see the pilot3-tunnel lines below."
    fi
fi
echo "Without the public link, from your machine:  ssh -N -L ${UI_PORT}:$(hostname):${UI_PORT} hyperpod"
echo "then open http://localhost:${UI_PORT}."
echo
echo "    To stop and take Docker down:  scancel ${SLURM_JOB_ID}"
echo

# Follow the container logs until the job is cancelled or reaches its time limit.
"${COMPOSE[@]}" logs -f &
LOGS_PID=$!
wait "$LOGS_PID" || true
