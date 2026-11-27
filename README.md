# Pilot3 RAG on the BSC Interactive Playground

This fork runs the **Pilot_3 RAG pipeline** (BGE-M3 retriever + Llama-Krikri-8B) behind the
**BSC Interactive Playground** UI. Two containers come up on your own machine; the only
remote piece is the LLM, which runs on a BSC GPU VM and is reached over an SSH tunnel.

```
Browser ──▶ localhost:8086  (IP UI container)
                 │  pilot3-http://pilot3-server:8000   (Docker bridge network)
                 ▼
            pilot3-server  (Pilot_3 FastAPI + BGE-M3 retriever, CPU)
                 │  PILOT3_SALAMANDRA_API_BASE = http://host.docker.internal:9001/v1
                 │  PILOT3_KRIKRI_API_BASE     = http://host.docker.internal:9002/v1
                 ▼
            SSH tunnel on your host  localhost:9001 ──▶ BSC VM vLLM (Salamandra)
                                     localhost:9002 ──▶ BSC VM vLLM (Krikri)
```

Everything except the LLM is CPU-only, so the whole stack runs locally.


The integration itself is: `pilot3/` (the vendored pipeline — `server.py`, `pipeline.py`,
`retriever.py`, `generator.py`, its own Dockerfile), a `Pilot3TaskHandler` in
`gradio_app/backend/task_handlers.py`, a relaxed LLM-selection gate in
`gradio_app/app_handlers.py`, and the task config at
`playground-data/configurations/task_configs/pilot3_rag.json`.

> **Running on the Slurm GPU cluster instead?** Everything runs on a GPU node, nothing on the
> login node, and the LLM is served locally with vLLM (no BSC tunnel). Two ways:
> - [Docker on a Slurm GPU node](#docker-on-a-slurm-gpu-node): one batch job, no Python
>   environments to set up. Recommended.
> - [Local GPU on Slurm](#local-gpu-on-slurm-no-docker-no-tunnel): native, with uv environments.
>
> For a permanent install on a dedicated GPU server (Docker or native), see [DEPLOY_SERVER.md](DEPLOY_SERVER.md).

## Prerequisites

- **Docker.** Docker Desktop works as-is. With Colima, use the Apple Virtualization
  backend — the default QEMU backend needs `qemu-img`, whereas `vz` is built into macOS 13+:
  ```bash
  colima start --vm-type vz --cpu 4 --memory 6
  ```
  > A profile's VM type is fixed at creation. To convert an existing QEMU profile:
  > `colima delete default && colima start --vm-type vz --cpu 4 --memory 6`.
- **Your own SSH account on the BSC VM.** vLLM binds to `127.0.0.1` inside the VM, so the
  only way to reach it is a tunnel that terminates in your own account. Request one from
  BSC, put the private key at `~/.ssh/bsc_vllm`, and `chmod 600 ~/.ssh/bsc_vllm` — SSH
  refuses keys that are readable by others.
- **The current vLLM ports.** Each model is served by its own vLLM instance on its own port
  (at the time of writing Salamandra on `58093`, Krikri on `58105`). BSC stops the models
  between sessions and the ports can change on restart, so ask them for the live ones.
- **~11 GB free disk and roughly 35 minutes for the first run.** Measured end-to-end on a
  Mac with an empty cache: 27 minutes to build both images (about 4 GB of wheels, including
  two separate torch installs), then 9 minutes on first startup while the pipeline downloads
  the retriever model and its Chroma index from HuggingFace. All are public — no
  HF token needed. Disk goes to the UI image (4.3 GB), the pipeline image (2.4 GB), base
  images (0.4 GB) and the model cache (about 2.4 GB).


## 1. Clone and configure

```bash
git clone <repo-url> && cd eloquence-interactive-playground-BSC
cp pilot3/.env.example pilot3/.env
```

## 2. Open the tunnel to the BSC LLM

Keep this terminal open for as long as you use the app — generation needs it:

```bash
ssh -i ~/.ssh/bsc_vllm -o IdentitiesOnly=yes -N \
  -L 9001:127.0.0.1:<SALAMANDRA_PORT> \
  -L 9002:127.0.0.1:<KRIKRI_PORT> \
  <your-bsc-user>@212.128.227.234
```

`9001` and `9002` are the local ports; they must match `PILOT3_SALAMANDRA_API_BASE` and
`PILOT3_KRIKRI_API_BASE` in `pilot3/.env`. `<SALAMANDRA_PORT>` / `<KRIKRI_PORT>` are where
each vLLM listens inside the VM. If you only need one model, forward only its port. Either
variable can be left unset, and that model then uses `LLM_API_BASE`.

`-o IdentitiesOnly=yes` is not optional. Without it SSH offers every key in your agent first
and BSC cuts the connection with `Too many authentication failures` before reaching
`bsc_vllm`.

Confirm the endpoints before touching the UI. Each must return JSON listing the model id
set in `pilot3/.env` (`PILOT3_SALAMANDRA_MODEL` / `PILOT3_KRIKRI_MODEL`):

```bash
curl -s localhost:9001/v1/models   # salamandra-7b-instruct
curl -s localhost:9002/v1/models   # Llama-Krikri-8B-Instruct
```

An empty reply means the tunnel is up but that model isn't running on BSC.

## 3. Build and start the stack

```bash
docker compose up -d --build     # or: make deploy
docker compose logs -f           # tail both services
```

Wait for:

- `pilot3-server` → `Uvicorn running on http://0.0.0.0:8000`
- `eloquence-ip-bsc` → `Running on local URL: http://0.0.0.0:8086`


## 4. Use it

1. Open `http://localhost:8086`.
2. Log in with an account from `prep_scripts/prepare_users.py`. The UI seeds its user
   database on first container start, so a fresh clone works without extra steps.
3. Playground → **Task configuration: "Pilot3 RAG (Call Center)"**.
4. Type a question and submit. The answer appears in the chat, retrieved documents in the
   right-hand panel.

### Model options

The pipeline supports three options. Each one is a fixed pair of response generator and retriever:

| Option | Generator (`llm_type`) | Retriever (`retriever_type`) |
|---|---|---|
| `Llama-Krikri-8B + fine-tuned BGE-M3 (Pilot3)` (shown, default) | Llama-Krikri-8B (`krikri`) | `Cutting3dg3/BGE_M3_TID_d_en_el`, BGE-M3 fine-tuned for English and Greek dialogues, over `Cutting3dg3/bge-m3-tid-chromadb` (`bge`) |
| `Llama-Krikri-8B + fine-tuned LaBSE (Pilot3)` (hidden) | Llama-Krikri-8B (`krikri`) | `Cutting3dg3/LaBSE-TID` over `Cutting3dg3/labse-tid-chromadb` (`finetuned`) |
| `Salamandra-7B + baseline LaBSE (Pilot3)` (hidden) | Salamandra-7B (`salamandra`) | stock `sentence-transformers/LaBSE` over the same LaBSE index (`baseline`) |

The pairs are defined in `PILOT3_OPTIONS` (`gradio_app/backend/task_handlers.py`), and the
retrievers in `RETRIEVER_SPECS` (`pilot3/retriever.py`). The `Available LLMs` radio under
**Task & Model Selection** shows only the default option. To offer another one again, remove it
from `PILOT3_HIDDEN` in `gradio_app/app_handlers.py`. For the Salamandra option on the
local-GPU path, also set `ENABLE_SALAMANDRA=1` (see below), since Salamandra is not loaded by
default. With several options shown, you can switch between turns; the change takes effect on
the next message.

Only the BGE-M3 retriever is loaded at server start. A LaBSE retriever loads the first time
its option is used, which takes a few minutes on the first use, because its model and index
(~3.7 GB) are downloaded then. The server log shows which retriever ran
(`[RETRIEVER:bge]`, `[RETRIEVER:finetuned]` or `[RETRIEVER:baseline]`), followed by the
`[GENERATOR]` line.

The BGE-M3 retriever uses the last 5 turns of the dialogue and drops documents with a cosine
distance above 0.45 (set `BGE_MAX_DISTANCE` on the pipeline to change it). With the LaBSE
retrievers the cut-off is 0.60.

Switching changes both the model name and the endpoint the pipeline calls: Salamandra goes
to `PILOT3_SALAMANDRA_API_BASE`, Krikri to `PILOT3_KRIKRI_API_BASE`. The server log shows
which endpoint was used, e.g. `[GENERATOR] Sending 1 turns to 'Llama-Krikri-8B-Instruct' at
http://host.docker.internal:9002/v1`. If Krikri fails with `Connection error`, its tunnel
(`9002`) is missing or Krikri isn't running on BSC. A `404` means `PILOT3_KRIKRI_MODEL`
doesn't match the id from `curl localhost:9002/v1/models`.

After editing `pilot3/.env`, run `docker compose up -d server`. A plain `restart` does not
reload `env_file`.

The generation parameters under **LLM Parameters** (temperature, top-p, max tokens) are
forwarded to the pipeline on all paths. Temperature 0 (the default) is greedy decoding: the
same question gives the same answer, and top-p has no effect. Top-p starts at 0.05, since 0
is not a valid value. The **Prompt Settings** section is hidden for the Pilot3 task, because the
pipeline uses its own system prompt (`pilot3/generator.py`).

**One question at a time.** All users share one GPU, so Pilot3 questions are answered one at a
time, first come, first served (`gradio_app/turns.py`). While another user's question is being
answered, the others see "Another user's question is being answered. You are number N in
line…" in the chat and the status line, and their question is sent automatically when it is
their turn. A user who closes the tab leaves the line. Answers take about 1 to 3 seconds, so
waits are usually short. The line only covers the UI; requests sent directly to the pipeline's
API wait in the pipeline instead, without a message.

## Local GPU on Slurm (no Docker, no tunnel)

`scripts/` runs the same stack natively, here inside one Slurm job. Krikri is downloaded from
HuggingFace (`ilsp/Llama-Krikri-8B-Instruct`) and served by vLLM on the allocated GPU.
Salamandra (`BSC-LT/salamandra-7b-instruct`) is off by default, since the UI does not offer it;
set `ENABLE_SALAMANDRA=1` for both scripts to download and serve it as a second vLLM instance. `pilot3/generator.py` talks to them
through the same OpenAI-compatible API it used for BSC, so only the endpoints change. All
processes belong to the Slurm job and stop with it. For the Docker variant, see
[Docker on a Slurm GPU node](#docker-on-a-slurm-gpu-node).

Do not run any of this on the login node. Both scripts refuse to start where no GPU is visible, which includes the login node.

1. One-time setup: three uv venvs (`.venv-vllm`, `pilot3/.venv`, `.venv-ip`) and about 16 GB of
   weights (31 GB with Salamandra) into `$PILOT3_HF_HOME` (default `~/.cache/huggingface`; the node-local `HF_HOME` from `/etc/profile.d` is deliberately ignored):
   ```bash
   srun --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --mem=256G \
        bash scripts/setup.sh
   ```
2. Start the stack, either interactively:
   ```bash
   srun --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --mem=256G --pty bash -i
   bash scripts/run_local_gpu.sh
   ```
   or as a batch job (the cluster's `sbatch` wrapper requires the resource flags on the
   command line; output goes to `slurm-<jobid>.out`):
   ```bash
   sbatch --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=24 --mem=256G \
          scripts/run_local_gpu.sh
   ```
   The script starts vLLM Krikri (`9002`), the pipeline (`8000`) and the UI (`8086`), plus vLLM
   Salamandra (`9001`) if enabled, waits for each, and prints the node name. Logs go to `logs/<jobid>/`.
3. Forward the UI port from your machine, e.g. `ssh -N -L 8086:<node>:8086 <user>@<login-node>`,
   and open `http://localhost:8086`.

Environment overrides for `run_local_gpu.sh`:

| Variable | Default | Purpose |
|---|---|---|
| `SALAMANDRA_PORT`, `KRIKRI_PORT`, `PILOT3_PORT`, `UI_PORT` | `9001`, `9002`, `8000`, `8086` | Change if a port is taken on the node |
| `MAX_MODEL_LEN` | `8192` | vLLM context window; also sets `PILOT3_MODEL_MAX_CONTEXT` |
| `VLLM_GPU_GIB` | `19.5` | GPU memory per vLLM instance in GiB; the rest is left to the retriever, which also runs on the GPU (fp16). Fits a 24 GB GPU. `GPU_MEM_FRACTION`, if set, overrides it |
| `ENABLE_SALAMANDRA` | `0` | Set `1` to also serve Salamandra (run `setup.sh` with it too, to download the weights) |
| `ENABLE_KRIKRI` | `1` | Set `0` to not serve Krikri |
| `SALAMANDRA_HF_ID`, `KRIKRI_HF_ID` | see above | Other HF checkpoints |

`pilot3/.env` is not read on this path; the script sets the pipeline's variables itself. The UI
reaches the pipeline through `PILOT3_ENDPOINT`, which overrides the `pilot3-server` hostname in
the task config.

## Docker on a Slurm GPU node

`docker-compose.gpu.yml` runs the stack as containers on one GPU: vLLM with Krikri, the
pipeline with the retriever (also on the GPU), the UI, and a tunnel that gives a public link
(settings in [DEPLOY_SERVER.md](DEPLOY_SERVER.md#docker)). On the cluster, it is started only by
the batch job `slurm/docker_stack.sbatch`.

**Commands** (all from the repo folder; full steps under [Run it](#run-it)):

| Task | Command |
|---|---|
| Start | `sbatch --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=08:00:00 slurm/docker_stack.sbatch` |
| Get the public link | `cat logs/pilot3-url-<jobid>.txt` |
| Follow the log | `tail -f logs/pilot3-docker-<jobid>.log` |
| Find the job ID | `squeue -u $USER -n pilot3-docker` |
| **Stop (take Docker down)** | `scancel <jobid>`, or `scancel -u $USER -n pilot3-docker` |

`scancel` is the only stop command needed: the job then runs `docker compose down` on the GPU
node, which removes all containers, and the link stops working. The log ends with
`Containers stopped.` Do not run `docker compose down` yourself.

**Rules**

- Never run `docker compose` by hand on the cluster: not on the login node, and not in an
  interactive `srun`. Docker containers are not part of a Slurm job, so Slurm does not stop
  them when the job ends; the batch job does that itself. A manual
  `docker compose -f docker-compose.gpu.yml up` fails on purpose with
  `required variable GPU_DEVICE is missing a value`.
- The login node is only used to submit, follow and cancel the job (`sbatch`, `tail`,
  `squeue`, `scancel`). Images are built and models downloaded on the GPU node.

### Run it

1. From the repo folder, submit the job. The cluster's `sbatch` wrapper needs the resource
   flags on the command line; set `--time` to how long you need the playground:
   ```bash
   cd <repo-dir>
   sbatch --partition=ml-cluster --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 \
          --mem=64G --time=08:00:00 slurm/docker_stack.sbatch
   ```
2. Follow the log until it prints `Stack is up` and the public link:
   ```bash
   tail -f logs/pilot3-docker-<jobid>.log
   ```
   ```
   Public link (anyone with it can open the login page):  https://<random-words>.trycloudflare.com
   ```
   The link is also saved in `logs/pilot3-url-<jobid>.txt`. Open it in any browser, from any
   network, and share it with the people who should test. They log in (e.g. as `test`) and
   select the task **"Pilot3 RAG (Call Center)"**. No SSH tunnel is needed.
3. When you are done, stop it. The job removes the containers before it ends, and the link
   stops working:
   ```bash
   scancel <jobid>
   ```
   At the time limit, the job gets a signal 2 minutes early and does the same.

**About the public link.** It comes from a Cloudflare quick tunnel: a container that connects
out to Cloudflare, which forwards `https://<random>.trycloudflare.com` to the UI. No account and
no open port are needed. Keep in mind:

- Anyone who has the link reaches the login page, so the UI's login is the only protection.
  Replace the shared test accounts (`prep_scripts/prepare_users.py`) with your own users and
  passwords before sharing links outside the team.
- All traffic, including what users type and the answers, passes through Cloudflare.
- The link is random and changes with every job. Quick tunnels have no uptime guarantee; they
  are meant for demos and tests.

For no public link, submit with `PUBLIC_URL=0 sbatch ...`. Then use an SSH tunnel to the node
instead; the job log prints the command (`ssh -N -L 8086:<node>:8086 hyperpod`), and the UI is
at `http://localhost:8086`.

The job does the following on the GPU node:

1. Finds the GPU that Slurm allocated and passes it to Docker as `GPU_DEVICE`.
2. Builds the pipeline and UI images, and pulls the vLLM image if the node does not have it.
3. Starts the containers as your user, so all files they write belong to you.
4. Starts vLLM, then the pipeline once vLLM is healthy, then the UI once the pipeline is
   healthy, then the tunnel. Prints the public link.
5. Streams the container logs into the job log.
6. Runs `docker compose down` when the job ends.

The containers never restart outside the job.

**Start-up time.** The first job on a node took 8 minutes in a test: it pulls the vLLM image
(~32 GB), builds the images, and downloads the models and indexes (~18 GB) into
`/opt/dlami/nvme/$USER/pilot3-hf-cache`. That cache is on the node's local disk, not on
`/workspace`, and it is kept, so later jobs on the same node only need the 2 to 3 minutes
that vLLM takes to load. To land on the same node again, add `--nodelist=<node>` to `sbatch`.

**Code changes.** Submit a new job. It rebuilds the images; only the changed layers are rebuilt.

### Settings

Set them in front of `sbatch`, e.g. `UI_PORT=8087 sbatch ... slurm/docker_stack.sbatch`:

| Variable | Default | Purpose |
|---|---|---|
| `PUBLIC_URL` | `1` | `0` for no public link (SSH tunnel only) |
| `UI_PORT` | `8086` | UI port on the node, for the SSH tunnel. Change it if the port is taken |
| `HF_CACHE_DIR` | `/opt/dlami/nvme/$USER/pilot3-hf-cache` | Model and index cache. Must be a plain directory, without symlinks inside |
| `VLLM_GPU_GIB` | `19.5` | GPU memory for vLLM, in GiB. The rest is left to the retriever |
| `MAX_MODEL_LEN` | `8192` | LLM context window in tokens |

The container names are fixed (`pilot3-vllm-krikri`, `pilot3-server`, `pilot3-ui`,
`pilot3-tunnel`), so only one such stack can run per node.

**GPU memory.** The LLM and the retriever share the job's GPU. Measured with the defaults:
vLLM 18.8 GiB (Krikri weights 15.3 GiB, CUDA graphs 0.6 GiB, KV cache 1.1 GiB for one
8,192-token context) and the retriever 1.8 GiB (BGE-M3 in fp16), 20.7 GiB in total. That fits a
24 GB GPU, see [DEPLOY_SERVER.md](DEPLOY_SERVER.md#1-requirements). On the cluster's 80 GB
GPUs, the rest stays unused.

### Cleaning up a node

Run these from a job on that node, never on the login node. For example, open a small
interactive job:
```bash
srun --partition=ml-cluster --nodelist=<node> --nodes=1 --ntasks=1 --cpus-per-task=2 --mem=4G --pty bash -i
```
Then, in that shell:

- **Leftover containers.** These only remain if a job was killed without the chance to clean
  up, e.g. a node failure. Check with `docker ps --filter name=pilot3`, and remove them with:
  ```bash
  docker rm -f pilot3-tunnel pilot3-ui pilot3-server pilot3-vllm-krikri
  ```
- **Model cache (~18 GB):**
  ```bash
  rm -rf /opt/dlami/nvme/$USER/pilot3-hf-cache
  ```
- **Images (~46 GB, in the node's Docker storage):**
  ```bash
  docker rmi pilot3-rag:latest eloquence-ip-bsc:latest vllm/vllm-openai:v0.31.0 cloudflare/cloudflared:2026.11.2
  ```

### Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `required variable GPU_DEVICE is missing a value` | `docker compose` was run by hand. Use the batch job |
| `Run this with sbatch, in a GPU job` in the job log | The script was started without `sbatch`, or the job has no GPU (`--gres=gpu:1` missing) |
| `container pilot3-... is unhealthy` | The job log ends with the last lines of each container's log, which show the cause. A `FileNotFoundError` under `/hf-cache/hub` means `HF_CACHE_DIR` contains symlinks |
| `Conflict. The container name "/pilot3-..." is already in use` | Another stack runs on that node. Use another node, or remove leftovers (see above) |
| `port is already allocated` | `UI_PORT` is taken on the node. Set another one |
| `No public link after 2 minutes` | The node cannot reach Cloudflare (outbound HTTPS and port 7844 are needed), or Cloudflare refused the quick tunnel. The SSH tunnel still works; the job log prints the command |
| vLLM log: `... KV cache ...` error, or `No available memory for the cache blocks` | `VLLM_GPU_GIB` is too small for `MAX_MODEL_LEN`. Raise it by 0.5, or lower `MAX_MODEL_LEN` |
| Pipeline log: `CUDA out of memory` | `VLLM_GPU_GIB` leaves too little for the retriever. Lower it by 0.5 (and `MAX_MODEL_LEN` if vLLM then fails) |
