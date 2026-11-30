# Deploying the Pilot3 Playground on a dedicated GPU server

This guide sets up the Pilot3 RAG playground as a permanent service on one Linux GPU server.
Users then open `http://<server>:8086` in a browser and log in. With Docker, the stack can also
publish a public link instead (see [Public link](#public-link)).

Everything runs on the server, on one GPU: the LLM, the retriever, and the UI. The app does not
need the BSC server, an SSH tunnel, or any API key. A 24 GB GPU is enough.

```
Browser ──▶ <server>:8086   Playground UI (gradio)                 the only port exposed
                │
                ▼
            127.0.0.1:8000  Pilot3 pipeline (FastAPI, BGE-M3 retriever on the GPU + Chroma)
                │
                └──▶ 127.0.0.1:9002  vLLM  Llama-Krikri-8B-Instruct  (GPU)
```

There are two ways to install it:

- **Docker** (below): one command, no Python environments on the host.
- **Native with systemd** (sections 1 to 8): no Docker needed.

## Docker

Needs Docker with the Compose plugin, the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and an NVIDIA driver 580 or newer. GPU, disk and network needs are the same as in
[Requirements](#1-requirements); the CUDA toolkit and `uv` are not needed.

```bash
git clone <repo-url> pilot3-playground && cd pilot3-playground
# Replace the test accounts in prep_scripts/prepare_users.py first (see Install, section 2).
echo "GPU_DEVICE=0" > .env     # which GPU to use (index or UUID from nvidia-smi -L); required
docker compose -f docker-compose.gpu.yml up -d --build
```

This builds the pipeline and UI images, pulls `vllm/vllm-openai`, and starts three containers:
vLLM with Krikri, the pipeline with the retriever (both on the GPU), and the UI. Each waits for
the previous one to be healthy. The first start took 8 minutes in a test on a fast connection:
it pulls ~32 GB of images and downloads ~18 GB of models and indexes into `./hf-cache`. Later
starts take 2 to 3 minutes. The containers restart on failure and after a reboot.

| Task | Command |
|---|---|
| Status | `docker compose -f docker-compose.gpu.yml ps` |
| Logs | `docker compose -f docker-compose.gpu.yml logs -f` |
| Public link (with `COMPOSE_PROFILES=public`) | `docker logs pilot3-tunnel 2>&1 \| grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'` |
| Stop (take Docker down) | `docker compose -f docker-compose.gpu.yml down` |
| Update | `git pull && docker compose -f docker-compose.gpu.yml up -d --build` |

Settings go in a `.env` file next to the compose file, e.g. `UI_PORT=8086`:

| Variable | Default | Purpose |
|---|---|---|
| `UI_PORT` | `8086` | Port users connect to |
| `GPU_DEVICE` | none, required | Which GPU to use, e.g. `0` |
| `VLLM_GPU_GIB` | `19.5` | GPU memory for the LLM in GiB; the rest is left to the retriever. See [GPU memory](#gpu-memory) |
| `MAX_MODEL_LEN` | `8192` | LLM context window in tokens |
| `COMPOSE_PROFILES` | none | `public` to also start the public link (see below) |
| `HF_CACHE_DIR` | `./hf-cache` | Where models and indexes are stored. Must be a plain directory, not a symlink chain |

User accounts and chat history are kept in `./playground-data`. The network notes in
[section 5](#5-network-access) apply too. Only the UI port is published.

### Public link

To let anyone with a link use the UI, without network access to the server, add
`COMPOSE_PROFILES=public` to `.env` and run the `up` command again. That starts a Cloudflare
quick tunnel container, which connects out to Cloudflare; no open port or account is needed.
Read the link from its log:

```bash
docker logs pilot3-tunnel 2>&1 | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

- The link is random and changes every time the tunnel container restarts (including after a
  reboot). Quick tunnels have no uptime guarantee: they suit demos and tests, not a permanent
  service. For a fixed address, use a named Cloudflare tunnel with an account, or a reverse
  proxy on the server.
- Anyone with the link reaches the login page, so the login is the only protection. Replace
  the test accounts first.
- All traffic, including questions and answers, passes through Cloudflare.
- The server needs outbound HTTPS and outbound TCP port 7844.

## 1. Requirements

| | Tested with | Notes |
|---|---|---|
| OS | Ubuntu, x86_64 | Any recent Linux with systemd |
| GPU | 1x NVIDIA H100 80 GB, limited to 24 GB-card settings; configured for Quadro RTX 6000 24 GB (Turing SM 7.5) | 24 GB or more. Native mode auto-selects `float16` on compute capability < 8.0 (e.g. Turing) and `bfloat16` on Ampere+. Docker mode requires bf16 (Ampere+). See [GPU memory](#gpu-memory) |
| NVIDIA driver | 570+ (native) / 580+ (Docker) | Native setup pins `vllm==0.19.1` (CUDA 12.8 wheel, driver >= 570); Docker requires CUDA 12.9+ |
| CUDA toolkit (`nvcc`) | 12.8+ (native) | vLLM/FlashInfer may compile kernels on first start |
| RAM | 64 GB or more | |
| Disk | ~45 GB native, ~65 GB Docker | ~18 GB models and indexes, plus ~20 GB Python environments (native) or ~46 GB images (Docker) |
| Tools | `uv`, `curl`, `git` | Install uv: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Internet | During setup and first start | HuggingFace and PyPI. Afterwards the app runs offline, except for the optional public link |

All models and indexes are public on HuggingFace, so no HF token is needed:

- LLM: `ilsp/Llama-Krikri-8B-Instruct`
- Retriever: `Cutting3dg3/BGE_M3_TID_d_en_el`
- Index: `Cutting3dg3/bge-m3-tid-chromadb`

Run the service as a regular user, not root. The guide uses the path
`/opt/eloquence-interactive-playground`. If you choose another path, change it in the systemd unit too.

## 2. Install

```bash
git clone <repo-url> /opt/eloquence-interactive-playground
cd /opt/eloquence-interactive-playground
```

**Set the user accounts before the first start.** The UI creates its login database
(`playground-data/ip.db`) from the list in `prep_scripts/prepare_users.py`, and only when that
file does not exist yet. The list in the repo contains test accounts with weak passwords. Replace
it with your own users and passwords. To change accounts later, stop the service, delete
`playground-data/ip.db`, edit the list, and start the service again.

Create the Python environments and download the models. This takes about 20 to 30 minutes:

```bash
bash scripts/setup.sh
```

This creates three virtualenvs in the repo (`.venv-vllm`, `pilot3/.venv`, `.venv-ip`) and
stores all `uv`/Python/HuggingFace/runtime caches and temp files under `<repo>/storage`
(models in `<repo>/storage/hf-cache`). To use a different storage or HF cache location, set
`PILOT3_STORAGE_DIR=/path` or `PILOT3_HF_HOME=/path`, and set the same value in the systemd unit.

The scripts run on any machine where `nvidia-smi` shows a GPU.

## 3. First run (foreground)

Start the stack in the foreground once, to check that it works before installing the service:

```bash
bash scripts/run_local_gpu.sh
```

The script starts the services one at a time and waits for each to be ready. The first start
takes longer (about 10 to 15 minutes), because it compiles a GPU kernel and downloads the
retriever model and index (~2.4 GB). The script is ready when it prints
`All services are up`. Open `http://<server>:8086`, log in, and select Task configuration
**"Pilot3 RAG (Call Center)"**. Press Ctrl-C to stop everything.

## 4. Run permanently (systemd)

Edit `deploy/pilot3-playground.service`. Set `User=`, and adjust the two paths if you did not
use `/opt/eloquence-interactive-playground`. Then:

```bash
sudo cp deploy/pilot3-playground.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now pilot3-playground
```

The service starts at boot. If any of the processes dies, the whole stack restarts after
30 seconds.

| Task | Command |
|---|---|
| Status | `systemctl status pilot3-playground` |
| Follow startup | `journalctl -u pilot3-playground -f` |
| Restart | `sudo systemctl restart pilot3-playground` |
| Stop | `sudo systemctl stop pilot3-playground` |
| Per-service logs | `logs/<start-timestamp>/{vllm-krikri,pilot3-server,ui}.log` |

Each start creates a new log folder under `logs/`, so remove old folders from time to time.

## 5. Network access

- Only the UI listens on all interfaces, on port 8086. The LLMs and the pipeline listen on
  `127.0.0.1` only.
- Open TCP 8086 in the server's firewall, for your internal network only, e.g. with ufw:
  `sudo ufw allow from 10.0.0.0/8 to any port 8086 proto tcp`.
- The UI uses plain HTTP and the app's own login. Do not expose it to the internet. For HTTPS,
  put a reverse proxy (nginx, Caddy) in front of it. If the proxy serves the app under a
  sub-path, set `ROOT_PATH` (see `settings.py`).
- Users without direct network access to the server can use an SSH tunnel:
  `ssh -N -L 8086:localhost:8086 <user>@<server>`, then open `http://localhost:8086`.

## 6. Configuration

Set these variables as `Environment=` lines in the systemd unit, or in front of the command in
foreground runs:

| Variable | Default | Purpose |
|---|---|---|
| `UI_PORT` | `8086` | Port users connect to |
| `PUBLIC_URL` | `1` | `1` to start a Cloudflare quick tunnel (`https://<random>.trycloudflare.com`) via `<repo>/storage/bin/cloudflared`; `0` to disable |
| `KRIKRI_PORT`, `PILOT3_PORT` | `9002`, `8000` | Internal ports, change only on conflicts |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | Keeps CUDA device indices aligned with `nvidia-smi` |
| `CUDA_VISIBLE_DEVICES` | `7` | Which GPU to use (index or UUID from `nvidia-smi`) |
| `VLLM_VERSION` | `0.19.1` | vLLM version installed by `setup.sh` (`0.19.1` uses CUDA 12.8 wheels for driver 570+) |
| `VLLM_DTYPE` | auto (`float16` if SM < 8.0, else `bfloat16`) | Model dtype passed to `vllm serve` |
| `VLLM_ATTENTION_BACKEND` | auto | Optional override for `--attention-backend` (e.g. `TRITON_ATTN` if FlashInfer JIT fails) |
| `VLLM_GPU_GIB` | `19.5` | GPU memory for the LLM in GiB; the rest is left to the retriever. See [GPU memory](#gpu-memory) |
| `MAX_MODEL_LEN` | `8192` | LLM context window in tokens |
| `PILOT3_STORAGE_DIR` | `<repo>/storage` | Root directory for all caches (uv, Python, HF, vLLM/Triton/PyTorch) and temp/upload files |
| `PILOT3_HF_HOME` | `<repo>/storage/hf-cache` | Model cache, must match the one used by `setup.sh` |

### GPU memory

The LLM and the retriever share one GPU. Measured with the defaults (H100, with vLLM limited to
the same 19.5 GiB it gets on a 24 GB card):

| Part | GPU memory |
|---|---|
| vLLM: Krikri weights (bf16) | 15.3 GiB |
| vLLM: CUDA graphs, activations | ~2.4 GiB |
| vLLM: KV cache (one 8,192-token context) | 1.1 GiB |
| Retriever: BGE-M3 in fp16, CUDA context | 1.8 GiB |
| **Total** | **20.7 GiB** |

A "24 GB" card has 22.5 GiB (L4, A10) to 24 GiB (RTX 3090/4090) usable, so 1.8 to 3.3 GiB stay
free. The amount for vLLM is set in GiB (`VLLM_GPU_GIB`), not as a share of the GPU, so the
same default works on 24 GB and 80 GB cards. On a larger GPU, raising it only adds KV cache,
which helps with many simultaneous users.

- vLLM fails with a KV cache or `No available memory for the cache blocks` error:
  `VLLM_GPU_GIB` is too small for `MAX_MODEL_LEN`. Raise it by 0.5, or set `MAX_MODEL_LEN=4096`.
- The pipeline fails with `CUDA out of memory`: too little is left for the retriever. Lower
  `VLLM_GPU_GIB` by 0.5, together with `MAX_MODEL_LEN`.
- `GPU_MEM_FRACTION`, if set, is passed to vLLM as `--gpu-memory-utilization` and
  overrides `VLLM_GPU_GIB`.

## 7. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `GPU ... has N GiB free; vLLM needs ~M GiB` | Another process uses the GPU. Free it, or choose another one with `CUDA_VISIBLE_DEVICES` |
| `Port ... is already in use` | Another program uses that port. Change it with the matching `*_PORT` variable |
| vLLM log: `No such file or directory: 'ninja'` or an `nvcc` error | The CUDA toolkit is missing or not in `/usr/local/cuda`. Install it, or set `CUDA_HOME` |
| vLLM log: `PermissionError ... huggingface` | The cache path is not writable, often because of a system-wide `HF_HOME`. Set `PILOT3_HF_HOME` to a writable path and run `setup.sh` again |
| Browser shows `Error: could not reach the Pilot_3 pipeline` | Check `logs/<latest>/pilot3-server.log` |
| Answers fail with a connection error | Check `logs/<latest>/vllm-krikri.log` |

Quick checks on the server:

```bash
curl -s localhost:9002/v1/models     # lists Llama-Krikri-8B-Instruct
curl -s localhost:8000/health        # {"status":"ready",...}
```

## 8. Updating

```bash
sudo systemctl stop pilot3-playground
git pull
bash scripts/setup.sh     # only if requirements changed
sudo systemctl start pilot3-playground
```

User accounts and chat history live in `playground-data/` and are kept across updates.
