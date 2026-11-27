# Deploying the Pilot3 Playground on a dedicated GPU server

This guide sets up the Pilot3 RAG playground as a permanent service on one Linux GPU server.
Users then open `http://<server>:8086` in a browser and log in.

Everything runs on the server: the LLM, the retrievers, and the UI. The app does not need the
BSC server, an SSH tunnel, Docker, or any API key.

```
Browser ──▶ <server>:8086   Playground UI (gradio)                 the only port exposed
                │
                ▼
            127.0.0.1:8000  Pilot3 pipeline (FastAPI, BGE-M3 retriever + Chroma)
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
git checkout feature/pilot3-2machine
# Replace the test accounts in prep_scripts/prepare_users.py first (see Install, section 2).
echo "GPU_DEVICE=0" > .env     # which GPU to use (index or UUID from nvidia-smi -L); required
docker compose -f docker-compose.gpu.yml up -d --build
```

This builds the pipeline and UI images, pulls `vllm/vllm-openai`, and starts three containers:
vLLM with Krikri on the GPU, the pipeline, and the UI. Each waits for the previous one to be
healthy. The first start takes 20 to 30 minutes, because it downloads the model weights and the
retriever indexes into `./hf-cache`. Later starts take a few minutes. The containers restart
on failure and after a reboot.

| Task | Command |
|---|---|
| Status | `docker compose -f docker-compose.gpu.yml ps` |
| Logs | `docker compose -f docker-compose.gpu.yml logs -f` |
| Stop | `docker compose -f docker-compose.gpu.yml down` |
| Update | `git pull && docker compose -f docker-compose.gpu.yml up -d --build` |

Settings go in a `.env` file next to the compose file, e.g. `UI_PORT=8086`:

| Variable | Default | Purpose |
|---|---|---|
| `UI_PORT` | `8086` | Port users connect to |
| `GPU_DEVICE` | none, required | Which GPU to use, e.g. `0` |
| `GPU_MEM_FRACTION` | `0.40` | Share of GPU memory for the LLM |
| `MAX_MODEL_LEN` | `8192` | LLM context window in tokens |
| `HF_CACHE_DIR` | `./hf-cache` | Where models and indexes are stored. Must be a plain directory, not a symlink chain |

User accounts and chat history are kept in `./playground-data`. The network notes in
[section 5](#5-network-access) apply too. Only the UI port is published.

## 1. Requirements

| | Tested with | Notes |
|---|---|---|
| OS | Ubuntu, x86_64 | Any recent Linux with systemd |
| GPU | 1x NVIDIA H100 80 GB | The LLM uses ~32 GB. For smaller GPUs, see [Tuning](#tuning) |
| NVIDIA driver | 580 | Must support CUDA 12.9 or newer |
| CUDA toolkit (`nvcc`) | 12.9, in `/usr/local/cuda` | vLLM compiles one sampling kernel on first start |
| RAM | 64 GB or more | |
| Disk | ~45 GB | ~20 GB model weights, ~20 GB Python environments |
| Tools | `uv`, `curl`, `git` | Install uv: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| Internet | During setup and first start | HuggingFace and PyPI. Afterwards the app runs offline |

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
git checkout feature/pilot3-2machine
```

**Set the user accounts before the first start.** The UI creates its login database
(`playground-data/ip.db`) from the list in `prep_scripts/prepare_users.py`, and only when that
file does not exist yet. The list in the repo contains test accounts with weak passwords. Replace
it with your own users and passwords. To change accounts later, stop the service, delete
`playground-data/ip.db`, edit the list, and start the service again.

Create the Python environments and download the models. This takes about 20 to 30 minutes:

```bash
bash slurm/setup.sh
```

This creates three virtualenvs in the repo (`.venv-vllm`, `pilot3/.venv`, `.venv-ip`) and
downloads the LLM to `~/.cache/huggingface`. To use a different cache location, set
`PILOT3_HF_HOME=/path`, and set the same value in the systemd unit.

The scripts were first written for a Slurm cluster, which is why they live in `slurm/`. They run
the same way on any machine where `nvidia-smi` shows a GPU.

## 3. First run (foreground)

Start the stack in the foreground once, to check that it works before installing the service:

```bash
bash slurm/run_local_gpu.sh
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
| `KRIKRI_PORT`, `PILOT3_PORT` | `9002`, `8000` | Internal ports, change only on conflicts |
| `CUDA_VISIBLE_DEVICES` | `0` | Which GPU to use |
| `GPU_MEM_FRACTION` | `0.40` | Share of GPU memory for the LLM |
| `MAX_MODEL_LEN` | `8192` | LLM context window in tokens |
| `PILOT3_HF_HOME` | `~/.cache/huggingface` | Model cache, must match the one used by `setup.sh` |

### Tuning

- **GPU with less than 80 GB.** Krikri needs ~16 GB for weights, plus KV cache. `GPU_MEM_FRACTION=0.40`
  of an 80 GB GPU is 32 GB, so on a 48 GB GPU set `GPU_MEM_FRACTION=0.65`. Not tested.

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
bash slurm/setup.sh     # only if requirements changed
sudo systemctl start pilot3-playground
```

User accounts and chat history live in `playground-data/` and are kept across updates.
