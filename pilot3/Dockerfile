FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# The retriever runs on the GPU when the container gets one (docker-compose.gpu.yml), else on
# the CPU. The LLM is reached over its OpenAI-compatible endpoint. CUDA 12.4 build of torch:
# needs NVIDIA driver 550 or newer. For a CPU-only image (BSC setup on a laptop, ~4 GB smaller):
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu pilot3
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124
COPY requirements.txt .
RUN pip install --upgrade pip \
 && pip install torch==2.6.0 --index-url ${TORCH_INDEX} \
 && pip install -r requirements.txt

COPY *.py ./

EXPOSE 8000
