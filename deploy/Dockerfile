# syntax=docker/dockerfile:1
# ---- API / maintenance image: no torch, no GPU libraries --------------------------------------------------
FROM python:3.12-slim AS api
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1
# ffmpeg/ffprobe for upload validation, util-linux for `prlimit` (resource limits), bubblewrap for sandboxing
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg util-linux bubblewrap \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt
RUN useradd --create-home --uid 10001 mom && mkdir -p /data/tmp && chown -R mom /data
COPY --chown=mom app app
COPY --chown=mom alembic alembic
COPY --chown=mom alembic.ini .
COPY --chown=mom scripts scripts
COPY --chown=mom static static
USER mom
ENV DATA_DIR=/data TMPDIR=/data/tmp
EXPOSE 8000
# --no-proxy-headers: uvicorn must not rewrite the client address from X-Forwarded-For. The app does it itself,
# and only for peers listed in TRUSTED_PROXIES (see app/core/proxy.py).
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]

# ---- GPU worker image ------------------------------------------------------------------------------------
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS worker
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common \
    && add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
    && apt-get install -y --no-install-recommends python3.12 python3.12-venv ffmpeg util-linux bubblewrap \
    && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /srv
COPY requirements-api.txt requirements-worker.txt ./
RUN pip install --default-timeout=300 --retries=10 -r requirements-worker.txt
RUN useradd --create-home --uid 10001 mom && mkdir -p /data/tmp /home/mom/.cache && chown -R mom /data /home/mom
COPY --chown=mom app app
COPY --chown=mom scripts scripts
USER mom
ENV DATA_DIR=/data TMPDIR=/data/tmp WORKER_ROLE=gpu HF_HOME=/home/mom/.cache/huggingface
# One job at a time on the GPU (solo pool): no CUDA-after-fork problems, simple metrics, cooperative cancel.
CMD ["celery", "-A", "app.worker.celery_app", "worker", "-Q", "mom", "-P", "solo", "--loglevel=INFO"]
# ---- CPU worker image for local development ----
FROM api AS worker-cpu

USER root

COPY requirements-worker-cpu.txt .

RUN pip install --default-timeout=300 --retries=10 \
    -r requirements-worker-cpu.txt \
    && pip install --default-timeout=300 --retries=10 \
    --index-url https://download.pytorch.org/whl/cpu \
    --force-reinstall \
    torch==2.11.0+cpu torchaudio==2.11.0+cpu

# PyPI's Linux TorchCodec default is CUDA-enabled and requires libnvrtc.so.13.
# Install the matching CPU wheel explicitly for the CPU development worker.
RUN pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
    torchcodec==0.11.1

RUN mkdir -p /home/mom/.cache/huggingface /data/tmp/matplotlib \
    && chown -R mom:mom /home/mom/.cache /data/tmp

USER mom

ENV HF_HOME=/home/mom/.cache/huggingface \
    MPLCONFIGDIR=/data/tmp/matplotlib

CMD ["celery", "-A", "app.worker.celery_app", "worker", "-Q", "mom", "-P", "solo", "--loglevel=INFO"]
