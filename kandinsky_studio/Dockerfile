FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv git ca-certificates ffmpeg nginx apache2-utils tini \
    libgl1 libglib2.0-0 curl && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/venv
WORKDIR /opt/kandinsky-studio
COPY . /opt/kandinsky-studio/
RUN python -m pip install --upgrade pip setuptools wheel && \
    python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 \
      --index-url https://download.pytorch.org/whl/cu128 && \
    python runtime/install_upstream.py && \
    python runtime/resolve_models.py && \
    python checks/check_static.py && \
    python -m pip check && \
    python -m pip freeze > /opt/kandinsky-studio/pip-freeze.txt
ENV HF_HOME=/workspace/kandinsky-studio/cache/huggingface \
    TORCH_HOME=/workspace/kandinsky-studio/cache/torch \
    TORCHINDUCTOR_CACHE_DIR=/workspace/kandinsky-studio/cache/inductor \
    KS_PREFETCH=both
EXPOSE 8188
WORKDIR /workspace
ENTRYPOINT ["/usr/bin/tini", "--", "/opt/venv/bin/python", "/opt/kandinsky-studio/runtime/entrypoint.py"]
