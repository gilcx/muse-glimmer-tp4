FROM python:3.12.16-slim-trixie@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ninja-build git libnuma1 libgomp1 libgl1 libglib2.0-0t64 ffmpeg libssl-dev && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.14.0
COPY requirements.lock /opt/glimmer/requirements.lock
RUN uv pip install --system --no-cache --no-deps --torch-backend=cu132 --extra-index-url https://wheels.vllm.ai/a3b7c249ee8923e2c1382d20953c7dcead7d295e -r /opt/glimmer/requirements.lock
COPY patches/muse_glimmer.py /usr/local/lib/python3.12/site-packages/vllm/model_executor/models/muse_glimmer.py
RUN echo '011a7fa301754b0cea34303bbaa6b7f8db51ff57fb0347f6845646f2f650d963  /usr/local/lib/python3.12/site-packages/vllm/model_executor/models/muse_glimmer.py' | sha256sum -c - && test -r /usr/local/lib/python3.12/site-packages/nvidia/cu13/include/curand_kernel.h
COPY vendor/ /opt/kvwatch/
COPY scripts/entrypoint.sh /usr/local/bin/start-glimmer
RUN mkdir -p /opt/curand-headers && \
    ln -s /usr/local/lib/python3.12/site-packages/nvidia/cu13/include/curand*.h /opt/curand-headers/ && \
    test -r /opt/curand-headers/curand_kernel.h

ENV PYTHONPATH=/opt/kvwatch CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:${PATH} NVCC_PREPEND_FLAGS=-I/opt/curand-headers
ENTRYPOINT ["/usr/local/bin/start-glimmer"]
