# Muse Glimmer 1.5 30B on four RTX 3060s

Docker Compose deployment for Meta’s NVFP4 checkpoint and DFlash-2 drafter. The tested configuration uses four RTX 3060 12 GB GPUs, TP4 over NCCL shared memory, Humming W4A16, FlashAttention 2 for sliding-window layers, and FlashInfer for global FP8 attention. The default is fixed K7, a 524,288-token context limit, and eight concurrent sequence slots sharing the KV pool. It serves vision, tool calling, and reasoning through the OpenAI-compatible API.

## Start the server

Use a Linux host with four idle NVIDIA GPUs visible as devices 0–3, a compatible NVIDIA driver, Docker Compose, NVIDIA Container Toolkit, and the CUDA 13.4 toolkit. Set `CUDA_TOOLKIT_DIR` if the toolkit is installed somewhere other than `/usr/local/cuda-13.4`.

From a fresh checkout, set up your private environment file:

```bash
umask 077
cp .env.example .env
printf '\nVLLM_API_KEY=%s\n' "$(openssl rand -hex 32)" >> .env
mkdir -p cache
```

The container runs as UID and GID 1000 by default. If your user differs, set `HOST_UID` and `HOST_GID` in `.env` to the outputs of `id -u` and `id -g`. The cache must be writable by that user, and the model files must be readable.

With the Hugging Face CLI installed, download the two checkpoints into the default locations:

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --local-dir models/NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
  --local-dir models/DFlash2
```

To use existing weights, set `TARGET_MODEL_DIR` to the target checkpoint and `DRAFT_STORE_DIR` to the parent directory containing `DFlash2/`. For Hugging Face cache symlinks, mount a parent that also contains the referenced blobs, or use a materialized download. [Target checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) · [DFlash-2 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f inference
```

The API listens on port `6767` and serves model ID `glimmer`. Use your `VLLM_API_KEY` as the bearer token. Startup can take several minutes while CUDA kernels compile and graphs are captured. Health also checks KVWatch telemetry on loopback port `6768` for all four workers.

```bash
curl -fsS http://127.0.0.1:6767/health
```

## KVWatch dashboard

Enable the optional dashboard profile to build KVWatch from its pinned GitHub source and start both services:

```bash
docker compose --profile dashboard up -d --build
```

Open [http://127.0.0.1:6769](http://127.0.0.1:6769) on the host. The dashboard binds to loopback by default. Both services use host networking. Keep the vLLM listener and dashboard on trusted networks, or put them behind an authenticated proxy. Stop any existing server or dashboard that uses the same ports before starting this Compose project.

## Benchmarks

Measured on four RTX 3060 12 GB cards over PCIe Gen3 with NCCL shared memory, fixed DFlash-2 K7, and the default 524,288-token context limit.

### Short-context decode

Each request generated 512 tokens at low reasoning effort. C1 is the median decode rate across five runs, measured from first to last output chunk. C4 is the aggregate rate for one batch of four requests, measured over the full batch wall time. [Benchmark harness](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090/blob/588e6401650e694828e203ba4f80fb593a81ac2d/bench/decode_ab.py)

| Workload | C1 decode (tok/s) | C4 aggregate (tok/s) |
| --- | ---: | ---: |
| Code, greedy | 155.3 | 322.0 |
| Code, sampled | 134.5 | 314.4 |
| Prose, greedy | 71.2 | 165.7 |
| Prose, sampled | 71.9 | 160.4 |

### Cold prefill

| Prompt length | Prefill (tok/s) | Time to first token |
| --- | ---: | ---: |
| 16K | 1,169 | 14.2 s |
| 64K | 1,124 | 58.2 s |
| 131K | 1,063 | 123.2 s |
| 262K | 957 | 274.3 s |

Tool calling passed, and the model recovered all three needles at each tested length from 16K through 250K.

## Build provenance

- The image installs vLLM `0.36.0rc1.dev395+ga3b7c249e` and the pinned dependencies in `requirements.lock`. [vLLM commit](https://github.com/vllm-project/vllm/commit/a3b7c249ee8923e2c1382d20953c7dcead7d295e)
- The build overlays `patches/muse_glimmer.py` from commit `9a768a06047ee64ea7c9b8598d4f3c67e3174162` and verifies its SHA-256. The Apache 2.0 license is in [patches/LICENSE](patches/LICENSE). [vLLM PR #75696](https://github.com/vllm-project/vllm/pull/75696)
- `vendor/kvwatch_v2` contains the KVWatch worker and scheduler from commit `47cff97da3c3790552df97c7b797472c3e72ff61` with local compatibility adjustments for the pinned vLLM build. The MIT license is in [vendor/LICENSE](vendor/LICENSE). [KVWatch repository](https://github.com/gilcx/KVWatch)
