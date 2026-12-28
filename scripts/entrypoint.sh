#!/bin/bash
set -euo pipefail

TP=${TP:-4}
PP=${PP:-1}

if [[ "$PP" == "2" ]]; then
    export VLLM_PP_LAYER_PARTITION="26,26"
else
    unset VLLM_PP_LAYER_PARTITION
fi

echo "Starting Glimmer with TP=$TP PP=$PP NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE"

# NVML memory accounting also sees workloads outside the container PID namespace.
usage=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
awk 'NF!=1 || $1 !~ /^[0-9]+$/ || $1 > 512 {bad=1} END {exit (NR!=4 || bad)}' <<< "$usage" || {
    echo "Expected four idle GPUs. Used MiB: $usage" >&2
    exit 1
}
python - <<'PY'
import socket
for port in (6767, 6768):
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError as e:
            raise SystemExit(f"Port {port} unavailable: {e}")
PY
export KVWATCH_RUN_DIR
KVWATCH_RUN_DIR=$(mktemp -d /tmp/kvwatch.XXXXXXXX)
test -r /draft-store/DFlash2/model.safetensors
exec vllm serve /models/NVFP4 \
    --worker-cls kvwatch_v2.worker.KVWatchWorker \
    --scheduler-cls kvwatch_v2.scheduler.KVWatchScheduler \
    --served-model-name glimmer \
    --host 0.0.0.0 \
    --port 6767 \
    --dtype bfloat16 \
    --tensor-parallel-size "$TP" \
    --pipeline-parallel-size "$PP" \
    --gpu-memory-utilization "$UTIL" \
    --max-model-len "$MAX_LEN" \
    --max-num-seqs "$MAX_SEQS" \
    --max-num-batched-tokens "$CHUNK" \
    --no-enable-extensible-kv-cache \
    --enable-prefix-caching \
    --disable-custom-all-reduce \
    --kv-cache-dtype fp8 \
    --kv-cache-dtype-skip-layers sliding_window \
    --kernel-config.linear_backend humming \
    --limit-mm-per-prompt "{\"image\":$MAX_IMAGES,\"video\":$MAX_VIDEOS}" \
    --enable-auto-tool-choice \
    --tool-call-parser muse \
    --reasoning-parser muse \
    --speculative-config "{\"method\":\"dflash\",\"model\":\"/draft-store/DFlash2\",\"num_speculative_tokens\":$SPEC}"
