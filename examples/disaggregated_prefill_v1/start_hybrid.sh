#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Single-node A3, 16 NPUs, colocated prefill and decode with INT8 HiSparse.
# Run the two policies separately with identical prompts and temperature=0.
# For MTP, append --speculative-config '{"method":"mtp","num_speculative_tokens":3}'.
set -euo pipefail

usage() {
    echo "Usage: $0 MODEL_PATH [lru|rplru] [vllm serve options...]"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ -z ${1:-} || $1 == -* ]]; then
    usage >&2
    exit 2
fi
model=$1
shift
case "${1-lru}" in
    lru|--*) policy=lru ;;
    rplru|reuse_prioritized_lru) policy=reuse_prioritized_lru ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 0 && $1 != --* ]]; then
    shift
fi

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}

# Keep Hot capacity fixed across policies and MTP settings.
attention='{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":10240}}'
transfer='{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4,"transfer_backend":"memfabric"}}'
printf -v eviction '{"hisparse_eviction_config":{"policy":"%s","probation_age":4}}' "$policy"

exec vllm serve "$model" \
    --host 127.0.0.1 --port 8000 --served-model-name hisparse \
    --tensor-parallel-size 16 --distributed-executor-backend mp \
    --enable-expert-parallel --quantization ascend \
    --seed 1024 --no-enable-prefix-caching \
    --max-model-len 32768 --max-num-seqs 4 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.95 --block-size 128 --kv-cache-dtype int8 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --attention-config "$attention" \
    --kv-transfer-config "$transfer" \
    --additional-config "$eviction" \
    "$@"
