#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# A3 TP16, colocated prefill and decode. Compare the same prompts at temperature 0.
set -euo pipefail

usage() {
    cat <<USAGE
Usage: $0 MODEL_PATH [lru|rplru|off] [options] [vllm serve options...]
  off                   Native INT8 SFA, with the same MoE and graph settings
  --a3-mode MODE        fused (default), overlap, mega, mega-shared or baseline
  --shared-expert-dp    Replicate shared weights (implicit in mega-shared, uses extra HBM)
  --no-static-kernel    Skip static and Super Kernel compilation, keep decode graphs
  --mtp3                Enable three draft tokens for an MTP-capable checkpoint
Use baseline for the previous MoE settings. Mega modes require compatible CANN ops.
Place launcher options before any extra vllm serve options.
USAGE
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
    off) policy=off ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# -gt 0 && $1 != --* ]]; then
    shift
fi

mode=fused
shared_dp=false
mtp3=false
static_kernel=true
while (( $# )); do
    case "$1" in
        --a3-mode) mode=${2:?Missing A3 mode}; shift 2 ;;
        --shared-expert-dp) shared_dp=true; shift ;;
        --no-static-kernel) static_kernel=false; shift ;;
        --mtp3) mtp3=true; shift ;;
        *) break ;;
    esac
done

# Fused MC2 and multi-stream shared experts are mutually exclusive.
overlap=false
optimized=true
case "$mode" in
    fused) mc2=1 ;;
    overlap) mc2=0; overlap=true ;;
    mega) mc2=2 ;;
    mega-shared) mc2=3; shared_dp=true ;;
    baseline) mc2=0; optimized=false; static_kernel=false ;;
    *) usage >&2; exit 2 ;;
esac

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-200}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}

# Leaving HiSparseConnector enabled would re-enable HiSparse in vLLM Core.
attention='{"indexer_kv_dtype":"int8"}'
eviction=''
if [[ $policy != off ]]; then
    attention='{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true,"device_buffer_size":10240}}'
    set -- --kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4,"transfer_backend":"memfabric"}}' "$@"
    printf -v eviction ',"hisparse_eviction_config":{"policy":"%s","probation_age":4}' "$policy"
fi

if [[ $mtp3 == true ]]; then
    set -- --speculative-config '{"method":"mtp","num_speculative_tokens":3}' "$@"
fi

additional="{
    \"ascend_compilation_config\":{
        \"enable_static_kernel\":$static_kernel,
        \"enable_super_kernel\":$static_kernel
    },
    \"enable_cpu_binding\":true,
    \"enable_flashcomm1\":$optimized,
    \"enable_prefill_mc2\":$optimized,
    \"enable_fused_mc2\":$mc2,
    \"multistream_overlap_shared_expert\":$overlap,
    \"enable_shared_expert_dp\":$shared_dp$eviction
}"

# Let vLLM derive capture sizes from the query length, TP padding and batch limit.
echo "A3 policy=$policy mode=$mode shared_expert_dp=$shared_dp static_kernel=$static_kernel" >&2
exec vllm serve "$model" \
    --host 127.0.0.1 --port 8000 --served-model-name hisparse \
    --tensor-parallel-size 16 --distributed-executor-backend mp \
    --enable-expert-parallel --quantization ascend \
    --seed 1024 --no-enable-prefix-caching \
    --max-model-len 32768 --max-num-seqs 1 --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.88 --block-size 128 --kv-cache-dtype int8 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --attention-config "$attention" \
    --additional-config "$additional" \
    "$@"
