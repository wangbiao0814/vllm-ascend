#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Compare the integrated HiSparse LRU and RPLRU on identical request traces.
set -euo pipefail

usage() {
    cat <<EOF
Usage: $0 [options] [request counts ...]
  --execution graph|eager|both|cpu   Default graph. CPU checks hit rates only.
  --measure resolver|gather|combined|all   Default resolver.
  --row-bytes 656|1152  --memfabric       Options for KV transfers.
  --rounds N  --repeats N  --probation-age P   Defaults 32, 20, 4.

Default requests: 1 2 4 8 16 24 25 32. MTP=3, TopK=2048, Hot=10240.
Example: bash benchmarks/run_hisparse_op_matrix.sh --measure all 1 8 32
EOF
}

requests=()
execution=graph
measure=resolver
repeats=20
common=(--mtp 3 --topk 2048 --hot-size 10240)
while (( $# )); do
    case "$1" in
        --execution) execution=${2:?missing execution mode}; shift 2 ;;
        --measure) measure=${2:?missing timing mode}; shift 2 ;;
        --repeats) repeats=${2:?missing repeat count}; shift 2 ;;
        --row-bytes|--rounds|--probation-age) common+=("$1" "${2:?missing value}"); shift 2 ;;
        --memfabric) common+=("$1"); shift ;;
        -h|--help) usage; exit 0 ;;
        ''|*[!0-9]*) usage >&2; exit 2 ;;
        *) requests+=("$1"); shift ;;
    esac
done
if (( ! ${#requests[@]} )); then requests=(1 2 4 8 16 24 25 32); fi
scenarios=(sliding-window sliding-random reuse-plus-scan cyclic-overflow disjoint zipf)
rates=(0 1 5 10 25 50 75 90 95 98 99 100)
common+=(--repeats "$repeats" --execution "$execution" --measure "$measure" --requests "${requests[@]}")

cd "$(dirname "$0")/.."
log=$(mktemp ./hisparse-op-matrix.XXXXXXXX)
echo "Raw benchmark log: $log"

run_case() {
    local scenario=$1
    shift
    printf '\n===== scenario=%s requests=%s =====\n' "$scenario" "${requests[*]}"
    python3 -u benchmarks/compare_hisparse_pr.py "${common[@]}" --scenario "$scenario" "$@"
}

# One process per scenario, reusing the initialized device across batch sizes.
{
    for scenario in "${scenarios[@]}"; do
        run_case "$scenario"
    done
    run_case hit-rate-sweep --prefill-hot --fixed-source --distinct 4096 --hit-rates "${rates[@]}"
} 2>&1 | tee "$log"

expected=$(( ${#requests[@]} * (${#scenarios[@]} + ${#rates[@]}) ))
if [[ $measure == all ]]; then expected=$((expected * 3)); fi
if [[ $execution == both ]]; then expected=$((expected * 2)); fi

# Use the reported delta instead of subtracting the rounded latency columns.
awk -v expected="$expected" '
    BEGIN {
        print "\nreq scenario execution measure hit(LRU/RPLRU) gain_pp misses(LRU/RPLRU) LRU_us RPLRU_us delta_us delta_pct"
    }
    /^(graph|eager|cpu) / && / requests=/ {
        split("", fields)
        pct = "-"
        for (i = 3; i <= NF; i++) {
            if ($i ~ /^\([+-][0-9.]+%\)$/) {
                pct = substr($i, 2, length($i) - 3)
            } else if (split($i, pair, "=") == 2) {
                sub(/(us|pp)$/, "", pair[2])
                fields[pair[1]] = pair[2]
            }
        }
        if ($1 == "cpu") {
            fields["measure"] = "reference"
            fields["LRU"] = fields["RPLRU"] = fields["delta"] = "-"
        } else if (pct == "-") exit 1
        if (!("requests" in fields && "measure" in fields && "hit(L/R)" in fields &&
              "gain" in fields && "misses(L/R)" in fields && "LRU" in fields &&
              "RPLRU" in fields && "delta" in fields)) exit 1
        print fields["requests"], $2, $1, fields["measure"], fields["hit(L/R)"], fields["gain"],
              fields["misses(L/R)"], fields["LRU"], fields["RPLRU"], fields["delta"], pct
        rows++
    }
    END {
        if (rows != expected) {
            printf "Incomplete summary (%d/%d). Check %s\n", rows, expected, FILENAME > "/dev/stderr"
            exit 1
        }
    }
' "$log"
