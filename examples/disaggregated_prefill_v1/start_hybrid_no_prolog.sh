#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the root of the built bw-test/rplru-pr-test checkout.
# Usage: bash examples/disaggregated_prefill_v1/start_hybrid_no_prolog.sh MODEL_PATH [lru|rplru] [launcher args...]
set -euo pipefail

launcher="$PWD/examples/disaggregated_prefill_v1/start_hybrid.sh"
if [[ ! -f "$launcher" || ! -f "$PWD/vllm_ascend/attention/sfa_hisparse.py" ]]; then
    echo "Run from the root of the vllm-ascend checkout containing start_hybrid.sh." >&2
    exit 2
fi
if [[ $# == 0 || ${1:-} == --help || ${1:-} == -h ]]; then
    exec bash "$launcher" --help
fi
if [[ ${2:-} == off ]]; then
    exec bash "$launcher" "$@"
fi

# Overlay only the HiSparse module. All other modules and built ops are
# symlinks into this checkout. All spawned TP workers inherit PYTHONPATH.
overlay=$(mktemp -d "${TMPDIR:-/tmp}/hisparse-native.XXXXXXXX")
trap 'rm -rf -- "$overlay"' EXIT
python3 - "$overlay" <<'PY'
import ast
import sys
from pathlib import Path

source = Path.cwd() / "vllm_ascend"
root = Path(sys.argv[1]).resolve() / source.name
for folder, exclude in [(Path("."), "attention"), (Path("attention"), "sfa_hisparse.py")]:
    (root / folder).mkdir(parents=True, exist_ok=True)
    for entry in (source / folder).iterdir():
        if entry.name not in {exclude, "__pycache__"}:
            (root / folder / entry.name).symlink_to(entry)

target = Path("attention/sfa_hisparse.py")
src = (source / target).read_text(encoding="utf-8")
tree = ast.parse(src)
[impl] = [c for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "AscendHiSparseImpl"]
methods = {m.name: m for m in impl.body if isinstance(m, ast.FunctionDef)}
method = methods["_fused_preprocess_type"]
if "super()._fused_preprocess_type()" not in ast.get_source_segment(src, method) or "_scatter_c8_kv" not in methods:
    raise SystemExit("Unexpected HiSparse implementation. Check the test branch before running.")
base = (source / "attention/sfa_v1.py").read_text(encoding="utf-8")
if "pp_type = self._fused_preprocess_type()" not in base or "return PreprocessType.NATIVE" not in base:
    raise SystemExit("This version does not have the expected native SFA fallback.")
lines = src.splitlines(keepends=True)
lines[method.body[0].lineno - 1:method.end_lineno] = [
    '        logger.warning_once("HiSparse A/B: forcing NATIVE preprocessing (MLA Prolog bypassed)")\n',
    '        return None\n',
]
patched = "".join(lines)
compile(patched, str(root / target), "exec")
(root / target).write_text(patched, encoding="utf-8")
PY
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
bash "$launcher" "$@"
