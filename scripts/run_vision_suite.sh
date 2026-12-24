#!/usr/bin/env bash
set -euo pipefail

# Generate configs for a named vision suite and run all unfinished jobs sequentially.
# Usage: bash scripts/run_vision_suite.sh <suite_name> [output_dir] [device]

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <suite_name> [output_dir] [device]" >&2
  exit 1
fi

suite_name="$1"
output_dir="${2:-outputs/runs}"
device="${3:-cuda:0}"
configs_dir="configs/generated/${suite_name}"

export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m src.generate_configs --suite "$suite_name" --out-dir configs/generated

for cfg in "${configs_dir}"/*.yaml; do
  run_id="$(basename "$cfg" .yaml)"
  if [[ -f "${output_dir}/${run_id}/summary.csv" ]]; then
    echo "[skip] ${run_id} already completed."
    continue
  fi
  echo "[run] ${run_id}"
  python -m src.train --config "$cfg" --output-dir "$output_dir" --device "$device"
done

if [[ "$suite_name" != "component_probe" ]]; then
  python -m src.analysis.suite_metrics \
    --configs-dir "$configs_dir" \
    --runs-dir "$output_dir" \
    --out "outputs/${suite_name}_summary.json"
fi
