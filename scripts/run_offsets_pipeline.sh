#!/usr/bin/env bash
set -euo pipefail

# End-to-end ImageNet-100 held-out per-task offset pipeline (Orders 8-12, U / M / S+F).
# Usage: bash scripts/run_offsets_pipeline.sh [output_dir] [device]

output_dir="${1:-outputs/runs}"
device="${2:-cuda:0}"
configs_dir="configs/generated/imagenet100_offsets"

python -m src.generate_configs --suite imagenet100_offsets --out-dir configs/generated

for cfg in "${configs_dir}"/*.yaml; do
  run_id="$(basename "$cfg" .yaml)"
  run_dir="${output_dir}/${run_id}"
  if [[ ! -f "${run_dir}/summary.csv" ]]; then
    echo "[train] ${run_id}"
    python -m src.train --config "$cfg" --output-dir "$output_dir" --device "$device"
  else
    echo "[skip] ${run_id} training already completed."
  fi
  if [[ ! -f "${run_dir}/final_logits.npz" ]]; then
    echo "[export] ${run_id}"
    python -m src.export_logits "$run_dir"
  fi
done

python -m src.analysis.offsets \
  --runs-dir "$output_dir" \
  --include-probes \
  --out "outputs/imagenet100_offsets_summary.json"
