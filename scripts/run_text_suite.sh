#!/usr/bin/env bash
set -euo pipefail

# Run the three text intent classification suites (5 paired class orders each):
#   1. CLINC150 + BERT-base (four arms: u, m, sn, sf)
#   2. CLINC150 + RoBERTa-base (u, m)
#   3. Banking77 + BERT-base (u, m)
# Usage: bash scripts/run_text_suite.sh <clinc_data_dir> <banking77_data_dir> [output_root]

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <clinc_data_dir> <banking77_data_dir> [output_root]" >&2
  exit 1
fi

clinc_data="$1"
banking_data="$2"
out_root="${3:-outputs/text}"

# 1. CLINC150 + BERT-base (four arms)
for seed in 0 1 2 3 4; do
  for arm in u m sn sf; do
    out="${out_root}/clinc_bert/${arm}_s${seed}.json"
    if [[ ! -f "$out" ]]; then
      python -m src.text_cl.train_text \
        --dataset clinc --model bert-base-uncased --arm "$arm" \
        --seed "$seed" --data "$clinc_data" --out "$out"
    fi
  done
done
python -m src.text_cl.analyze_text \
  --results-dir "${out_root}/clinc_bert" \
  --dataset clinc --model bert-base-uncased --arms u m sn sf \
  --out "${out_root}/clinc_bert_summary.json"

# 2. CLINC150 + RoBERTa-base (u, m)
for seed in 0 1 2 3 4; do
  for arm in u m; do
    out="${out_root}/clinc_roberta/${arm}_s${seed}.json"
    if [[ ! -f "$out" ]]; then
      python -m src.text_cl.train_text \
        --dataset clinc --model roberta-base --arm "$arm" \
        --seed "$seed" --data "$clinc_data" --out "$out"
    fi
  done
done
python -m src.text_cl.analyze_text \
  --results-dir "${out_root}/clinc_roberta" \
  --dataset clinc --model roberta-base --arms u m \
  --out "${out_root}/clinc_roberta_summary.json"

# 3. Banking77 + BERT-base (u, m)
for seed in 0 1 2 3 4; do
  for arm in u m; do
    out="${out_root}/banking77_bert/${arm}_s${seed}.json"
    if [[ ! -f "$out" ]]; then
      python -m src.text_cl.train_text \
        --dataset banking77 --model bert-base-uncased --arm "$arm" \
        --seed "$seed" --data "$banking_data" --out "$out"
    fi
  done
done
python -m src.text_cl.analyze_text \
  --results-dir "${out_root}/banking77_bert" \
  --dataset banking77 --model bert-base-uncased --arms u m \
  --out "${out_root}/banking77_bert_summary.json"
