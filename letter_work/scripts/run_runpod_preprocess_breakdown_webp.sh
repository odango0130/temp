#!/usr/bin/env bash
set -euo pipefail

cd /workspace/bench_webp

MANIFEST="letter_work/bench_data/webp_q75_m4_224_n1000/manifest.csv"
WEBP_LIB="data/tools/libwebpdecoder.so"
OUT_DIR="letter_work/results/preprocess_breakdown_webp"

mkdir -p "$OUT_DIR"

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --out-dir "$OUT_DIR"
  --batch-size "${BATCH_SIZE:-512}"
  --batches "${BATCHES:-80}"
  --warmup-images "${WARMUP_IMAGES:-512}"
)

for run in $(seq 1 "${RUNS:-3}"); do
  echo "[$(date -Is)] preprocess breakdown webp run=${run}/${RUNS:-3} mode=rgb_webp"
  python3 letter_work/scripts/profile_preprocess_breakdown.py \
    "${COMMON_ARGS[@]}" \
    --mode rgb_webp \
    --webp-lib "$WEBP_LIB"

  echo "[$(date -Is)] preprocess breakdown webp run=${run}/${RUNS:-3} mode=compressed_webp_extract_only"
  python3 letter_work/scripts/profile_preprocess_breakdown.py \
    "${COMMON_ARGS[@]}" \
    --mode compressed_webp_extract_only \
    --webp-lib "$WEBP_LIB"

  echo "[$(date -Is)] preprocess breakdown webp run=${run}/${RUNS:-3} mode=compressed_webp_layout"
  python3 letter_work/scripts/profile_preprocess_breakdown.py \
    "${COMMON_ARGS[@]}" \
    --mode compressed_webp_layout \
    --webp-lib "$WEBP_LIB"
done

python3 letter_work/scripts/summarize_preprocess_breakdown.py \
  --result-dir "$OUT_DIR" \
  --out-prefix letter_work/results/final_preprocess_breakdown_webp_summary
