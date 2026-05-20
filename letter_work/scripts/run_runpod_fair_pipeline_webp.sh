#!/usr/bin/env bash
set -euo pipefail

cd /workspace/bench_webp

MANIFEST="letter_work/bench_data/webp_q75_m4_224_n1000/manifest.csv"
RGB_CKPT="data/mthesis-regacy/train_rgb_resnet18_best_20260113_032247.pt"
WEBP_CKPT="data/mthesis-regacy/train_webp_fast_20260114_010453_best.pt"
WEBP_LIB="data/tools/libwebpdecoder.so"
WEBP_NORM="data/mthesis-regacy/imagenet100_ycbcr_dct16_global_meanstd_center224.npz"
OUT_DIR="letter_work/results/fair_pipeline_webp"

mkdir -p "$OUT_DIR"

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --out-dir "$OUT_DIR"
  --batch-size "${BATCH_SIZE:-512}"
  --num-batches "${NUM_BATCHES:-80}"
  --warmup-batches "${WARMUP_BATCHES:-3}"
  --inference-iters "${INFERENCE_ITERS:-300}"
  --num-workers "${NUM_WORKERS:-8}"
  --prefetch-factor "${PREFETCH_FACTOR:-1}"
  --pin-memory
  --persistent-workers
  --device cuda
)

for run in $(seq 1 "${RUNS:-3}"); do
  for measurement in e2e_overlap preprocess_only inference_only overlap_breakdown; do
    echo "[$(date -Is)] fair webp run=${run}/${RUNS:-3} measurement=${measurement} mode=rgb_webp"
    python3 letter_work/scripts/bench_fair_pipeline.py \
      "${COMMON_ARGS[@]}" \
      --measurement "$measurement" \
      --mode rgb_webp \
      --rgb-ckpt "$RGB_CKPT" \
      --webp-lib "$WEBP_LIB"

    echo "[$(date -Is)] fair webp run=${run}/${RUNS:-3} measurement=${measurement} mode=compressed_webp"
    python3 letter_work/scripts/bench_fair_pipeline.py \
      "${COMMON_ARGS[@]}" \
      --measurement "$measurement" \
      --mode compressed_webp \
      --webp-ckpt "$WEBP_CKPT" \
      --webp-lib "$WEBP_LIB" \
      --webp-norm-npz "$WEBP_NORM"
  done
done

python3 letter_work/scripts/summarize_fair_pipeline.py \
  --result-dir "$OUT_DIR" \
  --out-prefix letter_work/results/final_fair_pipeline_webp_summary
