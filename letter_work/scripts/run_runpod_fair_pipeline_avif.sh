#!/usr/bin/env bash
set -euo pipefail

cd /workspace/bench

MANIFEST="letter_work/bench_data/avif_q60_s6_224_n1000/manifest.csv"
RGB_CKPT="data/mthesis-regacy/train_rgb_resnet18_best_20260113_032247.pt"
AVIF_CKPT="data/train_avif_v5/v5_05_uv4_eob3_all5ctx_20260319_012537_best.pt"
RGB_WRAPPER="/workspace/bench/letter_work/tools/libavif_rgb_decode.so"
COEFF_WRAPPER="/workspace/bench/letter_work/tools/libavif_coeff_decode.so"
OUT_DIR="letter_work/results/fair_pipeline_avif"

mkdir -p "$OUT_DIR" letter_work/tools

sha256sum \
  data/tools/libavif_quantized.so \
  letter_work/scripts/avif_rgb_decode_wrapper.c \
  letter_work/scripts/avif_coeff_decode_wrapper.c \
  > "$OUT_DIR/avif_wrapper_build_inputs.sha256"

gcc -shared -fPIC \
  -Iletter_work/include \
  letter_work/scripts/avif_rgb_decode_wrapper.c \
  -Ldata/tools -l:libavif_quantized.so \
  -Wl,-rpath,'$ORIGIN/../../data/tools' \
  -o "$RGB_WRAPPER"

gcc -shared -fPIC -O3 \
  -Iletter_work/include \
  letter_work/scripts/avif_coeff_decode_wrapper.c \
  -Ldata/tools -l:libavif_quantized.so \
  -Wl,-rpath,'$ORIGIN/../../data/tools' \
  -o "$COEFF_WRAPPER"

ln -sf libavif_quantized.so data/tools/libavif.so.16

sha256sum \
  "$RGB_WRAPPER" \
  "$COEFF_WRAPPER" \
  data/tools/libavif_quantized.so \
  > "$OUT_DIR/avif_wrapper_build_outputs.sha256"

COMMON_ARGS=(
  --manifest "$MANIFEST"
  --out-dir "$OUT_DIR"
  --batch-size "${BATCH_SIZE:-128}"
  --num-batches "${NUM_BATCHES:-40}"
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
    echo "[$(date -Is)] fair avif run=${run}/${RUNS:-3} measurement=${measurement} mode=rgb_avif"
    LD_LIBRARY_PATH="/workspace/bench/data/tools:${LD_LIBRARY_PATH:-}" \
    python3 letter_work/scripts/bench_fair_pipeline.py \
      "${COMMON_ARGS[@]}" \
      --measurement "$measurement" \
      --mode rgb_avif \
      --rgb-ckpt "$RGB_CKPT" \
      --avif-rgb-wrapper "$RGB_WRAPPER"

    echo "[$(date -Is)] fair avif run=${run}/${RUNS:-3} measurement=${measurement} mode=compressed_avif"
    LD_LIBRARY_PATH="/workspace/bench/data/tools:${LD_LIBRARY_PATH:-}" \
    python3 letter_work/scripts/bench_fair_pipeline.py \
      "${COMMON_ARGS[@]}" \
      --measurement "$measurement" \
      --mode compressed_avif \
      --avif-ckpt "$AVIF_CKPT" \
      --avif-coeff-wrapper "$COEFF_WRAPPER"
  done
done

python3 letter_work/scripts/summarize_fair_pipeline.py \
  --result-dir "$OUT_DIR" \
  --out-prefix letter_work/results/final_fair_pipeline_avif_summary
