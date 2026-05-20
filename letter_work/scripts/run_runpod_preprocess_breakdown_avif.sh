#!/usr/bin/env bash
set -euo pipefail

cd /workspace/bench

MANIFEST="letter_work/bench_data/avif_q60_s6_224_n1000/manifest.csv"
RGB_WRAPPER="/workspace/bench/letter_work/tools/libavif_rgb_decode.so"
COEFF_WRAPPER="/workspace/bench/letter_work/tools/libavif_coeff_decode.so"
OUT_DIR="letter_work/results/preprocess_breakdown_avif"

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
  --batches "${BATCHES:-40}"
  --warmup-images "${WARMUP_IMAGES:-256}"
)

for run in $(seq 1 "${RUNS:-3}"); do
  echo "[$(date -Is)] preprocess breakdown avif run=${run}/${RUNS:-3} mode=rgb_avif"
  LD_LIBRARY_PATH="/workspace/bench/data/tools:${LD_LIBRARY_PATH:-}" \
  python3 letter_work/scripts/profile_preprocess_breakdown.py \
    "${COMMON_ARGS[@]}" \
    --mode rgb_avif \
    --avif-rgb-wrapper "$RGB_WRAPPER"

  echo "[$(date -Is)] preprocess breakdown avif run=${run}/${RUNS:-3} mode=compressed_avif"
  LD_LIBRARY_PATH="/workspace/bench/data/tools:${LD_LIBRARY_PATH:-}" \
  python3 letter_work/scripts/profile_preprocess_breakdown.py \
    "${COMMON_ARGS[@]}" \
    --mode compressed_avif \
    --avif-coeff-wrapper "$COEFF_WRAPPER"
done

python3 letter_work/scripts/summarize_preprocess_breakdown.py \
  --result-dir "$OUT_DIR" \
  --out-prefix letter_work/results/final_preprocess_breakdown_avif_summary
