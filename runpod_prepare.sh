#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="${BENCH_ROOT:-/workspace/bench}"
WEBP_BENCH_ROOT="${WEBP_BENCH_ROOT:-/workspace/bench_webp}"
AVIF_SRC="${AVIF_SRC:-/workspace/libavif-private}"
WEBP_SRC="${WEBP_SRC:-/workspace/libwebp-odango}"

if [[ ! -d "${BENCH_ROOT}" ]]; then
  echo "Missing BENCH_ROOT: ${BENCH_ROOT}" >&2
  exit 2
fi

echo "[prepare] repo: ${REPO_ROOT}"
echo "[prepare] bench: ${BENCH_ROOT}"
echo "[prepare] webp bench: ${WEBP_BENCH_ROOT}"
echo "[prepare] avif src: ${AVIF_SRC}"
echo "[prepare] webp src: ${WEBP_SRC}"

if command -v apt-get >/dev/null 2>&1; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    cmake ninja-build build-essential git ca-certificates pkg-config nasm yasm
fi

rm -rf "${AVIF_SRC}"
tar -xzf "${REPO_ROOT}/external/libavif-private-73fe76bd-src.tar.gz" -C "$(dirname "${AVIF_SRC}")"
if [[ "$(basename "${AVIF_SRC}")" != "libavif-private" ]]; then
  mv "$(dirname "${AVIF_SRC}")/libavif-private" "${AVIF_SRC}"
fi

rm -rf "${WEBP_SRC}"
tar -xzf "${REPO_ROOT}/external/libwebp-odango-872547e7-src.tar.gz" -C "$(dirname "${WEBP_SRC}")"
if [[ "$(basename "${WEBP_SRC}")" != "libwebp-odango" ]]; then
  mv "$(dirname "${WEBP_SRC}")/libwebp-odango" "${WEBP_SRC}"
fi

mkdir -p "${BENCH_ROOT}/letter_work/scripts" "${BENCH_ROOT}/letter_work/include" "${BENCH_ROOT}/data/tools"
cp -a "${REPO_ROOT}/letter_work/scripts/." "${BENCH_ROOT}/letter_work/scripts/"
cp -a "${REPO_ROOT}/letter_work/include/." "${BENCH_ROOT}/letter_work/include/"
chmod +x "${BENCH_ROOT}"/letter_work/scripts/*.sh

if [[ -d "${WEBP_BENCH_ROOT}" ]]; then
  mkdir -p "${WEBP_BENCH_ROOT}/letter_work/scripts" "${WEBP_BENCH_ROOT}/data/tools"
  cp -a "${REPO_ROOT}/letter_work/scripts/." "${WEBP_BENCH_ROOT}/letter_work/scripts/"
  chmod +x "${WEBP_BENCH_ROOT}"/letter_work/scripts/*.sh
fi

echo "[prepare] build libavif_quantized.so"
bash "${BENCH_ROOT}/letter_work/scripts/build_libavif_quantized_linux.sh" "${AVIF_SRC}"

echo "[prepare] hashes"
sha256sum \
  "${BENCH_ROOT}/data/tools/libavif_quantized.so" \
  "${BENCH_ROOT}/letter_work/scripts/avif_rgb_decode_wrapper.c" \
  "${BENCH_ROOT}/letter_work/scripts/avif_coeff_decode_wrapper.c"

if [[ -d "${WEBP_BENCH_ROOT}" ]]; then
  echo "[prepare] build libwebpdecoder.so"
  bash "${WEBP_BENCH_ROOT}/letter_work/scripts/build_libwebpdecoder_linux.sh" "${WEBP_SRC}"
  sha256sum "${WEBP_BENCH_ROOT}/data/tools/libwebpdecoder.so"
fi
