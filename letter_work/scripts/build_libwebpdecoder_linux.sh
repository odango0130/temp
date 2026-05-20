#!/usr/bin/env bash
set -euo pipefail

# Build the modified libwebp decoder as a Linux shared library for RunPod.
#
# Usage:
#   bash letter_work/scripts/build_libwebpdecoder_linux.sh /workspace/libwebp-odango
#
# Output:
#   data/tools/libwebpdecoder.so

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/libwebp-odango" >&2
  exit 2
fi

SRC="$(cd "$1" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${SRC}/build-runpod-release-shared"
OUT_DIR="${ROOT}/data/tools"
OUT_LIB="${OUT_DIR}/libwebpdecoder.so"

if [[ ! -f "${SRC}/CMakeLists.txt" ]]; then
  echo "Not a libwebp source directory: ${SRC}" >&2
  exit 2
fi

cmake -S "${SRC}" -B "${BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG" \
  -DBUILD_SHARED_LIBS=ON \
  -DWEBP_BUILD_ANIM_UTILS=OFF \
  -DWEBP_BUILD_CWEBP=OFF \
  -DWEBP_BUILD_DWEBP=OFF \
  -DWEBP_BUILD_GIF2WEBP=OFF \
  -DWEBP_BUILD_IMG2WEBP=OFF \
  -DWEBP_BUILD_VWEBP=OFF \
  -DWEBP_BUILD_WEBPINFO=OFF \
  -DWEBP_BUILD_WEBPMUX=OFF \
  -DWEBP_BUILD_EXTRAS=OFF \
  -DWEBP_BUILD_WEBP_JS=OFF \
  -DWEBP_ENABLE_SIMD=ON

cmake --build "${BUILD}" --target webpdecoder --parallel

mkdir -p "${OUT_DIR}"

LIB_CANDIDATE="$(find "${BUILD}" -maxdepth 3 -type f \( -name 'libwebpdecoder.so' -o -name 'libwebpdecoder.so.*' \) | sort | head -n 1)"
if [[ -z "${LIB_CANDIDATE}" ]]; then
  echo "Could not find built libwebpdecoder.so under ${BUILD}" >&2
  find "${BUILD}" -maxdepth 3 -type f -name '*.so*' >&2 || true
  exit 1
fi

cp "${LIB_CANDIDATE}" "${OUT_LIB}"
echo "Wrote ${OUT_LIB}"
ldd "${OUT_LIB}" || true
sha256sum "${OUT_LIB}"
