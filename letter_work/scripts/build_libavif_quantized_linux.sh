#!/usr/bin/env bash
set -euo pipefail

# Build the modified libavif/libaom coefficient extractor as a Linux shared
# library for RunPod.
#
# Usage:
#   bash letter_work/scripts/build_libavif_quantized_linux.sh /workspace/libavif-private
#
# Output:
#   data/tools/libavif_quantized.so

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/libavif-private" >&2
  exit 2
fi

SRC="$(cd "$1" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD="${SRC}/build-runpod-release-shared"
OUT_DIR="${ROOT}/data/tools"
OUT_LIB="${OUT_DIR}/libavif_quantized.so"

if [[ ! -f "${SRC}/CMakeLists.txt" ]]; then
  echo "Not a libavif source directory: ${SRC}" >&2
  exit 2
fi

if [[ ! -d "${SRC}/third_party/libaom-src" ]]; then
  echo "Missing modified libaom source: ${SRC}/third_party/libaom-src" >&2
  exit 2
fi

cmake -S "${SRC}" -B "${BUILD}" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -DODANGO_AOM_DECODE_TIMING=0 -DODANGO_SKIP_DEQUANT_FOR_QUANTIZED=1 -DODANGO_AVOID_UNUSED_COEFF_COPY=1 -DODANGO_SKIP_COEFF_EXTRACT_WRAPUP=1" \
  -DBUILD_SHARED_LIBS=ON \
  -DAVIF_CODEC_AOM=LOCAL \
  -DAVIF_CODEC_AOM_DECODE=ON \
  -DAVIF_CODEC_AOM_ENCODE=OFF \
  -DAVIF_BUILD_APPS=OFF \
  -DAVIF_BUILD_TESTS=OFF \
  -DAVIF_BUILD_EXAMPLES=OFF \
  -DAVIF_LIBYUV=LOCAL \
  -DAVIF_LIBSHARPYUV=OFF \
  -DAVIF_JPEG=OFF \
  -DAVIF_ZLIBPNG=OFF \
  -DFETCHCONTENT_SOURCE_DIR_LIBAOM="${SRC}/third_party/libaom-src"

cmake --build "${BUILD}" --target avif --parallel

mkdir -p "${OUT_DIR}"

LIB_CANDIDATE="$(find "${BUILD}" -maxdepth 3 -type f \( -name 'libavif.so' -o -name 'libavif.so.*' \) | sort | head -n 1)"
if [[ -z "${LIB_CANDIDATE}" ]]; then
  echo "Could not find built libavif.so under ${BUILD}" >&2
  find "${BUILD}" -maxdepth 3 -type f -name '*.so*' >&2 || true
  exit 1
fi

cp "${LIB_CANDIDATE}" "${OUT_LIB}"
echo "Wrote ${OUT_LIB}"
ldd "${OUT_LIB}" || true
