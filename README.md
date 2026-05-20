# Temporary RunPod Benchmark Payload

This repository contains the minimal public payload needed to rerun the AVIF/WebP fair benchmark on RunPod without uploading large files by SCP.

It intentionally does not contain datasets, checkpoints, or benchmark results.

## Contents

- `external/libavif-private-73fe76bd-src.tar.gz`
  - Source snapshot of `C:\forGit\libavif-private`
  - Commit: `73fe76bd6d21c8a132319e8f6dcfde060d434f02`
- `external/libwebp-odango-872547e7-src.tar.gz`
  - Source snapshot of `C:\forGit\libwebp-odango`
  - Commit: `872547e77e9347d205f919e12ec3f022d563ab9e`
- `letter_work/scripts/`
  - Fair pipeline benchmark scripts
  - Preprocess breakdown scripts
  - AVIF wrapper C sources
- `letter_work/include/avif/avif.h`
  - Header used to compile AVIF wrapper `.so` files against `libavif_quantized.so`
- `prebuilt/libwebpdecoder.so`
  - Fallback/reference copy only. Final measurements should use the RunPod-built `.so`.

## RunPod Usage

Assumption: the RunPod already has the existing benchmark workspace at `/workspace/bench` and `/workspace/bench_webp`, including datasets, manifests, and checkpoints.

```bash
cd /workspace
git clone --depth 1 https://github.com/odango0130/temp.git temp
bash /workspace/temp/runpod_prepare.sh
```

Then rerun AVIF:

```bash
cd /workspace/bench
rm -rf letter_work/results/fair_pipeline_avif \
       letter_work/results/preprocess_breakdown_avif \
       letter_work/results/final_fair_pipeline_avif_summary.* \
       letter_work/results/final_preprocess_breakdown_avif_summary.*

RUNS=3 NUM_BATCHES=40 WARMUP_BATCHES=3 NUM_WORKERS=8 \
  bash letter_work/scripts/run_runpod_fair_pipeline_avif.sh

RUNS=3 BATCHES=40 WARMUP_IMAGES=256 \
  bash letter_work/scripts/run_runpod_preprocess_breakdown_avif.sh
```

The AVIF run scripts now write these provenance files:

- `letter_work/results/fair_pipeline_avif/avif_wrapper_build_inputs.sha256`
- `letter_work/results/fair_pipeline_avif/avif_wrapper_build_outputs.sha256`
- `letter_work/results/preprocess_breakdown_avif/avif_wrapper_build_inputs.sha256`
- `letter_work/results/preprocess_breakdown_avif/avif_wrapper_build_outputs.sha256`

Do not accept AVIF results unless these files exist and include hashes for:

- `data/tools/libavif_quantized.so`
- `letter_work/scripts/avif_rgb_decode_wrapper.c`
- `letter_work/scripts/avif_coeff_decode_wrapper.c`
- `letter_work/tools/libavif_rgb_decode.so`
- `letter_work/tools/libavif_coeff_decode.so`

`runpod_prepare.sh` also builds WebP from source and prints the SHA256 of:

- `/workspace/bench_webp/data/tools/libwebpdecoder.so`

Optional WebP rerun:

```bash
cd /workspace/bench_webp
rm -rf letter_work/results/fair_pipeline_webp \
       letter_work/results/preprocess_breakdown_webp \
       letter_work/results/final_fair_pipeline_webp_summary.* \
       letter_work/results/final_preprocess_breakdown_webp_summary.*

RUNS=3 NUM_BATCHES=80 WARMUP_BATCHES=3 NUM_WORKERS=8 \
  bash letter_work/scripts/run_runpod_fair_pipeline_webp.sh

RUNS=3 BATCHES=80 WARMUP_IMAGES=512 \
  bash letter_work/scripts/run_runpod_preprocess_breakdown_webp.sh
```
