#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import ctypes as C
import json
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from bench_fair_pipeline import AvifCoeffRawDecoder, AvifRGBRawDecoder, WebPRGBRawDecoder, load_manifest  # noqa: E402
from bench_inference import WebPCoefficientBuffer, webp_coeffs_to_y_cb_cr  # noqa: E402


class WebPCoeffProfiler:
    def __init__(self, lib_path: Path):
        self.dll = C.CDLL(str(lib_path))
        self.dll.WebPDecodeCoefficients.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(WebPCoefficientBuffer),
        ]
        self.dll.WebPDecodeCoefficients.restype = C.c_int
        self.dll.WebPFreeCoefficientBuffer.argtypes = [C.POINTER(WebPCoefficientBuffer)]
        self.dll.WebPFreeCoefficientBuffer.restype = None

    def extract_only(self, data: bytes) -> None:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        out = WebPCoefficientBuffer()
        C.memset(C.byref(out), 0, C.sizeof(out))
        status = self.dll.WebPDecodeCoefficients(inbuf, len(data), C.byref(out))
        try:
            if status != 0:
                raise RuntimeError(f"WebPDecodeCoefficients failed: status={status}")
        finally:
            self.dll.WebPFreeCoefficientBuffer(C.byref(out))

    def extract_and_layout(self, data: bytes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        out = WebPCoefficientBuffer()
        C.memset(C.byref(out), 0, C.sizeof(out))
        status = self.dll.WebPDecodeCoefficients(inbuf, len(data), C.byref(out))
        if status != 0:
            raise RuntimeError(f"WebPDecodeCoefficients failed: status={status}")
        try:
            coeffs = np.ctypeslib.as_array(out.coeffs, shape=(out.coeffs_count,))
            coeffs2 = coeffs.reshape((int(out.num_macroblocks), int(out.coeffs_per_macroblock)))
            y, cb, cr = webp_coeffs_to_y_cb_cr(out, coeffs2)
            return torch.from_numpy(y), torch.from_numpy(cb), torch.from_numpy(cr)
        finally:
            self.dll.WebPFreeCoefficientBuffer(C.byref(out))

    def extract_and_layout_timed(self, data: bytes) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], float, float]:
        t0 = time.perf_counter()
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        out = WebPCoefficientBuffer()
        C.memset(C.byref(out), 0, C.sizeof(out))
        status = self.dll.WebPDecodeCoefficients(inbuf, len(data), C.byref(out))
        extract_s = time.perf_counter() - t0
        if status != 0:
            raise RuntimeError(f"WebPDecodeCoefficients failed: status={status}")
        try:
            t0 = time.perf_counter()
            coeffs = np.ctypeslib.as_array(out.coeffs, shape=(out.coeffs_count,))
            coeffs2 = coeffs.reshape((int(out.num_macroblocks), int(out.coeffs_per_macroblock)))
            y, cb, cr = webp_coeffs_to_y_cb_cr(out, coeffs2)
            item = torch.from_numpy(y), torch.from_numpy(cb), torch.from_numpy(cr)
            layout_s = time.perf_counter() - t0
            return item, extract_s, layout_s
        finally:
            self.dll.WebPFreeCoefficientBuffer(C.byref(out))


@dataclass
class Breakdown:
    run_id: str
    codec: str
    mode: str
    total_images: int
    batch_size: int
    read_ms_per_img: float
    decode_or_extract_ms_per_img: float
    layout_or_wrap_ms_per_img: float
    stack_ms_per_img: float
    total_cpu_ms_per_img: float
    fps_total_cpu: float
    output_bytes_per_img: int
    output_shape: Any
    output_dtype: str
    env: dict[str, Any]
    note: str


def env_info() -> dict[str, Any]:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
    }


def cycle_paths(paths: list[str], total: int):
    for i in range(total):
        yield paths[i % len(paths)]


def stack_items(items: list[Any]):
    if isinstance(items[0], tuple):
        return tuple(torch.stack([x[i] for x in items]).contiguous() for i in range(len(items[0])))
    return torch.stack(items).contiguous()


def tensor_info(x: Any) -> tuple[int, Any, str]:
    if isinstance(x, tuple):
        bytes_per = sum(int(t[0].numel() * t.element_size()) for t in x)
        shape = [list(t.shape) for t in x]
        dtype = "+".join(str(t.dtype) for t in x)
        return bytes_per, shape, dtype
    return int(x[0].numel() * x.element_size()), list(x.shape), str(x.dtype)


def make_ops(args: argparse.Namespace):
    if args.mode == "rgb_avif":
        decoder = AvifRGBRawDecoder(args.avif_rgb_wrapper)

        def decode(data: bytes):
            return decoder(data).numpy()

        def layout(decoded):
            return torch.from_numpy(decoded)

        return "avif", decode, layout, "libavif RGB full decode to uint8 HWC"

    if args.mode == "compressed_avif":
        decoder = AvifCoeffRawDecoder(args.avif_coeff_wrapper)

        def decode(data: bytes):
            return decoder(data).numpy()

        def layout(decoded):
            return torch.from_numpy(decoded)

        return "avif", decode, layout, "libavif/libaom coefficient extraction to final int16 tensor"

    if args.mode == "rgb_webp":
        decoder = WebPRGBRawDecoder(args.webp_lib)

        def decode(data: bytes):
            return decoder(data).numpy()

        def layout(decoded):
            return torch.from_numpy(decoded)

        return "webp", decode, layout, "libwebp RGB full decode to uint8 HWC"

    if args.mode == "compressed_webp_extract_only":
        decoder = WebPCoeffProfiler(args.webp_lib)

        def decode(data: bytes):
            decoder.extract_only(data)
            return None

        def layout(decoded):
            return torch.empty(0, dtype=torch.int16)

        return "webp", decode, layout, "libwebp coefficient extraction only; no Y/Cb/Cr layout conversion"

    if args.mode == "compressed_webp_layout":
        decoder = WebPCoeffProfiler(args.webp_lib)

        def decode(data: bytes):
            return decoder.extract_and_layout_timed(data)

        def layout(decoded):
            return decoded

        return "webp", decode, layout, "libwebp coefficient extraction plus Y/Cb/Cr layout conversion"

    raise ValueError(args.mode)


def run(args: argparse.Namespace) -> Breakdown:
    rows = load_manifest(args.manifest, args.limit)
    paths = [r["path"] for r in rows]
    codec, decode_fn, layout_fn, note = make_ops(args)

    # Warmup
    for path in cycle_paths(paths, args.warmup_images):
        data = Path(path).read_bytes()
        decoded = decode_fn(data)
        _ = layout_fn(decoded)

    total_images = args.batch_size * args.batches
    read_s = decode_s = layout_s = stack_s = 0.0
    output = None

    batch_items: list[Any] = []
    for i, path in enumerate(cycle_paths(paths, total_images), start=1):
        t0 = time.perf_counter()
        data = Path(path).read_bytes()
        read_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        decoded = decode_fn(data)
        measured_decode_s = time.perf_counter() - t0
        measured_layout_s = None
        if args.mode == "compressed_webp_layout":
            item, measured_decode_s, measured_layout_s = decoded
        decode_s += measured_decode_s

        t0 = time.perf_counter()
        item = layout_fn(item if measured_layout_s is not None else decoded)
        layout_s += measured_layout_s if measured_layout_s is not None else time.perf_counter() - t0
        batch_items.append(item)

        if i % args.batch_size == 0:
            t0 = time.perf_counter()
            output = stack_items(batch_items)
            stack_s += time.perf_counter() - t0
            batch_items = []

    if output is None:
        raise RuntimeError("no output batch")

    total_s = read_s + decode_s + layout_s + stack_s
    bytes_per, shape, dtype = tensor_info(output)
    return Breakdown(
        run_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
        codec=codec,
        mode=args.mode,
        total_images=total_images,
        batch_size=args.batch_size,
        read_ms_per_img=1000.0 * read_s / total_images,
        decode_or_extract_ms_per_img=1000.0 * decode_s / total_images,
        layout_or_wrap_ms_per_img=1000.0 * layout_s / total_images,
        stack_ms_per_img=1000.0 * stack_s / total_images,
        total_cpu_ms_per_img=1000.0 * total_s / total_images,
        fps_total_cpu=total_images / total_s,
        output_bytes_per_img=bytes_per,
        output_shape=shape,
        output_dtype=dtype,
        env=env_info(),
        note=note,
    )


def write_result(result: Breakdown, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"preprocess_breakdown_{result.mode}_{result.run_id}"
    with base.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)
    print(
        f"{result.mode}: total={result.total_cpu_ms_per_img:.4f} ms/img "
        f"read={result.read_ms_per_img:.4f} decode={result.decode_or_extract_ms_per_img:.4f} "
        f"layout={result.layout_or_wrap_ms_per_img:.4f} stack={result.stack_ms_per_img:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=["rgb_avif", "compressed_avif", "rgb_webp", "compressed_webp_extract_only", "compressed_webp_layout"],
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--batches", type=int, default=40)
    parser.add_argument("--warmup-images", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--avif-rgb-wrapper", type=Path)
    parser.add_argument("--avif-coeff-wrapper", type=Path)
    parser.add_argument("--webp-lib", type=Path)
    args = parser.parse_args()
    write_result(run(args), args.out_dir)


if __name__ == "__main__":
    main()
