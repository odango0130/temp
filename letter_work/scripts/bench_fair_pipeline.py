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
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset, Sampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "data" / "train_avif_v5"))

from bench_inference import (  # noqa: E402
    WebPDCT48FromBytes,
    load_avif_model,
    load_webp_model,
    load_webp_norm,
    webp_batch_to_gpu,
)


class RepeatWrapSampler(Sampler[int]):
    def __init__(self, n: int, total: int):
        if n <= 0:
            raise ValueError("empty dataset")
        self.n = n
        self.total = total

    def __iter__(self):
        for i in range(self.total):
            yield i % self.n

    def __len__(self) -> int:
        return self.total


def load_manifest(path: Path, limit: int) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit:
        rows = rows[:limit]
    for row in rows:
        raw = row["path"]
        if "\\" in raw or ":" in raw:
            row["path"] = str((path.parent / Path(raw.replace("\\", "/")).name).resolve())
            continue
        p = Path(raw)
        if not p.is_absolute():
            row["path"] = str((path.parent / p).resolve())
    return rows


class AvifRGBRawDecoder:
    def __init__(self, wrapper_path: Path):
        self.dll = C.CDLL(str(wrapper_path))
        self.dll.odango_avif_decode_rgb_into.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(C.c_int),
            C.POINTER(C.c_int),
        ]
        self.dll.odango_avif_decode_rgb_into.restype = C.c_int

    def __call__(self, data: bytes) -> torch.Tensor:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        arr = np.empty((224, 224, 3), dtype=np.uint8)
        width = C.c_int()
        height = C.c_int()
        status = self.dll.odango_avif_decode_rgb_into(
            inbuf,
            len(data),
            arr.ctypes.data_as(C.POINTER(C.c_uint8)),
            arr.nbytes,
            C.byref(width),
            C.byref(height),
        )
        if status != 0:
            raise RuntimeError(f"odango_avif_decode_rgb_into failed: status={status}")
        if width.value != 224 or height.value != 224:
            raise ValueError(f"expected 224x224 AVIF, got {width.value}x{height.value}")
        return torch.from_numpy(arr)


class AvifCoeffRawDecoder:
    def __init__(self, wrapper_path: Path):
        self.dll = C.CDLL(str(wrapper_path))
        self.dll.odango_avif_decode_coeffs_into.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(C.c_int16),
            C.c_size_t,
        ]
        self.dll.odango_avif_decode_coeffs_into.restype = C.c_int
        self.dll.odango_avif_coeff_output_elems.argtypes = []
        self.dll.odango_avif_coeff_output_elems.restype = C.c_int
        self.output_elems = int(self.dll.odango_avif_coeff_output_elems())
        if self.output_elems != 56 * 56 * 56:
            raise ValueError(f"unexpected AVIF coeff output size: {self.output_elems}")

    def __call__(self, data: bytes) -> torch.Tensor:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        arr = np.empty((56, 56, 56), dtype=np.int16)
        status = self.dll.odango_avif_decode_coeffs_into(
            inbuf,
            len(data),
            arr.ctypes.data_as(C.POINTER(C.c_int16)),
            arr.size,
        )
        if status != 0:
            raise RuntimeError(f"odango_avif_decode_coeffs_into failed: status={status}")
        return torch.from_numpy(arr)


class WebPRGBRawDecoder:
    def __init__(self, lib_path: Path):
        self.dll = C.CDLL(str(lib_path))
        self.dll.WebPGetInfo.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(C.c_int),
            C.POINTER(C.c_int),
        ]
        self.dll.WebPGetInfo.restype = C.c_int
        self.dll.WebPDecodeRGBInto.argtypes = [
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.POINTER(C.c_uint8),
            C.c_size_t,
            C.c_int,
        ]
        self.dll.WebPDecodeRGBInto.restype = C.POINTER(C.c_uint8)

    def __call__(self, data: bytes) -> torch.Tensor:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        width = C.c_int()
        height = C.c_int()
        ok = self.dll.WebPGetInfo(inbuf, len(data), C.byref(width), C.byref(height))
        if ok != 1:
            raise RuntimeError("WebPGetInfo failed")
        if width.value != 224 or height.value != 224:
            raise ValueError(f"expected 224x224 WebP, got {width.value}x{height.value}")
        arr = np.empty((224, 224, 3), dtype=np.uint8)
        out = self.dll.WebPDecodeRGBInto(
            inbuf,
            len(data),
            arr.ctypes.data_as(C.POINTER(C.c_uint8)),
            arr.nbytes,
            width.value * 3,
        )
        if not out:
            raise RuntimeError("WebPDecodeRGBInto failed")
        return torch.from_numpy(arr)


class BytesDecodeDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], decoder_factory: Callable[[], Callable[[bytes], Any]]):
        self.paths = [r["path"] for r in rows]
        self.decoder_factory = decoder_factory
        self.decoder: Callable[[bytes], Any] | None = None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Any:
        if self.decoder is None:
            self.decoder = self.decoder_factory()
        return self.decoder(Path(self.paths[idx]).read_bytes())


def load_rgb_model(ckpt_path: Path | None, num_classes: int, device: torch.device) -> nn.Module:
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if ckpt_path:
        obj = torch.load(ckpt_path, map_location="cpu")
        state = obj.get("model", obj) if isinstance(obj, dict) else obj
        model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def make_loader(ds: Dataset, total_samples: int, args: argparse.Namespace) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=args.batch_size,
        sampler=RepeatWrapSampler(len(ds), total_samples),
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=True,
        persistent_workers=(args.persistent_workers and args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )


def env_info(device: torch.device) -> dict[str, Any]:
    info = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def tensor_bytes_per_img(batch: Any) -> int:
    if isinstance(batch, (list, tuple)):
        return sum(int(t[0].numel() * t.element_size()) for t in batch)
    return int(batch[0].numel() * batch.element_size())


@dataclass
class FairResult:
    run_id: str
    codec: str
    mode: str
    measurement: str
    total_images: int
    elapsed_s: float
    fps: float
    batch_size: int
    num_batches: int
    warmup_batches: int
    num_workers: int
    prefetch_factor: int | None
    pin_memory: bool
    persistent_workers: bool
    cpu_input_bytes_per_img: int | None
    gpu_input_shape: list[int] | None
    params: int
    data_wait_s: float | None
    gpu_input_s: float | None
    forward_s: float | None
    env: dict[str, Any]
    note: str


def make_mode(args: argparse.Namespace, device: torch.device):
    if args.mode == "rgb_avif":
        ds = BytesDecodeDataset(load_manifest(args.manifest, args.limit), lambda: AvifRGBRawDecoder(args.avif_rgb_wrapper))
        model = load_rgb_model(args.rgb_ckpt, args.num_classes, device)
        mean = torch.tensor(args.rgb_mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(args.rgb_std, device=device).view(1, 3, 1, 1)

        def gpu_input(x_cpu):
            x = x_cpu.to(device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            return (x - mean) / std

        return "avif", ds, model, gpu_input

    if args.mode == "compressed_avif":
        ds = BytesDecodeDataset(load_manifest(args.manifest, args.limit), lambda: AvifCoeffRawDecoder(args.avif_coeff_wrapper))
        model = load_avif_model(args.avif_ckpt, device)

        def gpu_input(x_cpu):
            return x_cpu.to(device, non_blocking=True)

        return "avif", ds, model, gpu_input

    if args.mode == "rgb_webp":
        ds = BytesDecodeDataset(load_manifest(args.manifest, args.limit), lambda: WebPRGBRawDecoder(args.webp_lib))
        model = load_rgb_model(args.rgb_ckpt, args.num_classes, device)
        mean = torch.tensor(args.rgb_mean, device=device).view(1, 3, 1, 1)
        std = torch.tensor(args.rgb_std, device=device).view(1, 3, 1, 1)

        def gpu_input(x_cpu):
            x = x_cpu.to(device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            return (x - mean) / std

        return "webp", ds, model, gpu_input

    if args.mode == "compressed_webp":
        ds = BytesDecodeDataset(load_manifest(args.manifest, args.limit), lambda: WebPDCT48FromBytes(args.webp_lib))
        model = load_webp_model(args.webp_ckpt, args.num_classes, device)
        mean48, std48 = load_webp_norm(args.webp_norm_npz, device)

        def gpu_input(x_cpu):
            y, cb, cr = x_cpu
            return webp_batch_to_gpu(y, cb, cr, mean48, std48, device)

        return "webp", ds, model, gpu_input

    raise ValueError(args.mode)


def run_loader_only(loader: DataLoader, device: torch.device) -> None:
    for _ in loader:
        pass
    sync(device)


def run_e2e(loader: DataLoader, model: nn.Module, gpu_input: Callable[[Any], torch.Tensor], device: torch.device) -> None:
    with torch.inference_mode():
        for x_cpu in loader:
            x = gpu_input(x_cpu)
            _ = model(x)
    sync(device)


def run_breakdown(loader: DataLoader, model: nn.Module, gpu_input: Callable[[Any], torch.Tensor], device: torch.device):
    data_wait = 0.0
    gpu_input_s = 0.0
    forward_s = 0.0
    cpu_bytes = None
    gpu_shape = None
    it = iter(loader)
    with torch.inference_mode():
        while True:
            t0 = time.perf_counter()
            try:
                x_cpu = next(it)
            except StopIteration:
                break
            data_wait += time.perf_counter() - t0
            if cpu_bytes is None:
                cpu_bytes = tensor_bytes_per_img(x_cpu)

            sync(device)
            t0 = time.perf_counter()
            x = gpu_input(x_cpu)
            sync(device)
            gpu_input_s += time.perf_counter() - t0
            if gpu_shape is None:
                gpu_shape = list(x.shape)

            t0 = time.perf_counter()
            _ = model(x)
            sync(device)
            forward_s += time.perf_counter() - t0
    return data_wait, gpu_input_s, forward_s, cpu_bytes, gpu_shape


def run_inference_only(
    loader: DataLoader,
    model: nn.Module,
    gpu_input: Callable[[Any], torch.Tensor],
    device: torch.device,
    iters: int,
):
    x_cpu = next(iter(loader))
    cpu_bytes = tensor_bytes_per_img(x_cpu)
    x = gpu_input(x_cpu)
    sync(device)
    with torch.inference_mode():
        for _ in range(5):
            _ = model(x)
    sync(device)
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iters):
            _ = model(x)
    sync(device)
    elapsed = time.perf_counter() - t0
    return elapsed, cpu_bytes, list(x.shape)


def run_once(args: argparse.Namespace) -> FairResult:
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for fair pipeline benchmark")
    codec, ds, model, gpu_input = make_mode(args, device)
    timed_samples = args.batch_size * args.num_batches
    warmup_samples = args.batch_size * args.warmup_batches
    params = count_params(model)

    if args.measurement == "inference_only":
        loader = make_loader(ds, args.batch_size, args)
        elapsed, cpu_bytes, gpu_shape = run_inference_only(loader, model, gpu_input, device, args.inference_iters)
        total_images = args.batch_size * args.inference_iters
        return FairResult(
            run_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
            codec=codec,
            mode=args.mode,
            measurement=args.measurement,
            total_images=total_images,
            elapsed_s=elapsed,
            fps=total_images / elapsed,
            batch_size=args.batch_size,
            num_batches=args.num_batches,
            warmup_batches=args.warmup_batches,
            num_workers=args.num_workers,
            prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
            pin_memory=args.pin_memory,
            persistent_workers=args.persistent_workers,
            cpu_input_bytes_per_img=cpu_bytes,
            gpu_input_shape=gpu_shape,
            params=params,
            data_wait_s=None,
            gpu_input_s=None,
            forward_s=elapsed,
            env=env_info(device),
            note="Model forward only on one prebuilt GPU input batch; decode/preprocess and H2D are excluded.",
        )

    warmup_loader = make_loader(ds, warmup_samples, args)
    if args.measurement == "preprocess_only":
        run_loader_only(warmup_loader, device)
    else:
        run_e2e(warmup_loader, model, gpu_input, device)

    timed_loader = make_loader(ds, timed_samples, args)
    cpu_bytes = None
    gpu_shape = None
    data_wait = gpu_input_s = forward_s = None

    sync(device)
    t0 = time.perf_counter()
    if args.measurement == "preprocess_only":
        run_loader_only(timed_loader, device)
    elif args.measurement == "e2e_overlap":
        run_e2e(timed_loader, model, gpu_input, device)
    elif args.measurement == "overlap_breakdown":
        data_wait, gpu_input_s, forward_s, cpu_bytes, gpu_shape = run_breakdown(timed_loader, model, gpu_input, device)
    else:
        raise ValueError(args.measurement)
    sync(device)
    elapsed = time.perf_counter() - t0

    if cpu_bytes is None:
        sample_loader = make_loader(ds, args.batch_size, args)
        x_cpu = next(iter(sample_loader))
        cpu_bytes = tensor_bytes_per_img(x_cpu)
        if args.measurement == "e2e_overlap":
            x = gpu_input(x_cpu)
            sync(device)
            gpu_shape = list(x.shape)

    return FairResult(
        run_id=datetime.now().strftime("%Y%m%d_%H%M%S"),
        codec=codec,
        mode=args.mode,
        measurement=args.measurement,
        total_images=timed_samples,
        elapsed_s=elapsed,
        fps=timed_samples / elapsed,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        warmup_batches=args.warmup_batches,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        cpu_input_bytes_per_img=cpu_bytes,
        gpu_input_shape=gpu_shape,
        params=params,
        data_wait_s=data_wait,
        gpu_input_s=gpu_input_s,
        forward_s=forward_s,
        env=env_info(device),
        note=(
            "Fair pipeline: RGB CPU path outputs uint8 HWC only; RGB float/normalize/NCHW conversion is on GPU. "
            "Compressed CPU path outputs int16 coefficients; GPU input assembly is done on GPU."
        ),
    )


def write_result(result: FairResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"fair_{result.measurement}_{result.mode}_{result.run_id}"
    with base.with_suffix(".json").open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)
    print(f"{result.measurement} {result.mode}: {result.fps:.3f} img/s ({result.elapsed_s:.3f}s)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=["rgb_avif", "compressed_avif", "rgb_webp", "compressed_webp"], required=True)
    parser.add_argument("--measurement", choices=["e2e_overlap", "preprocess_only", "inference_only", "overlap_breakdown"], required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-batches", type=int, default=40)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--inference-iters", type=int, default=300)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=1)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--persistent-workers", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--rgb-ckpt", type=Path)
    parser.add_argument("--avif-ckpt", type=Path)
    parser.add_argument("--webp-ckpt", type=Path)
    parser.add_argument("--avif-rgb-wrapper", type=Path)
    parser.add_argument("--avif-coeff-wrapper", type=Path)
    parser.add_argument("--webp-lib", type=Path)
    parser.add_argument("--webp-norm-npz", type=Path)
    parser.add_argument("--rgb-mean", type=float, nargs=3, default=(0.485, 0.456, 0.406))
    parser.add_argument("--rgb-std", type=float, nargs=3, default=(0.229, 0.224, 0.225))
    args = parser.parse_args()

    result = run_once(args)
    write_result(result, args.out_dir)


if __name__ == "__main__":
    main()
