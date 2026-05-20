#!/usr/bin/env python3
"""Stage-aware inference benchmark for RGB and AVIF coefficient pipelines.

The main measurement includes CPU preprocessing and H2D transfer. The script
also reports stage breakdowns so storage and cloud I/O effects are visible.
"""

from __future__ import annotations

import argparse
import csv
import ctypes as C
import io
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.functional as TF
try:
    import pillow_avif  # Registers AVIF support for PIL.Image.open.
except ModuleNotFoundError:
    pillow_avif = None
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
TRAIN_AVIF_V5 = ROOT / "data" / "train_avif_v5"
if str(TRAIN_AVIF_V5) not in sys.path:
    sys.path.insert(0, str(TRAIN_AVIF_V5))


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


@dataclass
class BenchResult:
    run_id: str
    mode: str
    memory_resident: bool
    batch_size: int
    total_images: int
    repeats: int
    elapsed_s: float
    throughput_img_s: float
    storage_read_s: float
    preprocess_s: float
    h2d_s: float
    model_s: float
    note: str


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_manifest(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows = []
    manifest_dir = path.resolve().parent
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            r["label"] = int(r["label"])
            raw_path = r["path"]
            original = Path(raw_path)
            if not original.exists():
                filename = raw_path.replace("\\", "/").split("/")[-1]
                fallback = manifest_dir / filename
                if fallback.exists():
                    r["path"] = str(fallback)
            rows.append(r)
            if limit and len(rows) >= limit:
                break
    if not rows:
        raise ValueError(f"empty manifest: {path}")
    return rows


def cycle_batches(rows: list[dict[str, Any]], batch_size: int, batches: int) -> Iterable[list[dict[str, Any]]]:
    n = len(rows)
    idx = 0
    for _ in range(batches):
        batch = []
        for _ in range(batch_size):
            batch.append(rows[idx % n])
            idx += 1
        yield batch


def read_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def rgb_from_avif_bytes(data: bytes) -> torch.Tensor:
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB")
        x = TF.to_tensor(img)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


class WebPCoefficientBuffer(C.Structure):
    _fields_ = [
        ("coeffs", C.POINTER(C.c_int16)),
        ("coeffs_count", C.c_size_t),
        ("num_macroblocks", C.c_size_t),
        ("coeffs_per_macroblock", C.c_int),
        ("mb_width", C.c_int),
        ("mb_height", C.c_int),
        ("width", C.c_int),
        ("height", C.c_int),
    ]


class WebPDCT48FromBytes:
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

    def __call__(self, data: bytes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inbuf = (C.c_uint8 * len(data)).from_buffer_copy(data)
        out = WebPCoefficientBuffer()
        C.memset(C.byref(out), 0, C.sizeof(out))
        st = self.dll.WebPDecodeCoefficients(inbuf, len(data), C.byref(out))
        if st != 0:
            raise RuntimeError(f"WebPDecodeCoefficients failed: status={st}")
        try:
            coeffs = np.ctypeslib.as_array(out.coeffs, shape=(out.coeffs_count,))
            coeffs2 = coeffs.reshape((int(out.num_macroblocks), int(out.coeffs_per_macroblock)))
            y, cb, cr = webp_coeffs_to_y_cb_cr(out, coeffs2)
            return torch.from_numpy(y), torch.from_numpy(cb), torch.from_numpy(cr)
        finally:
            self.dll.WebPFreeCoefficientBuffer(C.byref(out))


def webp_coeffs_to_y_cb_cr(
    meta: WebPCoefficientBuffer, coeffs2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    width = int(meta.width)
    height = int(meta.height)
    mb_w = int(meta.mb_width)
    mb_h = int(meta.mb_height)
    if width != 224 or height != 224:
        raise ValueError(f"Expected 224x224 WebP, got {width}x{height}")
    if int(meta.coeffs_per_macroblock) < 384:
        raise ValueError(f"Unexpected coeffs_per_macroblock={meta.coeffs_per_macroblock}")
    mb = coeffs2[:, :384]

    y = mb[:, :256].reshape(mb_h, mb_w, 16, 16)
    y = y.reshape(mb_h, mb_w, 4, 4, 16).transpose(4, 0, 2, 1, 3).reshape(16, mb_h * 4, mb_w * 4)
    cb = mb[:, 256:320].reshape(mb_h, mb_w, 4, 16)
    cb = cb.reshape(mb_h, mb_w, 2, 2, 16).transpose(4, 0, 2, 1, 3).reshape(16, mb_h * 2, mb_w * 2)
    cr = mb[:, 320:384].reshape(mb_h, mb_w, 4, 16)
    cr = cr.reshape(mb_h, mb_w, 2, 2, 16).transpose(4, 0, 2, 1, 3).reshape(16, mb_h * 2, mb_w * 2)
    return y.astype(np.int16, copy=False), cb.astype(np.int16, copy=False), cr.astype(np.int16, copy=False)


def load_rgb_model(ckpt_path: Path | None, num_classes: int, device: torch.device) -> nn.Module:
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    if ckpt_path:
        obj = torch.load(ckpt_path, map_location="cpu")
        state = obj.get("model", obj) if isinstance(obj, dict) else obj
        model.load_state_dict(state, strict=False)
    return model.to(device).eval()


def load_avif_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    from train_avif_v5 import ChanCfg, FlexResNet18

    obj = torch.load(ckpt_path, map_location="cpu")
    chan = obj["chan_cfg"]
    chan_cfg = ChanCfg(
        name=chan["name"],
        float_ch=list(chan["float_ch"]),
        embed_specs=[tuple(x) for x in chan["embed_specs"]],
        note=chan.get("note", ""),
    )
    cfg = obj.get("config", {})
    model = FlexResNet18(chan_cfg, int(cfg.get("num_classes", 100)))
    model.load_state_dict(obj["model"], strict=True)
    return model.to(device).eval()


class StemlessResNet18(nn.Module):
    def __init__(self, num_classes: int = 100, in_ch: int = 48):
        super().__init__()
        base = torchvision.models.resnet18(weights=None)
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4
        self.avgpool = base.avgpool
        self.fc = nn.Linear(512, num_classes)

        block0 = self.layer1[0]
        block0.conv1 = nn.Conv2d(in_ch, 64, kernel_size=3, stride=1, padding=1, bias=False)
        block0.downsample = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        return self.fc(torch.flatten(x, 1))


def load_webp_model(ckpt_path: Path, num_classes: int, device: torch.device) -> nn.Module:
    model = StemlessResNet18(num_classes=num_classes, in_ch=48)
    obj = torch.load(ckpt_path, map_location="cpu")
    state = obj.get("model", obj) if isinstance(obj, dict) else obj
    state = {k: v for k, v in state.items() if k not in {"mean", "std"}}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_webp_norm(npz_path: Path, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    z = np.load(npz_path, allow_pickle=True)
    mean = torch.from_numpy(z["mean"].astype(np.float32)).to(device).view(1, 48, 1, 1)
    std = torch.from_numpy(z["std"].astype(np.float32)).to(device).view(1, 48, 1, 1).clamp_min(1e-6)
    return mean, std


def avif_tensor_from_bytes(pipe: Any, data: bytes) -> torch.Tensor:
    arr = pipe.process(data)
    if arr is None:
        return torch.zeros(56, 56, 56, dtype=torch.int16)
    return torch.from_numpy(arr)


def webp_batch_to_gpu(
    y_cpu: torch.Tensor,
    cb_cpu: torch.Tensor,
    cr_cpu: torch.Tensor,
    mean48: torch.Tensor,
    std48: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    y = y_cpu.to(device, non_blocking=True)
    cb = cb_cpu.to(device, non_blocking=True)
    cr = cr_cpu.to(device, non_blocking=True)
    cb = cb.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    cr = cr.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    x = torch.cat([y, cb, cr], dim=1).float()
    return (x - mean48) / std48


def make_env() -> dict[str, Any]:
    env = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,pci.bus_id", "--format=csv,noheader"], text=True)
        env["nvidia_smi"] = out.strip()
    except Exception:
        env["nvidia_smi"] = ""
    return env


def run_benchmark(args: argparse.Namespace) -> BenchResult:
    rows = load_manifest(args.manifest, args.limit)
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    byte_cache: dict[str, bytes] = {}
    if args.memory_resident:
        for r in rows:
            byte_cache[r["path"]] = read_bytes(r["path"])

    if args.mode.startswith("rgb"):
        model = load_rgb_model(args.rgb_ckpt, args.num_classes, device)
        pipe = None
        webp_norm = None
    elif args.mode.startswith("avif"):
        if not args.avif_ckpt:
            raise ValueError("--avif-ckpt is required for AVIF modes")
        if not args.avif_lib or not args.preprocess_lib:
            raise ValueError("--avif-lib and --preprocess-lib are required for AVIF coefficient modes")
        from train_avif_v5 import FullPipeline

        model = load_avif_model(args.avif_ckpt, device)
        pipe = FullPipeline(str(args.avif_lib), str(args.preprocess_lib))
        webp_norm = None
    elif args.mode.startswith("webp"):
        if not args.webp_ckpt or not args.webp_lib or not args.webp_norm_npz:
            raise ValueError("--webp-ckpt, --webp-lib, and --webp-norm-npz are required for WebP modes")
        model = load_webp_model(args.webp_ckpt, args.num_classes, device)
        pipe = WebPDCT48FromBytes(args.webp_lib)
        webp_norm = load_webp_norm(args.webp_norm_npz, device)
    else:
        raise ValueError(args.mode)

    total_storage = total_pre = total_h2d = total_model = 0.0
    total_images = args.batch_size * args.batches

    # Warmup uses the same path but is not counted.
    for batch in cycle_batches(rows, args.batch_size, args.warmup_batches):
        raw = [byte_cache.get(r["path"]) if args.memory_resident else read_bytes(r["path"]) for r in batch]
        if args.mode.startswith("rgb"):
            x = torch.stack([rgb_from_avif_bytes(data) for data in raw]).to(device, non_blocking=True)
        elif args.mode.startswith("webp"):
            ys, cbs, crs = zip(*(pipe(data) for data in raw))
            assert webp_norm is not None
            x = webp_batch_to_gpu(
                torch.stack(list(ys)),
                torch.stack(list(cbs)),
                torch.stack(list(crs)),
                webp_norm[0],
                webp_norm[1],
                device,
            )
        else:
            x = torch.stack([avif_tensor_from_bytes(pipe, data) for data in raw]).to(device, non_blocking=True)
        sync(device)
        with torch.inference_mode():
            _ = model(x)
        sync(device)

    t_all0 = time.perf_counter()
    for batch in cycle_batches(rows, args.batch_size, args.batches):
        raw = []
        t0 = time.perf_counter()
        for r in batch:
            raw.append(byte_cache.get(r["path"]) if args.memory_resident else read_bytes(r["path"]))
        total_storage += time.perf_counter() - t0

        t0 = time.perf_counter()
        if args.mode.startswith("rgb"):
            tensors = [rgb_from_avif_bytes(b) for b in raw]
            x_cpu = torch.stack(tensors)
        elif args.mode.startswith("webp"):
            tensors = [pipe(b) for b in raw]
            ys, cbs, crs = zip(*tensors)
            x_cpu = (torch.stack(list(ys)), torch.stack(list(cbs)), torch.stack(list(crs)))
        else:
            tensors = [avif_tensor_from_bytes(pipe, b) for b in raw]
            x_cpu = torch.stack(tensors)
        total_pre += time.perf_counter() - t0

        sync(device)
        t0 = time.perf_counter()
        if args.mode.startswith("webp"):
            assert webp_norm is not None
            y_cpu, cb_cpu, cr_cpu = x_cpu
            x_gpu = webp_batch_to_gpu(y_cpu, cb_cpu, cr_cpu, webp_norm[0], webp_norm[1], device)
        else:
            x_gpu = x_cpu.to(device, non_blocking=True)
        sync(device)
        total_h2d += time.perf_counter() - t0

        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model(x_gpu)
        sync(device)
        total_model += time.perf_counter() - t0

    elapsed = time.perf_counter() - t_all0
    return BenchResult(
        run_id=run_id,
        mode=args.mode,
        memory_resident=args.memory_resident,
        batch_size=args.batch_size,
        total_images=total_images,
        repeats=args.batches,
        elapsed_s=elapsed,
        throughput_img_s=total_images / elapsed,
        storage_read_s=total_storage,
        preprocess_s=total_pre,
        h2d_s=total_h2d,
        model_s=total_model,
        note=(
            "Manual non-overlapped stage timing; includes CPU preprocessing, H2D, and model in elapsed time. "
            "For webp_e2e, h2d_s also includes GPU-side chroma upsample, concat, float conversion, and normalization."
        ),
    )


def write_outputs(result: BenchResult, args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = args.out_dir / f"bench_{result.mode}_{result.run_id}"
    payload = {
        "result": asdict(result),
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "env": make_env(),
    }
    (base.with_suffix(".json")).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_path = base.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(result).keys()))
        writer.writeheader()
        writer.writerow(asdict(result))
    print(f"Wrote {base.with_suffix('.json')}")
    print(f"Wrote {csv_path}")
    print(f"{result.mode}: {result.throughput_img_s:.2f} img/s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "letter_work" / "results" / "bench")
    parser.add_argument("--mode", choices=["rgb_e2e", "avif_e2e", "webp_e2e"], required=True)
    parser.add_argument("--memory-resident", action="store_true")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--rgb-ckpt", type=Path)
    parser.add_argument("--avif-ckpt", type=Path)
    parser.add_argument("--avif-lib", type=Path)
    parser.add_argument("--preprocess-lib", type=Path)
    parser.add_argument("--webp-ckpt", type=Path)
    parser.add_argument("--webp-lib", type=Path)
    parser.add_argument("--webp-norm-npz", type=Path)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    result = run_benchmark(args)
    write_outputs(result, args)


if __name__ == "__main__":
    main()
