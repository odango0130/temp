#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any


def load_rows(result_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(result_dir.glob("fair_*.json")):
        with path.open(encoding="utf-8") as f:
            obj = json.load(f)
        rows.append(obj | {"source": str(path)})
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["codec"], row["mode"], row["measurement"])].append(row)

    out: list[dict[str, Any]] = []
    for (codec, mode, measurement), items in sorted(groups.items()):
        fps = [float(x["fps"]) for x in items]
        elapsed = [float(x["elapsed_s"]) for x in items]
        first = items[0]
        total_images = int(first["total_images"])
        data_wait = [x.get("data_wait_s") for x in items if x.get("data_wait_s") is not None]
        gpu_input = [x.get("gpu_input_s") for x in items if x.get("gpu_input_s") is not None]
        forward = [x.get("forward_s") for x in items if x.get("forward_s") is not None]
        out.append(
            {
                "codec": codec,
                "mode": mode,
                "measurement": measurement,
                "runs": len(items),
                "total_images_per_run": total_images,
                "fps_mean": mean(fps),
                "fps_std": stdev(fps) if len(fps) > 1 else 0.0,
                "elapsed_s_mean": mean(elapsed),
                "batch_size": first["batch_size"],
                "num_batches": first["num_batches"],
                "num_workers": first["num_workers"],
                "prefetch_factor": first["prefetch_factor"],
                "cpu_input_bytes_per_img": first.get("cpu_input_bytes_per_img"),
                "gpu_input_shape": first.get("gpu_input_shape"),
                "params": first.get("params"),
                "data_wait_s_mean": mean(data_wait) if data_wait else "",
                "gpu_input_s_mean": mean(gpu_input) if gpu_input else "",
                "forward_s_mean": mean(forward) if forward else "",
                "source_count": len(items),
            }
        )
    return out


def add_speedups(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_key = {(r["codec"], r["mode"], r["measurement"]): r for r in summary}
    pairs = {
        "avif": ("rgb_avif", "compressed_avif"),
        "webp": ("rgb_webp", "compressed_webp"),
    }
    for row in summary:
        rgb_mode, comp_mode = pairs[row["codec"]]
        if row["mode"] == comp_mode:
            rgb = by_key.get((row["codec"], rgb_mode, row["measurement"]))
            if rgb:
                row["speedup_vs_rgb"] = float(row["fps_mean"]) / float(rgb["fps_mean"])
            else:
                row["speedup_vs_rgb"] = ""
        else:
            row["speedup_vs_rgb"] = ""
    return summary


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "codec",
        "mode",
        "measurement",
        "runs",
        "total_images_per_run",
        "fps_mean",
        "fps_std",
        "speedup_vs_rgb",
        "elapsed_s_mean",
        "batch_size",
        "num_batches",
        "num_workers",
        "prefetch_factor",
        "cpu_input_bytes_per_img",
        "gpu_input_shape",
        "params",
        "data_wait_s_mean",
        "gpu_input_s_mean",
        "forward_s_mean",
        "source_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Fair Pipeline Summary",
        "",
        "RGB CPU path outputs uint8 HWC only. RGB float conversion, normalization, and NCHW conversion are done on GPU. Compressed CPU path outputs int16 coefficients only; GPU input assembly is done on GPU.",
        "",
        "| codec | mode | measurement | FPS mean | FPS std | speedup vs RGB | CPU input bytes/img | params |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        speedup = r.get("speedup_vs_rgb")
        speedup_s = f"{speedup:.3f}" if isinstance(speedup, float) else ""
        lines.append(
            f"| {r['codec']} | {r['mode']} | {r['measurement']} | "
            f"{float(r['fps_mean']):.3f} | {float(r['fps_std']):.3f} | {speedup_s} | "
            f"{r.get('cpu_input_bytes_per_img', '')} | {r.get('params', '')} |"
        )
    lines.extend(
        [
            "",
            "## Overlap Breakdown Rows",
            "",
            "`overlap_breakdown` uses synchronization around GPU input assembly and forward to expose diagnostic timing. It is not the primary end-to-end throughput claim.",
            "",
            "| codec | mode | data wait s | gpu input s | forward s | elapsed s |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        if r["measurement"] != "overlap_breakdown":
            continue
        lines.append(
            f"| {r['codec']} | {r['mode']} | {r.get('data_wait_s_mean', '')} | "
            f"{r.get('gpu_input_s_mean', '')} | {r.get('forward_s_mean', '')} | {float(r['elapsed_s_mean']):.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--out-prefix", required=True, type=Path)
    args = parser.parse_args()

    rows = add_speedups(summarize(load_rows(args.result_dir)))
    write_csv(rows, args.out_prefix.with_suffix(".csv"))
    write_md(rows, args.out_prefix.with_suffix(".md"))
    print(f"wrote {args.out_prefix.with_suffix('.csv')} and {args.out_prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
