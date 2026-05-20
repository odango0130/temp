#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


FIELDS = [
    "read_ms_per_img",
    "decode_or_extract_ms_per_img",
    "layout_or_wrap_ms_per_img",
    "stack_ms_per_img",
    "total_cpu_ms_per_img",
    "fps_total_cpu",
]


def load_rows(result_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for p in sorted(result_dir.glob("preprocess_breakdown_*.json")):
        with p.open(encoding="utf-8") as f:
            rows.append(json.load(f) | {"source": str(p)})
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["codec"], row["mode"])].append(row)

    out = []
    for (codec, mode), items in sorted(groups.items()):
        first = items[0]
        row = {
            "codec": codec,
            "mode": mode,
            "runs": len(items),
            "batch_size": first["batch_size"],
            "total_images_per_run": first["total_images"],
            "output_bytes_per_img": first["output_bytes_per_img"],
            "output_shape": first["output_shape"],
            "output_dtype": first["output_dtype"],
            "note": first["note"],
        }
        for field in FIELDS:
            vals = [float(x[field]) for x in items]
            row[field + "_mean"] = statistics.mean(vals)
            row[field + "_std"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        out.append(row)
    return out


def add_ratios(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_mode = {r["mode"]: r for r in rows}
    pairs = [
        ("compressed_avif", "rgb_avif"),
        ("compressed_webp_extract_only", "rgb_webp"),
        ("compressed_webp_layout", "rgb_webp"),
    ]
    for comp, rgb in pairs:
        if comp not in by_mode or rgb not in by_mode:
            continue
        c = by_mode[comp]
        r = by_mode[rgb]
        for field in ["decode_or_extract_ms_per_img", "total_cpu_ms_per_img"]:
            c[field + "_ratio_vs_rgb"] = c[field + "_mean"] / r[field + "_mean"]
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = [
        "codec",
        "mode",
        "runs",
        "batch_size",
        "total_images_per_run",
        "read_ms_per_img_mean",
        "decode_or_extract_ms_per_img_mean",
        "decode_or_extract_ms_per_img_ratio_vs_rgb",
        "layout_or_wrap_ms_per_img_mean",
        "stack_ms_per_img_mean",
        "total_cpu_ms_per_img_mean",
        "total_cpu_ms_per_img_ratio_vs_rgb",
        "fps_total_cpu_mean",
        "output_bytes_per_img",
        "output_shape",
        "output_dtype",
        "note",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def write_md(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Preprocess Breakdown Summary",
        "",
        "Single-process diagnostic timing. This separates file read, codec decode/extract, CPU layout/wrap, and batch stack. It is intended to explain why DataLoader `preprocess_only` can be close to 1x.",
        "",
        "| codec | mode | read ms/img | decode/extract ms/img | decode ratio vs RGB | layout ms/img | stack ms/img | total ms/img | total ratio vs RGB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        dr = row.get("decode_or_extract_ms_per_img_ratio_vs_rgb")
        tr = row.get("total_cpu_ms_per_img_ratio_vs_rgb")
        dr_s = f"{dr:.3f}" if isinstance(dr, float) else ""
        tr_s = f"{tr:.3f}" if isinstance(tr, float) else ""
        lines.append(
            f"| {row['codec']} | {row['mode']} | "
            f"{row['read_ms_per_img_mean']:.4f} | "
            f"{row['decode_or_extract_ms_per_img_mean']:.4f} | "
            f"{dr_s} | "
            f"{row['layout_or_wrap_ms_per_img_mean']:.4f} | "
            f"{row['stack_ms_per_img_mean']:.4f} | "
            f"{row['total_cpu_ms_per_img_mean']:.4f} | "
            f"{tr_s} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--out-prefix", required=True, type=Path)
    args = parser.parse_args()
    rows = add_ratios(summarize(load_rows(args.result_dir)))
    write_csv(rows, args.out_prefix.with_suffix(".csv"))
    write_md(rows, args.out_prefix.with_suffix(".md"))
    print(f"wrote {args.out_prefix.with_suffix('.csv')} and {args.out_prefix.with_suffix('.md')}")


if __name__ == "__main__":
    main()
