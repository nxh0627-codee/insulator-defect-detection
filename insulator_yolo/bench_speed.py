# -*- coding: utf-8 -*-
"""推理速度实测：.pt（torch CPU）与 .onnx（onnxruntime CPU）逐图耗时。

报告里"能否离线批量处理"需要一个实测数字，不能拿训练速度换算。

用法
----
    python bench_speed.py                      # 默认测 B(320) 与 C(640)
    python bench_speed.py --runs 30            # 每档多测几张
    python bench_speed.py --onnx ../demo/assets/best.onnx

输出
----
    runs/bench/speed.json   机器可读
    控制台表格               ms/图、FPS
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from common import HERE

DATA = HERE / "datasets" / "cplid"
OUT = HERE / "runs" / "bench"

CASES = [
    ("B_320", HERE / "runs" / "ablation" / "B_oversample_320" / "weights" / "best.pt", 320),
    ("C_640", HERE / "runs" / "ablation" / "C_640_oversample" / "weights" / "best.pt", 640),
]


def val_images(n: int) -> list[str]:
    paths = (DATA / "val.txt").read_text(encoding="utf-8").split()
    return paths[:n]


def bench_pt(label: str, weights: Path, imgsz: int, images: list[str], warmup: int = 3) -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    for p in images[:warmup]:
        model.predict(source=p, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)

    times = []
    for p in images:
        t0 = time.perf_counter()
        model.predict(source=p, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)
        times.append((time.perf_counter() - t0) * 1000)

    med = statistics.median(times)
    return {
        "model": label,
        "backend": "pt (torch cpu)",
        "imgsz": imgsz,
        "images": len(times),
        "ms_median": round(med, 1),
        "ms_mean": round(statistics.mean(times), 1),
        "ms_p90": round(sorted(times)[int(len(times) * 0.9) - 1], 1),
        "fps_median": round(1000 / med, 2),
    }


def bench_onnx(path: Path, imgsz: int, iters: int = 20) -> dict:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    x = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(3):
        sess.run(None, {inp.name: x})

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        times.append((time.perf_counter() - t0) * 1000)

    med = statistics.median(times)
    return {
        "model": path.name,
        "backend": "onnx (onnxruntime cpu, 8 threads)",
        "imgsz": imgsz,
        "images": iters,
        "ms_median": round(med, 1),
        "ms_mean": round(statistics.mean(times), 1),
        "ms_p90": round(sorted(times)[int(iters * 0.9) - 1], 1),
        "fps_median": round(1000 / med, 2),
        "input": str(inp.shape),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="推理速度实测")
    ap.add_argument("--runs", type=int, default=20, help="每档测多少张验证图")
    ap.add_argument("--onnx", type=Path, default=None)
    ap.add_argument("--onnx-imgsz", type=int, default=640)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    images = val_images(max(args.runs, 5))

    rows = []
    for label, weights, imgsz in CASES:
        if not weights.exists():
            print(f"[skip] 找不到权重 {weights}")
            continue
        row = bench_pt(label, weights, imgsz, images)
        rows.append(row)
        print(f"{row['model']:>8}  {row['backend']:<22} {row['imgsz']:>4}  "
              f"{row['ms_median']:>7.1f} ms/图  {row['fps_median']:>6.2f} FPS")

    if args.onnx and args.onnx.exists():
        row = bench_onnx(args.onnx, args.onnx_imgsz)
        rows.append(row)
        print(f"{row['model']:>8}  {row['backend']:<22} {row['imgsz']:>4}  "
              f"{row['ms_median']:>7.1f} ms/图  {row['fps_median']:>6.2f} FPS")

    (OUT / "speed.json").write_text(
        json.dumps({"rows": rows, "when": time.strftime("%Y-%m-%d %H:%M:%S")},
                   ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("saved", OUT / "speed.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())