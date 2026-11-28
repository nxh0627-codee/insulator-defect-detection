# -*- coding: utf-8 -*-
"""校验 ONNX 与 .pt 的预测是否一致（换模型后必跑一次）。

用法
----
    python check_onnx.py --pt ../insulator_yolo/runs/ablation/C_640_oversample/weights/best.pt ^
                         --onnx assets/best.onnx --img assets/sample/1400.jpg --imgsz 640
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description="ONNX / pt 预测一致性检查")
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--img", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    from ultralytics import YOLO

    a = YOLO(str(args.pt)).predict(str(args.img), imgsz=args.imgsz, conf=args.conf,
                                   device="cpu", verbose=False)[0]
    b = YOLO(str(args.onnx)).predict(str(args.img), imgsz=args.imgsz, conf=args.conf,
                                     verbose=False)[0]

    def pack(r):
        if r.boxes is None or not len(r.boxes):
            return np.zeros((0, 6), dtype=np.float32)
        xy = r.boxes.xyxy.cpu().numpy()
        cf = r.boxes.conf.cpu().numpy()[:, None]
        cl = r.boxes.cls.cpu().numpy()[:, None]
        return np.concatenate([xy, cf, cl], axis=1)

    pa, pb = pack(a), pack(b)
    print(f"pt  : {len(pa)} 框  {np.round(pa[:, 4], 3).tolist() if len(pa) else []}")
    print(f"onnx: {len(pb)} 框  {np.round(pb[:, 4], 3).tolist() if len(pb) else []}")
    if len(pa) != len(pb):
        print("!! 框数不一致，需检查 imgsz / opset / 预处理")
        return 1
    if len(pa):
        d = np.abs(pa[:, :4] - pb[:, :4]).max()
        dc = np.abs(pa[:, 4] - pb[:, 4]).max()
        print(f"最大坐标偏差 {d:.1f} px，最大置信度偏差 {dc:.4f}")
        print("结论：" + ("一致（偏差在 letterbox 实现差异范围内）" if d < 8 and dc < 0.05
                        else "偏差偏大，需排查"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())