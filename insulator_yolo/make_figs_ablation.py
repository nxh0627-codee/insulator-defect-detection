# -*- coding: utf-8 -*-
"""生成消融实验章节要用的三张图（fig09 / fig10 / fig11）。

与 make_figs.py 的分工：那个脚本整理"基线"产物，这个脚本只画消融（A/C 对比）相关的图。
图内标注一律用英文，避免无中文字体时出现方框；图题写在报告正文的图注里。

用法：
    python make_figs_ablation.py
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import HERE, imwrite_u

RUNS = HERE / "runs" / "ablation"
DATASET = HERE / "datasets" / "cplid"
FIGS = HERE.parent / "figs"
WEIGHTS_C = RUNS / "C_640_oversample" / "weights" / "best.pt"

GROUPS = {
    "A": ("A_baseline_320", "A (320, baseline)"),
    "C": ("C_640_oversample", "C (640, oversample)"),
}
COLORS = {"A": "#4472c4", "C": "#c0504d"}


def read_results(group: str) -> dict:
    run_dir = RUNS / GROUPS[group][0]
    path = run_dir / "results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    def col(name):
        return [float(r[name]) for r in rows]
    return {
        "epoch": [int(float(r["epoch"])) + 1 for r in rows],
        "map5095": col("metrics/mAP50-95(B)"),
        "map50": col("metrics/mAP50(B)"),
        "box": col("val/box_loss"),
    }


def fig_curves(out: Path) -> Path:
    """fig09：A 与 C 的验证曲线对比（左 mAP@0.5:0.95，右 box loss）。"""
    data = {g: read_results(g) for g in GROUPS}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=170)
    for g, d in data.items():
        axes[0].plot(d["epoch"], d["map5095"], lw=1.8, color=COLORS[g], label=GROUPS[g][1])
        axes[1].plot(d["epoch"], d["box"], lw=1.8, color=COLORS[g], label=GROUPS[g][1])

    ax = axes[0]
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mAP@0.5:0.95")
    ax.set_title("Validation mAP@0.5:0.95", fontsize=11)
    for g, d in data.items():
        ax.annotate(f"{d['map5095'][-1]:.3f}", xy=(d["epoch"][-1], d["map5095"][-1]),
                    xytext=(-4, 6), textcoords="offset points", fontsize=9,
                    color=COLORS[g], ha="right")

    ax = axes[1]
    ax.set_xlabel("epoch")
    ax.set_ylabel("val box loss")
    ax.set_title("Validation box regression loss", fontsize=11)

    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=9, loc="best")
        ax.set_xlim(left=1)

    fig.tight_layout()
    p = out / "fig09_ablation_curves.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_sweep(out: Path) -> Path:
    """fig11：C 组权重的阈值扫描（图级检出率 / 误报率 / 缺陷 F1）。"""
    src = HERE / "runs" / "eval" / "conf_sweep_C" / "sweep.csv"
    rows = list(csv.DictReader(src.open(encoding="utf-8-sig")))
    conf = [float(r["conf"]) for r in rows]
    rec = [float(r["img_recall_any"]) * 100 for r in rows]
    fpr = [float(r["img_fpr"]) * 100 for r in rows]
    f1 = [float(r["defect_F1"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.4, 4.2), dpi=170)
    ax.plot(conf, rec, "-o", ms=4, lw=1.8, color="#4472c4", label="image-level recall (%)")
    ax.plot(conf, fpr, "-s", ms=4, lw=1.6, color="#c0504d", label="false alarm rate (%)")
    ax.plot(conf, [f * 100 for f in f1], "--", lw=1.4, color="#4c9f70", label="defect F1 (x100)")
    ax.axvspan(0.20, 0.50, color="#4472c4", alpha=0.10)
    ax.annotate("deployment window 0.20-0.50\nrecall 100%, false alarm 0%",
                xy=(0.35, 55), fontsize=8.5, ha="center", color="#2f5496")
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("%  /  F1 x 100")
    ax.set_title("Threshold sweep on model C (170 val images)", fontsize=11)
    ax.set_ylim(-3, 105)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")

    fig.tight_layout()
    p = out / "fig11_C_conf_sweep.png"
    fig.savefig(p)
    plt.close(fig)
    return p


def fig_detect_sample(out: Path) -> tuple[Path, str, float]:
    """fig10：用 C 组权重在验证集缺陷图上推理，挑一张检出置信度高的。"""
    from ultralytics import YOLO

    val_labels = DATASET / "labels" / "val"
    candidates = []
    for lab in sorted(val_labels.glob("d_*.txt")):
        classes = {line.split()[0] for line in lab.read_text(encoding="utf-8").splitlines() if line.strip()}
        if "1" in classes:
            candidates.append(lab.stem)

    model = YOLO(str(WEIGHTS_C))
    best = None
    for stem in candidates[:8]:
        img = DATASET / "images" / "val" / f"{stem}.jpg"
        if not img.exists():
            continue
        res = model.predict(source=str(img), imgsz=640, conf=0.25, device="cpu", verbose=False)[0]
        confs = [float(b.conf[0]) for b in res.boxes if int(b.cls[0]) == 1]
        if not confs:
            continue
        top = max(confs)
        if best is None or top > best[2]:
            best = (img, res, top)
        if best[2] >= 0.95:
            break

    if best is None:
        raise SystemExit("没有检出缺陷的验证图，无法生成样例")

    img, res, top = best
    plotted = res.plot()
    p = out / "fig10_C_detect_sample.jpg"
    imwrite_u(p, plotted)
    return p, img.name, top


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    p1 = fig_curves(FIGS)
    print("ok", p1.name)
    p2 = fig_sweep(FIGS)
    print("ok", p2.name)
    p3, name, conf = fig_detect_sample(FIGS)
    print("ok", p3.name, "source:", name, "defect conf:", round(conf, 3))


if __name__ == "__main__":
    main()