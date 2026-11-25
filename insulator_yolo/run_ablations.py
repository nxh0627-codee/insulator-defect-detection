# -*- coding: utf-8 -*-
"""消融实验调度：顺序跑 A / B / D / C 四组，自动汇总成对比表。

为什么要单独一个脚本：
- 训练产物路径、数据集版本、随机种子必须完全一致，手工敲命令容易漏参数；
- CPU 上训练要几小时，中途崩了不能四组重来——每组跑完立刻落盘一行结果；
- 每组训练完顺手跑一次评估，拿到**逐类** AP（整体 mAP 会掩盖缺陷类的差异）。

用法：
    python run_ablations.py --dry-run          # 只打印将要执行的命令
    python run_ablations.py --groups A         # 只跑 A 组
    python run_ablations.py                    # 跑全部（已完成的自动跳过）
    python run_ablations.py --force --groups B # 强制重跑 B 组

产物：
    runs/ablation/<组名>/            训练产物（weights、results.csv…）
    runs/ablation/eval/<组名>/       评估产物（metrics.json）
    runs/ablation/summary.csv        四组对比表
    runs/ablation/summary.md         对比表（markdown，可直接贴进报告）
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from common import HERE, init_env

init_env()

DATA_ROOT = HERE / "datasets"
BASE_DATA = DATA_ROOT / "cplid"
OS2_DATA = DATA_ROOT / "cplid_os2"        # 缺陷过采样 ×2 版本
ABLATION_ROOT = HERE / "runs" / "ablation"
EVAL_ROOT = ABLATION_ROOT / "eval"

# 四组实验定义：只改一个变量，其余完全一致
GROUPS = [
    dict(id="A", name="A_baseline_320", data=BASE_DATA, imgsz=320, batch=16,
         extra=[], desc="基线：320 / 无过采样 / 原 BCE 损失"),
    dict(id="B", name="B_oversample_320", data=OS2_DATA, imgsz=320, batch=16,
         extra=[], desc="320 + 缺陷过采样 ×2"),
    dict(id="D", name="D_focal_os_320", data=OS2_DATA, imgsz=320, batch=16,
         extra=["--focal-gamma", "1.5", "--focal-alpha", "0.25", "--defect-weight", "2.0"],
         desc="320 + 过采样 + Focal(1.5, 0.25) + 缺陷类权重 2.0"),
    dict(id="C", name="C_640_oversample", data=OS2_DATA, imgsz=640, batch=16,
         extra=[], desc="640 + 过采样（batch 与 A/B/D 一致，只改分辨率）"),
]

SUMMARY_FIELDS = [
    "group", "desc", "imgsz", "batch", "epochs", "status",
    "mAP50", "mAP50_95", "precision", "recall",
    "insulator_AP50", "defect_AP50", "defect_AP50_95", "minutes",
]

# 只从评估结果里取指标字段，避免把 group/desc/status 等覆盖成 None
METRIC_FIELDS = ["mAP50", "mAP50_95", "precision", "recall",
                 "insulator_AP50", "defect_AP50", "defect_AP50_95"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- 防休眠
def keep_awake(enable: bool = True) -> bool:
    """训练期间阻止系统进入睡眠，避免长任务被中断（仅 Windows 生效）。

    之前 C 组跑到第 2 轮时机器休眠，后台训练被直接杀掉。
    ES_CONTINUOUS | ES_SYSTEM_REQUIRED 只影响"系统空闲睡眠"，不改变电源计划设置，
    进程退出后自动失效。
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        flags = ES_CONTINUOUS | ES_SYSTEM_REQUIRED if enable else ES_CONTINUOUS
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- 数据集
def ensure_oversampled_dataset():
    """生成缺陷过采样 ×2 的数据集版本（只做一次，已有则跳过）。"""
    if (OS2_DATA / "data.yaml").exists():
        log(f"[数据] 过采样数据集已存在：{OS2_DATA}")
        return
    log("[数据] 生成缺陷过采样 ×2 数据集（硬链接，不额外占空间）…")
    cmd = [sys.executable, "-u", "prepare_dataset.py",
           "--out", str(OS2_DATA), "--defect-repeat", "2", "--mode", "hardlink"]
    subprocess.run(cmd, cwd=str(HERE), check=True)
    log("[数据] 完成")


# ---------------------------------------------------------------- 训练
def train_cmd(group, epochs: int, seed: int) -> list[str]:
    cmd = [
        sys.executable, "-u", "train.py",
        "--data", str(group["data"] / "data.yaml"),
        "--epochs", str(epochs),
        "--imgsz", str(group["imgsz"]),
        "--batch", str(group["batch"]),
        "--workers", "0",
        "--seed", str(seed),
        "--name", group["name"],
        "--project", str(ABLATION_ROOT),
    ]
    return cmd + group["extra"]


def read_results_csv(run_dir: Path) -> dict:
    """取 results.csv 的最后一行，返回常用指标。"""
    path = run_dir / "results.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    last = {k.strip(): v for k, v in rows[-1].items()}

    def pick(*names):
        for n in names:
            if n in last and last[n] not in ("", None):
                return float(last[n])
        return None

    return {
        "mAP50": pick("metrics/mAP50(B)", "metrics/mAP_0.5"),
        "mAP50_95": pick("metrics/mAP50-95(B)", "metrics/mAP_0.5:0.95"),
        "precision": pick("metrics/precision(B)", "metrics/precision"),
        "recall": pick("metrics/recall(B)", "metrics/recall"),
        "epochs_done": int(float(last.get("epoch", 0) or 0)),
        "total_minutes": round(float(last.get("time", 0) or 0) / 60, 1),
    }


def evaluate_group(group, run_dir: Path) -> dict:
    """跑一次评估，拿逐类 AP（缺陷类是重点）。"""
    weights = run_dir / "weights" / "best.pt"
    if not weights.exists():
        return {}
    cmd = [
        sys.executable, "-u", "evaluate.py",
        "--weights", str(weights),
        "--data", str(group["data"] / "data.yaml"),
        "--imgsz", str(group["imgsz"]),
        "--project", str(EVAL_ROOT),
        "--name", group["name"],
    ]
    subprocess.run(cmd, cwd=str(HERE), check=True)
    metrics = EVAL_ROOT / group["name"] / "metrics.json"
    if not metrics.exists():
        return {}
    data = json.loads(metrics.read_text(encoding="utf-8"))
    out = {"mAP50": data.get("mAP50"), "mAP50_95": data.get("mAP50-95"),
           "precision": data.get("precision"), "recall": data.get("recall")}
    for row in data.get("per_class", []):
        name = row.get("class_name")
        if name == "insulator":
            out["insulator_AP50"] = row.get("AP50")
        elif name == "defect":
            out["defect_AP50"] = row.get("AP50")
            out["defect_AP50_95"] = row.get("AP50-95")
    return out


# ---------------------------------------------------------------- 汇总
def load_summary() -> dict:
    path = ABLATION_ROOT / "summary.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["group"]: row for row in csv.DictReader(f)}


def save_summary(rows: dict) -> None:
    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)
    ordered = [rows[g["id"]] for g in GROUPS if g["id"] in rows]
    with open(ABLATION_ROOT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(ordered)

    lines = ["| 组 | 配置 | mAP50 | mAP50-95 | 缺陷 AP50 | 缺陷 AP50-95 | 耗时 |",
             "|---|---|---|---|---|---|---|"]
    for r in ordered:
        lines.append(
            f"| {r['group']} | {r['desc']} | {r['mAP50']} | {r['mAP50_95']} | "
            f"{r['defect_AP50']} | {r['defect_AP50_95']} | {r['minutes']} min |"
        )
    (ABLATION_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="CPLID 消融实验调度")
    ap.add_argument("--groups", default="A,B,D,C", help="要跑的组，逗号分隔")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="已完成的组也重跑")
    ap.add_argument("--skip-eval", action="store_true", help="只训练不评估")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令")
    args = ap.parse_args(argv)

    wanted = [w.strip().upper() for w in args.groups.split(",") if w.strip()]
    selected = [g for g in GROUPS if g["id"] in wanted]
    if not selected:
        sys.exit(f"未匹配到实验组：{args.groups}（可选 A,B,C,D）")

    if args.dry_run:
        for g in selected:
            print(" ".join(train_cmd(g, args.epochs, args.seed)))
        return

    needs_os2 = any(g["data"] == OS2_DATA for g in selected)
    if needs_os2:
        ensure_oversampled_dataset()

    summary = load_summary()
    total_t0 = time.time()
    if keep_awake(True):
        log("[系统] 已阻止空闲休眠，训练结束后自动恢复")

    for g in selected:
        run_dir = ABLATION_ROOT / g["name"]
        finished = (run_dir / "results.csv").exists() and not args.force
        if finished:
            log(f"[跳过训练] {g['id']} 组已完成：{run_dir}")
            metrics = read_results_csv(run_dir)
            if not args.skip_eval:
                try:
                    metrics.update(evaluate_group(g, run_dir))
                except subprocess.CalledProcessError as exc:
                    log(f"[警告] {g['id']} 组评估失败：{exc}")
            row = {"group": g["id"], "desc": g["desc"], "imgsz": g["imgsz"],
                   "batch": g["batch"], "epochs": args.epochs, "status": "done",
                   "minutes": metrics.get("total_minutes") or ""}
            row.update({k: metrics.get(k) for k in METRIC_FIELDS})
            summary[g["id"]] = row
            save_summary(summary)
            continue

        log("=" * 66)
        log(f"[开始] {g['id']} 组：{g['desc']}")
        cmd = train_cmd(g, args.epochs, args.seed)
        log("命令：" + " ".join(cmd))
        t0 = time.time()
        result = subprocess.run(cmd, cwd=str(HERE))
        minutes = round((time.time() - t0) / 60, 1)

        status = "done" if result.returncode == 0 else f"failed({result.returncode})"
        metrics = read_results_csv(run_dir)
        if status == "done" and not args.skip_eval:
            try:
                metrics.update(evaluate_group(g, run_dir))
            except subprocess.CalledProcessError as exc:
                log(f"[警告] {g['id']} 组评估失败：{exc}（训练结果不受影响）")

        row = {"group": g["id"], "desc": g["desc"], "imgsz": g["imgsz"],
               "batch": g["batch"], "epochs": args.epochs, "status": status,
               "minutes": minutes}
        row.update({k: metrics.get(k) for k in METRIC_FIELDS})
        summary[g["id"]] = row
        save_summary(summary)
        log(f"[完成] {g['id']} 组，用时 {minutes} 分钟，状态 {status}")

    log("=" * 66)
    log(f"全部结束，总用时 {round((time.time() - total_t0) / 60, 1)} 分钟")
    log(f"对比表：{ABLATION_ROOT / 'summary.csv'}")
    print()
    print((ABLATION_ROOT / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()