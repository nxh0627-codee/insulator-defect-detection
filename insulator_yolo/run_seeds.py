# -*- coding: utf-8 -*-
"""补种子实验：B / D 各再跑 2 个种子，回答"两组到底有没有差别"。

背景
----
四组消融是单种子（seed=42）。B 与 D 的差距只有 ±1 个点，落在单次训练波动内，
不足以支撑"Focal 没用"这个结论。补 2 个种子后可以报"均值 ± 标准差"，
把"没有明显差别"从主观判断变成可检验的陈述。

做法
----
复用 run_ablations.py 里的组定义（数据、分辨率、batch、extra 参数完全一致），
只把 --seed 换掉、--name 加后缀，产物落在 runs/ablation/<组>_seed<N>/，
指标汇总到 runs/ablation/seeds.csv（不动 summary.csv，避免污染主表）。

用法
----
    python run_seeds.py                     # 跑 B/D × seed 1,2（已完成的自动跳过）
    python run_seeds.py --groups B --seeds 1
    python run_seeds.py --summary           # 只汇总已有结果
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from common import HERE
from run_ablations import ABLATION_ROOT, EVAL_ROOT, GROUPS, keep_awake, log

FIELDS = ["group", "seed", "run_name", "mAP50", "mAP50_95", "precision", "recall",
          "insulator_AP50", "defect_AP50", "defect_AP50_95", "minutes", "status"]


def by_id(gid: str) -> dict:
    for g in GROUPS:
        if g["id"] == gid:
            return g
    raise KeyError(gid)


def run_name(gid: str, seed: int) -> str:
    return f"{gid}_seed{seed}"


def train(g, name: str, seed: int, epochs: int) -> None:
    cmd = [
        sys.executable, "-u", "train.py",
        "--data", str(g["data"] / "data.yaml"),
        "--epochs", str(epochs),
        "--imgsz", str(g["imgsz"]),
        "--batch", str(g["batch"]),
        "--workers", "0",
        "--seed", str(seed),
        "--name", name,
        "--project", str(ABLATION_ROOT),
    ] + g["extra"]
    log(f"[训练] {name}  seed={seed}")
    subprocess.run(cmd, cwd=str(HERE), check=True)


def evaluate(g, name: str) -> dict:
    weights = ABLATION_ROOT / name / "weights" / "best.pt"
    if not weights.exists():
        return {}
    cmd = [
        sys.executable, "-u", "evaluate.py",
        "--weights", str(weights),
        "--data", str(g["data"] / "data.yaml"),
        "--imgsz", str(g["imgsz"]),
        "--project", str(EVAL_ROOT),
        "--name", name,
    ]
    subprocess.run(cmd, cwd=str(HERE), check=True)
    path = EVAL_ROOT / name / "metrics.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {
        "mAP50": data.get("mAP50"),
        "mAP50_95": data.get("mAP50-95"),
        "precision": data.get("precision"),
        "recall": data.get("recall"),
    }
    for row in data.get("per_class", []):
        if row.get("class_name") == "insulator":
            out["insulator_AP50"] = row.get("AP50")
        elif row.get("class_name") == "defect":
            out["defect_AP50"] = row.get("AP50")
            out["defect_AP50_95"] = row.get("AP50-95")
    return out


def minutes_of(name: str) -> float | None:
    path = ABLATION_ROOT / name / "results.csv"
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return round(float(rows[-1].get("time", 0) or 0) / 60, 1)


def load_rows() -> dict:
    path = ABLATION_ROOT / "seeds.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {(r["group"], r["seed"]): r for r in csv.DictReader(f)}


def save_rows(rows: dict) -> None:
    ordered = sorted(rows.values(), key=lambda r: (r["group"], int(r["seed"])))
    with open(ABLATION_ROOT / "seeds.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ordered)


def report(rows: dict, also_base: bool = True) -> None:
    """按组算均值 ± 标准差；--also-base 时把 seed=42 的原始组算进去。"""
    import statistics

    base = {}
    if also_base:
        path = ABLATION_ROOT / "summary.csv"
        if path.exists():
            with open(path, newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    base[r["group"]] = r

    print("\n组  种子数  mAP50-95              缺陷 AP50              缺陷 AP50-95")
    for gid in ("A", "B", "D", "C"):
        vals = {k: [] for k in ("mAP50_95", "defect_AP50", "defect_AP50_95")}
        n = 0
        for (g, _s), r in rows.items():
            if g != gid or r.get("status") != "done":
                continue
            n += 1
            for k in vals:
                if r.get(k) not in ("", None):
                    vals[k].append(float(r[k]))
        if gid in base:
            n += 1
            for k in vals:
                if base[gid].get(k) not in ("", None):
                    vals[k].append(float(base[gid][k]))
        if not n:
            continue
        cells = []
        for k in vals:
            arr = vals[k]
            if not arr:
                cells.append("—")
            elif len(arr) == 1:
                cells.append(f"{arr[0]:.4f}")
            else:
                cells.append(f"{statistics.mean(arr):.4f} ± {statistics.stdev(arr):.4f}")
        print(f"{gid:<3} {n:>6}  {cells[0]:<21} {cells[1]:<21} {cells[2]}")


def main() -> int:
    ap = argparse.ArgumentParser(description="补种子实验（B/D）")
    ap.add_argument("--groups", default="B,D")
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--only-summary", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    ABLATION_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()

    if not args.only_summary:
        keep_awake(True)
        try:
            for gid in [g.strip() for g in args.groups.split(",") if g.strip()]:
                g = by_id(gid)
                for seed in [int(s) for s in args.seeds.split(",") if s.strip()]:
                    name = run_name(gid, seed)
                    key = (gid, str(seed))
                    done = rows.get(key, {}).get("status") == "done"
                    finished = (ABLATION_ROOT / name / "weights" / "best.pt").exists()
                    if (done and finished) and not args.force:
                        log(f"[跳过] {name} 已完成")
                        continue

                    log(f"==== {name} 开始 ====")
                    train(g, name, seed, args.epochs)
                    metrics = evaluate(g, name)
                    rows[key] = {
                        "group": gid, "seed": str(seed), "run_name": name,
                        "status": "done" if metrics else "trained",
                        "minutes": minutes_of(name),
                        **{k: metrics.get(k) for k in
                           ("mAP50", "mAP50_95", "precision", "recall",
                            "insulator_AP50", "defect_AP50", "defect_AP50_95")},
                    }
                    save_rows(rows)
                    log(f"==== {name} 完成：缺陷 AP50 {rows[key].get('defect_AP50')} ====")
        finally:
            keep_awake(False)

    report(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())