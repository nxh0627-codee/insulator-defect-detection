# 基于深度学习的输电线路绝缘子缺陷检测系统

CPLID 数据集 + YOLOv8 的绝缘子缺陷检测：从数据转换、训练、评估到推理与阈值工作点选择的一条完整链路。

- **任务**：目标检测 —— 先定位绝缘子，再判定有无缺陷（`insulator` / `defect` 两类）
- **模型**：YOLOv8n，COCO 预训练权重迁移学习
- **数据**：CPLID（Chinese Power Line Insulator Dataset），848 张无人机航拍图（正常 600 / 缺陷 248），全部 1152×864
- **指标**：mAP@0.5、mAP@0.5:0.95、**图级检出率 / 误报率**（贴近业务口径）

## 当前结果（最终模型：C 组 / 640×640 / 缺陷过采样 / 30 轮 / CPU）

四组消融使用完全相同的划分（seed 42）、batch 16、30 轮，每组只改一个变量：

| 组 | 唯一变量 | mAP@0.5 | mAP@0.5:0.95 | 缺陷 AP@0.5 | 缺陷 AP@0.5:0.95 | 缺陷召回 |
|---|---|---|---|---|---|---|
| A | 基线 320 | 0.9797 | 0.7156 | 0.9791 | 0.5992 | 0.880 |
| B | A + 缺陷过采样 ×2 | 0.9830 | 0.7469 | 0.9892 | 0.6675 | 0.966 |
| D | B + Focal(γ1.5, α0.25) + 类权重 2.0 | 0.9758 | 0.7509 | 0.9830 | 0.6720 | 0.959 |
| **C** | **B + 640 输入** | **0.9885** | **0.8164** | **0.9950** | **0.7608** | **0.981** |

**最终选 C（640 + 过采样）。** 三项结论：分辨率是最大的单一因素（缺陷 AP@0.5:0.95 +9.3 点）；
过采样有效、收益在定位精度（+6.8 点）；Focal + 类权重在本数据上是负结果（补种子后确认是**轻微有害**，不只是无效）。
逐项归因见 [`reports/消融实验结论.md`](reports/消融实验结论.md)。

B、D 两组各补了 2 个种子（共 3 个），种子均值 ± 标准差：

| 组 | 缺陷 AP@0.5 | 缺陷 AP@0.5:0.95 | 缺陷召回 |
|---|---|---|---|
| B（3 种子） | 0.9910 ± 0.0022 | 0.6720 ± 0.0152 | 0.9665 ± 0.0026 |
| D（3 种子） | 0.9837 ± 0.0010 | 0.6745 ± 0.0074 | 0.9416 ± 0.0164 |

定位精度上两组无差别（差 0.25 点，在波动内）；但 D 的缺陷 AP@0.5 三个种子全部低于 B 的三个种子
（0.9830–0.9849 vs 0.9892–0.9934，区间不重叠），召回从 0.967 掉到 0.942 —— 过采样已把缺陷频次翻倍，
损失层再加权属于重复补偿。

C 组模型在验证集 170 张（缺陷 50 / 正常 120）、319 个标注框上的逐类 AP：

| 类别 | AP@0.5 | AP@0.5:0.95 |
|---|---|---|
| insulator（本体） | 0.9821 | 0.8720 |
| defect（缺陷） | **0.9950** | **0.7608** |
| 全部 | 0.9885 | 0.8164 |

换成业务口径（图级：50 张缺陷图是否至少检出一个缺陷框 / 120 张正常图是否误报）：

| 用途 | conf | 图级检出率 | 误报率 | 每图框数 |
|---|---|---|---|---|
| 宽松筛查 | 0.05 | 100% | 0.8% | 2.38 |
| **默认（推荐）** | **0.25** | **100%** | **0%** | 2.05 |
| 保守 | 0.50 | 100% | 0% | 1.94 |

> conf 在 0.20–0.50 之间时，检出率 100%、误报率 0%、缺陷 F1 = 1.0，模型对阈值不敏感，部署直接用默认 0.25。
> 产物见 [`insulator_yolo/runs/eval/conf_sweep_C/`](insulator_yolo/runs/eval/conf_sweep_C/)（`sweep.csv` / `sweep.png` / `sweep.json`）。

**速度与误差**（2026-11-28 实测，`bench_speed.py` / `error_analysis.py`）：

- 推理：320 输入 40 ms/图（24.9 FPS）、640 输入 85 ms/图（11.7 FPS，torch CPU）；
  640 权重导出 ONNX 后 45 ms/图（22.1 FPS），170 张验证图批量跑完约 8 秒。
- 误差：部署点（conf 0.25 / IoU 0.5）上 50 个缺陷框**全部命中、零漏检、零误报**；
  按 IoU 0.9 严格匹配时 33 个框只到 0.71–0.90（中位 0.863），说明 `AP@0.5` 与 `AP@0.5:0.95` 的差距
  全部来自框的贴合度，而不是漏检/误报。详见 [`reports/误差分析-C组.md`](reports/误差分析-C组.md)。

早期 8 轮基线（mAP@0.5 0.871 / 缺陷 AP@0.5 0.779）已被上面 30 轮四组消融取代，正文一律以 C 组数字为准；
同一份代码换环境复现不出来的问题见 [`reports/A组复现结论.md`](reports/A组复现结论.md) 与 [`reports/复现记录.md`](reports/复现记录.md)。

## 目录结构

```
.
├── insulator_yolo/            # 全部代码与训练产物
│   ├── common.py              # 环境预设 + 中文路径安全的图像读写
│   ├── prepare_dataset.py     # VOC(XML) → YOLO(txt)，分层划分 + 标注自检
│   ├── train.py               # 训练入口（cpu / full 两套预设）
│   ├── improve.py             # Focal Loss / 缺陷类权重的实现与自检
│   ├── run_ablations.py       # 四组消融一键跑（含过采样数据集生成、防休眠）
│   ├── evaluate.py            # 验证集评估，整体 + 逐类指标
│   ├── predict.py             # 推理，输出标注图 + 逐框明细 + 逐图汇总
│   ├── conf_sweep.py          # 置信度阈值扫描（图级检出率 / 误报率 / 工作点）
│   ├── make_figs.py           # 图表包（基线产物，输出到 figs/）
│   ├── make_figs_ablation.py  # 消融章节的三张图（曲线对比 / 检测样例 / 阈值扫描）
│   ├── README.md              # 工程细节、参数说明、常见问题
│   └── runs/                  # 训练与评估产物（权重不入库）
├── reports/                   # 数据卡片、泄漏核查、复现记录、误差分析、消融结论
├── figs/                      # 带编号的图表包（INDEX.md 说明来源）
├── demo/                      # 离线单页演示（浏览器内 ONNX 推理）
├── 开题报告-*.pptx
├── 输电线路绝缘子缺陷检测-项目文档.docx
└── 项目下一步计划.md          # 阶段路线与实验排期
```

## 快速开始

```powershell
cd insulator_yolo
pip install -r requirements.txt

# 1) 数据转换（把 CPLID 解压到 ../InsulatorDataSet-master 后执行）
python prepare_dataset.py --check 8

# 2) 四组消融（已完成的组自动跳过；训练期间自动阻止系统休眠）
python run_ablations.py --groups A,B,D,C --epochs 30

# 3) 评估（以最终模型 C 为例）
python evaluate.py --weights runs/ablation/C_640_oversample/weights/best.pt --imgsz 640

# 4) 推理（默认 0.25 即为推荐工作点）
python predict.py --weights runs/ablation/C_640_oversample/weights/best.pt --imgsz 640 --conf 0.25

# 5) 阈值工作点扫描
python conf_sweep.py --weights runs/ablation/C_640_oversample/weights/best.pt --imgsz 640
```

## 未入库的内容

| 内容 | 原因 | 如何获取 |
|---|---|---|
| `InsulatorDataSet-master/`、`insulator_yolo/datasets/` | 约 400–500 MB 图像 | 下载 CPLID 后用 `prepare_dataset.py` 生成 |
| `insulator_yolo/runs/**/weights/*.pt` | 每个 6 MB | 由 `train.py` / `run_ablations.py` 产生 |
| `insulator_yolo/runs/predict/` | 推理标注图 | 由 `predict.py` 产生 |

评估汇总（`metrics.json`、`results.csv`、混淆矩阵、P-R 曲线、阈值扫描结果）都保留在库里。

## 仓库与网络

当前网络下 `github.com:443` 不可达，仓库改用 **SSH over 443**（`ssh.github.com:443`）推送。
换机器后首次配置（前提：本机 SSH 公钥已添加到 GitHub 账户）：

```powershell
git config core.sshCommand "ssh -p 443 -o StrictHostKeyChecking=accept-new"
git remote set-url origin git@ssh.github.com:jinqu-bot/insulator-defect-detection.git
```

## 说明

- 数据集 CPLID 仅提供“正常 / 缺陷”二级标注，因此本工程按**二分类检测**实现；“破损 / 自爆 / 闪络”的细分类需自有标注数据，列为后续工作。
- 当前机器无 NVIDIA GPU：320 输入约 1.7 分钟/轮（30 轮 52 分钟），640 输入约 24 分钟/轮（30 轮约 12 小时）。`train.py --profile full`（150 轮 / 640）需 GPU 资源。