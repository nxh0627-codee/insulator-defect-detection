# 报告与核查文档索引（reports/）

> 数据与评估方向的文档集合。所有数字都可由脚本复现，命令见各文档末尾。

| 文档 | 对应 WBS | 内容 | 结论 |
|---|---|---|---|
| [数据卡片.md](数据卡片.md) | T1 | 数据来源、规模、划分、框数、目标尺寸 | 848 张，缺陷边长中位 55 px，框级不均衡 5.3:1 |
| [泄漏核查.md](泄漏核查.md) | T2 | pHash 近重复分组 + 像素级复核 | **无跨划分同源泄漏**；训练集内 3 对完全重复 |
| [复现记录.md](复现记录.md) | T10 前置 | 基线 0.871 的复现尝试（batch 8 环境） | 曾实测 0.4445、`defect` 训练集 AP50 0.0037；**已修正为环境差异，见文首注记** |
| [A组复现结论.md](A组复现结论.md) | T10 前置 | 换回 batch 16 复跑 320 / 30 轮 | defect AP@0.5 **0.9791**，推翻"缺陷类学不会" |
| [消融实验结论.md](消融实验结论.md) | 实验 | 四组消融（A/B/D/C）+ 最终选型 + 阈值工作点 | 选 C（640+过采样）：缺陷 AP@0.5 0.9950 / AP@0.5:0.95 0.7608 |
| [误差分析.md](误差分析.md) | T10 | 漏检/误检清单与归因（batch 8 权重） | 结论仅对该权重成立，**需用 C 组权重重跑** |
| [报告-第2章-数据.md](报告-第2章-数据.md) | T15 | 报告"数据集与预处理"整章初稿 | — |

配套代码与产物：

| 文件/目录 | 说明 |
|---|---|
| `insulator_yolo/pHash_split.py` | pHash 分组与泄漏统计 |
| `insulator_yolo/error_analysis.py` | 验证集误差分析（漏检/误检/定位偏差） |
| `insulator_yolo/run_ablations.py` | 四组消融一键跑（过采样数据集、评估、汇总、防休眠） |
| `insulator_yolo/conf_sweep.py` | 置信度阈值扫描（图级检出率 / 误报率） |
| `insulator_yolo/make_figs.py` | 图表包生成（基线产物，输出到 `figs/`） |
| `insulator_yolo/make_figs_ablation.py` | 消融三张图（曲线对比 / 检测样例 / 阈值扫描） |
| `insulator_yolo/runs/leakage/` | pHash 原始产物（hashes / pairs / summary） |
| `insulator_yolo/runs/ablation/summary.csv` | 四组消融的汇总指标（唯一权威数字来源） |
| `figs/INDEX.md` | 11 张图的编号、来源、建议用途 |