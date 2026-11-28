# 演示系统（T12）· 使用说明

对齐《项目计划书》T12：**单页 HTML 演示系统（离线、无依赖）**，验收标准「拖入图片即出检测框、统计表与结论」。

## 怎么用

1. 双击 **`启动演示.bat`**
2. 浏览器自动打开 `http://127.0.0.1:8765/report.html`（端口被占用会自动换）
3. 把巡检图片拖进虚线框，或点「选择图片」

关闭黑窗口即停止服务。全程不联网。

## 为什么不直接双击 report.html

浏览器对 `file://` 页面有 CORS 限制，`fetch()` 拿不到同目录的 `.onnx` / `.wasm`，模型加载必然失败。这是浏览器安全策略，不是代码问题。用本机 `127.0.0.1` 起一个只读静态服务是唯一稳妥的离线方案——服务只监听本机回环地址，外部访问不到。

**答辩现场**：先双击 `启动演示.bat`，确认页面能出框，再开始讲。若现场机器不对劲，按计划书风险表的处置走「离线 HTML + 录屏备份」。

## 目录内容

```
demo/
├── report.html          # 全部界面与推理逻辑（单文件）
├── demo_server.py       # 本机静态服务器（含 wasm MIME、自动开浏览器）
├── 启动演示.bat          # 双击入口
├── assets/
│   ├── ort.min.js                   # onnxruntime-web 1.19.2
│   ├── ort-wasm-simd-threaded.wasm  # ORT 的 WASM 运行时
│   ├── best.onnx                    # 由 best.pt 导出（640, opset 12, fp32）
│   └── sample/1400.jpg              # 验证集样例，点「载入样例」用
└── README-演示说明.md
```

## 模型是哪来的

```bash
yolo export model=best.pt format=onnx imgsz=640 opset=12 simplify=False dynamic=False
```

导出后已做数值对齐校验：同一张验证集图片，ONNX + 手写前后处理 与 ultralytics 原生 `predict` 的框数一致（5 个），坐标偏差 ≤ 6 px。置信度有 ±0.04 的差异，来源是 letterbox 插值实现不同（PIL 双线性 vs 浏览器 canvas），不影响演示结论。

**当前挂的是最终模型 C 组**（640 + 缺陷过采样，30 轮，seed 42，缺陷 AP@0.5 0.9950 / AP@0.5:0.95 0.7608），
来自 `insulator_yolo/runs/ablation/C_640_oversample/weights/best.pt`。换模型后重新做了对齐校验：

```powershell
python check_onnx.py --pt ..\insulator_yolo\runs\ablation\C_640_oversample\weights\best.pt `
                     --onnx assets\best.onnx --img assets\sample\1400.jpg --imgsz 640
# pt: 3 框 / onnx: 3 框，最大坐标偏差 5.2 px，最大置信度偏差 0.044 → 一致
```

以后换权重（比如再训出更强的模型）只要重导 onnx，再跑一遍 `check_onnx.py` 确认框数一致即可，界面不用改。
注意 `assets/` 不入库，换机器要按最后一节重新导出/复制。

## 已知限制（v0.1）

- 换阈值后需要重新选图，不做结果缓存
- 单线程 WASM（`numThreads=1`），640 输入大约 1–3 秒/张；开多线程需要 COOP/COEP 响应头，留到 v0.2
- 不做「同一根杆塔多图汇总」，那是 T13 的活
- 未做移动端适配

## 重新生成 assets

`assets/` 里的三个大文件（ort.min.js、wasm、best.onnx）**不入库**（见 `.gitignore`）。换机器后这样补：

```bash
# 1) ORT 浏览器运行时
npm pack onnxruntime-web@1.19.2 && tar xzf onnxruntime-web-1.19.2.tgz
copy package\dist\ort.min.js assets\
copy package\dist\ort-wasm-simd-threaded.wasm assets\

# 2) 模型
yolo export model=<你的 best.pt> format=onnx imgsz=640 opset=12 simplify=False
copy best.onnx assets\
```

`demo_server.py` 启动时若发现 `assets/best.onnx` 缺失，会自动尝试从 `D:\work\weights_backup\baseline-yolov8s\best.onnx` 复制一份。