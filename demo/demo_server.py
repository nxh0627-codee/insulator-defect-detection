# -*- coding: utf-8 -*-
"""演示系统本地服务器：纯离线，仅本机 127.0.0.1，自动打开浏览器。

为什么要它：report.html 直接双击（file://）打开时，浏览器会按 CORS 规则
拒绝 fetch 本地 .onnx / .wasm 文件，模型加载不出来。用本机 http 服务即可，
全程不联网、不依赖任何第三方服务。
"""
import http.server
import mimetypes
import os
import socket
import socketserver
import sys
import threading
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
NEED = ["ort.min.js", "ort-wasm-simd-threaded.wasm", "best.onnx"]

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("model/onnx", ".onnx")


def ensure_assets():
    missing = [n for n in NEED if not (ASSETS / n).exists()]
    if not missing:
        return True
    print("[!] assets 缺少：", ", ".join(missing))
    src = Path(r"D:\work\weights_backup\baseline-yolov8s\best.onnx")
    if "best.onnx" in missing and src.exists():
        print(f"[*] 自动从 {src} 复制模型…")
        ASSETS.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(src, ASSETS / "best.onnx")
        missing = [n for n in NEED if not (ASSETS / n).exists()]
    if missing:
        print("[×] 仍缺少：", ", ".join(missing))
        print("    请把 onnxruntime-web 的 dist/ort.min.js 与 dist/ort-wasm-simd-threaded.wasm 放进 assets/")
        return False
    return True


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(HERE), **kw)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # 静默，避免刷屏


def free_port(start=8765):
    for p in range(start, start + 50):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    return start


def main():
    if not ensure_assets():
        input("\n按回车退出…")
        return 1
    port = free_port()
    url = f"http://127.0.0.1:{port}/report.html"
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print("=" * 56)
        print("  绝缘子缺陷检测 · 演示系统（离线）")
        print(f"  地址：{url}")
        print("  浏览器没自动弹出的话，手动复制上面地址打开")
        print("  关闭本窗口即停止服务")
        print("=" * 56)
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止")
    return 0


if __name__ == "__main__":
    sys.exit(main())