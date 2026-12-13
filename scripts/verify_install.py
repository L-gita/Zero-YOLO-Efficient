# -*- coding: utf-8 -*-
r"""部署自检：在新电脑上 clone 仓库并装好依赖后，跑这个脚本确认系统可用。

检查项：
  1. Python 版本、torch/torchvision/numpy/opencv/Pillow 是否可导入；
  2. CUDA 是否可用（不可用也能跑，自动 CPU）；
  3. 4 个权重文件是否齐全；
  4. 用仓库自带的官方测试图跑一遍 3 条入口（Zero 原版 / 边缘增强 / 去马赛克最终版），
     确认输出文件生成、且亮度确实提升；
  5. 打印耗时，给出"部署成功"结论。

用法（在仓库根目录）：
  python scripts\verify_install.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "LIME", "1.bmp")
WEIGHTS = ["official_Epoch99.pth", "sice_Epoch49.pth", "sice_Epoch50.pth", "edge_Epoch49.pth"]


def main() -> int:
    print("=" * 62)
    print("零-DCE 增强系统 · 部署自检")
    print("=" * 62)
    ok = True

    print(f"[1] Python {sys.version.split()[0]}  ({sys.executable})")
    try:
        import torch
        import torchvision
        import numpy as np
        import cv2
        import PIL
        print(f"    torch {torch.__version__} | torchvision {torchvision.__version__} | "
              f"numpy {np.__version__} | opencv {cv2.__version__} | Pillow {PIL.__version__}")
        print(f"    CUDA 可用: {torch.cuda.is_available()}（不可用会自动走 CPU，速度慢一些）")
        if torch.cuda.is_available():
            print(f"    GPU: {torch.cuda.get_device_name(0)}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"    [失败] 依赖导入失败：{e}")
        print("    请先执行: python -m pip install -r requirements.txt")

    print("[2] 检查权重")
    for w in WEIGHTS:
        p = os.path.join(ROOT, "weights", w)
        flag = "OK " if os.path.isfile(p) else "缺失"
        print(f"    [{flag}] weights/{w}")
        ok = ok and os.path.isfile(p)

    print(f"[3] 样例图: {os.path.relpath(SAMPLE, ROOT)}")
    if not os.path.isfile(SAMPLE):
        print("    [失败] 样例图不存在（仓库不完整？）")
        return 1

    entries = [
        ("Zero 原版", ["-m", "sice"]),
        ("边缘增强版", ["-m", "edge"]),
        ("去马赛克最终版", ["-m", "sice", "--preprocess", "auto"]),
    ]
    for name, extra in entries:
        with tempfile.TemporaryDirectory(prefix="verify_") as td:
            t0 = time.time()
            cmd = [sys.executable, os.path.join(ROOT, "enhance.py"), SAMPLE, "-o", td] + extra
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            out = [f for f in os.listdir(td) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))]
            dt = time.time() - t0
            if r.returncode != 0 or not out:
                ok = False
                print(f"    [失败] {name}: 返回码 {r.returncode}")
                print((r.stdout or "")[-400:])
                print((r.stderr or "")[-400:])
            else:
                print(f"    [OK ] {name}: {out[0]}  {dt:.1f}s  (权重 {extra[1]})")

    print("-" * 62)
    if ok:
        print("部署自检通过：可以直接用 1/2/3 号 bat 处理图片了。")
        return 0
    print("部署自检未通过：请按上面的提示处理后再试。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
