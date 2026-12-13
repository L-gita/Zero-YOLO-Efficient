# -*- coding: utf-8 -*-
r"""BT.601 vs BT.709 vs mean(RGB) 的亮度口径敏感性（近黑门槛判定）。

统计 87 张图（真实拍摄 64 + 手机近黑 3 + darkset 10 + xdark 10）在三种口径下的
整图均值、门槛 5 的判定一致率、暗像素占比差异。
运行：python scripts\bt601_sensitivity.py
"""
import glob
import os

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
C601 = np.array([0.299, 0.587, 0.114], np.float32)
C709 = np.array([0.2126, 0.7152, 0.0722], np.float32)


def imread(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def stats(rgb):
    x = rgb.astype(np.float32)
    g = x.mean(axis=2)
    y601 = (x * C601).sum(axis=2)
    y709 = (x * C709).sum(axis=2)
    return dict(mean_rgb=float(g.mean()), y601=float(y601.mean()), y709=float(y709.mean()),
                m_rgb=float(g.mean()) < 5, m601=float(y601.mean()) < 5, m709=float(y709.mean()) < 5,
                p_lt3_601=float((y601 < 3).mean() * 100), p_lt3_709=float((y709 < 3).mean() * 100),
                p_lt12_601=float((y601 < 12).mean() * 100), p_lt12_709=float((y709 < 12).mean() * 100))


def main() -> int:
    groups = {
        "真实拍摄 01": sorted(glob.glob(os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "*.png"))),
        "手机 case1/case2": [os.path.join(ROOT, "demo_phone", "case1", "mf5_8bit.png"),
                             os.path.join(ROOT, "demo_phone", "case2", "mf8_8bit.png"),
                             os.path.join(ROOT, "demo_phone", "case2", "single_8bit.png")],
        "darkset 合成": sorted(glob.glob(os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "dark", "*.jpg")))[:10],
        "xdark 合成": sorted(glob.glob(os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark", "*.jpg")))[:10],
    }
    rows = []
    for name, paths in groups.items():
        sub = [stats(imread(p)) for p in paths if imread(p) is not None]
        rows += sub
        if not sub:
            print(f"[skip] {name}")
            continue
        print(f"{name:16s} n={len(sub):3d} | Y601={np.mean([r['y601'] for r in sub]):6.2f} "
              f"Y709={np.mean([r['y709'] for r in sub]):6.2f} | 601/709 判定一致 "
              f"{sum(1 for r in sub if r['m601'] == r['m709'])}/{len(sub)} | Y<3: "
              f"601 {np.mean([r['p_lt3_601'] for r in sub]):5.1f}% vs 709 {np.mean([r['p_lt3_709'] for r in sub]):5.1f}%")
    d601 = np.array([r["y601"] for r in rows]); d709 = np.array([r["y709"] for r in rows])
    drgb = np.array([r["mean_rgb"] for r in rows])
    print(f"\n总计 {len(rows)} 张：601 vs 709 判定一致 "
          f"{sum(1 for r in rows if r['m601'] == r['m709'])}/{len(rows)}；"
          f"RGB vs 601 一致 {sum(1 for r in rows if r['m_rgb'] == r['m601'])}/{len(rows)}")
    print(f"整图均值差：Y601-Y709 平均 {(d601 - d709).mean():+.2f}（max|Δ|={np.abs(d601 - d709).max():.2f}）；"
          f"Y601-meanRGB 平均 {(d601 - drgb).mean():+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())