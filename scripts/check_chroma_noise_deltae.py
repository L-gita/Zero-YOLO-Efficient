# -*- coding: utf-8 -*-
r"""用「常用色噪标准」CIEDE2000 口径复测当前最终版（fuse2_50）的色度噪声。

指标定义见 docs\指标定义与算法.md §25：
  chroma_noise_deltaE = std( CIEDE2000(lab(p), blur(lab)(p)) ) over 亮度平坦区
输出：eval15（低照/official/final/GT）、LIME（低照/official/final）、DICM（同上）的
      ΔE00 均值±标准差，以及与旧“灰阶口径” chroma_noise 的对照。
用法：python scripts\check_chroma_noise_deltae.py
"""
from __future__ import annotations

import glob
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _stat(vals):
    a = np.asarray(vals, float)
    return f"{a.mean():.3f} ± {a.std(ddof=1):.3f}"


def ev15():
    low_d = os.path.join(ROOT, "lol_test", "eval15", "low")
    high_d = os.path.join(ROOT, "lol_test", "eval15", "high")
    stems = sorted(s[:-4] for s in os.listdir(low_d) if s.endswith(".png"))
    stems = [s for s in stems if os.path.isfile(os.path.join(high_d, s + ".png"))]
    groups = {
        "低照输入": [os.path.join(low_d, s + ".png") for s in stems],
        "原版(官方权重)": [os.path.join(ROOT, "demo_metrics", "_bench_lit", "ev15", "official", s + "_enhanced.png") for s in stems],
        "最终版(fuse2_50·ΔE00分档)": [os.path.join(ROOT, "demo_metrics", "_deltae_switch", "ev15", s + "_enhanced.png") for s in stems],
        "正常光 GT": [os.path.join(high_d, s + ".png") for s in stems],
    }
    return ("eval15", stems, groups)


def pair_ds(name: str, low_dir: str, out_dir: str, ext: str, out_ext: str = "png"):
    low_files = sorted(glob.glob(os.path.join(low_dir, "*." + ext)))
    stems = [os.path.splitext(os.path.basename(p))[0] for p in low_files]
    groups = {
        "低照输入": [p for p in low_files],
        "原版(官方权重)": [os.path.join(out_dir, "official", s + "_enhanced." + out_ext) for s in stems],
        "最终版(fuse2_50·ΔE00分档)": [os.path.join(ROOT, "demo_metrics", "_deltae_switch", name.lower(), s + "_enhanced." + out_ext) for s in stems],
    }
    return (name, stems, groups)


def main() -> int:
    sets = [
        ev15(),
        pair_ds("LIME", os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "LIME"),
                os.path.join(ROOT, "demo_metrics", "_bench_lit", "lime"), "bmp"),
        pair_ds("DICM", os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "DICM"),
                os.path.join(ROOT, "demo_metrics", "_bench_lit", "dicm"), "jpg", "jpg"),
    ]
    print(f"{'数据集':10s} {'集合':16s} {'n':>3s} {'ΔE00 色噪':>16s} {'旧灰阶色噪':>14s}")
    for name, stems, groups in sets:
        for gname, paths in groups.items():
            des, olds = [], []
            for p in paths:
                img = imread(p)
                des.append(ML.chroma_noise_deltaE(img))
                olds.append(ML.chroma_noise_global(img))
            print(f"{name:10s} {gname:16s} {len(paths):3d} {_stat(des):>16s} {_stat(olds):>14s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
