# -*- coding: utf-8 -*-
"""把一组正常光图压成"极暗"版本（均值≈4），用于测试近黑分支。

用法：python scripts/make_xdark.py <src_dir> <out_dir> [--scale 0.039] [--noise 1.5] [--seed 0]
"""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=0.039, help="线性压暗系数（0.039≈均值 4）")
    ap.add_argument("--noise", type=float, default=1.5, help="叠加的高斯噪声 σ（灰阶）")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = 0
    for p in sorted(src.iterdir()):
        if p.suffix.lower() not in IMG_EXT:
            continue
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None:
            continue
        dark = im.astype(np.float32) * args.scale + rng.normal(0, args.noise, im.shape)
        cv2.imwrite(str(out / p.name), np.clip(dark + 0.5, 0, 255).astype(np.uint8))
        n += 1
    vals = [cv2.imread(str(q), cv2.IMREAD_GRAYSCALE).mean() for q in out.iterdir()]
    print(f"[ok] {n} 张 -> {out}，平均亮度 {np.mean(vals):.2f}")


if __name__ == "__main__":
    main()