# -*- coding: utf-8 -*-
r"""新默认 fuse2_50 验证图：相对 base / reg 的变化（4 数据集）+ case2/126 的绝对读数。"""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(ROOT, "demo_metrics", "_default_fuse2_50")
FIG = os.path.join(ROOT, "docs", "fig_default_fuse2_50.png")
CSV = os.path.join(OUT, "default_metrics.csv")
VARIANTS = ["base", "reg", "y8", "fuse2_50"]
DATASETS = ["eval15", "darkset", "xdark", "case2"]
KEYS = [("brightness", "亮度", False), ("saturation", "饱和S", False), ("chroma_noise", "色噪", True),
        ("blob", "彩块%", True), ("pe_a", "伪边A", True), ("ssim", "SSIM", False),
        ("psnr", "PSNR", False), ("lpips", "LPIPS", True), ("gmsd", "GMSD", True),
        ("niqe", "NIQE", True), ("vifp", "VIFP", False), ("gms", "GMS", False)]


def main() -> int:
    rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
    vals = defaultdict(list)
    for r in rows:
        for k in ("brightness", "saturation", "chroma_noise", "blob", "pe_a", "ssim", "psnr", "lpips", "gmsd",
                  "niqe", "vifp", "gms", "rmse", "pi"):
            if r.get(k) not in (None, "", "nan"):
                vals[(r["dataset"], r["variant"], k)].append(float(r[k]))
    mean = {k: float(np.mean(v)) for k, v in vals.items()}
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    # (a) eval15 & darkset: 相对 reg 变化, fuse2_50
    ax = axes[0, 0]
    x = np.arange(len(KEYS[:6]))
    for i, ds in enumerate(["eval15", "darkset"]):
        y = []
        for k, _, lower in KEYS[:6]:
            a, b = mean[(ds, "fuse2_50", k)], mean[(ds, "reg", k)]
            y.append((a - b) / b * 100 if b else 0)
        ax.bar(x + (i - 0.5) * 0.35, y, 0.35, label=ds)
    ax.set_xticks(x); ax.set_xticklabels([k[1] for k in KEYS[:6]]); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("fuse2_50 相对 reg 的变化%（常规图：eval15/darkset）", fontsize=11); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    # (b) xdark: absolute
    ax = axes[0, 1]
    xs = np.arange(len(VARIANTS))
    for k, lbl, _, in [("chroma_noise", "色噪", 0), ("saturation", "饱和S/2", 0)]:
        pass
    w = 0.2
    for i, k in enumerate(["chroma_noise", "saturation"]):
        y = [mean[("xdark", v, k)] for v in VARIANTS]
        if k == "saturation":
            y = [v / 5 for v in y]
        ax.bar(xs + (i - 0.5) * 0.35, y, 0.35, label=("色噪" if k == "chroma_noise" else "饱和S ÷5"))
    ax.set_xticks(xs); ax.set_xticklabels(VARIANTS); ax.set_title("xdark（极暗合成）：色噪与饱和", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    # (c) case2: absolute
    ax = axes[1, 0]
    for i, k in enumerate(["chroma_noise", "saturation"]):
        y = [mean[("case2", v, k)] for v in VARIANTS]
        if k == "saturation":
            y = [v / 5 for v in y]
        ax.bar(xs + (i - 0.5) * 0.35, y, 0.35, label=("色噪" if k == "chroma_noise" else "饱和S ÷5"))
    ax.set_xticks(xs); ax.set_xticklabels(VARIANTS); ax.set_title("case2（手机近黑）：色噪与饱和", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    # (d) 126: S / chroma
    ax = axes[1, 1]
    for i, k in enumerate(["chroma_noise", "saturation"]):
        y = [mean[("126_3_", v, k)] for v in VARIANTS]
        if k == "saturation":
            y = [v / 5 for v in y]
        ax.bar(xs + (i - 0.5) * 0.35, y, 0.35, label=("色噪" if k == "chroma_noise" else "饱和S ÷5"))
    ax.set_xticks(xs); ax.set_xticklabels(VARIANTS); ax.set_title("126_3_（真实极暗）：色噪与饱和", fontsize=11)
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("新默认 fuse2_50（统一门控 Y<8 + 近黑区色度 fuse2_50）验证", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG, dpi=130)
    print("[ok]", FIG)
    # print table
    for ds in DATASETS + ["126_3_"]:
        print(f"--- {ds}")
        for k in ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "ssim", "psnr", "lpips", "niqe", "pi"]:
            if (ds, "base", k) in mean:
                print(f"  {k:14s} " + " ".join(f"{mean[(ds, v, k)]:.3f}" for v in VARIANTS))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
