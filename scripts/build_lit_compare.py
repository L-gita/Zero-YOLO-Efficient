# -*- coding: utf-8 -*-
r"""生成路线 A 文献对比数据文件 + 图：LOL-v1 上文献方法与我们的 5 行（Y 口径 / RGB 口径）。"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

REPRO = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(REPRO, "demo_metrics", "_bench_lit")

# 文献值（LOL-v1 测试集，PSNR/SSIM；来源列于 source）
# 主来源：Retinexformer (CVPR 2024, arXiv:2303.06705v5) LOL-v1 对比表（Y 通道口径）
LIT = [
    ("SID", 7.76, 0.436, "Retinexformer 表"),
    ("3DLUT", 14.35, 0.445, "Retinexformer 表"),
    ("DeepUPE", 14.38, 0.446, "Retinexformer 表"),
    ("RF", 15.23, 0.452, "Retinexformer 表"),
    ("DeepLPF", 15.28, 0.473, "Retinexformer 表"),
    ("IPT", 16.27, 0.504, "Retinexformer 表"),
    ("UFormer", 16.36, 0.771, "Retinexformer 表"),
    ("RetinexNet", 16.77, 0.560, "Retinexformer 表"),
    ("Sparse", 17.20, 0.640, "Retinexformer 表"),
    ("EnlightenGAN", 17.48, 0.650, "Retinexformer 表"),
    ("RUAS", 18.23, 0.720, "Retinexformer 表"),
    ("FIDE", 18.27, 0.665, "Retinexformer 表"),
    ("DRBN", 20.13, 0.830, "Retinexformer 表"),
    ("KinD", 20.86, 0.790, "Retinexformer 表"),
    ("Restormer", 22.43, 0.823, "Retinexformer 表"),
    ("MIRNet", 24.14, 0.830, "Retinexformer 表"),
    ("SNR-Aware", 24.61, 0.842, "Retinexformer 表"),
    ("Retinexformer", 25.16, 0.845, "Retinexformer 表"),
    # 新增两项
    ("SCI", 14.78, 0.525, "P-PatchDiff (IJCV 2026) Table 2"),
    ("Zero-DCE++", 15.34, 0.573, "IET Image Processing ipr2.70059"),
    # 参考文献自报（RGB 口径），用于校准
    ("Zero-DCE (官方论文自报，RGB)", 14.86, 0.558, "Guo et al. CVPR 2020"),
]


def main():
    summ = json.load(open(os.path.join(OUT, "ours_summary.json"), encoding="utf-8"))
    ev = summ["eval15"]
    with open(os.path.join(OUT, "lit_LOLv1.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["method", "psnr", "ssim", "source"])
        for r in LIT:
            w.writerow(r)

    # 统一表：文献 + 我们（Y 口径）；另附我们 RGB 口径
    rows = []
    for name, p, s, src in LIT:
        rows.append({"group": "文献", "method": name, "psnr": p, "ssim": s, "source": src, "protocol": "Y" if "RGB" not in name else "RGB"})
    ours_names = [
        ("低照输入（我们实测）", "input"),
        ("Zero-DCE 官方权重（我们实测）", "official"),
        ("复现原版 SICE（我们实测）", "sice"),
        ("边缘损失版（我们实测）", "edge"),
        ("去马赛克最终版 fuse2_50（我们实测）", "final"),
    ]
    for label, k in ours_names:
        rows.append({"group": "我们(Y口径)", "method": label, "psnr": ev[k]["psnr_y"]["mean"], "ssim": ev[k]["ssim_y"]["mean"], "source": "ours_eval15.csv", "protocol": "Y"})
    for label, k in ours_names:
        rows.append({"group": "我们(RGB口径)", "method": label, "psnr": ev[k]["psnr_rgb"]["mean"], "ssim": ev[k]["ssim_rgb"]["mean"], "source": "ours_eval15.csv", "protocol": "RGB"})
    json.dump({"literature": rows, "ours_eval15": ev}, open(os.path.join(OUT, "compare_lit.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 图：LOL-v1 PSNR/SSIM 排序柱状（文献 + 我们 Y 口径）
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    lit = [(n, p, s) for n, p, s, _ in LIT if "RGB" not in n]
    lit.sort(key=lambda x: x[1])
    our = [(l, ev[k]["psnr_y"]["mean"], ev[k]["ssim_y"]["mean"]) for l, k in ours_names]
    fig, axes = plt.subplots(1, 2, figsize=(15, 9))
    ys = list(range(len(lit)))
    names_lit = [x[0] for x in lit]
    colors = ["#9fb7c9"] * len(lit)
    for ax, idx, title, xlim in [(axes[0], 1, "LOL-v1 PSNR (dB, Y 通道, 越高越好)", (0, 27)), (axes[1], 2, "LOL-v1 SSIM (Y 通道, 越高越好)", (0, 0.9))]:
        ax.barh(ys, [x[idx] for x in lit], color=colors, height=0.72)
        for i, x in enumerate(lit):
            ax.text(x[idx] + 0.15 if idx == 1 else x[idx] + 0.01, i, f"{x[idx]:.2f}" if idx == 1 else f"{x[idx]:.3f}", va="center", fontsize=8)
        for j, (l, p, s) in enumerate(our):
            yy = len(lit) + 1.2 + j * 0.95
            val = p if idx == 1 else s
            c = {"低照输入（我们实测）": "#888888", "Zero-DCE 官方权重（我们实测）": "#d9822b", "复现原版 SICE（我们实测）": "#2e8b57", "边缘损失版（我们实测）": "#7a5cc9", "去马赛克最终版 fuse2_50（我们实测）": "#d62728"}[l]
            ax.barh(yy, val, color=c, height=0.72)
            ax.text(val + (0.15 if idx == 1 else 0.01), yy, f"{val:.2f}" if idx == 1 else f"{val:.3f}", va="center", fontsize=8, color="#222")
        allnames = names_lit + [x[0] for x in our]
        ax.set_yticks(list(ys) + [len(lit) + 1.2 + j * 0.95 for j in range(len(our))])
        ax.set_yticklabels(allnames, fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(*xlim)
        ax.grid(axis="x", alpha=0.25)
        ax.axhline(len(lit) + 0.4, color="#bbbbbb", lw=0.8, ls="--")
    fig.suptitle("路线 A：文献值对照（Retinexformer 表 + 新增 SCI / Zero-DCE++ + 我们实测）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(REPRO, "docs", "fig_lit_compare_LOL.png"), dpi=130)
    print("[ok] lit_LOLv1.csv / compare_lit.json / docs/fig_lit_compare_LOL.png")


if __name__ == "__main__":
    main()
