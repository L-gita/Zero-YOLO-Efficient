# -*- coding: utf-8 -*-
r"""A/B 保色实验的图：① case2 关键指标；② 各数据集"偏灰度(S) vs 标准指标"权衡；③ 实图对比网格。"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(ROOT, "demo_metrics", "_ab_chroma")
figs = os.path.join(ROOT, "docs")
ORDER = ["base", "reg", "y8", "keep1", "keep15", "keep2", "keep3", "blend25", "blend50", "blend75"]
AB = ["y8", "keep1", "keep15", "keep2", "keep3", "blend25", "blend50", "blend75"]
LAB = {"base": "原版", "reg": "常规", "y8": "中性(y8)", "keep1": "保色1×", "keep15": "保色1.5×", "keep2": "保色2×",
       "keep3": "保色3×", "blend25": "混合25%", "blend50": "混合50%", "blend75": "混合75%"}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def load():
    rows = list(csv.DictReader(open(os.path.join(OUT, "ab_metrics.csv"), encoding="utf-8")))
    for r in rows:
        for k in list(r):
            if k not in ("dataset", "variant", "image"):
                try:
                    r[k] = float(r[k])
                except Exception:
                    r[k] = None
    return rows


def mean_by(rows, ds, key, variants=ORDER):
    out = {}
    for v in variants:
        vals = [r[key] for r in rows if r["dataset"] == ds and r["variant"] == v and r.get(key) is not None]
        out[v] = float(np.mean(vals)) if vals else np.nan
    return out


def main():
    rows = load()
    # ---- ① case2 关键指标 ----
    metrics = [("saturation", "饱和 S（越高越不灰）", "↑"), ("chroma_noise", "色噪（越低越干净）", "↓"),
               ("niqe", "NIQE（无参考，越低越好）", "↓"), ("pi", "PI（无参考，越低越好）", "↓"),
               ("lpips", "LPIPS（全参考，越低越好）", "↓"), ("ssim", "SSIM（全参考，越高越好）", "↑")]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))
    for ax, (key, title, arrow) in zip(axes.ravel(), metrics):
        vals = mean_by(rows, "case2", key)
        x = np.arange(len(ORDER))
        colors = ["#8d99ae" if v in ("base", "reg") else ("#e07a5f" if v == "y8" else "#3d7ea6") for v in ORDER]
        bars = ax.bar(x, [vals[v] for v in ORDER], color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels([LAB[v] for v in ORDER], rotation=35, ha="right", fontsize=8.5)
        ax.set_title(f"{title} {arrow}", fontsize=11)
        for b, v in zip(bars, ORDER):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{vals[v]:.2f}" if key in ("chroma_noise", "niqe", "pi") else f"{vals[v]:.3f}" if key == "ssim" else f"{vals[v]:.1f}" if key == "saturation" else f"{vals[v]:.2f}",
                    ha="center", va="bottom", fontsize=7)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("A/B 保色实验：手机真实近黑（case2，3 个输入平均）——标准指标与饱和度", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(figs, "fig_ab_chroma_case2.png"), dpi=130)
    plt.close(fig)

    # ---- ② 各数据集：S vs NIQE（并标出 PSNR/SSIM 表）----
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.6))
    for ax, ds in zip(axes, ["case2", "eval15", "darkset", "xdark"]):
        s = mean_by(rows, ds, "saturation")
        n = mean_by(rows, ds, "niqe")
        p = mean_by(rows, ds, "pi")
        for i, v in enumerate(AB):
            ax.scatter(s[v], n[v], s=46, color=plt.cm.tab10(i % 10), zorder=3)
            ax.annotate(LAB[v], (s[v], n[v]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.scatter(s["base"], n["base"], marker="x", s=60, color="#444", zorder=4)
        ax.annotate("原版", (s["base"], n["base"]), fontsize=7.5, color="#444", xytext=(3, -9), textcoords="offset points")
        ax.set_xlabel("饱和 S（越高越不灰 →）")
        ax.set_ylabel("NIQE（越低越自然 ↓）")
        ax.set_title(ds)
        ax.grid(alpha=0.25)
    fig.suptitle("偏灰度 vs NIQE：越靠右下 = 越不灰且 NIQE 更低（A 保色上限 / B 混合比例）", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(figs, "fig_ab_chroma_tradeoff.png"), dpi=130)
    plt.close(fig)

    # ---- ③ 实图网格 ----
    grid_items = [("eval15", "748"), ("eval15", "493"), ("xdark", "000000000030"), ("case2", "single"), ("case2", "mf8")]
    cols = ["reg", "y8", "keep1", "keep2", "keep3", "blend25", "blend50", "blend75"]
    cw, ch = 240, 240
    from PIL import Image as PILImage, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 15)
    W = 8 * (cw + 8) + 8
    H = len(grid_items) * 300 + 12
    sheet = np.full((H, W, 3), 16, np.uint8)
    pil = PILImage.fromarray(sheet)
    dr = ImageDraw.Draw(pil)
    for ri, (ds, key) in enumerate(grid_items):
        y0 = 30 + ri * 300
        dr.text((8, y0 - 22), f"{ds}/{key}", font=font, fill=(255, 220, 120))
        for ci, v in enumerate(cols):
            x0 = 8 + ci * (cw + 8)
            p = os.path.join(OUT, "visual", ds, key, v + ".png")
            if os.path.isfile(p):
                img = AB_imread(p)
                h, w = img.shape[:2]
                sc = min(cw / w, ch / h)
                small = cv2.resize(img, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
                yy = (ch - small.shape[0]) // 2
                xx = (cw - small.shape[1]) // 2
                pil.paste(PILImage.fromarray(small), (x0 + xx, y0 + yy + 16))
            dr.text((x0 + 4, y0 - 2), LAB[v], font=font, fill=(230, 230, 230))
    pil.save(os.path.join(figs, "fig_ab_chroma_visual.png"))
    print("[ok] figures ->", figs)


def AB_imread(p):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    main()
