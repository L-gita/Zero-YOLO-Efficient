# -*- coding: utf-8 -*-
"""论文用总结构图：Zero-DCE + 自适应后处理（常规色度去噪 / 统一近黑门控 + 近黑限增益 + 羽化混合）。

输出：docs/fig_paper_architecture.png（300 dpi）、docs/fig_paper_architecture.pdf
样式：白底、圆角模块块、平行四边形特征/中间图像、细箭头；参考"输入图像→模块→特征图"的简洁风格。
"""
from __future__ import annotations

import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch

ROOT = r"C:\Users\12983\Documents\repro"
FONT_PATH = r"C:\Windows\Fonts\msyh.ttc"
FP = fm.FontProperties(fname=FONT_PATH)

BLUE = ("#6E95D0", "#3F6098", "#FFFFFF")       # 模块（蓝）
GREEN = ("#CBE7CB", "#5C9A5C", "#1E4A1E")      # 特征/中间图（绿）
ORANGE = ("#F6D9B3", "#C4863B", "#5A3A10")     # 输出/近黑相关（橙）
CONTAINER = "#F6F7FB"
EDGE_BOX = "#6A6A6A"
ARROW = "#2B2B2B"


def rbox(ax, x, y, w, h, color, text="", fs=11, lw=1.1, rounding=1.0, z=2):
    face, edge, tc = color
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                       facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, fontproperties=FP, linespacing=1.35, zorder=z + 1)
    return p


def slab(ax, x, y, w, h, color, text="", fs=10, skew=1.5, lw=1.1, z=2):
    face, edge, tc = color
    pts = [(x, y), (x + w, y), (x + w + skew, y + h), (x + skew, y + h)]
    p = Polygon(pts, closed=True, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2 + skew / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, fontproperties=FP, linespacing=1.25, zorder=z + 1)
    return p


def arr(ax, p1, p2, rad=0.0, lw=1.5, color=ARROW, z=3):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, linewidth=lw,
                        color=color, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    return a


def img_box(ax, path, x, y, w, h, z=4):
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    ax.imshow(img, extent=[x, x + w, y, y + h], zorder=z, interpolation="bilinear")
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.35",
                       facecolor="none", edgecolor="#555555", linewidth=1.1, zorder=z + 0.5)
    ax.add_patch(p)


def main():
    fig = plt.figure(figsize=(13.2, 5.6), dpi=240)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 44)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------- 输入图像 ----------
    img_in = os.path.join(ROOT, "lol_test", "eval15", "low", "748.png")
    img_out = os.path.join(ROOT, "demo_metrics", "_bench_lit", "ev15", "final", "748_enhanced.png")
    img_box(ax, img_in, 1.4, 16.4, 12.0, 8.0)
    ax.text(7.4, 14.6, "输入低照图像 I", ha="center", va="center", fontsize=11, color="#111", fontproperties=FP)

    arr(ax, (13.7, 20.4), (16.4, 20.4))

    # ---------- Zero-DCE ----------
    rbox(ax, 16.4, 14.8, 14.2, 11.2, BLUE, "Zero-DCE\n增强", fs=12.5)
    arr(ax, (30.9, 20.4), (33.6, 20.4))

    # ---------- DCE 输出 ----------
    slab(ax, 33.6, 14.4, 9.0, 12.0, GREEN, "增强图\nI_DCE", fs=10)
    arr(ax, (43.9, 20.4), (46.8, 20.4))
    # 分支到上下两条支路
    ax.plot([46.8, 46.8], [14.3, 29.3], color=ARROW, lw=1.4, zorder=3, solid_capstyle="round")
    arr(ax, (46.8, 29.3), (47.9, 29.3))
    arr(ax, (46.8, 14.3), (47.9, 14.3))

    # ---------- 自适应后处理容器 ----------
    cont = FancyBboxPatch((46.2, 4.6), 46.2, 33.6, boxstyle="round,pad=0,rounding_size=1.2",
                          facecolor=CONTAINER, edgecolor="#8A8A8A", linewidth=1.1,
                          linestyle=(0, (4, 3)), zorder=1)
    ax.add_patch(cont)
    ax.text(47.6, 36.0, "自适应后处理（逐图判定 × 逐块门控）", ha="left", va="center",
            fontsize=10.5, color="#4A4A4A", fontproperties=FP, zorder=2)

    # 上支：常规色度去噪
    rbox(ax, 48.0, 24.6, 13.4, 9.4, BLUE, "色度去噪\n(ΔE00 分档, 保颗粒)", fs=10.5)
    arr(ax, (61.7, 29.3), (64.2, 29.3))
    slab(ax, 64.2, 24.0, 8.2, 10.8, GREEN, "常规输出\nI_reg", fs=9.6)

    # 下支：统一近黑门控 → 近黑限增益
    rbox(ax, 48.0, 9.6, 13.4, 9.4, GREEN, "统一近黑门控\n(Y<8, 增益>8×)", fs=10.2)
    arr(ax, (61.7, 14.3), (64.2, 14.3))
    rbox(ax, 64.2, 9.4, 14.6, 9.8, ORANGE, "近黑限增益\n+ 色度融合", fs=10.5)

    # 混合
    rbox(ax, 81.6, 13.0, 9.2, 11.0, BLUE, "块级\n羽化混合", fs=10.5)
    ax.text(86.2, 11.2, "(权重 w 来自门控)", ha="center", va="center", fontsize=8.0, color="#555", fontproperties=FP)

    # 进入混合的箭头
    arr(ax, (72.7, 28.4), (81.2, 21.6), rad=-0.12)
    arr(ax, (79.0, 14.2), (81.2, 16.6), rad=-0.08)

    # 输出
    arr(ax, (90.9, 18.5), (93.4, 18.5))
    img_box(ax, img_out, 93.4, 15.6, 10.2, 6.8)
    ax.text(98.5, 14.0, "输出增强图像", ha="center", va="center", fontsize=11, color="#111", fontproperties=FP)

    # 图例式说明（底部，可用 PAPER_ARCH_NONOTE=1 关闭）
    _no_note = os.environ.get("PAPER_ARCH_NONOTE", "") not in ("", "0")
    if not _no_note:
      ax.text(1.6, 3.35,
            "注：常规支路对 DCE 输出做自适应色度平滑；近黑支路按输入图与 DCE 输出的亮度 Y（BT.601）判定「块内 Y<8 像素占 ≥80% 且暗区平均增益>8×」的 8×8 块，",
            ha="left", va="center", fontsize=8.6, color="#333", fontproperties=FP)
      ax.text(1.6, 1.95,
            "叠加近黑限增益（γ=0.45，上限 8×）与色度融合，再按羽化块权重 w 与常规输出混合；Y 通道在常规支路中不做修改。",
            ha="left", va="center", fontsize=8.6, color="#333", fontproperties=FP)

    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    _suf = "_nonote" if os.environ.get("PAPER_ARCH_NONOTE", "") not in ("", "0") else ""
    png = os.path.join(ROOT, "docs", f"fig_paper_architecture{_suf}.png")
    pdf = os.path.join(ROOT, "docs", f"fig_paper_architecture{_suf}.pdf")
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print("[ok]", png)
    print("[ok]", pdf)


if __name__ == "__main__":
    main()
