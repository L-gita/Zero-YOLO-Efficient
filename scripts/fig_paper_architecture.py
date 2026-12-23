# -*- coding: utf-8 -*-
"""论文用总结构图（单链、横平竖直箭头版）：Zero-DCE + 自适应后处理。

流程（自左向右单线、无分支）：
输入低照图像 → Zero-DCE 增强 → 增强图 I_DCE → 色度去噪 → 常规输出 I_reg
→ 统一近黑门控 → 近黑限增益+色度融合 → 块级羽化混合 → 输出增强图像

输出：docs/fig_paper_architecture.png / .pdf（带底部注释），
      docs/fig_paper_architecture_nonote.png / .pdf（无注释，图注写论文里）。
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
FP = fm.FontProperties(fname=r"C:\Windows\Fonts\msyh.ttc")

BLUE = ("#6E95D0", "#3F6098", "#FFFFFF")
GREEN = ("#CBE7CB", "#5C9A5C", "#1E4A1E")
ORANGE = ("#F6D9B3", "#C4863B", "#5A3A10")
TEAL = ("#BFE3E0", "#3E8F8A", "#1D4A47")
ARROW = "#2B2B2B"


def rbox(ax, x, y, w, h, color, text="", fs=6.9, lw=0.9, rounding=1.0, z=2):
    face, edge, tc = color
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                       facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, fontproperties=FP, linespacing=1.35, zorder=z + 1)
    return p


def slab(ax, x, y, w, h, color, text="", fs=6.3, skew=1.2, lw=0.9, z=2):
    face, edge, tc = color
    pts = [(x, y), (x + w, y), (x + w + skew, y + h), (x + skew, y + h)]
    p = Polygon(pts, closed=True, facecolor=face, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2 + skew / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                color=tc, fontproperties=FP, linespacing=1.25, zorder=z + 1)
    return p


def harrow(ax, x1, x2, y, lw=1.0, z=3):
    """纯水平直箭头（横平竖直，不弯曲）。"""
    a = FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=8, linewidth=lw,
                        color=ARROW, shrinkA=0, shrinkB=0, zorder=z, connectionstyle="arc3,rad=0")
    ax.add_patch(a)


def img_box(ax, path, x, y, w, h, z=4):
    img = cv2.cvtColor(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    ax.imshow(img, extent=[x, x + w, y, y + h], zorder=z, interpolation="bilinear")
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.3",
                       facecolor="none", edgecolor="#555555", linewidth=1.1, zorder=z + 0.5)
    ax.add_patch(p)


def main():
    img_in = os.path.join(ROOT, "lol_test", "eval15", "low", "748.png")
    img_out = os.path.join(ROOT, "demo_metrics", "_bench_lit", "ev15", "final", "748_enhanced.png")

    items = [
        ("photo", "输入低照图像", 10.5),
        ("box", "多帧融合", 11.6, TEAL),
        ("box", "Zero-DCE\n增强", 13.0, BLUE),
        ("box", "色度去噪", 12.0, BLUE),
        ("box", "统一近黑门控", 13.8, GREEN),
        ("box", "近黑限增益\n+ 色度融合", 13.2, ORANGE),
        ("photo", "输出增强图像", 10.5),
    ]
    gaps = [2.4, 2.4, 2.4, 2.4, 2.4, 2.6]  # 相邻元素间（6 个间隔）
    H_BOX = 10.6
    H_SLAB = 11.6
    YC = 15.0           # 元素中心线
    X0 = 3.0
    xs = X0
    pos = []
    for i, it in enumerate(items):
        w = it[2]
        pos.append((xs, w))
        xs += w + (gaps[i] if i < len(gaps) else 0)
    # slab 因斜切，右边界再多 skew
    skew = 1.2

    W = xs + 2.4
    H = 23.0
    FIGW = 7.0
    fig = plt.figure(figsize=(FIGW, FIGW * H / W), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    for i, it in enumerate(items):
        x, w = pos[i]
        kind = it[0]
        if kind == "photo":
            h = 7.6
            img_box(ax, img_in if i == 0 else img_out, x, YC - h / 2, w, h)
            ax.text(x + w / 2, YC - h / 2 - 2.1, it[1], ha="center", va="center",
                    fontsize=7.2, color="#111", fontproperties=FP)
        elif kind == "box":
            rbox(ax, x, YC - H_BOX / 2, w, H_BOX, it[3], it[1], fs=6.9)
        else:
            slab(ax, x, YC - H_SLAB / 2, w - skew, H_SLAB, it[3], it[1], fs=6.0, skew=skew)

    # 纯水平箭头：相邻元素的间隙中点位置
    for i in range(len(items) - 1):
        x_right, w_right = pos[i]
        right_edge = x_right + w_right
        if items[i][0] == "slab":
            right_edge += skew
        nxt = pos[i + 1][0]
        harrow(ax, right_edge + 0.35, nxt - 0.35, YC)

    _no_note = os.environ.get("PAPER_ARCH_NONOTE", "") not in ("", "0")
    if not _no_note:
        ax.text(1.0, 6.5,
                "注：多帧融合对同一场景连拍的多帧先做对齐，再在亮度线性域平均，单帧输入时跳过；",
                ha="left", va="center", fontsize=5.6, color="#333", fontproperties=FP)
        ax.text(1.0, 5.1,
                "色度去噪仅平滑色度、不改变亮度；统一近黑门控按 8×8 块判定，块内 Y<8 像素占 ≥80% 且暗区平均增益 >8× 时选中该块，",
                ha="left", va="center", fontsize=5.6, color="#333", fontproperties=FP)
        ax.text(1.0, 3.7,
                "对选中块做近黑限增益与色度融合，γ=0.45、上限 8×，常规结果与近黑结果按羽化块权重 w 混合。",
                ha="left", va="center", fontsize=5.6, color="#333", fontproperties=FP)

    _suf = "_nonote" if _no_note else ""
    png = os.path.join(ROOT, "docs", f"fig_paper_architecture{_suf}.png")
    pdf = os.path.join(ROOT, "docs", f"fig_paper_architecture{_suf}.pdf")
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    print("[ok]", png)
    print("[ok]", pdf)


if __name__ == "__main__":
    main()
