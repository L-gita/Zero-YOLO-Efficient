# -*- coding: utf-8 -*-
"""论文插图：平坦区掩码的 3x3 腐蚀示意（逐像素、0/1 掩码）。

三块面板：
  (a) 3x3 腐蚀规则：邻域全 1 -> 中心保留 1；邻域有 0 -> 中心置 0
  (b) 腐蚀前：0/1 平坦区掩码（局部 11x15 像素）
  (c) 腐蚀后：边界向内缩 1 像素（浅红=被去掉的像素）
输出 docs/fig_erosion_demo.png + .pdf
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

ROOT = r"C:\Users\12983\Documents\repro"
plt.rcParams["font.sans-serif"] = ["SimSun", "Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"

C1 = "#9ed49b"    # 1 = 平坦像素
C0 = "#ffffff"    # 0 = 非平坦像素
CREM = "#f6b8b8"  # 被腐蚀去掉的 1
EDGE = "#8c8c8c"
RED = "#d9480f"
RED2 = "#a03030"

CMAP = ListedColormap([C0, C1])


def erode3(m):
    out = np.zeros_like(m)
    H, W = m.shape
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            if m[i - 1:i + 2, j - 1:j + 2].all():
                out[i, j] = 1
    return out


def draw_grid(ax, m, colors=None, title=""):
    arr = m.astype(int)
    ax.imshow(arr, cmap=CMAP, vmin=0, vmax=1, interpolation="nearest",
              extent=(-0.5, arr.shape[1] - 0.5, arr.shape[0] - 0.5, -0.5))
    H, W = arr.shape
    if colors is not None:
        for r in range(H):
            for c in range(W):
                if colors[r, c] is not None:
                    ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1,
                                           facecolor=colors[r, c], edgecolor=EDGE, lw=0.5, zorder=2))
    for x in range(W + 1):
        ax.plot([x - 0.5, x - 0.5], [-0.5, H - 0.5], color=EDGE, lw=0.5, zorder=3)
    for y in range(H + 1):
        ax.plot([-0.5, W - 0.5], [y - 0.5, y - 0.5], color=EDGE, lw=0.5, zorder=3)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, pad=8)


def draw_mini(ax, x0, y0, pattern, cell=0.95, fs=10.5):
    """在数据坐标里画一个 3x3 邻域小格；中心格用红框标出。"""
    m = np.asarray(pattern, int)
    for r in range(3):
        for c in range(3):
            x = x0 + c * cell
            y = y0 + (2 - r) * cell
            color = C1 if m[r, c] else C0
            ax.add_patch(Rectangle((x, y), cell, cell, facecolor=color,
                                   edgecolor=EDGE, lw=0.8, zorder=2))
            ax.text(x + cell / 2, y + cell / 2, str(m[r, c]), ha="center", va="center",
                    fontsize=fs, color="#1a3d1a" if m[r, c] else "#555", zorder=3)
    # 中心像素红框（row=1, col=1 -> x0+cell, y0+cell）
    ax.add_patch(Rectangle((x0 + cell, y0 + cell), cell, cell, facecolor="none",
                           edgecolor=RED, lw=2.4, zorder=5))
    return x0, y0


def main():
    # ---------------- 掩码（11x15） ----------------
    m = np.zeros((11, 15), np.uint8)
    m[2:10, 2:14] = 1
    for r, c in [(2, 2), (2, 3), (3, 2), (2, 13), (2, 12), (3, 13),
                 (9, 12), (9, 13), (8, 13), (9, 5), (6, 2), (7, 2),
                 (4, 13), (5, 13)]:
        m[r, c] = 0
    er = erode3(m)
    removed = (m == 1) & (er == 0)
    print("removed:", int(removed.sum()), "kept:", int(er.sum()), "before:", int(m.sum()))

    # 示例像素 p：被去掉、邻域含 0
    p = None
    for cand in [(2, 4), (3, 3), (4, 2), (8, 2), (2, 11), (9, 11)]:
        if removed[cand]:
            p = cand
            break
    if p is None:
        for r in range(1, 10):
            for c in range(1, 14):
                if removed[r, c]:
                    p = (r, c)
                    break
            if p:
                break
    print("p =", p)

    fig = plt.figure(figsize=(10.2, 3.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.42, 1.42], wspace=0.22,
                          left=0.02, right=0.99, top=0.84, bottom=0.17)

    # ---------- (a) 规则 ----------
    axa = fig.add_subplot(gs[0, 0])
    axa.set_xlim(0, 10)
    axa.set_ylim(0, 10)
    axa.axis("off")
    axa.text(5.0, 9.8, "(a) 3×3 腐蚀规则", ha="center", va="top", fontsize=11.5)
    axa.text(2.3, 8.62, "邻域全为 1 → 保留 1", ha="center", va="center", fontsize=8.4, color="#1a5c1a")
    axa.text(7.7, 8.62, "邻域有 0 → 置 0", ha="center", va="center", fontsize=8.4, color=RED2)
    draw_mini(axa, 1.0, 5.1, [[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    draw_mini(axa, 5.9, 5.1, [[1, 1, 0], [1, 1, 1], [1, 1, 1]])
    axa.text(5.0, 4.25,
             "红色框 = 中心像素 p\n结构元 = 3×3 全 1\n\n中心像素保留 1 的条件：\n"
             "以 p 为中心的 3×3 邻域（共 9 个像素）全为 1；\n邻域内有任一 0 → 把 p 置 0",
             ha="center", va="top", fontsize=8.8, color="#333", linespacing=1.55)
    axa.set_aspect("equal")

    # ---------- (b) 腐蚀前 ----------
    axb = fig.add_subplot(gs[0, 1])
    draw_grid(axb, m, title="(b) 腐蚀前：0/1 平坦区掩码")
    if p:
        pr, pc = p
        axb.add_patch(Rectangle((pc - 1.5, pr - 1.5), 3, 3, facecolor="none",
                                edgecolor=RED, lw=2.0, ls="--", zorder=6))
        axb.annotate("p", xy=(pc, pr), xytext=(pc + 3.0, pr - 1.8), fontsize=10.5,
                     color=RED, arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))

    # ---------- (c) 腐蚀后 ----------
    axc = fig.add_subplot(gs[0, 2])
    colors = np.empty(m.shape, dtype=object)
    colors[:] = None
    colors[removed] = CREM
    draw_grid(axc, m, colors=colors, title="(c) 腐蚀后：边界向内收缩 1 像素")
    if p:
        pr, pc = p
        axc.add_patch(Rectangle((pc - 1.5, pr - 1.5), 3, 3, facecolor="none",
                                edgecolor=RED, lw=2.0, ls="--", zorder=6))
        axc.annotate("p 被置 0", xy=(pc, pr), xytext=(pc + 1.2, pr + 3.4), fontsize=8.8,
                     color=RED2, arrowprops=dict(arrowstyle="->", color=RED2, lw=1.2),
                     bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=RED2, lw=0.7, alpha=0.92))
    axc.legend(loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3, frameon=False,
               fontsize=8.4, handlelength=1.2, columnspacing=1.0,
               handles=[
                   Rectangle((0, 0), 1, 1, facecolor=C1, edgecolor=EDGE, label="1 = 平坦像素"),
                   Rectangle((0, 0), 1, 1, facecolor=CREM, edgecolor=EDGE, label="被去掉的像素（1→0）"),
                   Rectangle((0, 0), 1, 1, facecolor=C0, edgecolor=EDGE, label="0 = 非平坦像素"),
               ])

    fig.text(0.5, 0.045,
             f"3×3 腐蚀（结构元为 3×3 全 1）：本示意去掉 {int(removed.sum())} 个贴边像素，平坦区从边界向内缩 1 像素；"
             "腐蚀只改掩码（0/1 权重），不改图像像素值",
             ha="center", va="center", fontsize=9.0, color="#333")

    for ext in ("png", "pdf"):
        out = os.path.join(ROOT, "docs", f"fig_erosion_demo.{ext}")
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        print("[ok]", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
