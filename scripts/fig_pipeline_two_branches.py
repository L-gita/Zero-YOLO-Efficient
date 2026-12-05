# -*- coding: utf-8 -*-
r"""两分支增强流程总图（当前实现）——左右并列布局，输出居中下方。

输入 →（可选 MFNR）→ DCE-Net → ① 常规分支（默认） / ② 近黑分支（冻结） → 输出
输出：docs/fig_pipeline_two_branches.png
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DOCS = r"C:\Users\12983\Documents\repro\docs"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

GREEN = ("#e8f5e9", "#2e7d32")
ORANGE = ("#fff3e0", "#e65100")
BLUE = ("#e3f2fd", "#1565c0")
GREY = ("#f5f5f5", "#616161")


def box(ax, x, y, w, h, title, lines, colors, dashed=False, fs_title=12.5, fs_body=9.8):
    fc, ec = colors
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.02",
                                facecolor=fc, edgecolor=ec, linewidth=1.8,
                                linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h - 0.030, title, ha="center", va="top",
            fontsize=fs_title, color=ec, fontweight="bold")
    if lines:
        ax.text(x + 0.012, y + h - 0.085, "\n".join(lines), ha="left", va="top",
                fontsize=fs_body, color="#263238", linespacing=1.5)


def arrow(ax, p1, p2, color="#37474f", rad=0.0, lw=1.8):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=17, linewidth=lw,
                                 color=color, connectionstyle=f"arc3,rad={rad}"))


def tag(ax, x, y, text, color="#455a64", fs=9.2):
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=color,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=0.8))


def main() -> int:
    fig, ax = plt.subplots(figsize=(16.8, 9.6), dpi=140)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.axis("off")

    ax.text(0.5, 0.995, "零-DCE 图像增强：两条分支（当前实现）", ha="center", va="top",
            fontsize=20.5, fontweight="bold", color="#1a237e")
    ax.text(0.5, 0.958,
            "DCE-Net 结构与权重未改动；改动都在「输入侧」与「输出侧」；两条分支二选一，默认走常规",
            ha="center", va="top", fontsize=10.5, color="#455a64")

    # 顶排：输入 / MFNR / DCE
    box(ax, 0.015, 0.655, 0.135, 0.185, "输入",
        ["单张低照图", "或 8~16 帧", "连拍（RAW/JPEG）"], BLUE, fs_title=12, fs_body=9.6)
    box(ax, 0.175, 0.645, 0.185, 0.205, "可选前置：多帧平均（MFNR）",
        ["· 亚像素对齐", "· 线性域平均（σ→σ/√N）",
         "· 显示域亮度对齐", "· 输出 8/16-bit"], GREY, dashed=True, fs_title=10.6, fs_body=9.2)
    box(ax, 0.395, 0.665, 0.15, 0.165, "DCE-Net（原版）",
        ["79,416 参数", "8 次 LE 曲线迭代", "权重：官方 / SICE"], BLUE, fs_title=12, fs_body=9.5)

    arrow(ax, (0.151, 0.748), (0.174, 0.748))
    arrow(ax, (0.362, 0.748), (0.394, 0.748))
    tag(ax, 0.378, 0.815, "可跳过", "#78909c", 8.6)

    # 分支：左常规、右近黑
    box(ax, 0.125, 0.355, 0.345, 0.26, "① 常规分支（默认）",
        ["· 估色度噪声 σc（Cb/Cr 高频残差 std）",
         "· σc<0.3 → 跳过（输出 = 原版基线）",
         "· 0.3~0.6/0.6~1.0/≥1.0 → 0.35σc/0.5σc/0.7σc",
         "· 仅亮度平坦区平滑 Cb/Cr + 幅度还原",
         "· 阴影补偿：均值<15 时 Y+4 级（float）",
         "· Y 通道不动：亮度/纹理/颗粒不变"], GREEN, fs_title=12.5, fs_body=9.4)
    box(ax, 0.545, 0.355, 0.345, 0.26, "② 近黑/抗马赛克分支（已冻结）",
        ["· 预处理：去块（按需）+ 亮度 NLM 20%",
         "· 同一 DCE-Net 重新增强",
         "· 引导滤波平滑色度 + 近黑限增益",
         "   Y<3 换中性抬亮斜坡 γ=0.45；3~12 羽化",
         "· 色噪最低、无彩色大斑，但边界变软",
         "   实测分割 mask50-95：0.657 → 0.471"], ORANGE, fs_title=12.5, fs_body=9.4)

    # 输出
    box(ax, 0.360, 0.115, 0.29, 0.155, "输出",
        ["8/16-bit 增强图", "→ 识别 / 分割 / 抓取"], BLUE, fs_title=12.5, fs_body=9.8)

    # DCE → 分支
    arrow(ax, (0.420, 0.665), (0.300, 0.617), rad=-0.08)
    arrow(ax, (0.520, 0.665), (0.640, 0.617), rad=0.08)
    tag(ax, 0.300, 0.640, "全部图像", GREEN[1], 9.0)
    tag(ax, 0.700, 0.640, "门控触发（当前默认不触发）", ORANGE[1], 9.0)

    # 分支 → 输出
    arrow(ax, (0.300, 0.355), (0.425, 0.272), rad=0.10)
    arrow(ax, (0.700, 0.355), (0.585, 0.272), rad=-0.10)

    ax.text(0.5, 0.045,
            "门控现状：--gate-mode off（默认，输出 = 常规分支）；--gate-mode mean（按输入均值 <5 触发，消融用）；"
            "规划：RGB-D 深度门控（色度平坦区内深度梯度显著 → 判为马赛克 → 切到 ②）",
            ha="center", va="center", fontsize=9.8, color="#37474f",
            bbox=dict(boxstyle="round,pad=0.45", fc="#fffde7", ec="#fbc02d"))

    os.makedirs(DOCS, exist_ok=True)
    out = os.path.join(DOCS, "fig_pipeline_two_branches.png")
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    print("[ok]", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
