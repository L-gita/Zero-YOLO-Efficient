# -*- coding: utf-8 -*-
"""Zero-DCE 增强系统结构图（当前默认：统一近黑门控 Y<8 + 近黑区色度 fuse2_50）。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_BLUE = "#E8F1FB"
C_GREEN = "#E7F4E7"
C_ORANGE = "#FFF2E0"
C_YELLOW = "#FFF6D5"
C_GRAY = "#F0F0F0"
EDGE_B = "#2E6DA4"
EDGE_G = "#2E7D32"
EDGE_O = "#C77700"


def box(ax, x, y, w, h, fc, ec, text, fs=12, color="#111", bold=False, lw=1.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            zorder=3, fontweight="bold" if bold else "normal", linespacing=1.55)


def arrow(ax, p1, p2, color="#333", style="-|>", lw=2.0, rad=0.0, ls="-"):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=16, linewidth=lw,
                        color=color, zorder=4, connectionstyle=f"arc3,rad={rad}", linestyle=ls)
    ax.add_patch(a)


def main():
    fig, ax = plt.subplots(figsize=(21.5, 14.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 66)
    ax.axis("off")

    ax.text(50, 64.3, "Zero-DCE 增强系统结构（当前默认：统一近黑门控 Y<8 + 近黑区色度 fuse2_50）",
            ha="center", va="center", fontsize=20, fontweight="bold", color="#1a2a44")
    ax.text(50, 62.6, "DCE-Net 结构/权重不动；改动全部在「输入侧可选项」与「输出侧常规后处理 + 分块门控 + 近黑融合」",
            ha="center", va="center", fontsize=12.5, color="#555")

    # 1 输入
    box(ax, 2.0, 44.0, 11.5, 13.0, C_BLUE, EDGE_B,
        "① 输入\n\n单张低照照片\n或\n8~16 帧连拍\n（可选 MFNR：\n对齐+线性域平均）", fs=11.5, bold=False)
    # 2 DCE-Net
    box(ax, 17.0, 44.0, 12.5, 13.0, C_BLUE, EDGE_B,
        "② Zero-DCE（DCE-Net）\n\n79,416 参数 · 8 次迭代\n权重 sice Epoch50\n（可选 official / edge）\n大图自动分块", fs=11.5, bold=True)
    # 3 常规输出侧
    box(ax, 33.5, 44.0, 15.5, 13.0, C_GREEN, EDGE_G,
        "③ 常规输出侧（只动色度）\n\n平坦区色度双边去噪\n+ 幅度还原（≤1.15×）\nσc 四档：<0.3 跳过\n0.3~0.6 / 0.6~1.0 / ≥1.0\n→ 0.35σc / 0.5σc / 0.7σc\nY 通道完全不动", fs=10.5, bold=True)
    # 4 门控
    box(ax, 33.5, 27.0, 15.5, 11.5, C_YELLOW, EDGE_O,
        "④ 统一近黑门控（8×8 块）\n\n块内 Y<8 且 暗区平均增益>8×\n→ 选中该块（块掩码高斯羽化）\n不满足 → 保持 ③ 常规输出", fs=10.5, bold=True)
    # 5 ldg
    box(ax, 55.5, 24.5, 22.0, 16.5, C_ORANGE, EDGE_O,
        "⑤ 近黑限增益 ldg（仅选中块）\n\n· 中性抬亮：γ=0.45（Y<2 全替换，2~8 线性羽化，>8 不动）\n· 增益上限 8×（BT.601 Y′，防噪声放大）\n· 近黑区色度 fuse2_50（默认）：\n    g = clip(lifted/(x·255), 0, 12)\n    amp = 0.5·clip(g, 0, 2.0) + 0.5·0.5\n    C_out = 128 + amp·(C_in输入 − 128)\n· strength 0.80 · smooth_radius 8", fs=9.8, bold=False)
    # 6 收尾
    box(ax, 55.5, 45.0, 22.0, 12.0, C_GRAY, "#777",
        "⑥ 收尾（全图）\n\n· 阴影补偿：已移除（--shadow-lift 默认 0，关闭）\n· 可选开关（默认关）：--dehaze / --y-gain / --target-mean / --shadow-lift\n· 输出 8-bit（或 --bit16）", fs=10.0)
    # 7 输出/下游
    box(ax, 82.0, 44.0, 15.0, 13.0, C_BLUE, EDGE_B,
        "⑦ 输出\n\nxxx_enhanced.png\n+ xxx_compare.png\n\n→ 指标计算器\n→ 识别 / 分割 / 抓取", fs=10.8, bold=True)

    # arrows 1->2->3
    arrow(ax, (13.5, 50.5), (17.0, 50.5))
    arrow(ax, (29.5, 50.5), (33.5, 50.5))
    # 3 -> 4 (gate)
    arrow(ax, (41.25, 44.0), (41.25, 38.5))
    ax.text(42.0, 41.0, "全部图先得到常规输出 u8", fontsize=9.2, color="#666", va="center")
    # 4 -> 5 (selected)  and 4 no-gate path up to mix
    arrow(ax, (49.0, 32.0), (55.5, 32.0), color=EDGE_O, lw=2.2)
    ax.text(52.2, 33.6, "选中块 w>0", ha="center", fontsize=9.2, color="#8a4b00")
    ax.text(49.4, 29.5, "未选中块\n保持常规输出", ha="center", fontsize=8.6, color="#666")
    # 5 -> 6 (blend result -> 收尾)
    arrow(ax, (66.5, 41.0), (66.5, 45.0), color=EDGE_O, lw=2.2)
    ax.text(73.2, 43.2, "按块权重 w 混合（w·ldg + (1−w)·reg）→ ⑥", fontsize=8.6, color="#8a4b00", va="center")
    # no-gate: 4 -> 6 (bypass ldg)
    arrow(ax, (49.0, 29.5), (57.0, 45.0), color="#666", lw=1.6, rad=-0.35)
    ax.text(49.0, 24.8, "未选中块（w=0）\n保持常规输出 → ⑥", fontsize=8.2, color="#666", ha="center")
    # 6 -> 7
    arrow(ax, (77.5, 51.0), (82.0, 51.0))

    # 底部说明条
    box(ax, 2.0, 2.2, 96.0, 12.6, "#FBFBFB", "#999", "", fs=1)
    txt = (
        "三种入口（bat，双击即可）：\n"
        "  · 1_Zero原版.bat → -m sice：纯原版 DCE，无任何后处理（对照用）\n"
        "  · 2_边缘增强版.bat → -m edge：仅边缘损失训练的权重，无预处理（论文消融用）\n"
        "  · 3_去马赛克最终版.bat → --preprocess auto：③+④+⑤+⑥ 全流程（当前默认；fuse2_50 已固化在其中）\n"
        "关键默认参数（enhance.py）：--gate-mode unified（默认）  --tile-chroma-mode fuse  --tile-chroma-cap 2.0  --tile-chroma-k 0.50  --tile-chroma-w 0.5\n"
        "  --tile-gate-grid 8  --tile-dark-thr 8.0  --tile-dark-frac 0.80  --tile-gain-thr 8.0  --tile-l0 2.0  --tile-l1 8.0  --tile-strength 0.80\n"
        "消融开关：--tile-chroma-mode neutral（旧灰默认）/ keep / blend / fuse；--gate-mode off（只做③）；--preprocess none（原版）；--shadow-lift -1（旧自动，均值<15 时 Y+4）"
    )
    ax.text(4.0, 8.4, txt, ha="left", va="center", fontsize=9.4, color="#222", linespacing=1.7)

    fig.savefig(r"C:\Users\12983\Documents\repro\docs\fig_system_overview_fuse2_50.png", dpi=110, bbox_inches="tight")
    print("[ok] docs/fig_system_overview_fuse2_50.png")


if __name__ == "__main__":
    main()
