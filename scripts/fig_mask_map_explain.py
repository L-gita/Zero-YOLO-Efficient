# -*- coding: utf-8 -*-
r"""画一张「mask mAP 是什么」的三联示意图，供讲解/论文附录使用。

输出：C:\Users\12983\Documents\repro\docs\fig_mask_map_explain.png
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = r"C:\Users\12983\Documents\repro\docs\fig_mask_map_explain.png"


def panel_iou(ax):
    ax.set_title("① 先算 IoU：预测掩码 vs 标注掩码（像素交并比）", fontsize=12)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    gt = Circle((4.5, 6.6), 2.1, facecolor=(0.25, 0.55, 0.95, 0.35), edgecolor="#1f6fd0", lw=2)
    pred = Circle((5.8, 6.1), 1.95, facecolor=(0.95, 0.55, 0.2, 0.35), edgecolor="#d97706", lw=2)
    ax.add_patch(gt)
    ax.add_patch(pred)
    ax.text(0.8, 9.35, "GT 掩码（人工/伪标注）", color="#1f6fd0", fontsize=9.5)
    ax.text(6.5, 9.35, "预测掩码", color="#d97706", fontsize=9.5)
    ax.text(4.9, 6.4, "交集", fontsize=10, ha="center", color="#7a3b00")
    ax.text(0.2, 4.85, r"IoU $=\dfrac{|\,GT\cap Pred\,|}{|\,GT\cup Pred\,|}$", fontsize=12.5)
    ax.text(0.2, 3.55, "并集 = 两个掩码覆盖的全部像素", fontsize=8.4, color="#333")
    ax.text(0.2, 2.75, "IoU≥0.5 才算“这个目标检对了” → AP50", fontsize=8.4, color="#333")
    ax.text(0.2, 1.75, "IoU≥0.5, 0.55, …, 0.95 每个阈值都算一遍 AP，再取平均", fontsize=8.0, color="#444")
    ax.text(0.2, 1.25, "→ AP50-95（更严格）", fontsize=8.0, color="#444")


def panel_pr(ax):
    ax.set_title("② 再画 PR 曲线：AP = 曲线下面积；mAP = 各类 AP 平均", fontsize=12)
    r1 = np.linspace(0, 1, 200)
    p1 = 1.0 / (1.0 + np.exp(6.0 * (r1 - 0.72))) * 0.95 + 0.03
    r2 = np.linspace(0, 1, 200)
    p2 = 0.85 / (1.0 + np.exp(7.5 * (r2 - 0.55))) + 0.02
    ax.plot(r1, p1, color="#1f6fd0", lw=2, label="类别 A（碗）")
    ax.plot(r2, p2, color="#2a9d8f", lw=2, label="类别 B（杯）")
    ax.fill_between(r1, 0, p1, color="#1f6fd0", alpha=0.12)
    ax.fill_between(r2, 0, p2, color="#2a9d8f", alpha=0.12)
    ax.set_xlabel("查全率 Recall")
    ax.set_ylabel("查准率 Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="lower left")
    ax.text(0.05, 0.90, "AP(A)=阴影面积≈0.78", color="#1f6fd0", fontsize=9)
    ax.text(0.05, 0.83, "AP(B)≈0.56", color="#2a9d8f", fontsize=9)
    ax.text(0.42, 0.12, "mAP = (AP(A)+AP(B)+…)/类别数", fontsize=9,
            bbox=dict(boxstyle="round", fc="#fff7e6", ec="#e0b25a"))


def panel_bars(ax):
    # 真实数据：30 张 darkset，yolov8s-seg COCO 预训练
    data = [
        ("原始正常光", 0.6900, 0.4496),
        ("合成暗光", 0.5303, 0.3421),
        ("Zero-DCE(SICE)", 0.5659, 0.3494),
        ("+边缘损失", 0.5624, 0.3550),
    ]
    x = np.arange(len(data))
    w = 0.36
    v50 = [d[1] for d in data]
    v95 = [d[2] for d in data]
    b1 = ax.bar(x - w / 2, v50, w, color="#2563eb", label="mask mAP50")
    b2 = ax.bar(x + w / 2, v95, w, color="#f59e0b", label="mask mAP50-95（更严格）")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height():.3f}", ha="center", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels([d[0] for d in data], fontsize=9)
    ax.set_ylim(0, 0.82)
    ax.set_ylabel("mask mAP（越高越好）")
    ax.set_title("③ 我们的实测：30 张 darkset，YOLOv8s-seg 直接推理", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)



def main():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    panel_iou(axes[0])
    panel_pr(axes[1])
    panel_bars(axes[2])
    fig.suptitle("mask mAP（mask mean Average Precision）是什么：IoU 匹配 → PR 面积 → 类别平均",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT, dpi=130)
    print("[ok]", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()
