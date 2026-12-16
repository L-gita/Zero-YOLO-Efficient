# -*- coding: utf-8 -*-
"""画消融实验的分割 mAP 图：case2（single/mf4/mf8）与 xdark（30 张）。"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = r"C:\Users\12983\Documents\repro\demo_metrics\_unified_ablation"
FONT = r"C:\Windows\Fonts\msyh.ttc"


def main() -> int:
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)
    fp = font_manager.FontProperties(fname=FONT)
    plt.rcParams["font.family"] = fp.get_name()
    plt.rcParams["axes.unicode_minus"] = False
    c2 = json.load(open(os.path.join(BASE, "seg_case2.json"), encoding="utf-8"))
    xd = json.load(open(os.path.join(BASE, "seg_xdark.json"), encoding="utf-8"))
    order = ["base", "reg", "guided", "cap6", "cap8", "ygain", "ldg", "ldg_guided", "ldg_nocap",
             "ldg_ygain", "prelift", "pre_dce", "lumaNLM", "deblock", "nb_full"]
    fig, axes = plt.subplots(1, 2, figsize=(18, 5.2), dpi=130)

    # 左：case2 按输入分组的 mask50-95
    inputs = ["single", "mf4", "mf8"]
    width = 0.26
    x = np.arange(len(order))
    for k, inp in enumerate(inputs):
        seed = {"single": 0.0, "mf4": 0.0, "mf8": 0.0}[inp]
        vals = []
        for v in order:
            row = next((r for r in c2["rows"] if r["variant"] == v and r["input"] == inp), None)
            vals.append(row["mask_mAP50_95"] if row else np.nan)
        axes[0].bar(x + (k - 1) * width, vals, width, label=f"输入={inp}", color=["#4c72b0", "#dd8452", "#55a868"][k])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order, rotation=55, ha="right", fontsize=8)
    axes[0].set_ylabel("mask mAP50-95")
    axes[0].set_title("真实近黑（手机第2组）各变体的分割 mask mAP50-95（伪GT）")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # 右：xdark
    vals = []
    for v in order:
        row = next((r for r in xd["rows"] if r["variant"] == v), None)
        vals.append(row["mask_mAP50_95"] if row else np.nan)
    axes[1].bar(x, vals, color="#8c6bb1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=55, ha="right", fontsize=8)
    axes[1].set_ylabel("mask mAP50-95")
    axes[1].set_title("极暗合成 xdark（30 张，伪GT）各变体的分割 mask mAP50-95")
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(vals):
        axes[1].text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    out = os.path.join(BASE, "fig_ablation_seg.png")
    fig.savefig(out)
    plt.close(fig)
    print("[ok]", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
