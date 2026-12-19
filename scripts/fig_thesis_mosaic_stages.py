# -*- coding: utf-8 -*-
r"""论文用图：暗部马赛克（台阶）产生的三个阶段
(a) 连续的真实亮度 + 传感器噪声（随机游走，不单调）
(b) 存成 8-bit 整数后被量化成阶梯（分段常函数）
(c) 被增强网络放大后，同一套台阶被拉开（台阶间距×9）

中间不写任何文字，只在每个子图下方标 a / b / c。
输出：docs\fig_mosaic_reason_abc.png 与 .pdf
"""
from __future__ import annotations

import os

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPRO = r"C:\Users\12983\Documents\repro"
OUT_PNG = os.path.join(REPRO, "docs", "fig_mosaic_reason_abc.png")
OUT_PDF = os.path.join(REPRO, "docs", "fig_mosaic_reason_abc.pdf")


def make_signal(n: int = 280, seed: int = 7) -> np.ndarray:
    """连续亮度：几个随机频率的正弦叠加 + 缓慢随机游走 + 传感器噪声（不单调）。"""
    rng = np.random.default_rng(seed)
    x = np.arange(n, dtype=np.float64) / n
    y = 2.9
    for _ in range(8):
        f = rng.uniform(0.7, 9.0)       # 整幅画面内 0.7~9 个起伏
        ph = rng.uniform(0, 2 * np.pi)
        y = y + rng.uniform(0.18, 0.55) * np.sin(2 * np.pi * f * x + ph)
    # 随机游走（低频漂移）
    steps = rng.normal(0, 0.07, n)
    y = y + np.cumsum(steps) * 0.8
    y = y - y.mean() + 3.0
    # 传感器噪声（高频小抖动）
    y = y + rng.normal(0, 0.20, n)
    # 压到 8-bit 暗部常见范围（约 1~5 级）
    y = np.clip(y, 1.05, 5.45)
    return y


def main() -> None:
    n = 280
    y_cont = make_signal(n, seed=11)
    y_q = np.rint(y_cont).astype(np.int32)       # 量化到整数（8-bit）
    gain = 9                                      # 增强网络把暗部放大约 9 倍
    y_amp = y_q * gain
    x = np.arange(n)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
    })

    fig, axes = plt.subplots(3, 1, figsize=(9.2, 7.6), sharex=True)
    titles = []  # 中间不写文字
    for ax, yy, draw, ylim in (
        (axes[0], y_cont, "default", (0.4, 6.0)),
        (axes[1], y_q, "steps-mid", (-0.2, 6.2)),
        (axes[2], y_amp, "steps-mid", (-2, 52)),
    ):
        if draw == "steps-mid":
            ax.step(x, yy, where="mid", color="#1f6fd0", lw=1.35, solid_joinstyle="round")
        else:
            ax.plot(x, yy, color="#1f6fd0", lw=1.35)
        ax.set_xlim(0, n - 1)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#cfcfcf", lw=0.6, alpha=0.9)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_color("#3a3a3a")
            s.set_linewidth(0.9)
        ax.tick_params(axis="y", labelsize=9, length=3, color="#3a3a3a")
        ax.tick_params(axis="x", bottom=False, labelbottom=False)

    # a / b / c 标签：居中放在每个子图下方
    for ax, tag in zip(axes, ("a", "b", "c")):
        ax.text(0.5, -0.14, tag, transform=ax.transAxes, ha="center", va="top",
                fontsize=15, fontweight="bold", color="#111111")

    fig.subplots_adjust(left=0.075, right=0.985, top=0.985, bottom=0.075, hspace=0.42)
    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PDF)
    print("[ok]", OUT_PNG, OUT_PDF)
    print("levels:", {int(v): int((y_q == v).sum()) for v in np.unique(y_q)})


if __name__ == "__main__":
    main()
