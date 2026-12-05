# -*- coding: utf-8 -*-
r"""用一张示意图讲清"色度噪声"：亮度/色度怎么分、为什么要减模糊、std 是什么。

输出：docs/fig_chroma_noise_explain.png
"""
from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOCS = r"C:\Users\12983\Documents\repro\docs"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(0)


def smooth_patch(n=96):
    """模拟一块"墙面"：亮度平滑过渡 + 一点点纹理。"""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    base = 120 + 30 * (xx / n) + 10 * np.sin(yy / 9.0)
    return base


def main() -> int:
    n = 96
    base = smooth_patch(n)

    # 干净图：只有亮度变化，色度恒定（Cb=Cr=128）
    y_clean = base
    cb_clean = np.full((n, n), 128.0, np.float32)
    cr_clean = np.full((n, n), 128.0, np.float32)

    # 脏图：色度上撒 ±6 量级的彩色噪点（模拟传感器色噪）
    cb_noisy = cb_clean + rng.normal(0, 6.0, (n, n)).astype(np.float32)
    cr_noisy = cr_clean + rng.normal(0, 6.0, (n, n)).astype(np.float32)

    def to_rgb(y, cb, cr):
        ycc = np.dstack([y, cr, cb]).astype(np.uint8)  # OpenCV: YCrCb 顺序 Y, Cr, Cb
        return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)

    clean_rgb = to_rgb(y_clean, cb_clean, cr_clean)
    noisy_rgb = to_rgb(y_clean, cb_noisy, cr_noisy)

    # 高频残差：Cb 减去 σ=1.5 的高斯模糊
    cb_blur = cv2.GaussianBlur(cb_noisy, (0, 0), 1.5)
    cb_hi = cb_noisy - cb_blur
    noise_level = float(np.std(cb_hi))

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.6), dpi=140)
    fig.suptitle("“色度噪声”到底是什么：把颜色拆成 Y(亮度) + Cb/Cr(两个颜色坐标)，"
                 "再量颜色坐标的“抖动幅度”", fontsize=14.5, y=0.99)

    ax = axes[0][0]
    ax.imshow(clean_rgb)
    ax.set_title("① 干净的“墙面”\n亮度有渐变，颜色是均匀的", fontsize=11)
    ax.axis("off")

    ax = axes[0][1]
    ax.imshow(noisy_rgb)
    ax.set_title("② 真实/暗光下拍出来\n颜色上多了随机的红绿斑点", fontsize=11)
    ax.axis("off")

    ax = axes[0][2]
    im = ax.imshow(cb_noisy, cmap="RdBu_r", vmin=112, vmax=144)
    ax.set_title("③ 只看 Cb 这个“颜色坐标”\n斑点 = 数值在 128 附近乱跳", fontsize=11)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[1][0]
    im = ax.imshow(cb_blur, cmap="RdBu_r", vmin=112, vmax=144)
    ax.set_title("④ 对 Cb 做一次模糊\n= 抹掉快变化，只剩慢变化（光照/物体本身的颜色）", fontsize=11)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[1][1]
    im = ax.imshow(cb_hi, cmap="RdBu_r", vmin=-18, vmax=18)
    ax.set_title("⑤ 原始 Cb − 模糊后的 Cb = 高频残差\n这里面几乎只剩下“彩色噪点”", fontsize=11)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    ax = axes[1][2]
    ax.hist(cb_hi.ravel(), bins=40, color="#5c6bc0", edgecolor="white")
    ax.axvline(0, color="#333", lw=1)
    ax.set_title(f"⑥ 量这个残差“抖得有多厉害”= 标准差\n本例 σ = {noise_level:.2f}（单位：0~255 的颜色刻度）",
                 fontsize=11)
    ax.set_xlabel("Cb 残差（灰阶）")
    ax.set_ylabel("像素数")
    ax.grid(alpha=0.25)

    fig.text(0.5, 0.015,
             "我们的 chroma_noise = (std(Cb残差) + std(Cr残差)) / 2。"
             "判读：<0.3 基本看不见；1~3 细看有彩点；>5 肉眼明显红绿斑。它只量“颜色抖动”，不惩罚亮度/纹理。",
             ha="center", fontsize=10.2, color="#37474f")
    fig.tight_layout(rect=[0, 0.045, 1, 0.955])
    out = os.path.join(DOCS, "fig_chroma_noise_explain.png")
    fig.savefig(out, facecolor="white")
    print("[ok]", out, f"σ={noise_level:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
