# -*- coding: utf-8 -*-
r"""核对：我们复现的四个损失（= Zero-DCE 官方仓库实现）vs 论文 (CVPR 2020, arXiv:2001.06826) 公式。

同一个随机张量上，同时算「论文公式版（严格按式 4~7，边界只算存在的邻居）」与
「代码版（Myloss.py 原样，CPU 复刻，因为 Myloss 的 L_spa 用了 .cuda()）」，
输出数值对照。仅用于说明差异，不参与训练。
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "Zero-DCE", "Zero-DCE_code"))


def pool4(x):   # mean over RGB -> 4x4 avg pool
    return F.avg_pool2d(x.mean(1, keepdim=True), 4)


def paper_spa(org, enh):
    """论文 (4): 1/K Σ_i Σ_{j∈Ω(i)} (|Y_i−Y_j| − |I_i−I_j|)², 四邻域, 只算存在的邻居。"""
    o, e = pool4(org), pool4(enh)
    b, _, h, w = e.shape
    k = h * w
    total = 0.0
    # 左右：沿 W 方向做差（每条差都对应一个存在的邻居）
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys = slice(max(dy, 0), h + min(dy, 0)); yt = slice(max(-dy, 0), h + min(-dy, 0))
        xs = slice(max(dx, 0), w + min(dx, 0)); xt = slice(max(-dx, 0), w + min(-dx, 0))
        do = o[:, :, ys, xs] - o[:, :, yt, xt]
        de = e[:, :, ys, xs] - e[:, :, yt, xt]
        total = total + ((de.abs() - do.abs()) ** 2).sum()
    return total / (k * b)


def code_spa(org, enh):
    """Myloss.L_spa 原样（CPU 复刻）：无 abs；4 个方向 conv(padding=1) 零填充；mean over batch*region。"""
    o, e = pool4(org), pool4(enh)
    kl = torch.tensor([[0., 0., 0.], [-1., 1., 0.], [0., 0., 0.]]).view(1, 1, 3, 3)
    kr = torch.tensor([[0., 0., 0.], [0., 1., -1.], [0., 0., 0.]]).view(1, 1, 3, 3)
    ku = torch.tensor([[0., -1., 0.], [0., 1., 0.], [0., 0., 0.]]).view(1, 1, 3, 3)
    kd = torch.tensor([[0., 0., 0.], [0., 1., 0.], [0., -1., 0.]]).view(1, 1, 3, 3)
    E = 0
    for kk in (kl, kr, ku, kd):
        E = E + (F.conv2d(o, kk, padding=1) - F.conv2d(e, kk, padding=1)) ** 2
    return E.mean()


def spa_nopad_noabs(org, enh):
    """只去掉边界零填充（仍无 abs）：把越界方向从 4 个方向的和里去掉，再 /K。"""
    o, e = pool4(org), pool4(enh)
    b, _, h, w = e.shape
    k = h * w
    total = 0.0
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys = slice(max(dy, 0), h + min(dy, 0)); yt = slice(max(-dy, 0), h + min(-dy, 0))
        xs = slice(max(dx, 0), w + min(dx, 0)); xt = slice(max(-dx, 0), w + min(-dx, 0))
        total = total + (((e[:, :, ys, xs] - e[:, :, yt, xt]) - (o[:, :, ys, xs] - o[:, :, yt, xt])) ** 2).sum()
    return total / (k * b)


def paper_exp(enh):
    y = F.avg_pool2d(enh.mean(1, keepdim=True), 16)
    return (y - 0.6).abs().mean()


def code_exp(enh):
    y = F.avg_pool2d(enh.mean(1, keepdim=True), 16)
    return ((y - 0.6) ** 2).mean()


def paper_col(enh):
    m = enh.mean((2, 3), keepdim=True)
    mr, mg, mb = m[:, 0:1], m[:, 1:2], m[:, 2:3]
    return ((mr - mg) ** 2 + (mr - mb) ** 2 + (mb - mg) ** 2).mean()


def code_col(enh):
    m = enh.mean((2, 3), keepdim=True)
    mr, mg, mb = m[:, 0:1], m[:, 1:2], m[:, 2:3]
    drg, drb, dgb = (mr - mg) ** 2, (mr - mb) ** 2, (mb - mg) ** 2
    return ((drg ** 2 + drb ** 2 + dgb ** 2) ** 0.5).mean()


def paper_tv(a, n_iter=8):
    """论文 (7): 1/N Σ_n Σ_c (|∇xA|+|∇yA|)²；A=[B,3N,H,W]。"""
    b, c, h, w = a.shape
    per = c // n_iter
    total = 0.0
    for n in range(n_iter):
        an = a[:, n * per:(n + 1) * per]
        gx = an[:, :, 1:, :] - an[:, :, :-1, :]
        gy = an[:, :, :, 1:] - an[:, :, :, :-1]
        gx = gx[:, :, :, :-1]; gy = gy[:, :, :-1, :]
        total = total + ((gx.abs() + gy.abs()) ** 2).mean(dim=(0, 2, 3)).sum()
    return total / n_iter / b


def code_tv(a):
    """Myloss.L_TV 原样：2*(Σ(Δx²)/((H-1)W) + Σ(Δy²)/(H(W-1)))/batch。"""
    b, c, h, w = a.shape
    htv = ((a[:, :, 1:, :] - a[:, :, :h - 1, :]) ** 2).sum()
    wtv = ((a[:, :, :, 1:] - a[:, :, :, :w - 1]) ** 2).sum()
    return 2 * (htv / ((h - 1) * w) + wtv / (h * (w - 1))) / b


def main():
    torch.manual_seed(0)
    B, H, W = 2, 64, 64
    org = torch.rand(B, 3, H, W) * 0.25 + 0.02
    enh = torch.rand(B, 3, H, W) * 0.5 + 0.35
    A = torch.rand(B, 24, H, W)
    enh_mono = torch.clamp(2.5 * org, 0, 1)
    rows = [
        ("L_spa (普通随机对)", paper_spa(org, enh).item(), code_spa(org, enh).item(), spa_nopad_noabs(org, enh).item()),
        ("L_spa (单调变亮 enh=2.5·org)", paper_spa(org, enh_mono).item(), code_spa(org, enh_mono).item(), spa_nopad_noabs(org, enh_mono).item()),
    ]
    print("== 论文公式版 vs 代码版（同一个张量） ==")
    print(f"{'项':30s} {'论文':>12s} {'代码':>12s} {'比值 code/paper':>16s}")
    for name, p, c, _ in rows:
        print(f"{name:30s} {p:12.6f} {c:12.6f} {c/p:16.2f}")
    print(f"{'L_exp (论文L1/代码L2)':30s} {paper_exp(enh):12.6f} {code_exp(enh):12.6f} {code_exp(enh)/paper_exp(enh):16.4f}")
    print(f"{'L_col (论文ΣΔ²/代码√ΣΔ⁴)':30s} {paper_col(enh):12.6f} {code_col(enh):12.6f} {code_col(enh)/paper_col(enh):16.4f}")
    print(f"{'L_tv (论文/代码)':30s} {paper_tv(A):12.6f} {code_tv(A):12.6f} {code_tv(A)/paper_tv(A):16.2f}")
    print()
    print("== L_spa 差异拆解（随机对） ==")
    print(f"  论文（abs + 只算存在的邻居）          = {paper_spa(org, enh):.6f}")
    print(f"  去掉边界零填充（无abs + 只算存在的邻居）= {spa_nopad_noabs(org, enh):.6f}")
    print(f"  代码（无abs + 零填充边界，Myloss 原样）  = {code_spa(org, enh):.6f}")
    print()
    print("== 训练脚本里的权重（lowlight_train.py:71/73/75/77） ==")
    print("  Loss_TV = 200*L_TV(A)     论文 W_tvA = 20   -> 代码 10×")
    print("  loss_spa = 1*mean(L_spa)   论文 1")
    print("  loss_col = 5*mean(L_color) 论文 W_col = 0.5 -> 代码 10×")
    print("  loss_exp = 10*mean(L_exp)  论文 1          -> 代码 10×")


if __name__ == "__main__":
    main()
