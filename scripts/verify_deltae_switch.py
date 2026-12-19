# -*- coding: utf-8 -*-
r"""切换 ΔE00 色噪口径后，默认(常规分支)色度平滑强度变化对输出的影响。

对比：切换前默认输出（_bench_lit\ev15\final、_bench_lit\lime\final，旧灰阶分档）
      vs 切换后默认输出（_deltae_switch\ev15、_deltae_switch\lime，ΔE00 分档）。
指标：ΔE00 色噪、旧灰阶色噪（对照）、PSNR(Y)/SSIM(Y)（仅 eval15 有 GT）、
      以及输出逐像素平均绝对差 |new-old|。
"""
from __future__ import annotations

import csv
import json
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

OUT = os.path.join(ROOT, "demo_metrics", "_deltae_switch")
BENCH = os.path.join(ROOT, "demo_metrics", "_bench_lit")


def rd(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def find(d, stem):
    for ext in (".png", ".jpg"):
        for suf in ("_enhanced", "_enhanced16", ""):
            p = os.path.join(d, stem + suf + ext)
            if os.path.isfile(p):
                return p
    return None


def ycc(u8):
    y = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    c = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    return y, c[..., 1], c[..., 2]


def y_psnr_ssim(a, b):
    ya, yb = ycc(a)[0], ycc(b)[0]
    mse = float(np.mean((ya - yb) ** 2))
    psnr = 10 * np.log10(255.0 * 255.0 / max(mse, 1e-12))
    ssim = ML.ssim_rgb(a, b)
    # Y-only SSIM: 用 metrics_lib 的实现对 1 通道图不做支持，这里用 RGB SSIM 为主
    return psnr, ssim


def main():
    rows = []
    # eval15
    low_d = os.path.join(ROOT, "lol_test", "eval15", "low")
    high_d = os.path.join(ROOT, "lol_test", "eval15", "high")
    for f in sorted(os.listdir(low_d)):
        if not f.endswith(".png"):
            continue
        stem = f[:-4]
        oldp = find(os.path.join(BENCH, "ev15", "final"), stem)
        newp = find(os.path.join(OUT, "ev15"), stem)
        gp = os.path.join(high_d, f)
        if not (oldp and newp and os.path.exists(gp)):
            continue
        old, new, gt = rd(oldp), rd(newp), rd(gp)
        po, so = y_psnr_ssim(old, gt)
        pn, sn = y_psnr_ssim(new, gt)
        rows.append(dict(dataset="eval15", file=stem,
                         de_old=round(ML.chroma_noise_deltaE(old), 4), de_new=round(ML.chroma_noise_deltaE(new), 4),
                         gray_old=round(float(ML.chroma_noise_global(old)), 4), gray_new=round(float(ML.chroma_noise_global(new)), 4),
                         psnr_old=round(po, 4), psnr_new=round(pn, 4), ssim_old=round(so, 4), ssim_new=round(sn, 4),
                         mad=round(float(np.mean(np.abs(new.astype(np.float32) - old.astype(np.float32)))), 4)))
    # LIME
    for f in sorted(os.listdir(os.path.join(ROOT, "低照图库", "02_LIME"))):
        if not f.lower().endswith(".bmp"):
            continue
        stem = f[:-4]
        oldp = find(os.path.join(BENCH, "lime", "final"), stem)
        newp = find(os.path.join(OUT, "lime"), stem)
        if not (oldp and newp):
            continue
        old, new = rd(oldp), rd(newp)
        rows.append(dict(dataset="lime", file=stem,
                         de_old=round(ML.chroma_noise_deltaE(old), 4), de_new=round(ML.chroma_noise_deltaE(new), 4),
                         gray_old=round(float(ML.chroma_noise_global(old)), 4), gray_new=round(float(ML.chroma_noise_global(new)), 4),
                         psnr_old="", psnr_new="", ssim_old="", ssim_new="",
                         mad=round(float(np.mean(np.abs(new.astype(np.float32) - old.astype(np.float32)))), 4)))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "switch_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("file                ΔE00old→new       grayOld→new        PSNR(Y) old→new    SSIM old→new     MAD")
    for r in rows:
        print(f"{r['dataset']}/{r['file']:8s} {r['de_old']:.3f}→{r['de_new']:.3f}   {r['gray_old']:.3f}→{r['gray_new']:.3f}   "
              f"{r['psnr_old']}→{r['psnr_new']}    {r['ssim_old']}→{r['ssim_new']}   {r['mad']:.3f}")
    for ds in ("eval15", "lime"):
        rr = [r for r in rows if r["dataset"] == ds]
        if not rr:
            continue
        print(f"== {ds} n={len(rr)}: ΔE00 mean {np.mean([r['de_old'] for r in rr]):.3f}→{np.mean([r['de_new'] for r in rr]):.3f}; "
              f"gray mean {np.mean([r['gray_old'] for r in rr]):.3f}→{np.mean([r['gray_new'] for r in rr]):.3f}; MAD mean {np.mean([r['mad'] for r in rr]):.3f}")
        if ds == "eval15":
            print(f"   PSNR(Y) mean {np.mean([r['psnr_old'] for r in rr]):.3f}→{np.mean([r['psnr_new'] for r in rr]):.3f}; "
                  f"SSIM(RGB) mean {np.mean([r['ssim_old'] for r in rr]):.4f}→{np.mean([r['ssim_new'] for r in rr]):.4f}")
    json.dump(rows, open(os.path.join(OUT, "switch_metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[ok]", OUT)


if __name__ == "__main__":
    main()
