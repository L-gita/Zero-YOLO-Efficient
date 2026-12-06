# -*- coding: utf-8 -*-
r"""近黑分支：BT.601 luma 统一 + 抬亮倍率上限（gain_cap=8）前后对比。

输入（已由 enhance.py 生成）：
  demo_metrics\nb_unify\before\*_enhanced.png   （改前：mean(RGB) 亮度 + 无倍率上限）
  demo_metrics\nb_unify\after\*_enhanced.png    （改后：BT.601 luma + 抬亮上限 8×）
输出：
  demo_metrics\nb_unify\compare.csv / .md
  docs\fig_nb_unify_before_after.png
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

OUT = os.path.join(ROOT, "demo_metrics", "nb_unify")
FIG = os.path.join(ROOT, "docs", "fig_nb_unify_before_after.png")

CASES = [
    ("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png"),
     None),
    ("mf8", os.path.join(ROOT, "demo_phone", "case2", "mf8_8bit.png"), None),
    ("493", os.path.join(ROOT, "lol_test", "eval15", "low", "493.png"),
     os.path.join(ROOT, "lol_test", "eval15", "high", "493.png")),
]


def imread(p):
    if not os.path.isfile(p):
        raise SystemExit("缺文件: " + p)
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("读不了: " + p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def stats(img, gt=None):
    u8 = np.ascontiguousarray(img, np.uint8)
    y = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    d = dict(
        bright=float(y.mean()),
        p5=float(np.percentile(y, 5)),
        p25=float(np.percentile(y, 25)),
        p50=float(np.percentile(y, 50)),
        p95=float(np.percentile(y, 95)),
        chroma=ML.chroma_noise_global(u8),
        blob=ML.colored_blob_share(u8),
        pe_a=ML.artificial_edges(u8),
        pe_b=ML.artificial_edges(u8, dc=6.0, dy=3.0),
        levels=int(len(np.unique(y))),
    )
    if gt is not None:
        d["psnr"] = ML.psnr(u8, gt)
        d["ssim"] = ML.ssim_rgb(u8, gt)
    return d


def main():
    rows = []
    panels = []
    for name, low_path, gt_path in CASES:
        low = imread(low_path)
        gt = imread(gt_path) if gt_path else None
        bf = imread(os.path.join(OUT, "before", os.path.basename(low_path).rsplit(".", 1)[0] + "_enhanced.png"))
        af = imread(os.path.join(OUT, "after", os.path.basename(low_path).rsplit(".", 1)[0] + "_enhanced.png"))
        if gt is not None and gt.shape[:2] != af.shape[:2]:
            gt = cv2.resize(gt, (af.shape[1], af.shape[0]), interpolation=cv2.INTER_AREA)
        s_low, s_bf, s_af = stats(low, gt), stats(bf, gt), stats(af, gt)
        for k in s_bf:
            if k in ("psnr", "ssim"):
                rows.append(dict(case=name, metric=k, low=s_low[k], before=s_bf[k], after=s_af[k]))
            else:
                rows.append(dict(case=name, metric=k, low=s_low[k], before=s_bf[k], after=s_af[k]))
        panels.append((name, low, bf, af, s_bf, s_af))

    os.makedirs(OUT, exist_ok=True)
    csvp = os.path.join(OUT, "compare.csv")
    with open(csvp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "metric", "low", "before", "after"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})

    # markdown 表
    lines = ["# 近黑分支：BT.601 luma 统一 + 抬亮上限 8× 前后对比", "",
             "口径：亮度分位数与色噪/彩块/伪边均按 `scripts/metrics_bib`（BT.601 Y′）。", ""]
    for name, _, _, _, s_bf, s_af in panels:
        lines += [f"## {name}", "", "| 指标 | 改前 | 改后 |", "|---|---|---|"]
        for k, lbl in [("bright", "亮度均值"), ("p5", "p5（黑位）"), ("p25", "p25"), ("p50", "p50（中位）"),
                       ("p95", "p95"), ("levels", "灰阶数"), ("chroma", "色度噪声"), ("blob", "彩色块 %"),
                       ("pe_a", "伪边缘A"), ("pe_b", "伪边缘B"), ("psnr", "PSNR vs GT"), ("ssim", "SSIM vs GT")]:
            if k in s_bf:
                lines.append(f"| {lbl} | {s_bf[k]:.3f} | {s_af[k]:.3f} |")
        lines.append("")
    with open(os.path.join(OUT, "compare.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    # 图：3 行（每图）× 3 列（低照 / 改前 / 改后）
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
    cw, ch = 620, 0
    tiles = []
    for name, low, bf, af, s_bf, s_af in panels:
        for tag, img in ((f"{name} · 输入", low), (f"{name} · 改前", bf), (f"{name} · 改后", af)):
            t = cv2.resize(img, (cw, int(img.shape[0] * cw / img.shape[1])), interpolation=cv2.INTER_AREA)
            cv2.putText(t, tag, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        tiles.append([cv2.resize(img, (cw, int(img.shape[0] * cw / img.shape[1])), interpolation=cv2.INTER_AREA)
                      for img in (low, bf, af)])
    ch = max(t.shape[0] for row in tiles for t in row)
    sheet = np.full((len(tiles) * (ch + 30) + 10, 3 * (cw + 8) + 8, 3), 24, np.uint8)
    pil = Image.fromarray(sheet)
    dr = ImageDraw.Draw(pil)
    for i, row in enumerate(tiles):
        y = 10 + i * (ch + 30)
        for j, t in enumerate(row):
            x = 8 + j * (cw + 8)
            sheet[y + 26:y + 26 + t.shape[0], x:x + cw] = t
            name = CASES[i][0]
            labels = [f"{name} · 低照输入", f"{name} · 改前", f"{name} · 改后"]
            dr.text((x + 6, y + 2), labels[j], font=font, fill=(255, 226, 140))
    sheet = np.array(pil)
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(FIG)
    print("[ok]", csvp)
    print("[ok]", FIG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
