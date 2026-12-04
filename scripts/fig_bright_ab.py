# -*- coding: utf-8 -*-
r"""亮度/近黑方案 A/B 的图：
  1) docs/fig_bright_case2_mf8.png  —— 手机 MF8：输入/基线/旧版(γ0.55)/新版(γ0.45)/新版+提亮/参考
  2) docs/fig_bright_xdark.png      —— 合成极暗：输入/基线/旧版/新版/新版+提亮/GT
  3) docs/fig_bright_summary.png    —— 跨数据集柱状（亮度/SSIM/PSNR/彩块）
"""
from __future__ import annotations

import csv
import os
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
OUT = os.path.join(ROOT, "demo_metrics", "cap_bright")
FIG = os.path.join(ROOT, "docs")
FONT = r"C:\Windows\Fonts\msyh.ttc"

VARIANTS = {
    "base": ["-m", "sice"],
    "old": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
            "--nb-strength", "fixed", "--dark-gamma", "0.55"],
    "r45f": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
             "--nb-strength", "fixed", "--dark-gamma", "0.45"],
    "r45fg": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
              "--nb-strength", "fixed", "--dark-gamma", "0.45", "--y-gain", "1.25"],
}


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def yellow(im: np.ndarray) -> float:
    y = cv2.cvtColor(im, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    return float(y.mean())


def run(src: str, tag: str, args: list[str]) -> np.ndarray:
    d = os.path.join(OUT, "_fig", tag)
    os.makedirs(d, exist_ok=True)
    for n in os.listdir(d):
        try:
            os.remove(os.path.join(d, n))
        except OSError:
            pass
    r = subprocess.run([PY, ENH, src, "-o", d] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-500:] + r.stderr[-500:])
    names = [n for n in os.listdir(d) if "_enhanced" in n]
    return imread(os.path.join(d, sorted(names, key=len)[0]))


def panel(name: str, sub: str, img: np.ndarray, w: int, scale: float = 1.0) -> np.ndarray:
    t = img.astype(np.float32) * scale if scale != 1.0 else img.astype(np.float32)
    t = np.clip(t, 0, 255).astype(np.uint8)
    h = int(round(t.shape[0] * w / t.shape[1]))
    t = cv2.resize(t, (w, h), interpolation=cv2.INTER_AREA)
    c = Image.new("RGB", (w, h + 52), (24, 24, 24))
    c.paste(Image.fromarray(t), (0, 52))
    dr = ImageDraw.Draw(c)
    dr.text((6, 4), name, font=ImageFont.truetype(FONT, 19), fill=(255, 235, 120))
    dr.text((6, 28), sub, font=ImageFont.truetype(FONT, 13), fill=(215, 215, 215))
    return np.array(c)


def strip(rows: list[list[np.ndarray]], out: str) -> None:
    h = max(t.shape[0] for r in rows for t in r)
    w = sum(t.shape[1] for t in rows[0]) + 8 * (len(rows[0]) + 1)
    sheet = np.full((h * len(rows) + 8 * (len(rows) + 1), w, 3), 20, np.uint8)
    y = 8
    for r in rows:
        x = 8
        for t in r:
            sheet[y:y + t.shape[0], x:x + t.shape[1]] = t
            x += t.shape[1] + 8
        y += h + 8
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(out)
    print("[ok]", out, sheet.shape)


def fig_case2() -> None:
    case = os.path.join(ROOT, "demo_phone", "case2")
    src = os.path.join(case, "mf8_8bit.png")
    ref = imread(os.path.join(case, "reference.png"))
    row = [panel("① MF8 输入", f"Y {yellow(imread(src)):.2f}", imread(src), 430, 6.0),
           panel("② 原版基线", "只跑 DCE-Net", run(src, "c2_base", VARIANTS["base"]), 430, 3.0),
           panel("③ 旧版 γ0.55", "改动前", run(src, "c2_old", VARIANTS["old"]), 430, 3.0),
           panel("④ 新版 γ0.45", "提亮" + "", run(src, "c2_r45f", VARIANTS["r45f"]), 430, 3.0),
           panel("⑤ 新版+提亮", "--y-gain 1.25", run(src, "c2_r45fg", VARIANTS["r45fg"]), 430, 3.0),
           panel("⑥ 正常光参考", f"Y {yellow(ref):.1f}", ref, 430, 1.0)]
    strip([row], os.path.join(FIG, "fig_bright_case2_mf8.png"))


def fig_xdark() -> None:
    d = os.path.join(ROOT, "demo_metrics", "_darkset5")
    name = "000000000009"
    src = os.path.join(d, "images", "xdark", name + ".jpg")
    gt = imread(os.path.join(d, "images", "orig", name + ".jpg"))
    row = [panel("① 合成极暗输入", f"Y {yellow(imread(src)):.2f}", imread(src), 430, 8.0),
           panel("② 原版基线", "只跑 DCE-Net", run(src, "xd_base", VARIANTS["base"]), 430, 2.0),
           panel("③ 旧版 γ0.55", "改动前", run(src, "xd_old", VARIANTS["old"]), 430, 2.0),
           panel("④ 新版 γ0.45", "提亮", run(src, "xd_r45f", VARIANTS["r45f"]), 430, 2.0),
           panel("⑤ 新版+提亮", "--y-gain 1.25", run(src, "xd_r45fg", VARIANTS["r45fg"]), 430, 2.0),
           panel("⑥ 正常光 GT", f"Y {yellow(gt):.1f}", gt, 430, 0.6)]
    strip([row], os.path.join(FIG, "fig_bright_xdark.png"))


def fig_summary() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rows = list(csv.DictReader(open(os.path.join(OUT, "cap_bright_metrics.csv"), encoding="utf-8-sig")))
    datasets = ["case2", "xdark", "darkset", "eval15"]
    variants = ["base", "old", "r45f", "r45fg"]
    labels = {"base": "原版基线", "old": "旧版 γ0.55", "r45f": "新版 γ0.45", "r45fg": "新版+提亮"}
    metrics = [("brightness", "亮度"), ("ssim", "SSIM"), ("psnr", "PSNR"), ("blob", "彩块%")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (key, title) in zip(axes.ravel(), metrics):
        x = np.arange(len(datasets))
        width = 0.2
        for j, v in enumerate(variants):
            vals = []
            for ds in datasets:
                xs = [float(r[key]) for r in rows
                      if r["dataset"] == ds and r["variant"] == v and abs(float(r[key])) > 0
                      and np.isfinite(float(r[key]))]
                vals.append(float(np.mean(xs)) if xs else 0.0)
            ax.bar(x + (j - 1.5) * width, vals, width, label=labels[v])
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_title(title)
        if key == "ssim":
            ax.set_ylim(0, 1)
        if key == "blob":
            ax.set_ylim(0, 80)
    axes[0][0].legend(fontsize=8)
    fig.suptitle("亮度/近黑方案 A/B：原版 vs 旧版(γ0.55) vs 新版(γ0.45) vs 新版+提亮")
    fig.tight_layout()
    out = os.path.join(FIG, "fig_bright_summary.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("[ok]", out)


def main() -> int:
    fig_case2()
    fig_xdark()
    fig_summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
