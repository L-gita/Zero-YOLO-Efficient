# -*- coding: utf-8 -*-
r"""出图：① 近黑图变脏后的 mask mAP 与指标对比；② 一组的四联视觉对比。

读 demo_metrics\_darkset8\summary.json
出 docs\fig_dirty_xdark_metrics.png、docs\fig_dirty_xdark_visual.png
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\12983\Documents\repro")
OUT = ROOT / "demo_metrics" / "_darkset8"
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "scripts"))

for f in glob.glob(r"C:\Windows\Fonts\msyh*.ttc"):
    try:
        font_manager.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
LEVELS = [("lv00", "现有近黑图\n(色噪0.17)"), ("lv04", "变脏一档\n(色噪0.25)", ), ("lv08", "变脏两档\n(色噪0.26)")]


def imread(p) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def panel_metrics(data: dict) -> None:
    seg = {r["variant"]: r for r in data["seg"]}
    met = {m["variant"]: m for m in data["metrics"]}
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), constrained_layout=True)
    fig.suptitle("近黑图做得更脏之后：最终版 vs 原版的 mask mAP 与指标（30 张 COCO 场景，yolov8s-seg）", fontsize=15)

    ax = axes[0][0]
    x = np.arange(3)
    w = 0.26
    for i, (tag, color, label) in enumerate([("", "#b0b0b0", "低照输入"), ("_base", "#3b6fd4", "原版基线"), ("_final", "#d9622b", "去噪最终版")]):
        vals = [seg[f"{lv}{tag}"]["mask50"] for lv, _ in LEVELS]
        b = ax.bar(x + (i - 1) * w, vals, w, color=color, label=label)
        ax.bar_label(b, fmt="%.4f", fontsize=8)
    ax.set_xticks(x, [n for _, n in LEVELS])
    ax.set_ylabel("mask mAP50")
    ax.set_title("① 实例分割 mask mAP50（越高越好）")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[0][1]
    for i, (tag, color, label) in enumerate([("", "#b0b0b0", "低照输入"), ("_base", "#3b6fd4", "原版基线"), ("_final", "#d9622b", "去噪最终版")]):
        vals = [met[f"{lv}{tag}"]["chroma"] for lv, _ in LEVELS]
        b = ax.bar(x + (i - 1) * w, vals, w, color=color, label=label)
        ax.bar_label(b, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, [n for _, n in LEVELS])
    ax.set_ylabel("色度噪声（越小越干净）")
    ax.set_title("② 色度噪声（越低越干净）")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1][0]
    for i, (tag, color, label) in enumerate([("_base", "#3b6fd4", "原版基线"), ("_final", "#d9622b", "去噪最终版")]):
        vals = [met[f"{lv}{tag}"]["pe_a"] for lv, _ in LEVELS]
        b = ax.bar(x + (i - 0.5) * 0.34, vals, 0.34, color=color, label=label)
        ax.bar_label(b, fmt="%.1f", fontsize=8)
    ax.set_xticks(x, [n for _, n in LEVELS])
    ax.set_ylabel("伪边缘（每 10 万像素）")
    ax.set_title("③ 伪边缘密度（越低越干净）")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1][1]
    ax.axis("off")
    rows = [["版本", "mask50", "mask50-95", "色噪", "伪边缘", "彩色块%"]]
    for lv, _ in LEVELS:
        for tag, name in (("", "输入"), ("_base", "原版"), ("_final", "最终版")):
            v = f"{lv}{tag}"
            rows.append([f"{lv}{'/' + name if name != '输入' else ''}", f"{seg[v]['mask50']:.4f}",
                         f"{seg[v]['mask5095']:.4f}", f"{met[v]['chroma']:.2f}", f"{met[v]['pe_a']:.1f}",
                         f"{met[v]['blob']:.1f}"])
    tb = ax.table(cellText=rows, loc="center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    tb.scale(1.0, 1.35)
    for j in range(6):
        tb[0, j].set_facecolor("#e8eef7")
    ax.set_title("④ 明细表", pad=2)

    p = DOCS / "fig_dirty_xdark_metrics.png"
    fig.savefig(p, dpi=160, facecolor="white")
    print("[ok]", p)


def label(img: np.ndarray, text: str) -> np.ndarray:
    pil = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(pil)
    f = ImageFont.truetype(FONT_B, 20)
    d.text((8, 6), text, font=f, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
    return np.array(pil)


def panel_visual(data: dict, stem: str = "000000000009") -> None:
    f_t = ImageFont.truetype(FONT_B, 22)
    f_l = ImageFont.truetype(FONT, 16)
    cols = [("lv00", "现有近黑图"), ("lv04", "变脏一档"), ("lv08", "变脏两档")]
    variants = [("", "脏输入"), ("_base", "原版基线"), ("_final", "去噪最终版")]
    cell_w = 560
    rows = []
    for lv, lvname in cols:
        row = []
        for tag, vname in variants:
            p = OUT / "images" / f"{lv}{tag}" / (stem + ("_enhanced" if tag else "") + ".jpg")
            if not p.is_file():
                p = next((OUT / "images" / f"{lv}{tag}").glob(stem + "*"))
            img = imread(p)
            h, w = img.shape[:2]
            img = cv2.resize(img, (cell_w, int(round(h * cell_w / w))), interpolation=cv2.INTER_AREA)
            row.append(label(img, f"{lvname}·{vname}"))
        gt = imread(OUT / "images" / "orig" / (stem + ".jpg"))
        h, w = gt.shape[:2]
        gt = cv2.resize(gt, (cell_w, int(round(h * cell_w / w))), interpolation=cv2.INTER_AREA)
        row.append(label(gt, "正常光 GT"))
        rows.append((lvname, row))
    ch = max(r[0].shape[0] for _, r in rows)
    W = 4 * (cell_w + 8) + 8
    H = len(rows) * (ch + 8) + 8
    canvas = np.full((H, W, 3), 30, np.uint8)
    y = 8
    for _, row in rows:
        x = 8
        for im in row:
            canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
            x += cell_w + 8
        y += ch + 8
    p = DOCS / "fig_dirty_xdark_visual.png"
    cv2.imencode(".png", cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))[1].tofile(str(p))
    print("[ok]", p)


def main() -> int:
    data = json.load(open(OUT / "summary.json", encoding="utf-8"))
    panel_metrics(data)
    panel_visual(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
