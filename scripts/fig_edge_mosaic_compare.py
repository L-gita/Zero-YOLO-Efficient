# -*- coding: utf-8 -*-
r"""五列对比图（PIL 绘制，支持中文）：原版 / 去马赛克最终版 / 仅边缘增强 / 带边缘损失的去马赛克版 / 正常光GT。

用法：python scripts\fig_edge_mosaic_compare.py
输出：docs\fig_edge_mosaic_compare.png
"""
from __future__ import annotations

import csv
import io
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
EM = os.path.join(ROOT, "demo_metrics", "_edge_mosaic")
CSVP = os.path.join(EM, "edge_mosaic_metrics.csv")
FIG = os.path.join(ROOT, "docs", "fig_edge_mosaic_compare.png")

ROW_SPECS = [
    ("eval15", "1", "eval15 / 1（书柜）"),
    ("eval15", "493", "eval15 / 493（玩偶+色卡）"),
    ("eval15", "748", "eval15 / 748（游泳馆）"),
    ("eval15", "23", "eval15 / 23（储物间）"),
    ("darkset", "000000000009", "合成暗光 / COCO-9（便当）"),
    ("darkset", "000000000030", "合成暗光 / COCO-30（花瓶）"),
    ("xdark", "000000000009", "极暗 xdark / COCO-9（便当）"),
]
VARIANTS = [("base", "原版基线"), ("final", "去马赛克最终版"), ("edge", "仅边缘增强"), ("edge_final", "带边缘损失的去马赛克版")]
CELL_W = 268
PAD = 8
HEAD = 26

FONT = None
for cand in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.isfile(cand):
        FONT = cand
        break


def font(size: int) -> ImageFont.FreeTypeFont:
    if FONT:
        return ImageFont.truetype(FONT, size)
    return ImageFont.load_default()


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def find_variant(ds: str, var: str, stem: str) -> str | None:
    d = os.path.join(EM, {"eval15": "eval15", "darkset": "darkset", "xdark": "xdark"}[ds], var)
    for cand in (stem + "_enhanced.png", stem + "_enhanced.jpg"):
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            return p
    return None


def find_gt(ds: str, stem: str) -> str | None:
    if ds == "eval15":
        cands = [os.path.join(ROOT, "lol_test", "eval15", "high", stem + ".png")]
    else:
        cands = [os.path.join(r"C:\Users\12983\Documents\yolov8seg\data\darkset\images\orig", stem + ext) for ext in (".jpg", ".png")]
    for p in cands:
        if os.path.isfile(p):
            return p
    return None


def panel(path: str, text: str, w: int) -> Image.Image:
    a = imread(path)
    h, iw = a.shape[:2]
    nh = int(round(h * w / iw))
    a = cv2.resize(a, (w, nh), interpolation=cv2.INTER_AREA)
    im = Image.fromarray(a).convert("RGB")
    tile = Image.new("RGB", (w, nh + HEAD), (26, 26, 26))
    tile.paste(im, (0, HEAD))
    d = ImageDraw.Draw(tile)
    d.text((4, 3), text, font=font(13), fill=(255, 255, 255))
    return tile


def main() -> int:
    rows = list(csv.DictReader(io.open(CSVP, encoding="utf-8-sig")))
    idx = {(r["dataset"], r["image"]): r } if False else {(r["dataset"], r["image"]): r for r in rows}
    tiles = []
    for ds, img, shown in ROW_SPECS:
        rec = idx.get((ds, img))
        if rec is None:
            print("[skip] no row", ds, img)
            continue
        panels = []
        for var, vname in VARIANTS:
            p = find_variant(ds, var, img)
            if p is None:
                panels = []
                break
            panels.append(panel(p, f"{vname}  PSNR {float(rec[var + '.psnr']):.2f}", CELL_W))
        gt = find_gt(ds, img)
        if panels and gt:
            panels.append(panel(gt, "正常光 GT", CELL_W))
        if len(panels) == 5:
            tiles.append((shown, panels))
        else:
            print("[skip] incomplete", ds, img, len(panels))

    if not tiles:
        raise SystemExit("没有可画的图")
    row_h = max(p.height for _, ps in tiles for p in ps) + 24
    width = 5 * (CELL_W + PAD) + PAD
    canvas = Image.new("RGB", (width, len(tiles) * (row_h + PAD) + PAD), (32, 32, 32))
    y = PAD
    for shown, panels in tiles:
        d = ImageDraw.Draw(canvas)
        d.text((PAD, y + 2), shown, font=font(15), fill=(255, 210, 120))
        x = PAD
        for p in panels:
            canvas.paste(p, (x, y + 24))
            x += CELL_W + PAD
        y += row_h + PAD
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    canvas.save(FIG)
    print("[ok]", FIG, canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
