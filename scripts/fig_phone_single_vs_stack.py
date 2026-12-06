# -*- coding: utf-8 -*-
r"""手机两轮：单帧 vs 多帧叠加，各自 原图 / 基线 / 常规 / 近黑 四列。

输出：docs/fig_phone_single_vs_stack.png
"""
from __future__ import annotations

import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
DOCS = os.path.join(ROOT, "docs")
FONT = r"C:\Windows\Fonts\msyh.ttc"
CELL = 300
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def cell(path: str, label: str) -> np.ndarray:
    img = imread(path)
    h, w = img.shape[:2]
    nh = int(round(h * CELL / w))
    t = cv2.resize(img, (CELL, nh), interpolation=cv2.INTER_AREA)
    c = Image.new("RGB", (CELL, nh + 30), (18, 18, 18))
    c.paste(Image.fromarray(t), (0, 30))
    ImageDraw.Draw(c).text((6, 4), label, font=ImageFont.truetype(FONT, 15), fill=(238, 238, 238))
    return np.array(c)


def row(round_tag: str, single: list[str], stack: list[str], labels: list[str], gap: int = 14):
    left = [cell(p, lab) for p, lab in zip(single, labels)]
    right = [cell(p, lab) for p, lab in zip(stack, ["叠加" + x for x in labels])]
    tiles = left + right
    ch = max(t.shape[0] for t in tiles)
    cw = CELL
    gap = 34
    width = len(left) * (cw + 6) + gap + len(right) * (cw + 6) + 12
    sheet = np.full((ch + 34, width, 3), 12, np.uint8)
    pil = Image.fromarray(sheet)
    ImageDraw.Draw(pil).text((8, 5), round_tag, font=ImageFont.truetype(FONT, 17), fill=(255, 214, 120))
    sheet = np.array(pil)
    x = 6
    for t in left:
        sheet[34:34 + t.shape[0], x:x + cw] = t
        x += cw + 6
    x += gap
    for t in right:
        sheet[34:34 + t.shape[0], x:x + cw] = t
        x += cw + 6
    sheet[34:ch + 34, x - gap - 12:x - gap - 10] = 90
    return sheet


def main() -> int:
    c1 = os.path.join(ROOT, "demo_phone", "case1")
    c2 = os.path.join(ROOT, "demo_phone", "case2")
    nb = os.path.join(DOCS, "single_vs_stack")
    labels = ["原图", "+基线", "+常规", "+近黑"]

    rows = []
    rows.append(row("第 1 轮（5 帧）", [
        os.path.join(c1, "single_8bit.png"),
        os.path.join(c1, "variants", "single_base.png"),
        os.path.join(c1, "variants", "single_final.png"),
        os.path.join(nb, "case1_single_nearblack.png"),
    ], [
        os.path.join(c1, "mf5_8bit.png"),
        os.path.join(c1, "variants", "mf_base.png"),
        os.path.join(c1, "variants", "mf_final.png"),
        os.path.join(DOCS, "branch_demo", "case1_nearblack.png"),
    ], labels))
    rows.append(row("第 2 轮（8 帧）", [
        os.path.join(c2, "single_8bit.png"),
        os.path.join(c2, "variants", "single_base.png"),
        os.path.join(c2, "variants", "single_final.png"),
        os.path.join(nb, "case2_single_nearblack.png"),
    ], [
        os.path.join(c2, "mf8_8bit.png"),
        os.path.join(c2, "variants", "mf8_base.png"),
        os.path.join(c2, "variants", "mf8_final.png"),
        os.path.join(DOCS, "branch_demo", "case2_nearblack.png"),
    ], labels))

    w = max(r.shape[1] for r in rows)
    h = sum(r.shape[0] + 8 for r in rows) + 40
    sheet = np.full((h, w, 3), 10, np.uint8)
    y = 40
    pil = Image.fromarray(sheet)
    ImageDraw.Draw(pil).text((10, 8), "手机两轮：单帧 vs 多帧叠加（各 原图 / 基线 / 常规 / 近黑）",
                             font=ImageFont.truetype(FONT, 19), fill=(255, 235, 170))
    sheet = np.array(pil)
    for r in rows:
        sheet[y:y + r.shape[0], 0:r.shape[1]] = r
        y += r.shape[0] + 8
    out = os.path.join(DOCS, "fig_phone_single_vs_stack.png")
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(out)
    print("[ok]", out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
