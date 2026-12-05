# -*- coding: utf-8 -*-
r"""手机两轮结果对比图（极简标注）：列 = 原图 / 基线 / 常规支线 / 近黑支线。

轮次 1：手机第 1 组（5 帧平均，输入均值 9.3）
轮次 2：手机第 2 组（8 帧平均，输入均值 2.5）
近黑支线输出由 enhance.py --gate-mode mean --near-black-mean 99 强制触发得到。
"""
from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
DOCS = os.path.join(ROOT, "docs")
FONT = r"C:\Windows\Fonts\msyh.ttc"
CELL = 470
COLS = ["原图", "基线", "常规支线", "近黑支线"]

ROWS = [
    ("第 1 轮（5 帧平均）", [
        os.path.join(ROOT, "demo_phone", "case1", "mf5_8bit.png"),
        os.path.join(ROOT, "demo_phone", "case1", "variants", "mf_base.png"),
        os.path.join(ROOT, "demo_phone", "case1", "variants", "mf_final.png"),
        os.path.join(DOCS, "branch_demo", "case1_nearblack.png"),
    ]),
    ("第 2 轮（8 帧平均）", [
        os.path.join(ROOT, "demo_phone", "case2", "mf8_8bit.png"),
        os.path.join(ROOT, "demo_phone", "case2", "variants", "mf8_base.png"),
        os.path.join(ROOT, "demo_phone", "case2", "variants", "mf8_final.png"),
        os.path.join(DOCS, "branch_demo", "case2_nearblack.png"),
    ]),
]


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def cell(img: np.ndarray, label: str) -> np.ndarray:
    h, w = img.shape[:2]
    nh = int(round(h * CELL / w))
    t = cv2.resize(img, (CELL, nh), interpolation=cv2.INTER_AREA)
    c = Image.new("RGB", (CELL, nh + 34), (20, 20, 20))
    c.paste(Image.fromarray(t), (0, 34))
    d = ImageDraw.Draw(c)
    d.text((7, 6), label, font=ImageFont.truetype(FONT, 19), fill=(240, 240, 240))
    return np.array(c)


def main() -> int:
    made = []
    for tag, paths in ROWS:
        tiles = [cell(imread(p), lab) for p, lab in zip(paths, COLS)]
        ch = max(t.shape[0] for t in tiles)
        cw = CELL
        sheet = np.full((ch + 26, cw * 4 + 10 * 5, 3), 16, np.uint8)
        pil = Image.fromarray(sheet)
        ImageDraw.Draw(pil).text((10, 3), tag, font=ImageFont.truetype(FONT, 20), fill=(255, 214, 120))
        sheet = np.array(pil)
        for j, t in enumerate(tiles):
            x = 10 + j * (cw + 10)
            sheet[26:26 + t.shape[0], x:x + cw] = t
        name = "fig_phone_round1_fourcols.png" if tag.startswith("第 1") else "fig_phone_round2_fourcols.png"
        out = os.path.join(DOCS, name)
        cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(out)
        made.append(out)
        print("[ok]", out, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
