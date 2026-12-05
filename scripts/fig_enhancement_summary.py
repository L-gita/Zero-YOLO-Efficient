# -*- coding: utf-8 -*-
r"""生成"图像增强总览"用的结果图（三联/四联），中文标注用 PIL。

图1：手机第 2 组（近黑，8 帧）—— 输入 / 原版基线 / 常规输出（现在默认），列为 单帧/MF4/MF8 + 正常光参考
图2/3：MFNR 合成实验（darkset / xdark）—— 输入 / 原版基线 / 常规输出，列为 单帧/MF4/MF16 + GT

用法：python scripts\fig_enhancement_summary.py [--only case2|mfnr_darkset|mfnr_xdark|all]
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
DOCS = os.path.join(ROOT, "docs")
FONT = r"C:\Windows\Fonts\msyh.ttc"
CELL = 430


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def tile(img: np.ndarray, title: str, sub: str = "") -> np.ndarray:
    h, w = img.shape[:2]
    nh = int(round(h * CELL / w))
    t = cv2.resize(img, (CELL, nh), interpolation=cv2.INTER_AREA)
    canvas = Image.new("RGB", (CELL, nh + 46), (24, 24, 24))
    canvas.paste(Image.fromarray(t), (0, 46))
    dr = ImageDraw.Draw(canvas)
    dr.text((6, 3), title, font=ImageFont.truetype(FONT, 17), fill=(255, 220, 120))
    if sub:
        dr.text((6, 24), sub, font=ImageFont.truetype(FONT, 13), fill=(212, 212, 212))
    return np.array(canvas)


def blank() -> np.ndarray:
    return np.full((CELL * 3 // 4 + 46, CELL, 3), 24, np.uint8)


def grid(rows: list[list[np.ndarray]], path: str, head: str) -> None:
    nr = len(rows)
    nc = max(len(r) for r in rows)
    ch = max(t.shape[0] for r in rows for t in r)
    cw = max(t.shape[1] for r in rows for t in r)
    sheet = np.full((60 + nr * (ch + 10) + 10, nc * (cw + 10) + 10, 3), 16, np.uint8)
    pil = Image.fromarray(sheet)
    ImageDraw.Draw(pil).text((12, 10), head, font=ImageFont.truetype(FONT, 19), fill=(255, 235, 160))
    sheet = np.array(pil)
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            y0 = 60 + i * (ch + 10)
            x0 = 10 + j * (cw + 10)
            sheet[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(path)
    print("[ok]", path)


def find(d: str, stem: str) -> str:
    for pat in ("_enhanced.png", "_enhanced.jpg", ".png", ".jpg", ".png", ".PNG"):
        p = os.path.join(d, stem + pat)
        if os.path.isfile(p):
            return p
    raise RuntimeError(f"{d} 缺 {stem}")


def build_case2() -> None:
    case = os.path.join(ROOT, "demo_phone", "case2")
    var = os.path.join(case, "variants")
    ref = os.path.join(case, "reference.png")
    cols = ["single", "mf4", "mf8"]
    names = {"single": "单帧", "mf4": "MF4", "mf8": "MF8"}
    row_in = [tile(imread(os.path.join(case, c + "_8bit.png")), f"{names[c]} 输入（MFNR{'后' if c != 'single' else ''}）") for c in cols]
    row_in.append(tile(imread(ref), "正常光参考", "同场景 / 同机位"))
    row_base = [tile(imread(os.path.join(var, c + "_base.png")), f"{names[c]} + 原版基线", "只跑 DCE-Net") for c in cols]
    row_base.append(blank())
    row_fin = [tile(imread(os.path.join(var, c + "_final.png")), f"{names[c]} + 常规输出", "现在默认（近黑分支已冻结）") for c in cols]
    row_fin.append(blank())
    grid([row_in, row_base, row_fin], os.path.join(DOCS, "fig_case2_regular_compare.png"),
         "手机第 2 组（近黑，8 帧）：单帧 / MF4 / MF8 × 原版基线 vs 常规输出（默认=不走近黑分支）")


def build_mfnr(tag: str, out: str, head: str, stems: list[str]) -> None:
    d = os.path.join(ROOT, "demo_metrics", tag)
    conds = ["single", "mf4", "mf16"]
    names = {"single": "单帧", "mf4": "MF4", "mf16": "MF16"}
    rows = []
    for stem in stems:
        row_in = [tile(imread(find(os.path.join(d, "images", c), stem)), f"{names[c]} 输入") for c in conds]
        gt = find(os.path.join(d, "images", "orig"), stem)
        row_in.append(tile(imread(gt), "正常光 GT", stem))
        row_base = [tile(imread(find(os.path.join(d, "images", c + "_base"), stem)), f"{names[c]} + 原版基线") for c in conds]
        row_base.append(blank())
        row_fin = [tile(imread(find(os.path.join(d, "images", c + "_final"), stem)), f"{names[c]} + 常规输出") for c in conds]
        row_fin.append(blank())
        rows += [row_in, row_base, row_fin]
    grid(rows, out, head)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all")
    a = ap.parse_args()
    if a.only in ("all", "case2"):
        build_case2()
    if a.only in ("all", "mfnr_darkset"):
        try:
            build_mfnr("_mfnr_reg", os.path.join(DOCS, "fig_mfnr_darkset_regular.png"),
                       "MFNR 合成实验（darkset，均值≈30）：多帧平均 × 原版基线 vs 常规输出",
                       ["000000000009", "000000000030"])
        except Exception as e:  # noqa: BLE001
            print("[skip mfnr_darkset]", e)
    if a.only in ("all", "mfnr_xdark"):
        try:
            build_mfnr("_mfnr_xdark_reg", os.path.join(DOCS, "fig_mfnr_xdark_regular.png"),
                       "MFNR 合成实验（xdark，均值≈4）：多帧平均 × 原版基线 vs 常规输出",
                       ["000000000009", "000000000030"])
        except Exception as e:  # noqa: BLE001
            print("[skip mfnr_xdark]", e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
