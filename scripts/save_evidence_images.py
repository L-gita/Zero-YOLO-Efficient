# -*- coding: utf-8 -*-
r"""生成"成对通道"的佐证图：同一张图的 低照输入 / 原版基线 / 去噪最终版 / 正常光GT 四联，
并在每格标注亮度、色度噪声、F_b、PSNR（相对正常光 GT）。

数据来源（全部是已跑好的真实产物，不重新增强，保证与交付结果一致）：
  eval15 ：lol_test\eval15\{low,high}\<stem>.png
           base  = demo_metrics\evidence_eval15_v2\_cache\enhanced_base\<stem>_enhanced.png
           final = demo_metrics\evidence_eval15_v2\_cache\enhanced\<stem>_enhanced.png
  darkset：demo_metrics\_darkset4\images\{orig,dark,base,final}\<stem>.[jpg|png]
           （orig 作 GT，dark 是低照输入）

输出：C:\Users\12983\Documents\repro\demo_metrics\evidence_final_png\<group>_<stem>.png
用法：python scripts\save_evidence_images.py
"""
from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"C:\Users\12983\Documents\repro")
OUT = ROOT / "demo_metrics" / "evidence_final_png"
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_lib as ML  # noqa: E402

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"
CELL_W = 620
PAD = 8
LABEL_H = 64

EV15 = ROOT / "lol_test" / "eval15"
EV_CACHE = ROOT / "demo_metrics" / "evidence_eval15_v2" / "_cache"
DS = ROOT / "demo_metrics" / "_darkset4" / "images"

EV15_STEMS = ["748", "493", "23"]
DS_STEMS = ["000000000009", "000000000030", "000000000089"]
DS_NAMES = {"000000000009": "便当盒", "000000000030": "花瓶", "000000000089": "厨房台面"}
EV_NAMES = {"748": "游泳池", "493": "玩偶+色卡", "23": "储物间"}


def imread(p: Path) -> np.ndarray:
    b = np.fromfile(str(p), np.uint8)
    u8 = cv2.imdecode(b, cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def find_one(dirp: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        for pat in (stem + "_enhanced" + ext, stem + ext):
            p = dirp / pat
            if p.is_file():
                return p
    hits = list(dirp.glob(stem + "*"))
    return hits[0] if hits else None


def metrics(u8: np.ndarray, gt: np.ndarray) -> dict:
    return {
        "bright": ML.brightness(u8),
        "chroma": ML.chroma_noise_global(u8),
        "f": ML.boundary_f(u8, gt)["f"],
        "psnr": ML.psnr(u8, gt),
        "ssim": ML.ssim_rgb(u8, gt),
    }


def fit(img: np.ndarray, w: int) -> np.ndarray:
    h0, w0 = img.shape[:2]
    h = int(round(h0 * w / w0))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def build_row(strip_path: Path, title: str, cells: list[tuple[str, np.ndarray, dict | None]]) -> None:
    f_t = ImageFont.truetype(FONT_B, 22)
    f_l = ImageFont.truetype(FONT, 17)
    f_s = ImageFont.truetype(FONT, 15)
    imgs = [fit(img, CELL_W) for _, img, _ in cells]
    h = max(i.shape[0] for i in imgs)
    W = len(cells) * (CELL_W + PAD) + PAD
    H = LABEL_H + h + 2 * PAD + 34
    canvas = Image.new("RGB", (W, H), (32, 32, 32))
    d = ImageDraw.Draw(canvas)
    d.text((PAD + 4, 8), title, font=f_t, fill=(255, 214, 120))
    x = PAD
    for (name, _, m), img in zip(cells, imgs):
        pil = Image.fromarray(img)
        canvas.paste(pil, (x, LABEL_H + PAD))
        d.text((x + 4, LABEL_H - 26), name, font=f_l, fill=(230, 230, 230))
        if m:
            txt = f"亮度 {m['bright']:.1f}  色噪 {m['chroma']:.2f}"
            d.text((x + 4, LABEL_H + PAD + h + 6), txt, font=f_s, fill=(200, 230, 255))
            txt2 = f"F_b {m['f']:.3f}  PSNR {m['psnr']:.2f}  SSIM {m['ssim']:.3f}"
            d.text((x + 4, LABEL_H + PAD + h + 24), txt2, font=f_s, fill=(190, 220, 200))
        x += CELL_W + PAD
    strip_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(strip_path))
    print("[ok]", strip_path, canvas.size)


def make_eval15(stem: str) -> None:
    low = imread(EV15 / "low" / f"{stem}.png")
    gt = imread(EV15 / "high" / f"{stem}.png")
    base_p = find_one(EV_CACHE / "enhanced_base", stem)
    fin_p = find_one(EV_CACHE / "enhanced", stem)
    cells = [("低照输入", low, metrics(low, gt))]
    if base_p:
        b = imread(base_p)
        cells.append(("原版基线", b, metrics(b, gt)))
    if fin_p:
        f = imread(fin_p)
        cells.append(("去噪最终版", f, metrics(f, gt)))
    cells.append(("正常光 GT", gt, None))
    build_row(OUT / f"eval15_{stem}.png", f"eval15 / {stem}（{EV_NAMES.get(stem, '')}）", cells)


def make_darkset(stem: str) -> None:
    gt = imread(find_one(DS / "orig", stem))
    dark = imread(find_one(DS / "dark", stem))
    cells = [("低照输入（合成）", dark, metrics(dark, gt))]
    for name, sub in (("原版基线", "base"), ("去噪最终版", "final")):
        p = find_one(DS / sub, stem)
        if p:
            im = imread(p)
            cells.append((name, im, metrics(im, gt)))
    cells.append(("正常光 GT", gt, None))
    build_row(OUT / f"darkset_{stem}.png", f"darkset / {stem}（{DS_NAMES.get(stem, '')}）", cells)


def main() -> int:
    for s in EV15_STEMS:
        make_eval15(s)
    for s in DS_STEMS:
        make_darkset(s)
    # 汇总成 2 张大图（每张 3 行）
    for group, stems in (("eval15", EV15_STEMS), ("darkset", DS_STEMS)):
        paths = [OUT / f"{group}_{s}.png" for s in stems]
        ims = [Image.open(p) for p in paths]
        W = max(i.width for i in ims)
        H = sum(i.height for i in ims)
        canvas = Image.new("RGB", (W, H), (20, 20, 20))
        y = 0
        for i in ims:
            canvas.paste(i, (0, y))
            y += i.height
        p = OUT / f"汇总_{group}.png"
        canvas.save(str(p))
        print("[ok]", p, canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
