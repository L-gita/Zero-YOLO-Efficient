# -*- coding: utf-8 -*-
r"""画近黑门槛实验的对比图：低照输入 / 原版基线 / 最终版(门槛5=当前) / 门槛10→近黑分支 / 正常光 GT。

输入：demo_metrics\exp_near_black_threshold\{base,normal,nb10}\*_enhanced.png 与 lol_test\eval15\{low,high}
输出：docs\fig_near_black_threshold_5to10.png（PIL 绘制，支持中文）
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(ROOT, "demo_metrics", "exp_near_black_threshold")
EV15 = os.path.join(ROOT, "lol_test", "eval15")
RESULT = os.path.join(OUT, "near_black_threshold.json")
FIG = os.path.join(ROOT, "docs", "fig_near_black_threshold_5to10.png")


def font(size: int) -> ImageFont.FreeTypeFont:
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F_HEAD = font(17)
F_TAG = font(14)
F_ROW = font(18)

W, H = 380, 260           # 单格尺寸
PAD, GAP = 8, 6
COLS = [("low", "低照输入"), ("base", "原版基线"),
        ("normal", "最终版（门槛5=当前）"), ("nb10", "门槛10→近黑分支"), ("high", "正常光 GT")]


def find(dirp: str, stem: str) -> str:
    for cand in (stem + "_enhanced.png", stem + "_enhanced.jpg", stem + ".png", stem + ".jpg"):
        p = os.path.join(dirp, cand)
        if os.path.isfile(p):
            return p
    raise RuntimeError(f"{dirp} 缺 {stem}")


def tile(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((W, H), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), (20, 20, 20))
    canvas.paste(im, ((W - im.width) // 2, (H - im.height) // 2))
    return canvas


def main() -> int:
    d = json.load(open(RESULT, encoding="utf-8"))
    rows = d["rows"]
    row_h = H + 30 + GAP
    col_w = W + GAP
    canvas_w = PAD * 2 + col_w * len(COLS)
    canvas_h = PAD * 2 + row_h * len(rows) + 34
    canvas = Image.new("RGB", (canvas_w, canvas_h), (32, 32, 32))
    dr = ImageDraw.Draw(canvas)

    # 顶部列标题
    for j, (_k, name) in enumerate(COLS):
        dr.text((PAD + j * col_w + 4, 6), name, font=F_HEAD, fill=(255, 225, 140))

    y = 34
    for r in rows:
        stem = r["image"]
        dr.text((PAD + 4, y + 2), f"{stem}.png   输入亮度 {r['bright_in']:.2f}", font=F_ROW,
                fill=(160, 220, 255))
        y += 26
        for j, (key, name) in enumerate(COLS):
            p = os.path.join(EV15, "low" if key == "low" else "high", stem + ".png") \
                if key in ("low", "high") else find(os.path.join(OUT, key), stem)
            img = tile(p)
            v = r["variants"].get(key) if key not in ("low", "high") else None
            if v:
                tag = f"亮度{v['brightness']:.0f} 色噪{v['chroma_noise']:.1f} 伪边A{v['pe_a']:.0f} F_b{v['f_raw']:.2f}"
            else:
                tag = name
            dr.rectangle([PAD + j * col_w, y, PAD + j * col_w + W, y + H], fill=(20, 20, 20))
            canvas.paste(img, (PAD + j * col_w, y))
            dr.text((PAD + j * col_w + 4, y + H + 4), tag, font=F_TAG, fill=(235, 235, 235))
        y += row_h

    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    canvas.save(FIG, optimize=True)
    print("[ok]", FIG, canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
