# -*- coding: utf-8 -*-
"""fuse2_50 实测展示：输入 / 原版基线 / 新默认（3 列），带指标。"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML

FONT = r"C:\Windows\Fonts\msyh.ttc"
F19 = ImageFont.truetype(FONT, 19)
F13 = ImageFont.truetype(FONT, 13)
INP = os.path.join(ROOT, "demo_metrics", "test_fuse2_50", "input")
BASE = os.path.join(ROOT, "demo_metrics", "test_fuse2_50", "base")
DEF = os.path.join(INP, "去马赛克最终版结果")
OUT = os.path.join(ROOT, "docs", "fig_fuse2_50_demo.png")

ITEMS = [
    ("126_3_", "126_3_.png", "真实极暗（校园夜景）"),
    ("493", "493.png", "LOL 暗光（玩偶+色卡）"),
    ("748", "748.png", "LOL 暗光（游泳池）"),
    ("778", "778.png", "LOL 暗光（体育馆看台）"),
    ("147_0_", "147_0_.png", "手机暗光（墙面/桌面）"),
    ("phone_single", "phone_single.png", "手机近黑单帧（桌面）"),
]


def imread(p):
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("cannot read " + p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def stats(u8):
    y = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    return f"Y{y.mean():.0f} S{ML.saturation(u8):.0f} 色噪{ML.chroma_noise_global(u8):.2f} 彩块{ML.colored_blob_share(u8):.0f}%"


def cell(label, img, sub):
    w = 380
    h = int(img.shape[0] * w / img.shape[1])
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    c = Image.new("RGB", (w, h + 50), (24, 24, 24))
    c.paste(Image.fromarray(small), (0, 50))
    dr = ImageDraw.Draw(c)
    dr.text((5, 3), label, font=F19, fill=(255, 228, 140))
    dr.text((5, 28), sub, font=F13, fill=(215, 215, 215))
    return np.array(c)


rows = []
for key, fname, note in ITEMS:
    low = imread(os.path.join(INP, fname))
    base_p = os.path.join(BASE, os.path.splitext(fname)[0] + "_enhanced.png")
    base_p = base_p if os.path.isfile(base_p) else base_p.replace(".png", ".jpg")
    df_p = os.path.join(DEF, key + "_enhanced.png")
    b = imread(base_p)
    d = imread(df_p)
    rows.append([cell(f"{key} · 输入\n{note}", low, stats(low)),
                 cell(f"{key} · 原版基线（-m sice）", b, stats(b)),
                 cell(f"{key} · 新默认 fuse2_50", d, stats(d))])
hh = max(t.shape[0] for r in rows for t in r)
cw = 380
sheet = np.full((len(rows) * (hh + 10) + 8, 3 * (cw + 8) + 8, 3), 14, np.uint8)
y = 8
for r in rows:
    x = 8
    for t in r:
        sheet[y:y + t.shape[0], x:x + cw] = t
        x += cw + 8
    y += hh + 10
cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(OUT)
print("[ok]", OUT, sheet.shape)
