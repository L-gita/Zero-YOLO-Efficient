# -*- coding: utf-8 -*-
"""把 126_3_ 与两轮手机图（单帧/多帧）在不同 Y 阈值下的输出拼成一页对比图。"""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML
D = os.path.join(ROOT, "demo_metrics", "_tile_y_thr", "visual")
FONT = r"C:\Windows\Fonts\msyh.ttc"
F19 = ImageFont.truetype(FONT, 19); F14 = ImageFont.truetype(FONT, 14); F13 = ImageFont.truetype(FONT, 13)
COLS = [("input", "输入"), ("base", "原版基线"), ("reg", "常规(当前默认)"), ("y12", "tile8·Y<12"), ("y8", "tile8·Y<8"), ("y5", "tile8·Y<5")]
ROWS = [
    ("126_3_（真实校园夜路）", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png"), os.path.join(D, "126_3_"), None),
    ("手机第1轮 · 单帧", os.path.join(ROOT, "demo_phone", "case1", "single_8bit.png"), os.path.join(D, "case1"), "single"),
    ("手机第1轮 · MF5(5帧)", os.path.join(ROOT, "demo_phone", "case1", "mf5_8bit.png"), os.path.join(D, "case1"), "mf5"),
    ("手机第2轮 · 单帧", os.path.join(ROOT, "demo_phone", "case2", "single_8bit.png"), os.path.join(D, "case2"), "single"),
    ("手机第2轮 · MF4(4帧)", os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2", "mf4_8bit.png"), os.path.join(D, "case2"), "mf4"),
    ("手机第2轮 · MF8(8帧)", os.path.join(ROOT, "demo_phone", "case2", "mf8_8bit.png"), os.path.join(D, "case2"), "mf8"),
]
REF1 = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case1", "reference.png")
REF2 = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2", "reference.png")
def imread(p): return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
CW = 330; CH = 248
def tag(u8, ref=None):
    s = f"亮{ML.brightness(u8):.0f} 色噪{ML.chroma_noise_global(u8):.1f} 彩块{ML.colored_blob_share(u8):.0f}%"
    if ref is not None:
        s += f"\nSSIM{ML.ssim_rgb(u8, ref):.3f}"
    return s
rows = []
for name, inp, vdir, key in ROWS:
    ref = None
    if key:  # phone
        ref = imread(REF1 if "第1轮" in name else REF2)
    u8 = imread(inp)
    cells = []
    for ck, cl in COLS:
        if ck == "input":
            img = u8.copy()
            # 乘 4 显示，便于看见
            img = np.clip(img.astype(np.float32) * 4, 0, 255).astype(np.uint8)
            sub = f"（显示×4）{tag(u8, ref)}"
        else:
            p = os.path.join(vdir, f"{key}__{ck}.png") if key else os.path.join(vdir, f"126_3___{ck}.png")
            img = imread(p)
            sub = tag(img, ref)
        im = cv2.resize(img, (CW, CH), interpolation=cv2.INTER_AREA)
        canvas = Image.new("RGB", (CW, CH + 44), (24, 24, 24))
        canvas.paste(Image.fromarray(im), (0, 0))
        dr = ImageDraw.Draw(canvas)
        dr.text((5, CH + 2), cl, font=F19, fill=(255, 226, 140))
        dr.text((5, CH + 23), sub, font=F13, fill=(215, 215, 215), spacing=2)
        cells.append(np.array(canvas))
    rows.append((name, cells))
row_w = 6 * (CW + 6) + 8
row_h = CH + 44 + 26
sheet = np.full((8 + len(rows) * (row_h + 8), row_w, 3), 16, np.uint8)
y = 6
for name, cells in rows:
    pil = Image.fromarray(sheet); d = ImageDraw.Draw(pil)
    d.text((8, y + 2), name, font=F19, fill=(255, 255, 255)); sheet = np.array(pil)
    x = 6
    for c in cells:
        sheet[y + 24:y + 24 + c.shape[0], x:x + c.shape[1]] = c
        x += CW + 6
    y += row_h + 8
out = os.path.join(ROOT, "docs", "fig_y_thr_showcase.png")
cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(out)
print("[ok]", out, sheet.shape)