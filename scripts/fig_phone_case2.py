# -*- coding: utf-8 -*-
r"""手机近黑成对实验（第 2 组）对比图：参考图 / 单帧 / MF8 × 原版/最终版。

输出 docs\fig_phone_case2_nearblack.png（2 行 × 4 列）
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
CASE = os.path.join(ROOT, "demo_phone", "case2")
FONT = r"C:\Windows\Fonts\msyh.ttc"
OUT = os.path.join(ROOT, "docs", "fig_phone_case2_nearblack.png")

TILES = [
    [("reference.png", "① 正常光参考图（GT）", "Y 均值 83.7 | 同构图"),
     ("single_8bit.png", "② 近黑单帧输入", "Y 均值 2.54 | p99 15 | 72 灰阶"),
     ("variants/single_base.png", "③ 单帧 + 原版基线", "亮度 21.4 | 色噪 6.76 | SSIM .130"),
     ("variants/single_final.png", "④ 单帧 + 最终版", "亮度 22.3 | 色噪 1.87 | SSIM .379")],
    [("mf8_8bit.png", "⑤ MF8 输入（8 帧平均）", "hf 噪声 0.62→0.26 | 亮度对齐 2.47"),
     ("variants/mf8_base.png", "⑥ MF8 + 原版基线", "亮度 21.6 | 色噪 2.91 | SSIM .294"),
     ("variants/mf8_final.png", "⑦ MF8 + 最终版", "亮度 22.6 | 色噪 1.04 | SSIM .434"),
     (None, None, None)],
]


def load(rel: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(os.path.join(CASE, rel), np.uint8), cv2.IMREAD_COLOR),
                        cv2.COLOR_BGR2RGB)


def panel(img: np.ndarray, name: str, sub: str, scale: float, w: int = 700) -> np.ndarray:
    t = np.clip(img.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    t = cv2.resize(t, (w, int(round(t.shape[0] * w / t.shape[1]))), interpolation=cv2.INTER_AREA)
    canvas = Image.new("RGB", (w, t.shape[0] + 62), (26, 26, 26))
    canvas.paste(Image.fromarray(t), (0, 62))
    dr = ImageDraw.Draw(canvas)
    dr.text((6, 4), name, font=ImageFont.truetype(FONT, 21), fill=(255, 235, 120))
    dr.text((6, 32), sub, font=ImageFont.truetype(FONT, 14), fill=(215, 215, 215))
    return np.array(canvas)


def main() -> int:
    ref = load("reference.png")
    rows = []
    for row in TILES:
        panels = []
        for rel, name, sub in row:
            if rel is None:
                panels.append(None)
                continue
            img = load(rel)
            scale = 3.2 if rel in ("single_8bit.png", "mf8_8bit.png") else 1.6
            if rel == "reference.png":
                scale = 0.6
            panels.append(panel(img, name, sub, scale))
        rows.append(panels)

    h = max(p.shape[0] for r in rows for p in r if p is not None)
    w = max(p.shape[1] for r in rows for p in r if p is not None)
    sheet = np.full((len(rows) * (h + 10) + 10, 4 * (w + 10) + 10, 3), 22, np.uint8)
    for i, r in enumerate(rows):
        for j, p in enumerate(r):
            if p is None:
                continue
            y, x = 10 + i * (h + 10), 10 + j * (w + 10)
            sheet[y:y + p.shape[0], x:x + p.shape[1]] = p
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(OUT)
    meta = {
        "figure": OUT,
        "note": "左列=参考图/输入，右侧为 原版基线 与 去马赛克最终版 的增强结果；显示倍率已标注",
        "seg_map": json.load(open(os.path.join(CASE, "seg_map.json"), encoding="utf-8"))["rows"],
    }
    with open(os.path.join(CASE, "figure_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print("[ok]", OUT, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
