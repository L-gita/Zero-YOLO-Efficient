# -*- coding: utf-8 -*-
r"""手机成对实验的对比图：参考图 / 低照单帧 / 单帧+基线 / 单帧+最终版 / MFNR / MFNR+基线 / MFNR+最终版。

输出：docs\fig_phone_case1_compare.png（2×4 网格，每格标亮度/色噪/PSNR/SSIM/F_b/mAP50）
"""
from __future__ import annotations

import json
import os

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
CASE = os.path.join(ROOT, "demo_phone", "case1")
FIG = os.path.join(ROOT, "docs", "fig_phone_case1_compare.png")
FONT = r"C:\Windows\Fonts\msyh.ttc"

CELL_W = 620
PAD = 8
TITLE_H = 46


def imread_any(p: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def panel(img: np.ndarray, title: str, sub: str) -> np.ndarray:
    h, w = img.shape[:2]
    nh = int(h * CELL_W / w)
    im = Image.fromarray(cv2.resize(img, (CELL_W, nh), interpolation=cv2.INTER_AREA))
    canvas = Image.new("RGB", (CELL_W, nh + TITLE_H), (28, 28, 28))
    canvas.paste(im, (0, TITLE_H))
    d = ImageDraw.Draw(canvas)
    f1 = ImageFont.truetype(FONT, 19)
    f2 = ImageFont.truetype(FONT, 14)
    d.text((6, 3), title, font=f1, fill=(255, 235, 120))
    d.text((6, 26), sub, font=f2, fill=(225, 225, 225))
    return np.array(canvas)


def main() -> int:
    metrics = {r["variant"]: r for r in json.load(open(os.path.join(CASE, "metrics_with_cnr.json"), encoding="utf-8"))}
    seg = {r["variant"]: r for r in json.load(open(os.path.join(CASE, "seg_map.json"), encoding="utf-8"))["rows"]}
    meta = json.load(open(os.path.join(CASE, "case_meta.json"), encoding="utf-8"))
    nf = meta["n_frames"]

    def sub_of(key: str | None, extra: str) -> str:
        if key is None:
            return extra
        m, s = metrics[key], seg.get(key, {})
        return (f"亮度 {m['brightness']:.1f} | 色噪 {m['chroma_noise']:.2f} | PSNR {m['psnr']:.2f} | SSIM {m['ssim']:.3f}\n"
                f"F_b {m['f_b_raw']:.3f} | 伪边 {m['pe_a']:.1f} | CNR(C) {m['cnr_c']:.2f} | mAP50 {s.get('mask_mAP50', float('nan')):.3f}")

    items = [
        (os.path.join(CASE, "reference.png"), "① 正常光参考图（GT）", "手机 DNG，同机位同构图"),
        (os.path.join(CASE, "single_8bit.png"), "② 低照单帧（原始）", "DNG 单帧，未做任何处理"),
        (os.path.join(CASE, "variants", "single_base.png"), "③ 单帧 + 原版基线", None),
        (os.path.join(CASE, "variants", "single_final.png"), "④ 单帧 + 最终版", None),
        (os.path.join(CASE, "mf%d_8bit.png" % nf), f"⑤ {nf} 帧平均（MFNR）", "曝光归一化后线性域平均"),
        (os.path.join(CASE, "variants", "mf_base.png"), f"⑥ {nf} 帧 + 原版基线", None),
        (os.path.join(CASE, "variants", "mf_final.png"), f"⑦ {nf} 帧 + 最终版（任务②）", None),
    ]
    panels = []
    for path, title, extra in items:
        img = imread_any(path)
        key = None
        for k in ("single_base", "single_final", "mf_base", "mf_final"):
            if path.replace("/", "\\").endswith(k + ".png"):
                key = k
        if key is None:
            if "reference" in path:
                sub = extra
            else:
                sub = "（原始输入）"
            if "single_8bit" in path:
                sub = "DNG 单帧，未做任何处理"
            if "mf%d_8bit" % nf in path.replace("/", "\\"):
                sub = "曝光归一化后线性域平均"
        else:
            sub = sub_of(key, extra or "")
        panels.append(panel(img, title, sub))

        # ③ 与 ⑦ 这两列是用户要的核心对比，后面单独列出

    cols = 4
    rows = (len(panels) + cols - 1) // cols
    hh = max(p.shape[0] for p in panels)
    ww = max(p.shape[1] for p in panels)
    sheet = np.full((rows * (hh + PAD) + PAD, cols * (ww + PAD) + PAD, 3), 20, np.uint8)
    for i, p in enumerate(panels):
        r, c = divmod(i, cols)
        sheet[PAD + r * (hh + PAD):PAD + r * (hh + PAD) + p.shape[0],
              PAD + c * (ww + PAD):PAD + c * (ww + PAD) + p.shape[1]] = p
    os.makedirs(os.path.dirname(FIG), exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(FIG)
    print("[ok]", FIG, sheet.shape)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
