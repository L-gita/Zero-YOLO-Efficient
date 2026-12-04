# -*- coding: utf-8 -*-
r"""生成"马赛克人工标注包"：把 pass1（常规输出）拼成编号大图 + 一张待填的标签表。

用法: python scripts\make_mosaic_labels.py [--limit N]
输出: demo_metrics\mosaic_label\
        sheet_1.png ... (每张 3×4 格，每格标注编号/来源/亮度/残余色噪/平坦块)
        labels.csv   (image,dataset,mean,sc_dark,flat_dark,label  ← label 留空，等人工填 0/1)
        index.md     (怎么看 + 填法说明)
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
OUT = os.path.join(ROOT, "demo_metrics", "mosaic_label")
FONT = r"C:\Windows\Fonts\msyh.ttc"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402
import preprocess as pp  # noqa: E402

# pass1 = 常规输出：gate 阈值拉到极大 → 永不触发分支
PASS1 = ["-m", "sice", "--preprocess", "auto", "--gate-sc", "999", "--gate-flat", "999"]


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def run_pass1(src: str, tag: str) -> np.ndarray:
    d = os.path.join(OUT, "_pass1", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([PY, ENH, src, "-o", d] + PASS1, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
    f = [x for x in sorted(os.listdir(d)) if "_enhanced" in x][0]
    return imread(os.path.join(d, f))


def collect() -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    case = os.path.join(ROOT, "demo_phone", "case2")
    for k in ["single_8bit", "mf4_8bit", "mf8_8bit"]:
        p = os.path.join(case, k + ".png")
        if os.path.isfile(p):
            items.append(("手机近黑", p))
    for ds, name in [("_darkset5", "xdark 合成极暗"), ("_darkset4", "darkset 合成暗光")]:
        d = os.path.join(ROOT, "demo_metrics", ds, "images", "xdark" if ds == "_darkset5" else "dark")
        for s in ["000000000009", "000000000030", "000000000089",
                  "000000000164", "000000000234", "000000001139"]:
            for e in (".jpg", ".png"):
                p = os.path.join(d, s + e)
                if os.path.isfile(p):
                    items.append((name, p))
                    break
    ev = os.path.join(ROOT, "lol_test", "eval15", "low")
    for s in ["493", "748", "1", "23", "55", "665", "778", "111", "547", "669"]:
        p = os.path.join(ev, s + ".png")
        if os.path.isfile(p):
            items.append(("LOL eval15", p))
    lib = os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp")
    for s in ["101_0_", "126_3_", "132_2_", "147_0_", "512_0_", "761_0_"]:
        for e in (".png", ".jpg"):
            p = os.path.join(lib, s + e)
            if os.path.isfile(p):
                items.append(("真实拍摄", p))
                break
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    items = collect()
    if args.limit:
        items = items[: args.limit]
    rows = []
    for i, (ds, p) in enumerate(items, 1):
        img = run_pass1(p, f"{i:03d}")
        st = pp.mosaic_score(img, imread(p))
        y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[..., 0].mean()
        rows.append({"id": f"{i:03d}", "image": os.path.basename(p), "dataset": ds,
                     "mean_out": round(float(y), 1),
                     "sc_dark": round(float(st["sc_dark"]), 2),
                     "flat_dark": round(float(st["flat_dark"]) * 100, 2),
                     "label": ""})
        print(f"[{i}/{len(items)}] {os.path.basename(p):24s} Y{y:6.1f} sc {st['sc_dark']:5.2f} flat {st['flat_dark']*100:5.2f}%")

    # 拼图：每张 3 列 × 4 行
    per = 3 * 4
    cell_w = 520
    for si in range(0, len(rows), per):
        chunk = rows[si: si + per]
        tiles = []
        for r in chunk:
            img = imread(os.path.join(OUT, "_pass1", r["id"],
                                      [x for x in os.listdir(os.path.join(OUT, "_pass1", r["id"]))
                                       if "_enhanced" in x][0]))
            h, w = img.shape[:2]
            t = cv2.resize(img, (cell_w, int(h * cell_w / w)), interpolation=cv2.INTER_AREA)
            pil = Image.fromarray(t)
            canvas = Image.new("RGB", (cell_w, t.shape[0] + 46), (24, 24, 24))
            canvas.paste(pil, (0, 46))
            dr = ImageDraw.Draw(canvas)
            dr.text((6, 3), f"#{r['id']}  {r['dataset']}", font=ImageFont.truetype(FONT, 17), fill=(255, 220, 120))
            dr.text((6, 24), f"亮度 {r['mean_out']:.0f} | 残余色噪 {r['sc_dark']:.2f} | 平坦块 {r['flat_dark']:.2f}%",
                    font=ImageFont.truetype(FONT, 13), fill=(215, 215, 215))
            tiles.append(np.array(canvas))
        cols = 3
        rows_n = (len(tiles) + cols - 1) // cols
        ch = max(t.shape[0] for t in tiles)
        sheet = np.full((rows_n * (ch + 10) + 10, cols * (cell_w + 10) + 10, 3), 16, np.uint8)
        for k, t in enumerate(tiles):
            r0, c0 = divmod(k, cols)
            y0 = 10 + r0 * (ch + 10)
            x0 = 10 + c0 * (cell_w + 10)
            sheet[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
        sp = os.path.join(OUT, f"sheet_{si // per + 1}.png")
        cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(sp)
        print("[ok]", sp)

    with open(os.path.join(OUT, "labels.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "index.md"), "w", encoding="utf-8") as f:
        f.write("# 马赛克人工标注包\n\n"
                "每格是**常规输出（pass1）**，也就是我们不改用抗马赛克分支时会交付的图。\n\n"
                "请在 `labels.csv` 的 `label` 列填：\n"
                "- `1` = **有明显马赛克/彩色大块/量化硬台阶**（需要抗马赛克分支）\n"
                "- `0` = **没有明显马赛克**（保持常规输出即可，只是噪声/颗粒不算）\n\n"
                "判断标准（尽量按第一眼观感）：\n"
                "1. 画面里出现**成片、边界很硬的色块**（一块块颜色不一样，像低分辨率贴图）；\n"
                "2. 暗部出现**大片颜色均匀但不自然的区域**（灰块/绿块/紫块）；\n"
                "3. 过渡处有**阶梯状硬边**（不是平滑渐变）。\n\n"
                "只是\"有噪点/颗粒感\"、\"有点灰\"**不算**马赛克。\n\n"
                f"共 {len(rows)} 张，见 sheet_*.png；填完把 labels.csv 发我即可。\n")
    print("[ok] labels.csv / index.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
