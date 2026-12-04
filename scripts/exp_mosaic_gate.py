# -*- coding: utf-8 -*-
r"""实验：用"基线输出里有没有大片马赛克"来替代"全图平均亮度"决定是否进抗马赛克分支。

对每张图：
  1) 跑原版基线（-m sice，无任何预处理/后处理）→ 算 flat_patch_stats（马赛克严重度）；
  2) 跑近黑分支（--preprocess auto）→ 与基线比：色噪、彩色大块、伪边缘、F_b、PSNR/SSIM；
  3) 输出表格，用来找"马赛克分数"与"分支是否真的有益"之间的分界线。

用法: python scripts\exp_mosaic_gate.py
输出: demo_metrics\mosaic_gate\mosaic_gate.csv / .md
"""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
OUT = os.path.join(ROOT, "demo_metrics", "mosaic_gate")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def run(src: str, tag: str, args: list[str]) -> np.ndarray:
    d = os.path.join(OUT, "_runs", tag)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([PY, ENH, src, "-o", d] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-300:] + r.stderr[-300:])
    f = [x for x in sorted(os.listdir(d)) if "_enhanced" in x][0]
    return imread(os.path.join(d, f))


def main() -> int:
    items: list[tuple[str, str, str | None]] = []
    case = os.path.join(ROOT, "demo_phone", "case2")
    ref2 = os.path.join(case, "reference.png")
    for k in ["single_8bit", "mf4_8bit", "mf8_8bit"]:
        items.append(("phone_case2", os.path.join(case, k + ".png"), ref2))
    xd = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
    for s in ["000000000009", "000000000030", "000000000089"]:
        for e in (".jpg", ".png"):
            p = os.path.join(xd, "xdark", s + e)
            if os.path.isfile(p):
                items.append(("xdark_synth", p, os.path.join(xd, "orig", s + e)))
                break
    ds = os.path.join(ROOT, "demo_metrics", "_darkset4", "images")
    for s in ["000000000009", "000000000030", "000000000089"]:
        for e in (".jpg", ".png"):
            p = os.path.join(ds, "dark", s + e)
            if os.path.isfile(p):
                items.append(("darkset_dark", p, os.path.join(ds, "orig", s + e)))
                break
    lib = os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp")
    for s in ["126_3_"]:
        for e in (".png", ".jpg"):
            p = os.path.join(lib, s + e)
            if os.path.isfile(p):
                items.append(("real_dark", p, None))
                break
    ev = os.path.join(ROOT, "lol_test", "eval15")
    for s in ["493", "748"]:
        items.append(("lol_eval15", os.path.join(ev, "low", s + ".png"),
                      os.path.join(ev, "high", s + ".png")))

    rows = []
    for ds_name, src, gt in items:
        base = run(src, f"{ds_name}_{os.path.basename(src)}_base", ["-m", "sice"])
        br = run(src, f"{ds_name}_{os.path.basename(src)}_branch", ["-m", "sice", "--preprocess", "auto"])
        ref = imread(gt) if gt and os.path.isfile(gt) else None
        st = ML.flat_patch_stats(base)
        rec = {
            "dataset": ds_name, "image": os.path.basename(src),
            "in_mean": float(cv2.cvtColor(imread(src), cv2.COLOR_RGB2YCrCb)[..., 0].mean()),
            "base_Y": float(cv2.cvtColor(base, cv2.COLOR_RGB2YCrCb)[..., 0].mean()),
            **{f"base_{k}": v for k, v in st.items()},
            "base_chroma": float(ML.chroma_noise_global(base)),
            "base_blob": float(ML.colored_blob_share(base)),
            "br_chroma": float(ML.chroma_noise_global(br)),
            "br_blob": float(ML.colored_blob_share(br)),
            "d_chroma": float(ML.chroma_noise_global(br) - ML.chroma_noise_global(base)),
            "d_blob": float(ML.colored_blob_share(br) - ML.colored_blob_share(base)),
        }
        st2 = ML.flat_patch_stats(br)
        rec.update({f"br_{k}": v for k, v in st2.items()})
        if ref is not None:
            fb0, fb1 = ML.boundary_f(base, ref), ML.boundary_f(br, ref)
            rec.update({
                "base_psnr": float(ML.psnr(base, ref)), "br_psnr": float(ML.psnr(br, ref)),
                "base_ssim": float(ML.ssim_rgb(base, ref)), "br_ssim": float(ML.ssim_rgb(br, ref)),
                "base_f": float(fb0["f"]), "br_f": float(fb1["f"]),
            })
        rows.append(rec)
        print(f"[{ds_name}] {rec['image']}: 输入Y {rec['in_mean']:5.1f} | 基线马赛克 max {st['max_patch_pct']:5.2f}% "
              f"总 {st['total_patch_pct']:5.2f}% | 分支 Δ色噪 {rec['d_chroma']:+5.2f} Δ彩块 {rec['d_blob']:+6.2f}pp")

    os.makedirs(OUT, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, "mosaic_gate.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("[ok]", os.path.join(OUT, "mosaic_gate.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
