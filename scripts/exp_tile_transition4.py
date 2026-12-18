# -*- coding: utf-8 -*-
r"""交界过渡收紧版（ramp 0.70 / 6.0）：bilinear 过渡 vs 当前默认 none。

只跑 bilinear 变体（输出到 `_tile_transition4\bilinear\<ds>\<key>_enhanced.*`），
其余指标对照复用 `_tile_transition3` 已跑好的 none/base/reg 输出。
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
OUT = os.path.join(ROOT, "demo_metrics", "_tile_transition4")
OLD = os.path.join(ROOT, "demo_metrics", "_tile_transition3")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML

CASES = [
    ("eval15", os.path.join(ROOT, "lol_test", "eval15", "low"), os.path.join(ROOT, "lol_test", "eval15", "high"), ".png"),
    ("xdark", os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark"),
     os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig"), ".jpg"),
    ("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp"), None, ".png"),
]


def imread(p: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def luma601(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def grain(rgb: np.ndarray) -> float:
    y = luma601(rgb)
    return float(np.sqrt(((y - cv2.GaussianBlur(y, (0, 0), 2.0)) ** 2).mean()))


def seam_ratio(u8: np.ndarray, grid: int = 8):
    H, W = u8.shape[:2]
    th = int(np.ceil(H / float(grid))); tw = int(np.ceil(W / float(grid)))
    y = luma601(u8)
    ycc = cv2.cvtColor(u8.astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    ch = np.abs(ycc[..., 1] - 128.0) + np.abs(ycc[..., 2] - 128.0)

    def ratio(img):
        dy = np.abs(np.diff(img, axis=1)); dx = np.abs(np.diff(img, axis=0))
        bcols = np.zeros(W - 1, bool); brows = np.zeros(H - 1, bool)
        for x in range(tw, W, tw):
            bcols[x - 1] = True
        for yy in range(th, H, th):
            brows[yy - 1] = True
        b = np.concatenate([dy[:, bcols].ravel(), dx[brows, :].ravel()])
        i = np.concatenate([dy[:, ~bcols].ravel(), dx[~brows, :].ravel()])
        return float(b.mean() / max(i.mean(), 1e-6))

    return ratio(y), ratio(ch)


def run_one(img_path: str, out_dir: str, args) -> str:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    for ext in (".png", ".jpg"):
        c = os.path.join(out_dir, base + "_enhanced" + ext)
        if os.path.isfile(c):
            return c
    cmd = [PY, os.path.join(ROOT, "enhance.py"), img_path, "-o", out_dir, "-m", "sice",
           "--preprocess", "auto"] + list(args)
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-300:] + r.stderr[-500:])
    for ext in (".png", ".jpg"):
        c = os.path.join(out_dir, base + "_enhanced" + ext)
        if os.path.isfile(c):
            return c
    raise RuntimeError("no output " + img_path)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, indir, refdir, ext in CASES:
        files = sorted(f for f in os.listdir(indir) if f.lower().endswith(ext))
        if name == "126_3_":
            files = [f for f in files if f == "126_3_.png"]
        for fn in files:
            ip = os.path.join(indir, fn)
            base = os.path.splitext(fn)[0]
            out_p = run_one(ip, os.path.join(OUT, "bilinear", name), ["--tile-transition", "bilinear"])
            out = imread(out_p)
            none_p = os.path.join(OLD, "none", name, base + "_enhanced" + ext)
            none = imread(none_p)
            rp = os.path.join(refdir, fn) if refdir and os.path.isfile(os.path.join(refdir, fn)) else None
            ref = imread(rp) if rp else None
            ry, rc = seam_ratio(out)
            ryn, rcn = seam_ratio(none)
            row = dict(dataset=name, image=base,
                       seam_luma=ry, seam_chroma=rc, seam_luma_none=ryn, seam_chroma_none=rcn,
                       brightness=float(luma601(out).mean()), brightness_none=float(luma601(none).mean()),
                       chroma_noise=ML.chroma_noise_global(out), chroma_noise_none=ML.chroma_noise_global(none),
                       blob=ML.colored_blob_share(out), blob_none=ML.colored_blob_share(none),
                       pe_a=ML.artificial_edges(out), pe_a_none=ML.artificial_edges(none),
                       grain=grain(out), grain_none=grain(none),
                       detail8=ML.detail_std8(out), detail8_none=ML.detail_std8(none),
                       sat=ML.saturation(out), sat_none=ML.saturation(none),
                       psnr=ML.psnr(out, ref) if ref is not None else float("nan"),
                       psnr_none=ML.psnr(none, ref) if ref is not None else float("nan"),
                       ssim=ML.ssim_rgb(out, ref) if ref is not None else float("nan"),
                       ssim_none=ML.ssim_rgb(none, ref) if ref is not None else float("nan"))
            rows.append(row)
            print(f"[{name:6s}] {base:14s} seamY {ryn:5.3f}→{ry:5.3f} seamC {rcn:5.3f}→{rc:5.3f}  "
                  f"颗粒 {row['grain_none']:5.2f}→{row['grain']:5.2f} 伪边A {row['pe_a_none']:5.1f}→{row['pe_a']:5.1f}  "
                  f"色噪 {row['chroma_noise_none']:4.2f}→{row['chroma_noise']:4.2f}", flush=True)
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("\n=== 汇总（bilinear4 vs none） ===")
    for ds in ("eval15", "xdark", "126_3_"):
        rs = [r for r in rows if r["dataset"] == ds]

        def m(k):
            return float(np.mean([r[k] for r in rs]))
        print(f"{ds:7s} n={len(rs):2d}  seamY {m('seam_luma_none'):.3f}→{m('seam_luma'):.3f}  seamC {m('seam_chroma_none'):.3f}→{m('seam_chroma'):.3f}  "
              f"颗粒 {m('grain_none'):.2f}→{m('grain'):.2f}  伪边A {m('pe_a_none'):.1f}→{m('pe_a'):.1f}  "
              f"色噪 {m('chroma_noise_none'):.2f}→{m('chroma_noise'):.2f}  彩块 {m('blob_none'):.1f}→{m('blob'):.1f}  "
              f"SSIM {m('ssim_none'):.4f}→{m('ssim'):.4f}  PSNR {m('psnr_none'):.2f}→{m('psnr'):.2f}")
    print("[ok] ->", os.path.join(OUT, "metrics.csv"))


if __name__ == "__main__":
    raise SystemExit(main())
