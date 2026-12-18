# -*- coding: utf-8 -*-
r"""交界过渡 第1+2步 实验：旧版硬门控(feather 0.25) vs 连续评分+双线性铺图。

变体：base(原版) / reg(仅色度) / none(当前默认) / bilinear(--tile-transition bilinear)
数据：eval15(15, 有 GT) + xdark(30, GT=orig) + 126_3_
输出：demo_metrics\_tile_transition3\{metrics.csv, summary.md, w_*.png}
"""
from __future__ import annotations
import csv, os, subprocess, sys
import cv2, numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML
import preprocess as PP

OUT = os.path.join(ROOT, "demo_metrics", "_tile_transition3")
XD = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
CASES = [
    ("eval15", os.path.join(ROOT, "lol_test", "eval15", "low"), os.path.join(ROOT, "lol_test", "eval15", "high"), ".png"),
    ("xdark", os.path.join(XD, "xdark"), os.path.join(XD, "orig"), ".jpg"),
    ("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp"), None, ".png"),
]
VARIANTS = [
    ("base", ["--preprocess", "none"]),
    ("reg", ["--preprocess", "auto", "--gate-mode", "off"]),
    ("none", ["--preprocess", "auto"]),
    ("bilinear", ["--preprocess", "auto", "--tile-transition", "bilinear"]),
]


def imread(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def luma601(rgb):
    f = rgb.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def grain(rgb):
    y = luma601(rgb)
    return float(np.sqrt(((y - cv2.GaussianBlur(y, (0, 0), 2.0)) ** 2).mean()))


def seam_ratio(u8, grid=8):
    """块边界处相邻像素差分均值 ÷ 块内相邻像素差分均值（越接近 1 越无接缝）。"""
    H, W = u8.shape[:2]
    th = int(np.ceil(H / float(grid))); tw = int(np.ceil(W / float(grid)))
    y = luma601(u8)
    ycc = cv2.cvtColor(u8.astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    ch = np.abs(ycc[..., 1] - 128.0) + np.abs(ycc[..., 2] - 128.0)

    def ratio(img):
        dy = np.abs(np.diff(img, axis=1))    # (H, W-1): pair (x, x+1)
        dx = np.abs(np.diff(img, axis=0))    # (H-1, W): pair (y, y+1)
        bcols = np.zeros(W - 1, bool); brows = np.zeros(H - 1, bool)
        for x in range(tw, W, tw):
            bcols[x - 1] = True
        for yy in range(th, H, th):
            brows[yy - 1] = True
        # 只统计暗方向（距离边界 ±1 像素内）避免把边界外的亮区混进来
        b = np.concatenate([dy[:, bcols].ravel(), dx[brows, :].ravel()])
        i = np.concatenate([dy[:, ~bcols].ravel(), dx[~brows, :].ravel()])
        return float(b.mean() / max(i.mean(), 1e-6)), float(b.mean()), float(i.mean())

    ry, by, iy = ratio(y)
    rc, bc, ic = ratio(ch)
    return ry, rc, by, iy, bc, ic


def run_one(img_path, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(img_path))[0]
    for ext in (".png", ".jpg"):
        c = os.path.join(out_dir, base + "_enhanced" + ext)
        if os.path.isfile(c):
            return c
    cmd = [PY, os.path.join(ROOT, "enhance.py"), img_path, "-o", out_dir, "-m", "sice"] + args
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-600:])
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
        for vname, vargs in VARIANTS:
            od = os.path.join(OUT, vname, name)
            for fn in files:
                ip = os.path.join(indir, fn); base = os.path.splitext(fn)[0]
                op = run_one(ip, vargs, od)
                low = imread(ip); out = imread(op)
                rp = os.path.join(refdir, fn) if refdir and os.path.isfile(os.path.join(refdir, fn)) else None
                ref = imread(rp) if rp else None
                ry, rc, by, iy, bc, ic = seam_ratio(out)
                row = dict(dataset=name, variant=vname, image=base,
                           seam_luma=ry, seam_chroma=rc,
                           brightness=float(luma601(out).mean()),
                           chroma_noise=ML.chroma_noise_global(out),
                           blob=ML.colored_blob_share(out),
                           pe_a=ML.artificial_edges(out), pe_b=ML.artificial_edges(out, dc=6.0, dy=3.0),
                           grain=grain(out), detail8=ML.detail_std8(out),
                           sat=ML.saturation(out),
                           psnr=ML.psnr(out, ref) if ref is not None else float("nan"),
                           ssim=ML.ssim_rgb(out, ref) if ref is not None else float("nan"),
                           fb_raw=ML.boundary_f(out, ref, normalize=False) if ref is not None else float("nan"),
                           fb_norm=ML.boundary_f(out, ref, normalize=True) if ref is not None else float("nan"))
                rows.append(row)
                print(f"[{name:6s}] {vname:8s} {base:14s} seamY {ry:5.3f} seamC {rc:5.3f} 亮度 {row['brightness']:5.1f} 色噪 {row['chroma_noise']:5.2f} 彩块 {row['blob']:5.1f}% 伪边A {row['pe_a']:5.1f} 颗粒 {row['grain']:5.2f} 细节 {row['detail8']:5.2f}", flush=True)
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("[ok] ->", os.path.join(OUT, "metrics.csv"), len(rows), "rows")


if __name__ == "__main__":
    raise SystemExit(main())