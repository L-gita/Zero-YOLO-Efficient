# -*- coding: utf-8 -*-
r"""Ldg 强度对照：默认 strength=0.8 vs 0.6/0.4，xdark(30) + 126_3_ + 493，量化"暗区增益/马赛克指标"。

用法: python scripts\exp_ldg_strength.py
输出: demo_metrics\_ldg_strength\{metrics.csv, summary.md}
"""
from __future__ import annotations
import csv, os, subprocess, sys
import cv2, numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML

OUT = os.path.join(ROOT, "demo_metrics", "_ldg_strength")
XD = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
CASES = [
    ("xdark", os.path.join(XD, "xdark"), os.path.join(XD, "orig"), ".jpg"),
    ("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp"), None, ".png"),
    ("493", os.path.join(ROOT, "lol_test", "eval15", "low"), os.path.join(ROOT, "lol_test", "eval15", "high"), ".png"),
]
VARIANTS = [("base", ["--preprocess", "none"]),
            ("reg", ["--preprocess", "auto", "--gate-mode", "off"]),
            ("s08", ["--preprocess", "auto"]),
            ("s06", ["--preprocess", "auto", "--tile-strength", "0.6"]),
            ("s04", ["--preprocess", "auto", "--tile-strength", "0.4"])]


def imread(p):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def luma601(rgb):
    f = rgb.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def grain(rgb):
    y = luma601(rgb)
    return float(np.sqrt(((y - cv2.GaussianBlur(y, (0, 0), 2.0)) ** 2).mean()))


def dark_gain(out, low):
    yi = luma601(low); yo = luma601(out)
    m = yi < 8.0
    if m.sum() < 50:
        return float("nan")
    return float(yo[m].mean() / max(yi[m].mean(), 1e-6))


def run_one(img_path, args, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [PY, os.path.join(ROOT, "enhance.py"), img_path, "-o", out_dir, "-m", "sice"] + args
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    base = os.path.splitext(os.path.basename(img_path))[0]
    for ext in (".png", ".jpg", ".jpeg", ".bmp"):
        cand = os.path.join(out_dir, base + "_enhanced" + ext)
        if os.path.isfile(cand):
            return cand
    raise RuntimeError("no output for " + img_path)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, indir, refdir, ext in CASES:
        files = sorted(f for f in os.listdir(indir) if f.lower().endswith(ext))
        if name == "126_3_":
            files = [f for f in files if f == "126_3_.png"]
        for vname, vargs in VARIANTS:
            od = os.path.join(OUT, name, vname)
            for fn in files:
                ip = os.path.join(indir, fn); base = os.path.splitext(fn)[0]
                op = None
                for e in (".png", ".jpg", ".jpeg"):
                    c = os.path.join(od, base + "_enhanced" + e)
                    if os.path.isfile(c):
                        op = c; break
                if op is None:
                    op = run_one(ip, vargs, od)
                low = imread(ip); out = imread(op)
                rp = os.path.join(refdir, fn) if refdir and os.path.isfile(os.path.join(refdir, fn)) else None
                ref = imread(rp) if rp else None
                r = dict(dataset=name, variant=vname, image=base,
                         brightness=float(luma601(out).mean()),
                         dark_gain=dark_gain(out, low),
                         chroma_noise=ML.chroma_noise_global(out),
                         blob=ML.colored_blob_share(out),
                         pe_a=ML.artificial_edges(out), pe_b=ML.artificial_edges(out, dc=6.0, dy=3.0),
                         grain=grain(out), detail8=ML.detail_std8(out),
                         psnr=ML.psnr(out, ref) if ref is not None else float("nan"),
                         ssim=ML.ssim_rgb(out, ref) if ref is not None else float("nan"))
                rows.append(r)
                print(f"[{name:6s}] {vname:4s} {base:14s} 亮度 {r['brightness']:6.1f} 暗区增益 {r['dark_gain']:5.2f} 色噪 {r['chroma_noise']:6.2f} 彩块 {r['blob']:6.2f}% 伪边A {r['pe_a']:6.1f} 颗粒 {r['grain']:5.2f}", flush=True)
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("[ok] ->", os.path.join(OUT, "metrics.csv"), len(rows), "rows")


if __name__ == "__main__":
    raise SystemExit(main())