# -*- coding: utf-8 -*-
r"""门控分块/过渡/增益上限 实验（对应用户提问：493 绿色玩偶变光滑、8×8→10×10、交界处平滑、上限 8→10）

输出：demo_metrics\_tile_transition\metrics.csv + summary.md + visual sheet
变体：
  base            原版（--preprocess none）
  reg             常规输出（--gate-mode off）
  cur             当前默认（grid8, cap8, feather0.25, strength0.80）
  g10             grid10, cap8, feather0.25
  g10c10          grid10, cap10, feather0.25
  g10c10f5        grid10, cap10, feather0.5
  g10c10f10       grid10, cap10, feather1.0
  g10c10f20       grid10, cap10, feather2.0
  g10c10f10s6     grid10, cap10, feather1.0, strength0.6
  g10c8f10        grid10, cap8, feather1.0
  g10c10f10sm4    grid10, cap10, feather1.0, dark-smooth 4
  g8c10f5         grid8, cap10, feather0.5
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
OUT = os.path.join(ROOT, "demo_metrics", "_tile_transition")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML

IMGS = [
    ("493", os.path.join(ROOT, "lol_test", "eval15", "low", "493.png"), os.path.join(ROOT, "lol_test", "eval15", "high", "493.png")),
    ("748", os.path.join(ROOT, "lol_test", "eval15", "low", "748.png"), os.path.join(ROOT, "lol_test", "eval15", "high", "748.png")),
    ("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png"), None),
    ("101_0_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "101_0_.png"), None),
    ("665", os.path.join(ROOT, "lol_test", "eval15", "low", "665.png"), os.path.join(ROOT, "lol_test", "eval15", "high", "665.png")),
    ("778", os.path.join(ROOT, "lol_test", "eval15", "low", "778.png"), os.path.join(ROOT, "lol_test", "eval15", "high", "778.png")),
    ("12", os.path.join(ROOT, "demo_metrics", "_verify_bats", "input", "12.jpg"), None),
]
VARIANTS = [
    ("base", ["--preprocess", "none"]),
    ("reg", ["--preprocess", "auto", "--gate-mode", "off"]),
    ("cur", ["--preprocess", "auto"]),
    ("g10", ["--preprocess", "auto", "--tile-gate-grid", "10"]),
    ("g10c10", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10"]),
    ("g10c10f5", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10", "--tile-feather", "0.5"]),
    ("g10c10f10", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10", "--tile-feather", "1.0"]),
    ("g10c10f20", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10", "--tile-feather", "2.0"]),
    ("g10c10f10s6", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10", "--tile-feather", "1.0", "--tile-strength", "0.6"]),
    ("g10c8f10", ["--preprocess", "auto", "--tile-gate-grid", "10", "--tile-feather", "1.0"]),
    ("g10c10f10sm4", ["--preprocess", "auto", "--tile-gate-grid", "10", "--nb-gain-cap", "10", "--tile-feather", "1.0", "--dark-smooth", "4"]),
    ("g8c10f5", ["--preprocess", "auto", "--nb-gain-cap", "10", "--tile-feather", "0.5"]),
]


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite(p: str, rgb: np.ndarray) -> None:
    cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(p)


def grain(rgb: np.ndarray) -> float:
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    return float((y - cv2.GaussianBlur(y, (0, 0), 2.0)).std())


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, path, gt_path in IMGS:
        low = imread(path)
        gt = imread(gt_path) if gt_path else None
        for vname, extra in VARIANTS:
            d = os.path.join(OUT, vname, name)
            os.makedirs(d, exist_ok=True)
            cmd = [PY, os.path.join(ROOT, "enhance.py"), path, "-o", d, "-m", "sice"] + extra
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            if r.returncode != 0:
                print("FAIL", name, vname, r.stdout[-200:], r.stderr[-200:])
                continue
            cands = sorted(f for f in os.listdir(d) if f.endswith("_enhanced.png") or f.endswith("_enhanced.jpg"))
            if not cands:
                raise RuntimeError(f"no output in {d} | rc={r.returncode} | {r.stdout[-400:]} | {r.stderr[-300:]}")
            outp = os.path.join(d, cands[0])
            rgb = imread(outp)
            m = ML.measure_all(rgb, low, gt if gt is not None else None)
            fb_raw = ML.boundary_f(rgb, low, tol=2, normalize=False)
            fb_norm = ML.boundary_f(rgb, low, tol=2, normalize=True, lo=50, hi=120)
            m.update({
                "image": name, "variant": vname, "grain": grain(rgb),
                "f_b_raw": fb_raw["f"], "f_b_norm": fb_norm["f"],
                "psnr_vs_low": ML.psnr(rgb, low), "ssim_vs_low": ML.ssim_rgb(rgb, low),
            })
            rows.append(m)
        print("[done]", name)
    keys = ["image", "variant", "brightness", "chroma_noise_global", "chroma_noise_flat", "luma_noise_flat",
            "detail_std8", "detail_std3", "artificial_edges_lo", "artificial_edges_hi", "colored_blob_share",
            "saturation", "grain", "f_b_raw", "f_b_norm", "psnr_vs_ref", "ssim_vs_ref", "psnr_vs_low", "ssim_vs_low"]
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    print("[ok] metrics.csv", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
