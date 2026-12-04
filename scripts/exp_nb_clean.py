# -*- coding: utf-8 -*-
r"""近黑"干净输入"方案实验：减少平滑（light/off）+ 去灰底（dehaze）。

用法: python scripts\exp_nb_clean.py
输出: demo_metrics\nb_clean\{nb_clean_metrics.csv,.md} + docs\fig_nb_clean_*.png
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
OUT = os.path.join(ROOT, "demo_metrics", "nb_clean")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

VARIANTS = {
    "base": ["-m", "sice"],
    "replace": ["-m", "sice", "--preprocess", "auto"],
    "light": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "light"],
    "off": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "off"],
    "replace_dh": ["-m", "sice", "--preprocess", "auto", "--dehaze", "0.6"],
    "light_dh": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "light", "--dehaze", "0.6"],
    "off_dh": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "off", "--dehaze", "0.6"],
    "replace_dhg": ["-m", "sice", "--preprocess", "auto", "--dehaze", "0.6", "--y-gain", "1.15"],
}


def imread(p: str) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def run(src: str, tag: str, args: list[str]) -> np.ndarray:
    d = os.path.join(OUT, "_out", tag)
    if os.path.isdir(d):
        for n in os.listdir(d):
            try:
                os.remove(os.path.join(d, n))
            except OSError:
                pass
    os.makedirs(d, exist_ok=True)
    r = subprocess.run([PY, ENH, src, "-o", d] + args, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-400:] + r.stderr[-400:])
    names = sorted([n for n in os.listdir(d) if "_enhanced" in n], key=len)
    return imread(os.path.join(d, names[0]))


def metrics(img: np.ndarray, ref: np.ndarray | None) -> dict:
    y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    m = {
        "brightness": float(y.mean()),
        "p5": float(np.percentile(y, 5)),
        "p50": float(np.percentile(y, 50)),
        "p95": float(np.percentile(y, 95)),
        "contrast": float(np.percentile(y, 95) - np.percentile(y, 5)),
        "chroma_noise": float(ML.chroma_noise_global(img)),
        "blob": float(ML.colored_blob_share(img)),
        "pe_a": float(ML.artificial_edges(img)),
        "sat": float(ML.saturation(img)),
    }
    if ref is not None:
        fb = ML.boundary_f(img, ref)
        m.update({"psnr": float(ML.psnr(img, ref)), "ssim": float(ML.ssim_rgb(img, ref)),
                  "f_b_raw": float(fb["f"]), "f_b_norm": float(ML.boundary_f(img, ref, normalize=True)["f"])})
    return m


def case2_rows() -> list[dict]:
    case = os.path.join(ROOT, "demo_phone", "case2")
    ref = imread(os.path.join(case, "reference.png"))
    rows = []
    for key in ["single_8bit", "mf4_8bit", "mf8_8bit"]:
        src = os.path.join(case, key + ".png")
        for v, a in VARIANTS.items():
            img = run(src, f"c2_{key}_{v}", a)
            rec = {"dataset": "case2", "image": key, "variant": v}
            rec.update(metrics(img, ref))
            rows.append(rec)
            print(f"[case2] {key:10s} {v:11s} Y {rec['brightness']:5.1f} p5 {rec['p5']:4.1f} "
                  f"C {rec['contrast']:5.1f} 色噪 {rec['chroma_noise']:4.2f} 彩块 {rec['blob']:5.2f}% "
                  f"SSIM {rec['ssim']:.4f} PSNR {rec['psnr']:5.2f}")
    return rows


def sample_rows(name: str, img_dir: str, gt_dir: str, stems: list[str]) -> list[dict]:
    rows = []
    for stem in stems:
        src = next((os.path.join(img_dir, stem + e) for e in (".jpg", ".png")
                    if os.path.isfile(os.path.join(img_dir, stem + e))), None)
        gt = next((os.path.join(gt_dir, stem + e) for e in (".jpg", ".png")
                   if os.path.isfile(os.path.join(gt_dir, stem + e))), None)
        if not src:
            continue
        ref = imread(gt) if gt else None
        for v, a in VARIANTS.items():
            img = run(src, f"{name}_{stem}_{v}", a)
            rec = {"dataset": name, "image": stem, "variant": v}
            rec.update(metrics(img, ref))
            rows.append(rec)
        print(f"[{name}] {stem} 完成 {len(VARIANTS)} 变体")
    return rows


def summarize(rows: list[dict]) -> None:
    os.makedirs(OUT, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(OUT, "nb_clean_metrics.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["variant"]), []).append(r)
    lines = ["# 近黑干净输入：减少平滑 + 去灰底", "",
             "| 数据集 | 变体 | n | 亮度 | p5(灰底) | 对比度p95-p5 | 色噪 | 彩块% | PSNR | SSIM | F_b(raw) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ds, v), rs in sorted(groups.items()):
        def avg(k):
            vals = [r[k] for r in rs if k in r and np.isfinite(r[k])]
            return float(np.mean(vals)) if vals else float("nan")
        lines.append(f"| {ds} | {v} | {len(rs)} | {avg('brightness'):.1f} | {avg('p5'):.1f} | "
                     f"{avg('contrast'):.1f} | {avg('chroma_noise'):.2f} | {avg('blob'):.2f} | "
                     f"{avg('psnr'):.2f} | {avg('ssim'):.4f} | {avg('f_b_raw'):.3f} |")
    with open(os.path.join(OUT, "nb_clean_metrics.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[ok]", os.path.join(OUT, "nb_clean_metrics.csv"))
    print("\n".join(lines))


def main() -> int:
    rows = []
    rows += case2_rows()
    rows += sample_rows("xdark", os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark"),
                        os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig"),
                        ["000000000009"])
    rows += sample_rows("eval15", os.path.join(ROOT, "lol_test", "eval15", "low"),
                        os.path.join(ROOT, "lol_test", "eval15", "high"), ["493", "748"])
    summarize(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
