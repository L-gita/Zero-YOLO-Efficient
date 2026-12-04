# -*- coding: utf-8 -*-
r"""档2（近黑限增益 cap）+ 亮度微调 的 A/B 实验。

变体（每组输入）：
  base   : -m sice                       （原版基线）
  old    : --preprocess auto --near-black-mode replace --nb-strength fixed --dark-gamma 0.55
           （= 改动前的"最终版"行为，用于验证向后兼容）
  new    : --preprocess auto             （默认：cap + 强度自适应 + gamma 0.45）
  newg   : new + --y-gain 1.25           （再叠加亮度增益）

数据集：
  case2  : 手机近黑成对（single/mf4/mf8，参考图 = 正常光 DNG）
  xdark  : 30 张合成极暗（GT = orig）
  darkset: 30 张合成暗光（GT = orig）
  eval15 : 15 对真实成对（GT = high）

用法：
  python scripts\exp_cap_bright.py --dataset case2
  python scripts\exp_cap_bright.py --dataset all
"""
from __future__ import annotations

import argparse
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
OUT = os.path.join(ROOT, "demo_metrics", "cap_bright")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

VARIANTS = {
    "base": ["-m", "sice"],
    "old": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
            "--nb-strength", "fixed", "--dark-gamma", "0.55"],
    "r45f": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
             "--nb-strength", "fixed", "--dark-gamma", "0.45"],
    "r45fg": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "replace",
              "--nb-strength", "fixed", "--dark-gamma", "0.45", "--y-gain", "1.25"],
    "cap": ["-m", "sice", "--preprocess", "auto", "--near-black-mode", "cap",
            "--nb-strength", "auto", "--dark-gamma", "0.45"],
}


def imread_u8(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("读图失败: " + p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_enh(src: str, dst_dir: str, tag: str, args: list[str]) -> str:
    """跑 enhance.py，返回输出图路径。"""
    if os.path.isdir(dst_dir):
        for n in os.listdir(dst_dir):
            try:
                os.remove(os.path.join(dst_dir, n))
            except OSError:
                pass
    os.makedirs(dst_dir, exist_ok=True)
    before = set()
    cmd = [PY, ENH, src, "-o", dst_dir] + args
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败 {tag}: {r.stdout[-800:]}\n{r.stderr[-800:]}")
    after = [n for n in os.listdir(dst_dir) if n not in before]
    if not after:
        raise RuntimeError("没有新输出: " + tag)
    after.sort(key=lambda n: len(n))
    return os.path.join(dst_dir, after[0])


def metrics(img: np.ndarray, ref: np.ndarray | None) -> dict:
    y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    m = {
        "brightness": float(y.mean()),
        "p95": float(np.percentile(y, 95)),
        "chroma_noise": float(ML.chroma_noise_global(img)),
        "detail_std8": float(ML.detail_std8(img)),
        "blob": float(ML.colored_blob_share(img)),
        "pe_a": float(ML.artificial_edges(img)),
        "pe_b": float(ML.artificial_edges(img, dc=6.0, dy=3.0)),
        "sat": float(ML.saturation(img)),
    }
    if ref is not None:
        fb = ML.boundary_f(img, ref)
        m.update({
            "psnr": float(ML.psnr(img, ref)),
            "ssim": float(ML.ssim_rgb(img, ref)),
            "f_b_raw": float(fb["f"]),
            "f_b_norm": float(ML.boundary_f(img, ref, normalize=True)["f"]),
            "edge_p": float(fb["p"]),
            "edge_r": float(fb["r"]),
        })
    return m


def collect_case2() -> list[dict]:
    case = os.path.join(ROOT, "demo_phone", "case2")
    ref = imread_u8(os.path.join(case, "reference.png"))
    rows = []
    for key in ["single_8bit", "mf4_8bit", "mf8_8bit"]:
        src = os.path.join(case, key + ".png")
        for vname, vargs in VARIANTS.items():
            dst = os.path.join(OUT, "case2", vname)
            outp = run_enh(src, dst, f"{key}/{vname}", vargs)
            img = imread_u8(outp)
            rec = {"dataset": "case2", "image": key, "variant": vname}
            rec.update(metrics(img, ref))
            rows.append(rec)
            print(f"[case2] {key:10s} {vname:5s} 亮度 {rec['brightness']:6.2f} "
                  f"色噪 {rec['chroma_noise']:5.2f} 彩块 {rec['blob']:5.2f}% "
                  f"SSIM {rec.get('ssim', float('nan')):.4f} PSNR {rec.get('psnr', float('nan')):5.2f}")
    return rows


def _pairs_dir(img_dir: str, gt_dir: str) -> list[tuple[str, str]]:
    out = []
    for n in sorted(os.listdir(img_dir)):
        if os.path.splitext(n)[1].lower() not in (".png", ".jpg", ".jpeg"):
            continue
        p = os.path.join(img_dir, n)
        stem = os.path.splitext(n)[0]
        cands = [os.path.join(gt_dir, stem + ext) for ext in (".png", ".jpg", ".jpeg")]
        cands += [os.path.join(gt_dir, stem.replace("_enhanced", "") + ext) for ext in (".png", ".jpg")]
        gt = next((c for c in cands if os.path.isfile(c)), None)
        if gt:
            out.append((p, gt))
    return out


def collect_dir(name: str, img_dir: str, gt_dir: str, limit: int = 0) -> list[dict]:
    pairs = _pairs_dir(img_dir, gt_dir)
    if limit:
        pairs = pairs[:limit]
    rows = []
    for src, gtp in pairs:
        ref = imread_u8(gtp)
        stem = os.path.splitext(os.path.basename(src))[0]
        for vname, vargs in VARIANTS.items():
            dst = os.path.join(OUT, name, vname)
            outp = run_enh(src, dst, f"{stem}/{vname}", vargs)
            img = imread_u8(outp)
            rec = {"dataset": name, "image": stem, "variant": vname}
            rec.update(metrics(img, ref))
            rows.append(rec)
        print(f"[{name}] {stem:16s} 完成 {len(VARIANTS)} 变体")
    return rows


def summarize(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    # 按 dataset×variant 汇总
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["variant"]), []).append(r)
    lines = ["# 档2（近黑 cap）+ 亮度微调 A/B", "",
             "| 数据集 | 变体 | n | 亮度 | 色噪 | 彩块% | 伪边A | PSNR | SSIM | F_b(raw) | F_b(norm) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ds, v), rs in sorted(groups.items()):
        def avg(k):
            vals = [r[k] for r in rs if k in r and np.isfinite(r[k])]
            return float(np.mean(vals)) if vals else float("nan")
        lines.append(f"| {ds} | {v} | {len(rs)} | {avg('brightness'):.2f} | {avg('chroma_noise'):.2f} | "
                     f"{avg('blob'):.2f} | {avg('pe_a'):.1f} | {avg('psnr'):.2f} | {avg('ssim'):.4f} | "
                     f"{avg('f_b_raw'):.3f} | {avg('f_b_norm'):.3f} |")
    with open(path.replace(".csv", ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[ok]", path)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="case2", choices=["case2", "xdark", "darkset", "eval15", "all"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rows: list[dict] = []
    if args.dataset in ("case2", "all"):
        rows += collect_case2()
    if args.dataset in ("xdark", "all"):
        rows += collect_dir("xdark", os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark"),
                            os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig"), args.limit)
    if args.dataset in ("darkset", "all"):
        rows += collect_dir("darkset", os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "dark"),
                            os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "orig"), args.limit)
    if args.dataset in ("eval15", "all"):
        rows += collect_dir("eval15", os.path.join(ROOT, "lol_test", "eval15", "low"),
                            os.path.join(ROOT, "lol_test", "eval15", "high"), args.limit)
    if rows:
        summarize(rows, os.path.join(OUT, "cap_bright_metrics.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
