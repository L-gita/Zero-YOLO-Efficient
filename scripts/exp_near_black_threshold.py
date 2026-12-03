# -*- coding: utf-8 -*-
r"""消融实验：把「近黑分支」亮度门槛从 5 调到 10，让 eval15 里 5~10 的真实成对图进入该分支。

三个版本对比（同一批图、同一 GT）：
  base    : 原版 Zero-DCE（-m sice，无任何预处理）
  normal  : 当前默认（--preprocess auto，门槛 5 → 这些图走 normal 分支：只做轻度色度平滑）
  nb10    : --preprocess auto --near-black-mean 10（强制走 near_black 分支：去块 + 中性抬亮 + 限增益 + 引导平滑）

指标：F_b(raw/norm)、CNR(Y)/D_eff(Y)、CNR(CbCr)/D_eff(CbCr)、伪边缘 A/B、彩色块、亮度、色度噪声。
掩码：yolov8seg 在 GT 正常光图上的伪 GT 掩码（与之前同口径）。

输出：JSON + markdown 片段 + 三联图（base / normal / nb10）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics_lib as ML  # noqa: E402
import preprocess as PP  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV15 = os.path.join(ROOT, "lol_test", "eval15")
V2 = os.path.join(ROOT, "demo_metrics", "evidence_eval15_v2")
OUT = os.path.join(ROOT, "demo_metrics", "exp_near_black_threshold")
PY = sys.executable
ENHANCE = os.path.join(ROOT, "enhance.py")


def load_u8(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def masks_of(stem: str) -> np.ndarray:
    p = os.path.join(V2, "_cache", "seg", stem, "patch", f"{stem}_masks.npz")
    if not os.path.isfile(p):
        return np.zeros((0, 1, 1), np.uint8)
    return np.load(p)["masks"]


def run_enhance(src: str, dst_dir: str, extra: list[str]) -> str:
    os.makedirs(dst_dir, exist_ok=True)
    cmd = [PY, ENHANCE, src, "-o", dst_dir] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败：{' '.join(extra)}\n{r.stdout}\n{r.stderr}")
    out = os.path.join(dst_dir, os.path.splitext(os.path.basename(src))[0] + "_enhanced.png")
    if not os.path.isfile(out):
        cands = [f for f in os.listdir(dst_dir) if f.endswith("_enhanced.png")]
        if not cands:
            raise RuntimeError(f"找不到输出：{dst_dir}")
        out = os.path.join(dst_dir, cands[0])
    return out


def measure(u8: np.ndarray, gt: np.ndarray, stem: str) -> dict:
    d: dict = {}
    d["brightness"] = ML.brightness(u8)
    d["chroma_noise"] = ML.chroma_noise_global(u8)
    fb = ML.boundary_f(u8, gt)
    fn = ML.boundary_f(u8, gt, normalize=True)
    d["f_raw"] = fb.get("f", float("nan"))
    d["f_norm"] = fn.get("f", float("nan"))
    ms = masks_of(stem)
    if ms.shape[0] > 0:
        cy = ML.cnr_masks(u8, ms, chroma=False)
        cc = ML.cnr_masks(u8, ms, chroma=True)
        d.update(cnr_y=cy.get("cnr_mean", float("nan")), d_eff_y=cy.get("d_eff_mean", float("nan")),
                 cnr_c=cc.get("cnr_mean", float("nan")), d_eff_c=cc.get("d_eff_mean", float("nan")),
                 n_obj=cy.get("n", 0))
    else:
        d.update(cnr_y=float("nan"), d_eff_y=float("nan"), cnr_c=float("nan"),
                 d_eff_c=float("nan"), n_obj=0)
    d["pe_a"] = ML.artificial_edges(u8)
    d["pe_b"] = ML.artificial_edges(u8, dc=6.0, dy=3.0)
    d["blob"] = ML.colored_blob_share(u8)
    return d


def main() -> int:
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(EV15, "low"))
                   if f.lower().endswith((".png", ".jpg", ".bmp")))
    lo_dir = os.path.join(OUT, "low")
    # 挑选 5 <= mean < 10 的图
    chosen = []
    for s in stems:
        p = os.path.join(EV15, "low", s + ".png")
        u8 = load_u8(p)
        m = ML.brightness(u8)
        if 5.0 <= m < 10.0:
            chosen.append((s, m, p))
    print(f"选中 {len(chosen)} 张：", [(s, round(m, 2)) for s, m, _p in chosen])

    variants = {
        "base": ["-m", "sice"],
        "normal": ["--preprocess", "auto"],
        "nb10": ["--preprocess", "auto", "--near-black-mean", "10"],
    }
    rows = []
    for s, m, p in chosen:
        gt = load_u8(os.path.join(EV15, "high", s + ".png"))
        rec = {"image": s, "bright_in": m, "variants": {}}
        for v, extra in variants.items():
            dst = os.path.join(OUT, v)
            out = run_enhance(p, dst, extra)
            u8 = load_u8(out)
            rec["variants"][v] = measure(u8, gt, s)
        rows.append(rec)

    # 汇总
    def agg(v: str, k: str) -> float:
        xs = [r["variants"][v][k] for r in rows if np.isfinite(r["variants"][v].get(k, np.nan))]
        return float(np.mean(xs)) if xs else float("nan")

    metrics = ["brightness", "chroma_noise", "f_raw", "f_norm", "cnr_y", "d_eff_y",
               "cnr_c", "d_eff_c", "pe_a", "pe_b", "blob"]
    summary = {v: {k: agg(v, k) for k in metrics} for v in variants}
    result = {"chosen": [[s, m] for s, m, _ in chosen], "summary": summary, "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "near_black_threshold.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print("\n== 汇总（均值，n=%d） ==" % len(rows))
    hdr = f"{'指标':>12} {'base':>10} {'normal(5)':>11} {'nb10':>10}"
    print(hdr)
    for k in metrics:
        print(f"{k:>12} {summary['base'][k]:>10.3f} {summary['normal'][k]:>11.3f} {summary['nb10'][k]:>10.3f}")
    print("\n[ok] saved", os.path.join(OUT, "near_black_threshold.json"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
