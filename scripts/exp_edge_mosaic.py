# -*- coding: utf-8 -*-
r"""第四个通道：边缘损失模型 + 去马赛克预处理（"带边缘损失的去马赛克版"）的对比实验。

四个版本（同一批图、同一 GT）：
  base       = 原版 Zero-DCE（-m sice，无预处理）
  final      = 去马赛克最终版（-m sice --preprocess auto）
  edge       = 边缘损失模型（-m edge，无预处理）
  edge_final = 带边缘损失的去马赛克版（-m edge --preprocess auto）  ← 新高通

三组有 GT 的数据：
  eval15  : 真实成对 15 对（GT=high），15 张
  darkset : 合成暗光 30 张（GT=orig）
  xdark   : 极暗合成 30 张（GT=orig，均值≈4.1）

指标：F_b(raw/norm)、CNR/D_eff(Y)、CNR/D_eff(CbCr)、伪边缘 A/B、最大彩色块、亮度、色度噪声、PSNR/SSIM。
掩码：yolov8seg 在 GT 图上的伪 GT 掩码（复用 evidence_*_v2 的缓存）。

用法：
    .venv\Scripts\python.exe scripts\exp_edge_mosaic.py
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib as ML  # noqa: E402

REPRO = Path(__file__).resolve().parents[1]
ENHANCE = REPRO / "enhance.py"
PY = sys.executable
OUT = REPRO / "demo_metrics" / "_edge_mosaic"

SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
DATASETS = {
    "eval15": dict(low=REPRO / "lol_test" / "eval15" / "low",
                   gt=REPRO / "lol_test" / "eval15" / "high",
                   cache=REPRO / "demo_metrics" / "evidence_eval15_v2",
                   ext=".png"),
    "darkset": dict(low=SEG / "data" / "darkset" / "images" / "dark",
                    gt=SEG / "data" / "darkset" / "images" / "orig",
                    cache=REPRO / "demo_metrics" / "evidence_darkset_v2",
                    ext=".jpg"),
    "xdark": dict(low=REPRO / "demo_metrics" / "_darkset5" / "images" / "xdark",
                  gt=REPRO / "demo_metrics" / "_darkset5" / "images" / "orig",
                  cache=REPRO / "demo_metrics" / "evidence_xdark_v2",
                  ext=".jpg"),
}
VARIANTS = {
    "base": ["-m", "sice"],
    "final": ["-m", "sice", "--preprocess", "auto"],
    "edge": ["-m", "edge"],
    "edge_final": ["-m", "edge", "--preprocess", "auto"],
}
METRICS = ["brightness", "chroma_noise", "f_raw", "f_norm", "cnr_y", "d_eff_y",
           "cnr_c", "d_eff_c", "pe_a", "pe_b", "blob", "psnr", "ssim"]


def load_u8(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def masks_of(cache: Path, stem: str) -> np.ndarray:
    p = cache / "_cache" / "seg" / stem / "patch" / f"{stem}_masks.npz"
    if not p.is_file():
        return np.zeros((0, 1, 1), np.uint8)
    return np.load(str(p))["masks"]


def run_enhance(src: Path, dst_dir: Path, extra: list[str]) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    outs = list(dst_dir.glob(src.stem + "_enhanced.*"))
    if outs:
        return outs[0]
    cmd = [PY, str(ENHANCE), str(src), "-o", str(dst_dir)] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败 {' '.join(extra)}\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    outs = sorted(dst_dir.glob("*_enhanced.*"))
    if not outs:
        raise RuntimeError(f"{dst_dir} 无输出")
    return outs[0]


def measure(u8: np.ndarray, gt: np.ndarray, masks: np.ndarray) -> dict:
    d = {
        "brightness": ML.brightness(u8),
        "chroma_noise": ML.chroma_noise_global(u8),
        "f_raw": ML.boundary_f(u8, gt)["f"],
        "f_norm": ML.boundary_f(u8, gt, normalize=True)["f"],
        "pe_a": ML.artificial_edges(u8),
        "pe_b": ML.artificial_edges(u8, dc=6.0, dy=3.0),
        "blob": ML.colored_blob_share(u8),
        "psnr": ML.psnr(u8, gt) if hasattr(ML, "psnr") else float("nan"),
        "ssim": ML.ssim_rgb(u8, gt) if hasattr(ML, "ssim_rgb") else float("nan"),
    }
    if masks.shape[0] > 0:
        cy = ML.cnr_masks(u8, masks, chroma=False)
        cc = ML.cnr_masks(u8, masks, chroma=True)
        d.update(cnr_y=cy.get("cnr_mean", float("nan")), d_eff_y=cy.get("d_eff_mean", float("nan")),
                 cnr_c=cc.get("cnr_mean", float("nan")), d_eff_c=cc.get("d_eff_mean", float("nan")),
                 n_obj=cy.get("n", 0))
    else:
        d.update(cnr_y=float("nan"), d_eff_y=float("nan"), cnr_c=float("nan"),
                 d_eff_c=float("nan"), n_obj=0)
    return d


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for ds, cfg in DATASETS.items():
        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        stems = sorted(p.stem for p in cfg["low"].iterdir() if p.suffix.lower() in exts)
        print(f"\n===== {ds}（{len(stems)} 张）====", flush=True)
        for i, stem in enumerate(stems, 1):
            low_p = next(p for p in cfg["low"].iterdir() if p.stem == stem)
            gt_p = next(p for p in cfg["gt"].iterdir() if p.stem == stem)
            gt = load_u8(gt_p)
            masks = masks_of(cfg["cache"], stem)
            row = {"dataset": ds, "image": stem, "n_obj": int(masks.shape[0])}
            for v, extra in VARIANTS.items():
                outp = run_enhance(low_p, OUT / ds / v, extra)
                u8 = load_u8(outp)
                if u8.shape != gt.shape:
                    u8 = cv2.resize(u8, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
                m = measure(u8, gt, masks)
                for k in METRICS:
                    row[f"{v}.{k}"] = m.get(k, float("nan"))
            all_rows.append(row)
            if i % 10 == 0 or i == len(stems):
                print(f"  [{i}/{len(stems)}] {stem}", flush=True)

    # CSV
    cols = ["dataset", "image", "n_obj"] + [f"{v}.{k}" for v in VARIANTS for k in METRICS]
    csv_p = OUT / "edge_mosaic_metrics.csv"
    with open(csv_p, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: ("" if isinstance(r.get(k), float) and not np.isfinite(r[k]) else r.get(k))
                        for k in cols})

    # 汇总
    def agg(ds: str, v: str, k: str) -> tuple[float, int]:
        xs = [r[f"{v}.{k}"] for r in all_rows if r["dataset"] == ds]
        xs = [x for x in xs if isinstance(x, float) and np.isfinite(x)]
        return (float(np.mean(xs)) if xs else float("nan")), len(xs)

    summary: dict = {}
    for ds in DATASETS:
        summary[ds] = {}
        for v in VARIANTS:
            summary[ds][v] = {k: {"mean": round(agg(ds, v, k)[0], 4), "n": agg(ds, v, k)[1]} for k in METRICS}
    (OUT / "edge_mosaic_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # markdown 摘要
    lines = ["# 带边缘损失的去马赛克版 vs 其他三版本（有 GT 数据）\n",
             "版本：base=原版；final=去马赛克最终版；edge=边缘损失模型；edge_final=边缘损失+去马赛克（新高通）\n"]
    for ds in DATASETS:
        lines.append(f"## {ds}\n")
        lines.append("| 指标 | base | final | edge | **edge_final** |")
        lines.append("|---|---|---|---|---|")
        for k in METRICS:
            cells = []
            for v in VARIANTS:
                m = summary[ds][v][k]["mean"]
                cells.append("—" if not np.isfinite(m) else f"{m:.4f}")
            lines.append(f"| {k} | " + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[ok] {csv_p}\n[ok] {OUT/'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
