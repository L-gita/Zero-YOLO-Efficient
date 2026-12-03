# -*- coding: utf-8 -*-
r"""真实成对 eval15：5 个版本的分割端到端对比（含"带边缘损失的去马赛克版"）。

版本：
  base        = 原版（-m sice，无预处理）
  final       = 去马赛克最终版（-m sice --preprocess auto）
  edge        = 边缘损失模型（-m edge）
  edge_final  = 带边缘损失的去马赛克版（-m edge --preprocess auto）
  gt          = 正常光 GT（自洽上限）

标签 = yolov8seg 在 GT 图上的伪 GT 掩码（复用 evidence_eval15_v2 缓存），同一套标签评所有版本。
用法（必须用 yolov8seg 的 venv）：
    C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
        scripts\eval_real_paired_seg4.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPRO = Path(__file__).resolve().parents[1]
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
EV15 = REPRO / "lol_test" / "eval15"
V2 = REPRO / "demo_metrics" / "evidence_eval15_v2"
EM = REPRO / "demo_metrics" / "_edge_mosaic" / "eval15"
OUT = REPRO / "demo_metrics" / "_real_paired_seg4"
NAMES = [f"c{i}" for i in range(80)]


def load_u8(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def mask_to_polygon(mask: np.ndarray, eps_ratio: float = 0.002):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None
    peri = cv2.arcLength(c, True)
    c = cv2.approxPolyDP(c, eps_ratio * peri, True).reshape(-1, 2)
    return c if len(c) >= 3 else None


def build_labels(stem: str, h: int, w: int, out_txt: Path) -> int:
    npz = V2 / "_cache" / "seg" / stem / "patch" / f"{stem}_masks.npz"
    lines = []
    if npz.is_file():
        d = np.load(str(npz))
        masks, cls = d["masks"], d["cls_ids"]
        for i in range(masks.shape[0]):
            poly = mask_to_polygon(masks[i])
            if poly is None:
                continue
            poly = poly.astype(np.float64)
            poly[:, 0] = np.clip(poly[:, 0] / (w - 1), 0, 1)
            poly[:, 1] = np.clip(poly[:, 1] / (h - 1), 0, 1)
            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly)
            lines.append(f"{int(cls[i])} {coords}")
    out_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def src_for(v: str, stem: str) -> Path:
    if v == "base":
        return V2 / "_cache" / "enhanced_base" / f"{stem}_enhanced.png"
    if v == "final":
        return V2 / "_cache" / "enhanced" / f"{stem}_enhanced.png"
    if v == "edge":
        return EM / "edge" / f"{stem}_enhanced.png"
    if v == "edge_final":
        return EM / "edge_final" / f"{stem}_enhanced.png"
    return EV15 / "high" / f"{stem}.png"


def main() -> int:
    import torch
    from ultralytics import YOLO

    variants = ["base", "final", "edge", "edge_final", "gt"]
    stems = sorted(p.stem for p in (EV15 / "low").glob("*.png"))
    if OUT.exists():
        shutil.rmtree(OUT)
    for v in variants:
        (OUT / "images" / v).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / v).mkdir(parents=True, exist_ok=True)

    n_obj = 0
    for s in stems:
        gt = load_u8(EV15 / "high" / f"{s}.png")
        h, w = gt.shape[:2]
        lbl = OUT / "labels" / "base" / f"{s}.txt"
        n_obj += build_labels(s, h, w, lbl)
        for v in variants:
            src = src_for(v, s)
            if not src.is_file():
                raise RuntimeError(f"缺文件 {src}")
            shutil.copy2(src, OUT / "images" / v / f"{s}.png")
            if v != "base":
                shutil.copy2(lbl, OUT / "labels" / v / f"{s}.txt")

    body = ["path: " + OUT.as_posix(), "train: images/base", "val: images/base", "names:"]
    body += [f"  - {n}" for n in NAMES]
    for v in variants:
        lines = list(body)
        lines[2] = f"val: images/{v}"
        (OUT / f"{v}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    model = YOLO(str(SEG / "runs/exp/exp_orig/weights/best.pt"))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in variants:
        m = model.val(data=str(OUT / f"{v}.yaml"), imgsz=640, conf=0.001, iou=0.7,
                      split="val", verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {"variant": v,
             "mask50": round(float(m.seg.map50), 4),
             "mask5095": round(float(m.seg.map), 4),
             "box50": round(float(m.box.map50), 4),
             "P": round(float(m.box.mp), 4),
             "R": round(float(m.box.mr), 4)}
        rows.append(r)
        print(f"{v:11s} mask50 {r['mask50']:.4f}  mask50-95 {r['mask5095']:.4f}  "
              f"box50 {r['box50']:.4f}  P {r['P']:.4f}  R {r['R']:.4f}", flush=True)

    (OUT / "real_paired_seg4.json").write_text(
        json.dumps({"n_images": len(stems), "n_objects": n_obj, "rows": rows},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] {len(stems)} 张 / {n_obj} 个伪 GT 目标；saved {OUT/'real_paired_seg4.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
