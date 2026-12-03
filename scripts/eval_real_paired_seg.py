# -*- coding: utf-8 -*-
r"""真实成对集（eval15）端到端分割验证：色度轻平滑到底有没有改变"识别结果"。

思路：
  - 用 yolov8seg 在**正常光 GT 图**上预测的掩码作为"伪 GT 标签"（与正式评测同权重的标注替代品）；
  - 同一批标签下，分别评测 seg 在「原版基线图」与「最终版图」上的 mask mAP / P / R；
  - 两边用同一模型、同一标签，差异只来自图像质量 → 可回答"轻微色度优化是否真的改变识别"。

注意：伪 GT 由同一模型生成，属于"一致性"评测（bias 在对比中抵消），不能替代人工标注。

用法（必须用 yolov8seg 的 venv）：
    C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
        scripts\eval_real_paired_seg.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

REPRO = Path(__file__).resolve().parents[1]
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
EV15 = REPRO / "lol_test" / "eval15"
V2 = REPRO / "demo_metrics" / "evidence_eval15_v2"
OUT = REPRO / "demo_metrics" / "_real_paired_seg"
VARIANTS = ("base", "final", "gt")
NAMES = [f"c{i}" for i in range(80)]


def load_u8(p: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def mask_to_polygon(mask: np.ndarray, eps_ratio: float = 0.002) -> np.ndarray | None:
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


def main() -> int:
    import torch
    from ultralytics import YOLO

    stems = sorted(p.stem for p in (EV15 / "low").glob("*.png"))
    base_dir = V2 / "_cache" / "enhanced_base"
    final_dir = V2 / "_cache" / "enhanced"

    if OUT.exists():
        shutil.rmtree(OUT)
    for v in VARIANTS:
        (OUT / "images" / v).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / v).mkdir(parents=True, exist_ok=True)

    n_obj = 0
    for s in stems:
        gt = load_u8(EV15 / "high" / f"{s}.png")
        h, w = gt.shape[:2]
        lbl = OUT / "labels" / "base" / f"{s}.txt"
        n_obj += build_labels(s, h, w, lbl)
        for v, src in (("base", base_dir / f"{s}_enhanced.png"),
                       ("final", final_dir / f"{s}_enhanced.png"),
                       ("gt", EV15 / "high" / f"{s}.png")):
            shutil.copy2(src, OUT / "images" / v / f"{s}.png")
            dst_lbl = OUT / "labels" / v / f"{s}.txt"
            if dst_lbl.resolve() != lbl.resolve():
                shutil.copy2(lbl, dst_lbl)

    body = ["path: " + OUT.as_posix(),
            "train: images/base",
            "val: images/base",
            "names:"] + [f"  - {n}" for n in NAMES]
    (OUT / "base.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")
    for v in ("final", "gt"):
        lines = [ln for ln in body]
        lines[2] = f"val: images/{v}"
        (OUT / f"{v}.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")

    model = YOLO(str(SEG / "runs/exp/exp_orig/weights/best.pt"))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in VARIANTS:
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
        print(f"{v:6s} mask50 {r['mask50']:.4f}  mask50-95 {r['mask5095']:.4f}  "
              f"box50 {r['box50']:.4f}  P {r['P']:.4f}  R {r['R']:.4f}", flush=True)

    (OUT / "real_paired_seg.json").write_text(
        json.dumps({"n_images": len(stems), "n_objects": n_obj, "rows": rows},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] {len(stems)} 张 / {n_obj} 个伪 GT 目标；saved {OUT/'real_paired_seg.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
