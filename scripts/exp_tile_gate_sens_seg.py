# -*- coding: utf-8 -*-
r"""分区/逐像素门控的近黑限增益 — 分割 mAP 评测（在 yolov8seg 的 venv 里运行）。

输入：`demo_metrics/_unified_ablation/seg_inputs/`
  case2/<variant>__<single|mf4|mf8>.png   伪 GT = seg_ref_case2\reference\reference\plain\reference_masks.npz
  xdark/<variant>__<stem>.jpg             伪 GT = _darkset5\labels\xdark\<stem>.txt（= 正常光 orig 的伪标注）

输出：`demo_metrics/_unified_ablation/seg_case2.json`、`seg_xdark.json`

运行：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_unified_seg.py --only case2
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_unified_seg.py --only xdark
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
ABL = os.path.join(ROOT, "demo_metrics", "_tile_gate_sens")
SEGIN = os.path.join(ABL, "seg_inputs")
SEGREF = os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain")
WEIGHTS = r"C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt"
XLAB = os.path.join(ROOT, "demo_metrics", "_darkset5", "labels", "xdark")


def mask_to_polygons(mask: np.ndarray):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys, area_min = [], mask.size * 0.0005
    for c in cnts:
        if cv2.contourArea(c) < area_min:
            continue
        ap = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
        if len(ap) >= 3:
            polys.append(ap)
    return polys


def case2_labels() -> list[str]:
    z = np.load(os.path.join(SEGREF, "reference_masks.npz"), allow_pickle=True)
    masks, cls = z["masks"], z["cls_ids"]
    H, W = masks.shape[1], masks.shape[2]
    lines = []
    for m, c in zip(masks, cls):
        for poly in mask_to_polygons(m):
            n = poly.copy()
            n[:, 0] /= W
            n[:, 1] /= H
            lines.append(f"{int(c)} " + " ".join(f"{v:.6f}" for v in n.reshape(-1)))
    return lines


def yaml_for(td: str) -> str:
    import torch  # noqa: F401  (ultralytics 环境)
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    names = model.names
    yp = os.path.join(td, "d.yaml")
    with open(yp, "w", encoding="utf-8") as f:
        f.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
        for i in sorted(names):
            f.write(f"  {int(i)}: {names[i]}\n")
    return yp


def val_one(model, img_path: str, label_lines: list[str], tag: str):
    with tempfile.TemporaryDirectory(prefix="segval_abl_") as td:
        imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
        os.makedirs(imgs)
        os.makedirs(lbls)
        ext = os.path.splitext(img_path)[1].lower()
        shutil.copy2(img_path, os.path.join(imgs, tag + ext))
        with open(os.path.join(lbls, tag + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines) + "\n")
        yp = os.path.join(td, "d.yaml")
        names = model.names
        with open(yp, "w", encoding="utf-8") as f:
            f.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
            for i in sorted(names):
                f.write(f"  {int(i)}: {names[i]}\n")
        res = model.val(data=yp, split="val", imgsz=1280, conf=0.001, iou=0.7,
                        plots=False, verbose=False, workers=0)
    return {
        "mask_mAP50": round(float(res.seg.map50), 4),
        "mask_mAP50_95": round(float(res.seg.map), 4),
        "box_mAP50": round(float(res.box.map50), 4),
        "box_mAP50_95": round(float(res.box.map), 4),
        "mask_P": round(float(res.seg.mp), 4),
        "mask_R": round(float(res.seg.mr), 4),
    }


def run_case2(model) -> list:
    d = os.path.join(SEGIN, "case2")
    files = sorted(f for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []
    if not files:
        print("[skip] case2 无输入图", d)
        return []
    lines = case2_labels()
    rows = []
    for f in files:
        tag = os.path.splitext(f)[0]          # <variant>__<input>
        variant, inp = tag.split("__", 1)
        r = val_one(model, os.path.join(d, f), lines, tag)
        r.update({"variant": variant, "input": inp})
        rows.append(r)
        print("[case2]", json.dumps(r, ensure_ascii=False), flush=True)
    out = os.path.join(ABL, "seg_case2.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"pseudo_gt": {"npz": os.path.join(SEGREF, "reference_masks.npz"), "n_polygons": len(lines)},
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print("[ok] ->", out, flush=True)
    return rows


def run_xdark(model) -> list:
    d = os.path.join(SEGIN, "xdark")
    files = sorted(f for f in os.listdir(d) if f.endswith(".jpg")) if os.path.isdir(d) else []
    if not files:
        print("[skip] xdark 无输入图", d)
        return []
    variants = {}
    for f in files:
        tag = os.path.splitext(f)[0]           # <variant>__<stem>
        variant, stem = tag.split("__", 1)
        variants.setdefault(variant, []).append((stem, os.path.join(d, f)))
    rows = []
    for variant, items in variants.items():
        with tempfile.TemporaryDirectory(prefix="segval_xd_") as td:
            imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
            os.makedirs(imgs)
            os.makedirs(lbls)
            for stem, p in items:
                shutil.copy2(p, os.path.join(imgs, stem + ".jpg"))
                src = os.path.join(XLAB, stem + ".txt")
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(lbls, stem + ".txt"))
            names = model.names
            yp = os.path.join(td, "d.yaml")
            with open(yp, "w", encoding="utf-8") as f:
                f.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
                for i in sorted(names):
                    f.write(f"  {int(i)}: {names[i]}\n")
            res = model.val(data=yp, split="val", imgsz=640, conf=0.001, iou=0.7,
                            plots=False, verbose=False, workers=0)
            r = {
                "variant": variant, "n_images": len(items),
                "mask_mAP50": round(float(res.seg.map50), 4),
                "mask_mAP50_95": round(float(res.seg.map), 4),
                "box_mAP50": round(float(res.box.map50), 4),
                "box_mAP50_95": round(float(res.box.map), 4),
                "mask_P": round(float(res.seg.mp), 4),
                "mask_R": round(float(res.seg.mr), 4),
            }
            rows.append(r)
            print("[xdark]", json.dumps(r, ensure_ascii=False), flush=True)
    out = os.path.join(ABL, "seg_xdark.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"pseudo_gt": {"labels": XLAB, "imgsz": 640}, "rows": rows}, f, ensure_ascii=False, indent=2)
    print("[ok] ->", out, flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["case2", "xdark", "all"], default="all")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    if args.only in ("case2", "all"):
        run_case2(model)
    if args.only in ("xdark", "all"):
        run_xdark(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
