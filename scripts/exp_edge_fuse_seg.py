# -*- coding: utf-8 -*-
r"""边缘损失 × fuse2_50 — 分割 mAP 评测（在 yolov8seg 的 venv 里运行）。

输入：demo_metrics/_edge_fuse/seg_inputs/{case2,xdark}/<variant>__<stem>.png
伪 GT：case2 = demo_phone/seg_ref_case2/.../reference_masks.npz（7 个目标）；
       xdark = demo_metrics/_darkset5/labels/xdark/<stem>.txt（orig 的伪标注）
权重：C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt
输出：demo_metrics/_edge_fuse/seg_case2.json、seg_xdark.json
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

ROOT = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(ROOT, "demo_metrics", "_edge_fuse")
SEGIN = os.path.join(OUT, "seg_inputs")
SEGREF = os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain")
WEIGHTS = r"C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt"
XLAB = os.path.join(ROOT, "demo_metrics", "_darkset5", "labels", "xdark")

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from exp_unified_seg import case2_labels, mask_to_polygons  # noqa: E402  (import pure-python helpers only)


def yaml_for(td: str, names) -> str:
    yp = os.path.join(td, "d.yaml")
    with open(yp, "w", encoding="utf-8") as f:
        f.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
        for i in sorted(names):
            f.write(f"  {int(i)}: {names[i]}\n")
    return yp


def val_one(model, img_path: str, label_lines, tag: str, imgsz: int, ext: str):
    with tempfile.TemporaryDirectory(prefix="segval_ef_") as td:
        imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
        os.makedirs(imgs)
        os.makedirs(lbls)
        shutil.copy2(img_path, os.path.join(imgs, tag + ext))
        with open(os.path.join(lbls, tag + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(label_lines) + "\n")
        yp = yaml_for(td, model.names)
        res = model.val(data=yp, split="val", imgsz=imgsz, conf=0.001, iou=0.7,
                        plots=False, verbose=False, workers=0)
    return {
        "mask_mAP50": round(float(res.seg.map50), 4),
        "mask_mAP50_95": round(float(res.seg.map), 4),
        "box_mAP50": round(float(res.box.map50), 4),
        "box_mAP50_95": round(float(res.box.map), 4),
        "mask_P": round(float(res.seg.mp), 4),
        "mask_R": round(float(res.seg.mr), 4),
    }


def run_case2(model):
    d = os.path.join(SEGIN, "case2")
    files = sorted(f for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []
    lines = case2_labels()
    rows = []
    for f in files:
        tag = os.path.splitext(f)[0]
        variant, inp = tag.split("__", 1)
        r = val_one(model, os.path.join(d, f), lines, tag, 1280, ".png")
        r.update({"variant": variant, "input": inp})
        rows.append(r)
        print("[case2]", json.dumps(r, ensure_ascii=False), flush=True)
    with open(os.path.join(OUT, "seg_case2.json"), "w", encoding="utf-8") as fh:
        json.dump({"pseudo_gt": {"npz": os.path.join(SEGREF, "reference_masks.npz"), "n_polygons": len(lines)},
                   "rows": rows}, fh, ensure_ascii=False, indent=2)
    print("[ok] -> seg_case2.json", flush=True)


def run_xdark(model):
    d = os.path.join(SEGIN, "xdark")
    files = sorted(f for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []
    variants = {}
    for f in files:
        tag = os.path.splitext(f)[0]
        variant, stem = tag.split("__", 1)
        variants.setdefault(variant, []).append((stem, os.path.join(d, f)))
    rows = []
    for variant, items in variants.items():
        with tempfile.TemporaryDirectory(prefix="segval_xd_") as td:
            imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
            os.makedirs(imgs)
            os.makedirs(lbls)
            for stem, p in items:
                shutil.copy2(p, os.path.join(imgs, stem + ".png"))
                src = os.path.join(XLAB, stem + ".txt")
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(lbls, stem + ".txt"))
            yp = yaml_for(td, model.names)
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
    with open(os.path.join(OUT, "seg_xdark.json"), "w", encoding="utf-8") as fh:
        json.dump({"pseudo_gt": {"labels": XLAB, "imgsz": 640}, "rows": rows}, fh, ensure_ascii=False, indent=2)
    print("[ok] -> seg_xdark.json", flush=True)


def main() -> int:
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    run_case2(model)
    run_xdark(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
