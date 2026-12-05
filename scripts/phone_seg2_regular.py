# -*- coding: utf-8 -*-
r"""手机近黑成对实验（第 2 组）的 seg mAP：用参考图（正常光）的 seg 伪 GT，逐版本评估。

伪 GT：demo_phone\seg_ref_case2\reference\reference\plain\reference_masks.npz
每个版本单独 val（1 张图、7 个实例、4 个类别），mAP 只能同场景内横向比较。

在 yolov8seg 的 venv 里运行：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\phone_seg2_nearblack.py
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
CASE = os.path.join(ROOT, "demo_phone", "case2")
SEGREF = os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain")
WEIGHTS = r"C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt"
WANT = ["single_base", "single_final", "mf4_base", "mf4_final", "mf8_base", "mf8_final"]


def mask_to_polygons(mask: np.ndarray) -> list[np.ndarray]:
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys, area_min = [], mask.size * 0.0005
    for c in cnts:
        if cv2.contourArea(c) < area_min:
            continue
        ap = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2).astype(np.float32)
        if len(ap) >= 3:
            polys.append(ap)
    return polys


def main() -> int:
    from ultralytics import YOLO

    z = np.load(os.path.join(SEGREF, "reference_masks.npz"), allow_pickle=True)
    masks, cls, scores = z["masks"], z["cls_ids"], z["scores"]
    H, W = masks.shape[1], masks.shape[2]
    lines = []
    for m, c in zip(masks, cls):
        for poly in mask_to_polygons(m):
            n = poly.copy()
            n[:, 0] /= W
            n[:, 1] /= H
            lines.append(f"{int(c)} " + " ".join(f"{v:.6f}" for v in n.reshape(-1)))
    uniq = sorted(set(int(c) for c in cls))
    print(f"[伪GT] 掩码 {len(masks)} 个 → 多边形 {len(lines)} 条；类别 {uniq}")
    print(f"[真实内容] 类别 {[int(c) for c in cls]} 分数 {np.round(scores, 3).tolist()}")

    model = YOLO(WEIGHTS)
    names = model.names

    rows = []
    for key in WANT:
        img = os.path.join(CASE, "variants", key + ".png")
        if not os.path.isfile(img):
            print("[skip]", key, "缺图")
            continue
        with tempfile.TemporaryDirectory(prefix="segval2_") as td:
            imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
            os.makedirs(imgs)
            os.makedirs(lbls)
            shutil.copy2(img, os.path.join(imgs, key + ".png"))
            with open(os.path.join(lbls, key + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            yaml_path = os.path.join(td, "d.yaml")
            with open(yaml_path, "w", encoding="utf-8") as f:
                f.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
                for i in sorted(names):
                    f.write(f"  {int(i)}: {names[i]}\n")
            res = model.val(data=yaml_path, split="val", imgsz=1280, conf=0.001, iou=0.7,
                            plots=False, verbose=False, workers=0)
            row = {
                "variant": key,
                "mask_mAP50": round(float(res.seg.map50), 4),
                "mask_mAP50_95": round(float(res.seg.map), 4),
                "box_mAP50": round(float(res.box.map50), 4),
                "mask_P": round(float(res.seg.mp), 4),
                "mask_R": round(float(res.seg.mr), 4),
            }
        rows.append(row)
        print("[seg]", json.dumps(row, ensure_ascii=False))

    with open(os.path.join(CASE, "seg_map_regular.json"), "w", encoding="utf-8") as f:
        json.dump({"pseudo_gt": {"npz": os.path.join(SEGREF, "reference_masks.npz"),
                                 "classes": uniq, "n_masks": int(len(masks)), "n_polygons": len(lines)},
                   "rows": rows}, f, ensure_ascii=False, indent=2)
    print("[完成]", os.path.join(CASE, "seg_map_regular.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
