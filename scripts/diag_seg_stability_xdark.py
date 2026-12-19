# -*- coding: utf-8 -*-
r"""xdark 分割评估稳定性测试（在 yolov8seg 的 venv 里运行）。

对同一份图像/标签反复 val，比较 mask mAP50 / mAP50-95 / P / R 是否完全一致。
验证对象：
  xdark 输入（原图）
  fuse 默认输出（_edge_fuse/outputs/xdark/fuse/*_enhanced.png）
用法：
  <yolov8seg python> scripts\diag_seg_stability_xdark.py [--runs 2] [--tag xdark] [--images <dir>] [--out <json>]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile

ROOT = r"C:\Users\12983\Documents\repro"
WEIGHTS = r"C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt"
LABELS = os.path.join(ROOT, "demo_metrics", "_darkset5", "labels", "xdark")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tag", default="xdark")
    ap.add_argument("--images", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    from ultralytics import YOLO

    img_dir = args.images or os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark")
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".png", ".jpeg")))
    td = os.path.join(ROOT, "demo_metrics", "_xdark_stab", "seg_ds_" + args.tag)
    if os.path.isdir(td):
        shutil.rmtree(td)
    imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
    os.makedirs(imgs)
    os.makedirs(lbls)
    for f in files:
        stem = os.path.splitext(f)[0].replace("_enhanced", "")
        ext = os.path.splitext(f)[1].lower()
        shutil.copy2(os.path.join(img_dir, f), os.path.join(imgs, stem + ext))
        lab = os.path.join(LABELS, stem + ".txt")
        if os.path.isfile(lab):
            shutil.copy2(lab, os.path.join(lbls, stem + ".txt"))
    model = YOLO(WEIGHTS)
    names = model.names
    yp = os.path.join(td, "d.yaml")
    with open(yp, "w", encoding="utf-8") as fh:
        fh.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
        for i in sorted(names):
            fh.write(f"  {int(i)}: {names[i]}\n")

    rows = []
    for k in range(args.runs):
        res = model.val(data=yp, split="val", imgsz=args.imgsz, conf=0.001, iou=0.7,
                        plots=False, verbose=False, workers=0)
        r = {"tag": args.tag, "run": k + 1, "n_images": len(files),
             "mask_mAP50": round(float(res.seg.map50), 5),
             "mask_mAP50_95": round(float(res.seg.map), 5),
             "mask_P": round(float(res.seg.mp), 5),
             "mask_R": round(float(res.seg.mr), 5),
             "box_mAP50": round(float(res.box.map50), 5),
             "box_mAP50_95": round(float(res.box.map), 5)}
        rows.append(r)
        print("[seg-stab]", json.dumps(r, ensure_ascii=False), flush=True)
    out = args.out or os.path.join(ROOT, "demo_metrics", "_xdark_stab", f"seg_stability_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)
    print("[ok] ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
