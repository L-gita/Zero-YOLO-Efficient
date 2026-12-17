# -*- coding: utf-8 -*-
r"""A/B 保色实验 — case2 分割 mAP 评测（在 yolov8seg 的 venv 里运行）。

输入：`demo_metrics/_ab_chroma/seg_inputs/case2/<variant>__<single|mf4|mf8>.png`
伪 GT：`demo_phone/seg_ref_case2/reference/reference/plain/reference_masks.npz`
输出：`demo_metrics/_ab_chroma/seg_case2.json`
"""
from __future__ import annotations

import json
import os
import tempfile

ROOT = r"C:\Users\12983\Documents\repro"
ABL = os.path.join(ROOT, "demo_metrics", "_ab_chroma")
SEGIN = os.path.join(ABL, "seg_inputs", "case2")
SEGREF = os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain")
WEIGHTS = r"C:\Users\12983\Documents\yolov8seg\runs\exp\exp_orig\weights\best.pt"

import sys  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from exp_unified_seg import case2_labels, yaml_for  # noqa: E402


def main() -> int:
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    lines = case2_labels()
    files = sorted(f for f in os.listdir(SEGIN) if f.endswith(".png"))
    rows = []
    for f in files:
        tag = os.path.splitext(f)[0]
        variant, inp = tag.split("__", 1)
        with tempfile.TemporaryDirectory(prefix="segval_ab_") as td:
            imgs, lbls = os.path.join(td, "images"), os.path.join(td, "labels")
            os.makedirs(imgs)
            os.makedirs(lbls)
            import shutil
            shutil.copy2(os.path.join(SEGIN, f), os.path.join(imgs, tag + ".png"))
            with open(os.path.join(lbls, tag + ".txt"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
            yp = os.path.join(td, "d.yaml")
            names = model.names
            with open(yp, "w", encoding="utf-8") as fh:
                fh.write(f"path: {td}\ntrain: images\nval: images\nnames:\n")
                for i in sorted(names):
                    fh.write(f"  {int(i)}: {names[i]}\n")
            res = model.val(data=yp, split="val", imgsz=1280, conf=0.001, iou=0.7,
                            plots=False, verbose=False, workers=0)
        r = {
            "variant": variant, "input": inp,
            "mask_mAP50": round(float(res.seg.map50), 4),
            "mask_mAP50_95": round(float(res.seg.map), 4),
            "box_mAP50": round(float(res.box.map50), 4),
            "box_mAP50_95": round(float(res.box.map), 4),
            "mask_P": round(float(res.seg.mp), 4),
            "mask_R": round(float(res.seg.mr), 4),
        }
        rows.append(r)
        print("[ab-seg]", json.dumps(r, ensure_ascii=False), flush=True)
    out = os.path.join(ABL, "seg_case2.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"pseudo_gt": {"npz": os.path.join(SEGREF, "reference_masks.npz"), "n_polygons": len(lines)},
                   "rows": rows}, fh, ensure_ascii=False, indent=2)
    print("[ok] ->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
