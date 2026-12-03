# -*- coding: utf-8 -*-
r"""修正标签命名后，重新评测 _darkset6（两档"更脏"合成极暗图）的分割 mAP。

原因：enhance.py 输出的文件名是 <stem>_enhanced.jpg，而标签必须同名 → 需要
把标签复制成 <stem>_enhanced.txt，否则 ultralytics 会全部当背景（0 实例）。

用法：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\eval_dirty_seg.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
from pathlib import Path

ROOT = Path(r"C:\Users\12983\Documents\repro")
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
OUT = ROOT / "demo_metrics" / "_darkset6"
WEIGHTS = SEG / "runs/exp/exp_orig/weights/best.pt"
VARIANTS = ["orig", "lv05", "lv05_base", "lv05_final", "lv09", "lv09_base", "lv09_final"]


def fix_labels(variant: str) -> None:
    img_dir = OUT / "images" / variant
    src = OUT / "labels" / "orig"
    dst = OUT / "labels" / variant
    dst.mkdir(parents=True, exist_ok=True)
    enh = variant.endswith("_base") or variant.endswith("_final")
    for f in glob.glob(str(src / "*.txt")):
        stem = Path(f).stem
        target = stem + ("_enhanced.txt" if enh else ".txt")
        if (img_dir / (stem + ("_enhanced.jpg" if enh else ".jpg"))).is_file():
            dstp = dst / target
            if str(dstp.resolve()) == str(Path(f).resolve()):
                continue
            shutil.copyfile(f, dstp)
    # 清掉 ultralytics 的旧缓存，避免读到空标签
    for c in glob.glob(str(OUT / "labels" / (variant + ".cache"))):
        os.remove(c)


def make_yaml(variant: str) -> Path:
    txt = (SEG / "data/darkset/dark.yaml").read_text(encoding="utf-8").splitlines()
    names = txt[txt.index("names:"):]
    body = [f"path: {OUT.as_posix()}", "train: images/orig", f"val: images/{variant}"] + names
    p = OUT / f"{variant}.yaml"
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def main() -> int:
    import torch
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in VARIANTS:
        fix_labels(v)
        n_img = len(glob.glob(str(OUT / "images" / v / "*.jpg")))
        n_lab = len(glob.glob(str(OUT / "labels" / v / "*.txt")))
        yp = make_yaml(v)
        m = model.val(data=str(yp), imgsz=640, conf=0.001, iou=0.7, split="val",
                      verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {"variant": v, "images": n_img, "labels": n_lab,
             "mask50": round(float(m.seg.map50), 4), "mask5095": round(float(m.seg.map), 4),
             "box50": round(float(m.box.map50), 4),
             "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4)}
        rows.append(r)
        print("  seg", r, flush=True)
    (OUT / "seg.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok]", OUT / "seg.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
