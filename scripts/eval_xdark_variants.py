# -*- coding: utf-8 -*-
r"""在极暗（xdark）/ 原版基线（base_x）/ 最终版（final_x）/ 正常光（orig）上评测 YOLOv8-seg。

回答的问题："极端暗光下，我们的最终版（限增益）相比原版基线，
对实例分割是更好还是更差？" —— 用用户自己的 yolov8seg 模型（exp_orig）+ 同一套标签。

用法（必须用 yolov8seg 的 venv）：
    C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
        scripts\eval_xdark_variants.py

输出：metrics_evidence 目录下的 xdark_eval.json + 控制台表格。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPRO = Path(__file__).resolve().parents[1]
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
DATA = REPRO / "demo_metrics" / "_darkset5"
OUT = REPRO / "demo_metrics" / "_xdark_eval"
VARIANTS = ("orig", "xdark", "base_x", "final_x")


def write_yamls() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    txt = (SEG / "data/darkset/dark.yaml").read_text(encoding="utf-8").splitlines()
    names = txt[txt.index("names:"):]
    for v in VARIANTS:
        body = [f"path: {DATA.as_posix()}", "train: images/orig", f"val: images/{v}"] + names
        (OUT / f"{v}.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")


def main() -> int:
    import torch
    from ultralytics import YOLO

    write_yamls()
    model = YOLO(str(SEG / "runs/exp/exp_orig/weights/best.pt"))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in VARIANTS:
        m = model.val(data=str(OUT / f"{v}.yaml"), imgsz=640, conf=0.001, iou=0.7,
                      split="val", verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {
            "variant": v,
            "mask50": round(float(m.seg.map50), 4),
            "mask5095": round(float(m.seg.map), 4),
            "box50": round(float(m.box.map50), 4),
            "P": round(float(m.box.mp), 4),
            "R": round(float(m.box.mr), 4),
        }
        rows.append(r)
        print(f"{v:8s} mask50 {r['mask50']:.4f}  mask50-95 {r['mask5095']:.4f}  "
              f"box50 {r['box50']:.4f}  P {r['P']:.4f}  R {r['R']:.4f}", flush=True)
    (OUT / "xdark_eval.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[ok] saved", OUT / "xdark_eval.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
