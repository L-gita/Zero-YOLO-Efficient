# -*- coding: utf-8 -*-
r"""多帧平均（MFNR）对"最终版 vs 原版基线"的影响：合成实验。

思路：真实的"暗光单帧"= 场景 + 噪声。取 darkset 的干净暗场景 S（30 张 COCO，均值≈30），
合成 N 个独立噪声帧 F_i = S + noise_i，平均得到 MFNR_N（噪声按 √N 下降）：
  single = F_1（单帧，8-bit）
  mf4    = mean(F_1..F_4)   → 噪声 ×0.5
  mf16   = mean(F_1..F_16)  → 噪声 ×0.25
每档都跑：原版基线（-m sice）与去噪最终版（--preprocess auto），算指标 + yolov8s-seg mask mAP。

目的：回答"用了多帧平均之后，我们的最终版还有没有效果、相对基线还剩多少提升"。

用法：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_mfnr.py
"""
from __future__ import annotations

import glob
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\12983\Documents\repro")
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
import os as _os
_TAG = _os.environ.get("MFNR_TAG", "")
OUT = ROOT / "demo_metrics" / ("_mfnr" + _TAG)
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = SEG / "runs/exp/exp_orig/weights/best.pt"
SRC_DIR = Path(_os.environ.get("MFNR_SRC", str(ROOT / "demo_metrics" / "_darkset4" / "images" / "dark")))
LABELS_SRC = ROOT / "demo_metrics" / "_darkset5" / "labels" / "orig"
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_lib as ML  # noqa: E402

# 噪声参数：参考真实暗图输入口径（luma≈0.99、chroma≈0.64）
NOISE = {"luma": 1.0, "hi": 0.55, "lo": 0.35}
N_LIST = [4, 16]
CONDS = ["single", "mf4", "mf16"]
VARIANTS = []
for c in CONDS:
    VARIANTS += [c, c + "_base", c + "_final"]


def imread(p) -> np.ndarray:
    u8 = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def new_frame(scene: np.ndarray, rng) -> np.ndarray:
    ycc = cv2.cvtColor(scene, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    h, w = ycc.shape[:2]
    ycc[:, :, 0] += rng.normal(0, 1, (h, w)).astype(np.float32) * NOISE["luma"]
    ycc[:, :, 1:] += rng.normal(0, 1, (h, w, 2)).astype(np.float32) * NOISE["hi"]
    lh, lw = max(2, h // 8), max(2, w // 8)
    low = rng.normal(0, 1, (lh, lw, 2)).astype(np.float32) * NOISE["lo"]
    ycc[:, :, 1:] += cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def imwrite(p: Path, rgb: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(str(p))


def make_cond(cond, scenes, stems, rng):
    n = {"single": 1, "mf4": 4, "mf16": 16}[cond]
    d = OUT / "images" / cond
    for stem, s in zip(stems, scenes):
        acc = np.zeros(s.shape, np.float32)
        for _ in range(n):
            acc += new_frame(s, rng).astype(np.float32)
        imwrite(d / (stem + ".png"), np.clip(acc / n + 0.5, 0, 255).astype(np.uint8))
    lab = OUT / "labels" / cond
    lab.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(LABELS_SRC / "*.txt")):
        shutil.copyfile(f, lab / Path(f).name)
    print(f"[gen] {cond} (n={n})", flush=True)


def copy_orig(scenes_dir: Path, stems):
    d = OUT / "images" / "orig"
    d.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        for ext in (".jpg", ".png"):
            p = scenes_dir / (stem + ext)
            if p.is_file():
                shutil.copyfile(p, d / (stem + ext))
                break
    lab = OUT / "labels" / "orig"
    lab.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(LABELS_SRC / "*.txt")):
        shutil.copyfile(f, lab / Path(f).name)


def enhance(cond):
    for tag, extra in (("base", ["-m", "sice"]), ("final", ["--preprocess", "auto"])):
        dst = OUT / "images" / f"{cond}_{tag}"
        print("[enhance]", cond, tag, flush=True)
        subprocess.run([str(PY), str(ROOT / "enhance.py"), str(OUT / "images" / cond), "-o", str(dst)] + extra,
                       check=True, cwd=str(ROOT), capture_output=True)
        lab = OUT / "labels" / f"{cond}_{tag}"
        lab.mkdir(parents=True, exist_ok=True)
        for f in glob.glob(str(OUT / "labels" / cond / "*.txt")):
            shutil.copyfile(f, lab / (Path(f).stem + "_enhanced.txt"))


def yaml_for(v):
    names = (SEG / "data/darkset/dark.yaml").read_text(encoding="utf-8").split("names:")[1]
    body = [f"path: {OUT.as_posix()}", "train: images/orig", f"val: images/{v}", "names:"] + names.strip("\n").splitlines()
    p = OUT / f"{v}.yaml"
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def seg_eval():
    import torch
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in ["orig"] + VARIANTS:
        m = model.val(data=str(yaml_for(v)), imgsz=640, conf=0.001, iou=0.7, split="val",
                      verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {"variant": v, "mask50": round(float(m.seg.map50), 4), "mask5095": round(float(m.seg.map), 4),
             "box50": round(float(m.box.map50), 4), "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4)}
        rows.append(r)
        print("  seg", r, flush=True)
    return rows


def find(d, stem):
    for ext in (".png", ".jpg"):
        for pat in (stem + "_enhanced" + ext, stem + ext):
            p = d / pat
            if p.is_file():
                return p
    return None


def metrics(stems):
    rows = []
    for v in ["orig"] + VARIANTS:
        vals = []
        for stem in stems:
            g = imread(OUT / "images" / "orig" / (stem + ".jpg"))
            p = find(OUT / "images" / v, stem)
            if p is None:
                continue
            im = imread(p)
            vals.append(dict(bright=ML.brightness(im), chroma=ML.chroma_noise_global(im),
                             f_raw=ML.boundary_f(im, g)["f"], f_norm=ML.boundary_f(im, g, normalize=True)["f"],
                             pe_a=ML.artificial_edges(im), blob=ML.colored_blob_share(im),
                             psnr=ML.psnr(im, g), ssim=ML.ssim_rgb(im, g)))
        a = {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}
        a["variant"] = v
        rows.append(a)
        print("  met", v, {k: round(val, 3) for k, val in a.items() if isinstance(val, float)}, flush=True)
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261206)
    paths = sorted(glob.glob(str(SRC_DIR / "*.jpg")))
    stems = [Path(p).stem for p in paths]
    scenes = [imread(p) for p in paths]
    copy_orig(SRC_DIR, stems)
    for c in CONDS:
        make_cond(c, scenes, stems, rng)
        enhance(c)
    seg = seg_eval()
    met = metrics(stems)
    (OUT / "summary.json").write_text(json.dumps({"noise": NOISE, "seg": seg, "metrics": met}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print("[ok]", OUT / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
