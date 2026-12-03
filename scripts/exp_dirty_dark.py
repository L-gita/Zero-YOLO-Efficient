# -*- coding: utf-8 -*-
r""""更接近真实"的合成极暗图实验：两档噪声 + 原版/最终版增强 + 分割 mAP + 指标表。

背景：真实手机夜拍输入其实没那么脏（噪声主要来自增强放大），而之前的 xdark 太干净。
这里按两档目标把合成图做"脏"：
  lv05：色度噪声 ≈0.45（接近真实 01_真实拍摄 的输入水平 0.31~0.6）
  lv09：色度噪声 ≈0.85（接近 LOL eval15 低照输入 ≈1.0）

流程：合成 → 原版增强(-m sice)/最终版(--preprocess auto) → yolov8seg 评测 → 指标表 → 图。

用法（必须用 yolov8seg 的 venv，因为要跑 ultralytics）：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_dirty_dark.py
"""
from __future__ import annotations

import glob
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\12983\Documents\repro")
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
OUT = ROOT / "demo_metrics" / "_darkset6"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = SEG / "runs/exp/exp_orig/weights/best.pt"
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_lib as ML  # noqa: E402
from make_dirty_dark import DARK_SCALE, JPEG_Q, add_noise, darken, imread  # noqa: E402

LEVELS = {"lv05": (0.45, 0.40), "lv09": (0.85, 0.45)}
SOURCE = ROOT / "demo_metrics" / "_darkset4" / "images" / "orig"
LABELS_SRC = ROOT / "demo_metrics" / "_darkset5" / "labels" / "orig"


def measure(imgs):
    ch, lu = [], []
    for u8 in imgs:
        ch.append(ML.chroma_noise_global(u8))
        f, _ = ML.luma_noise_flat(u8, u8)
        lu.append(f)
    return float(np.mean(ch)), float(np.mean(lu))


def calibrate(darks, rng, target_c, target_l, n_sample=8):
    best = None
    sample = darks[:: max(1, len(darks) // n_sample)][:n_sample]
    for high_c in (4.0, 6.0, 8.0, 12.0, 16.0):
        for y_h in (3.0, 6.0, 10.0):
            imgs = [add_noise(d, rng, shot=0.6, read=1.6, high_c=high_c, low_c=4.0, y_h=y_h) for d in sample]
            c, l = measure(imgs)
            score = abs(c - target_c) / target_c + abs(l - target_l) / target_l
            if best is None or score < best[0]:
                best = (score, high_c, y_h, c, l)
    return best


def gen_level(name, darks, rng, target_c, target_l, cal):
    _, high_c, y_h, c, l = cal
    out = OUT / "images" / name
    out.mkdir(parents=True, exist_ok=True)
    for p, d in zip(sorted(glob.glob(str(SOURCE / "*.jpg"))), darks):
        u8 = add_noise(d, rng, shot=0.6, read=1.6, high_c=high_c, low_c=4.0, y_h=y_h)
        stem = Path(p).stem
        cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            out / (stem + ".jpg"))
    # 标签
    lab_dst = OUT / "labels" / name
    lab_dst.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(LABELS_SRC / "*.txt")):
        stem = Path(f).stem
        if (out / (stem + ".jpg")).is_file():
            (lab_dst / Path(f).name).write_text(Path(f).read_text(), encoding="utf-8")
    print(f"[gen] {name}: target c={target_c} l={target_l} -> cal c={c:.3f} l={l:.3f} hi={high_c} yh={y_h}")
    return {"name": name, "target_chroma": target_c, "target_luma": target_l,
            "calib_chroma": c, "calib_luma": l, "high_c": high_c, "y_h": y_h}


def enhance(name):
    for tag, extra in (("base", ["-m", "sice"]), ("final", ["--preprocess", "auto"])):
        src = str(OUT / "images" / name)
        dst = OUT / "images" / f"{name}_{tag}"
        cmd = [str(PY), str(ROOT / "enhance.py"), src, "-o", dst] + extra
        print("[enhance]", tag, name, flush=True)
        subprocess.run(cmd, check=True, cwd=str(ROOT), capture_output=True)
        lab_dst = OUT / "labels" / f"{name}_{tag}"
        lab_dst.mkdir(parents=True, exist_ok=True)
        for f in glob.glob(str(OUT / "labels" / name / "*.txt")):
            (lab_dst / Path(f).name).write_text(Path(f).read_text(), encoding="utf-8")


def make_yaml(name, variant):
    txt = (SEG / "data/darkset/dark.yaml").read_text(encoding="utf-8").splitlines()
    names = txt[txt.index("names:"):]
    body = [f"path: {OUT.as_posix()}", "train: images/orig", f"val: images/{variant}"] + names
    p = OUT / f"{variant}.yaml"
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def seg_eval(variants):
    import torch
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in variants:
        yp = make_yaml(v, v)
        m = model.val(data=str(yp), imgsz=640, conf=0.001, iou=0.7, split="val",
                      verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {"variant": v, "mask50": round(float(m.seg.map50), 4), "mask5095": round(float(m.seg.map), 4),
             "box50": round(float(m.box.map50), 4), "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4)}
        rows.append(r)
        print("  seg", v, r, flush=True)
    return rows


def find(dirp: Path, stem: str) -> Path | None:
    for ext in (".png", ".jpg"):
        for pat in (stem + "_enhanced" + ext, stem + ext):
            p = dirp / pat
            if p.is_file():
                return p
    return None


def metrics_table(levels):
    from compare_base_final import align  # noqa: F401  (keep import error visible if missing)
    out = []
    orig_dir = OUT / "images" / "orig"
    for lv in levels:
        name = lv["name"]
        for variant in (name, f"{name}_base", f"{name}_final"):
            vals = []
            for p in sorted(glob.glob(str(OUT / "images" / "orig" / "*.jpg"))):
                stem = Path(p).stem
                u8 = imread(p)
                vp = find(OUT / "images" / variant, stem)
                if vp is None:
                    continue
                v = cv2.cvtColor(cv2.imdecode(np.fromfile(str(vp), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                fb = ML.boundary_f(v, u8)
                pe_a = ML.artificial_edges(v)
                pe_b = ML.artificial_edges(v, dc=6.0, dy=3.0)
                vals.append(dict(bright=ML.brightness(v), chroma=ML.chroma_noise_global(v),
                                 f_raw=fb["f"], f_norm=ML.boundary_f(v, u8, normalize=True)["f"],
                                 pe_a=pe_a, pe_b=pe_b, blob=ML.colored_blob_share(v),
                                 psnr=ML.psnr(v, u8), ssim=ML.ssim_rgb(v, u8)))
            a = {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}
            a["level"] = name
            a["variant"] = variant.replace(name + "_", "").replace(name, "input")
            a["n"] = len(vals)
            out.append(a)
            print("  met", name, a["variant"], {k: round(v, 4) for k, v in a.items() if isinstance(v, float)}, flush=True)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    paths = sorted(glob.glob(str(SOURCE / "*.jpg")))
    origs = [imread(p) for p in paths]
    darks = [darken(o) for o in origs]
    levels = []
    for name, (tc, tl) in LEVELS.items():
        cal = calibrate(darks, rng, tc, tl)
        levels.append(gen_level(name, darks, rng, tc, tl, cal))
        enhance(name)
    variants = ["orig"]
    for lv in levels:
        variants += [lv["name"], lv["name"] + "_base", lv["name"] + "_final"]
    seg = seg_eval(variants)
    met = metrics_table(levels)
    (OUT / "summary.json").write_text(json.dumps({"levels": levels, "seg": seg, "metrics": met},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok] summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
