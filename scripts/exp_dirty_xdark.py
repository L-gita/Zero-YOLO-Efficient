# -*- coding: utf-8 -*-
r"""把"压出来的近黑图"（_darkset5\xdark，均值 4.09）做得更脏，逼近真实近黑图的噪声水平，
然后跑 原版/最终版 增强 + yolov8-seg（mask mAP 等）+ 指标表。

真实近黑图的噪声参考（我们自己的指标口径）：
  real `低照图库\01_真实拍摄_ZeroDCEpp`（64 张，均值 17.4）：luma 0.598 / chroma 0.307
  real eval15 low（15 张，均值 15.2）：luma 0.994 / chroma 1.042
  synthetic xdark（30 张，均值 4.09）：luma 0.614 / chroma 0.171  ← 太干净
本实验两档目标：
  lv04：chroma≈0.45、luma≈0.65（接近"真实拍摄"那批）
  lv08：chroma≈0.85、luma≈0.90（接近 eval15 那批）
噪声加在 8-bit YCrCb 空间（小幅！σ 只有 0.2~1.5 灰阶，不会像上一版那样毁内容）+ 低频色斑 + JPEG q92。

用法（用 yolov8seg 的 venv，含 ultralytics）：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_dirty_xdark.py
"""
from __future__ import annotations

import glob
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\12983\Documents\repro")
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
OUT = ROOT / "demo_metrics" / "_darkset8"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = SEG / "runs/exp/exp_orig/weights/best.pt"
SRC_DARK = ROOT / "demo_metrics" / "_darkset5" / "images" / "xdark"
SRC_ORIG = ROOT / "demo_metrics" / "_darkset4" / "images" / "orig"
SRC_LABELS = ROOT / "demo_metrics" / "_darkset5" / "labels" / "orig"
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_lib as ML  # noqa: E402

LEVELS = {"lv04": (0.45, 0.65), "lv08": (0.85, 0.90)}
VARIANTS = ["orig", "lv00", "lv00_base", "lv00_final",
            "lv04", "lv04_base", "lv04_final", "lv08", "lv08_base", "lv08_final"]


def imread(p) -> np.ndarray:
    u8 = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def imwrite(p: Path, rgb: np.ndarray, q: int = 95) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])[1].tofile(str(p))


def add_noise(rgb: np.ndarray, rng: np.random.Generator, hi: float, lo: float,
              luma: float, jpeg_q: int = 92) -> np.ndarray:
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    h, w = ycc.shape[:2]
    if luma > 0:
        ycc[:, :, 0] += rng.normal(0, 1, (h, w)).astype(np.float32) * luma
    if hi > 0:
        ycc[:, :, 1:] += rng.normal(0, 1, (h, w, 2)).astype(np.float32) * hi
    if lo > 0:
        lh, lw = max(2, h // 8), max(2, w // 8)
        low = rng.normal(0, 1, (lh, lw, 2)).astype(np.float32) * lo
        ycc[:, :, 1:] += cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def measure(imgs) -> tuple[float, float, float]:
    bright = float(np.mean([ML.brightness(x) for x in imgs]))
    chroma = float(np.mean([ML.chroma_noise_global(x) for x in imgs]))
    luma = float(np.mean([ML.luma_noise_flat(x, x)[0] for x in imgs]))
    return bright, chroma, luma


def calibrate(darks, rng, target_c, target_l, n=10):
    sample = darks[:: max(1, len(darks) // n)][:n]
    best = None
    for hi, lo, lu in itertools.product((0.2, 0.4, 0.6, 0.9, 1.2), (0.2, 0.5, 0.8), (0.0, 0.3, 0.6)):
        imgs = [add_noise(x, rng, hi, lo, lu) for x in sample]
        b, c, l = measure(imgs)
        score = abs(c - target_c) / target_c + abs(l - target_l) / max(target_l, 1e-6)
        if best is None or score < best[0]:
            best = (score, hi, lo, lu, b, c, l)
    print(f"[cal] hi={best[1]} lo={best[2]} luma={best[3]} -> bright={best[4]:.2f} chroma={best[5]:.3f} luma_noise={best[6]:.3f}",
          flush=True)
    return {"chroma_hi": best[1], "chroma_lo": best[2], "luma_sigma": best[3],
            "bright": best[4], "chroma": best[5], "luma_noise": best[6]}


def build(name, darks, stems, rng, cal):
    img_dir = OUT / "images" / name
    for stem, d in zip(stems, darks):
        imwrite(img_dir / (stem + ".jpg"), add_noise(d, rng, cal["chroma_hi"], cal["chroma_lo"], cal["luma_sigma"]))
    lab = OUT / "labels" / name
    lab.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(SRC_LABELS / "*.txt")):
        shutil.copyfile(f, lab / Path(f).name)
    print(f"[gen] {name} -> {len(stems)} imgs", flush=True)


def copy_plain(name, src: Path, stems):
    dst = OUT / "images" / name
    dst.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        for ext in (".jpg", ".png"):
            p = src / (stem + ext)
            if p.is_file():
                shutil.copyfile(p, dst / (stem + ext))
                break
    lab = OUT / "labels" / name
    lab.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(SRC_LABELS / "*.txt")):
        shutil.copyfile(f, lab / Path(f).name)


def enhance(name):
    for tag, extra in (("base", ["-m", "sice"]), ("final", ["--preprocess", "auto"])):
        dst = OUT / "images" / f"{name}_{tag}"
        print("[enhance]", name, tag, flush=True)
        subprocess.run([str(PY), str(ROOT / "enhance.py"), str(OUT / "images" / name), "-o", str(dst)] + extra,
                       check=True, cwd=str(ROOT), capture_output=True)
        lab = OUT / "labels" / f"{name}_{tag}"
        lab.mkdir(parents=True, exist_ok=True)
        for f in glob.glob(str(OUT / "labels" / name / "*.txt")):
            shutil.copyfile(f, lab / (Path(f).stem + "_enhanced.txt"))


def yaml_for(variant) -> Path:
    names = ["names:"]
    src_yaml = SEG / "data/darkset/dark.yaml"
    names = src_yaml.read_text(encoding="utf-8").split("names:")[1]
    body = [f"path: {OUT.as_posix()}", "train: images/orig", f"val: images/{variant}", "names:"] + names.strip("\n").splitlines()
    p = OUT / f"{variant}.yaml"
    p.write_text("\n".join(body) + "\n", encoding="utf-8")
    return p


def seg_eval():
    import torch
    from ultralytics import YOLO
    model = YOLO(str(WEIGHTS))
    dev = 0 if torch.cuda.is_available() else "cpu"
    rows = []
    for v in VARIANTS:
        m = model.val(data=str(yaml_for(v)), imgsz=640, conf=0.001, iou=0.7, split="val",
                      verbose=False, device=dev, workers=0,
                      project=str(OUT / "val"), name=v, exist_ok=True)
        r = {"variant": v, "mask50": round(float(m.seg.map50), 4), "mask5095": round(float(m.seg.map), 4),
             "box50": round(float(m.box.map50), 4), "P": round(float(m.box.mp), 4), "R": round(float(m.box.mr), 4)}
        rows.append(r)
        print("  seg", r, flush=True)
    return rows


def find(dirp: Path, stem: str):
    for ext in (".png", ".jpg"):
        for pat in (stem + "_enhanced" + ext, stem + ext):
            p = dirp / pat
            if p.is_file():
                return p
    return None


def metrics():
    stems = sorted(Path(p).stem for p in glob.glob(str(OUT / "images" / "orig" / "*.jpg")))
    rows = []
    for v in VARIANTS:
        vals = []
        for stem in stems:
            g = imread(OUT / "images" / "orig" / (stem + ".jpg"))
            p = find(OUT / "images" / v, stem)
            if p is None:
                continue
            im = imread(p)
            vals.append(dict(bright=ML.brightness(im), chroma=ML.chroma_noise_global(im),
                             f_raw=ML.boundary_f(im, g)["f"], f_norm=ML.boundary_f(im, g, normalize=True)["f"],
                             pe_a=ML.artificial_edges(im), pe_b=ML.artificial_edges(im, dc=6.0, dy=3.0),
                             blob=ML.colored_blob_share(im), psnr=ML.psnr(im, g), ssim=ML.ssim_rgb(im, g)))
        a = {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}
        a["variant"] = v
        rows.append(a)
        print("  met", v, {k: round(val, 3) for k, val in a.items() if isinstance(val, float)}, flush=True)
    return rows


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261205)
    dark_paths = sorted(glob.glob(str(SRC_DARK / "*.jpg")))
    stems = [Path(p).stem for p in dark_paths]
    darks = [imread(p) for p in dark_paths]
    copy_plain("orig", SRC_ORIG, stems)
    copy_plain("lv00", SRC_DARK, stems)
    levels = [{"name": "lv00", "note": "现有近黑图（均值4.09）"}]
    for name, (tc, tl) in LEVELS.items():
        cal = calibrate(darks, rng, tc, tl)
        build(name, darks, stems, rng, cal)
        levels.append({"name": name, "target_chroma": tc, "target_luma": tl, **cal})
    for name in ("lv00", "lv04", "lv08"):
        enhance(name)
    seg = seg_eval()
    met = metrics()
    (OUT / "summary.json").write_text(json.dumps({"levels": levels, "seg": seg, "metrics": met}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok]", OUT / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
