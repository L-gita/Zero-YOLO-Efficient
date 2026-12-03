# -*- coding: utf-8 -*-
r"""更真实的合成极暗图：物理式噪点模型（线性域曝光 + 散粒噪声 + 读出噪声 + 色度噪声 + JPEG），
两档噪声各生成 30 张，跑 原版/最终版 增强 + yolov8-seg 评测 + 指标表。

关键教训（上一版的错误）：在 8-bit 域直接叠加 σ=4~16 的色度噪声会把内容彻底毁掉
→ 分割 mAP 掉到 0.0004，属于"合成的噪点太假"。本版改为线性域物理模型：
  1) 线性化 (img/255)^2.2
  2) 曝光衰减 exposure（平均输出亮度 ≈5）
  3) 散粒噪声 Poisson(信号×满阱电荷)/满阱 + 读出噪声
  4) gamma 编码回 8-bit
  5) 只加小幅色度噪声（高/低频，σ≈0.3~1.2 灰阶，对齐真实图测得的 0.3~1.0）
  6) JPEG 压缩 q=92
两档目标（用我们指标口径）：lv05 色度≈0.45、亮度噪声≈0.45；lv09 色度≈0.85、亮度噪声≈0.6。

用法（用 yolov8seg 的 venv 跑，含 ultralytics）：
  C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\exp_dirty_dark2.py
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"C:\Users\12983\Documents\repro")
SEG = Path(r"C:\Users\12983\Documents\yolov8seg")
OUT = ROOT / "demo_metrics" / "_darkset7"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = SEG / "runs/exp/exp_orig/weights/best.pt"
SOURCE = ROOT / "demo_metrics" / "_darkset4" / "images" / "orig"
LABELS_SRC = ROOT / "demo_metrics" / "_darkset5" / "labels" / "orig"
sys.path.insert(0, str(ROOT / "scripts"))
import metrics_lib as ML  # noqa: E402

GAMMA = 2.2
TARGET_BRIGHT = 5.0
LEVELS = {"lv05": (0.45, 0.45), "lv09": (0.85, 0.60)}
VARIANTS = ["orig", "lv05", "lv05_base", "lv05_final", "lv09", "lv09_base", "lv09_final"]


def imread(p) -> np.ndarray:
    u8 = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def synth(orig: np.ndarray, rng: np.random.Generator, exposure: float, full_well: float,
          read_e: float, chroma_hi: float, chroma_lo: float, jpeg_q: int = 92) -> np.ndarray:
    lin = (orig.astype(np.float32) / 255.0) ** GAMMA
    sig = np.clip(lin * exposure, 0, 1)
    e = sig * full_well
    noisy = rng.poisson(np.maximum(e, 0)).astype(np.float32) / full_well
    noisy += rng.normal(0, 1, noisy.shape).astype(np.float32) * (read_e / full_well)
    out = (np.clip(noisy, 0, 1) ** (1.0 / GAMMA)) * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)
    # 小幅色度噪声（真实 ISP 色度噪声量级：0.3~1.2 灰阶）
    ycc = cv2.cvtColor(out, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    h, w = ycc.shape[:2]
    if chroma_hi > 0:
        ycc[:, :, 1:] += rng.normal(0, 1, (h, w, 2)).astype(np.float32) * chroma_hi
    if chroma_lo > 0:
        lh, lw = max(2, h // 8), max(2, w // 8)
        low = rng.normal(0, 1, (lh, lw, 2)).astype(np.float32) * chroma_lo
        ycc[:, :, 1:] += cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR),
                           [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def measure(imgs):
    m, ch, lu = [], [], []
    for u8 in imgs:
        m.append(ML.brightness(u8))
        ch.append(ML.chroma_noise_global(u8))
        v, _ = ML.luma_noise_flat(u8, u8)
        lu.append(v)
    return float(np.mean(m)), float(np.mean(ch)), float(np.mean(lu))


def calibrate(origs, rng, target_c, target_l, n=8):
    sample = origs[:: max(1, len(origs) // n)][:n]
    # 1) 曝光：让平均亮度落在 5 左右（线性域求解）
    lin_mean = float(np.mean([((o.astype(np.float32) / 255.0) ** GAMMA).mean() for o in sample]))
    exposure = ((TARGET_BRIGHT / 255.0) ** GAMMA) / max(lin_mean, 1e-8)
    best = None
    for full_well in (2000.0, 5000.0, 12000.0, 30000.0):
        for read_e in (1.0, 3.0):
            for chroma_hi in (0.2, 0.4, 0.7, 1.0):
                for chroma_lo in (0.2, 0.5):
                    imgs = [synth(o, rng, exposure, full_well, read_e, chroma_hi, chroma_lo) for o in sample]
                    b, c, l = measure(imgs)
                    score = abs(c - target_c) / target_c + abs(l - target_l) / target_l + 0.2 * abs(b - TARGET_BRIGHT) / TARGET_BRIGHT
                    if best is None or score < best[0]:
                        best = (score, exposure, full_well, read_e, chroma_hi, chroma_lo, b, c, l)
    print(f"[cal] exposure={best[1]:.5f} fw={best[2]} read={best[3]} hi={best[4]} lo={best[5]} "
          f"-> bright={best[6]:.2f} chroma={best[7]:.3f} luma={best[8]:.3f}")
    return best


def gen_level(name, origs, rng, target_c, target_l, cal):
    _, exposure, fw, read_e, hi, lo, b, c, l = cal
    img_dir = OUT / "images" / name
    img_dir.mkdir(parents=True, exist_ok=True)
    for p, o in zip(sorted(glob.glob(str(SOURCE / "*.jpg"))), origs):
        u8 = synth(o, rng, exposure, fw, read_e, hi, lo)
        stem = Path(p).stem
        cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            img_dir / (stem + ".jpg"))
    lab = OUT / "labels" / name
    lab.mkdir(parents=True, exist_ok=True)
    for f in glob.glob(str(LABELS_SRC / "*.txt")):
        stem = Path(f).stem
        if (img_dir / (stem + ".jpg")).is_file():
            shutil.copyfile(f, lab / (stem + ".txt"))
    print(f"[gen] {name} -> bright={b:.2f} chroma={c:.3f} luma={l:.3f}")
    return {"name": name, "target_chroma": target_c, "target_luma": target_l,
            "exposure": exposure, "full_well": fw, "read_e": read_e,
            "chroma_hi": hi, "chroma_lo": lo, "bright": b, "chroma": c, "luma": l}


def enhance_all(name):
    for tag, extra in (("base", ["-m", "sice"]), ("final", ["--preprocess", "auto"])):
        dst = OUT / "images" / f"{name}_{tag}"
        print("[enhance]", name, tag, flush=True)
        subprocess.run([str(PY), str(ROOT / "enhance.py"), str(OUT / "images" / name), "-o", str(dst)] + extra,
                       check=True, cwd=str(ROOT), capture_output=True)
        lab = OUT / "labels" / f"{name}_{tag}"
        lab.mkdir(parents=True, exist_ok=True)
        for f in glob.glob(str(OUT / "labels" / name / "*.txt")):
            stem = Path(f).stem
            shutil.copyfile(f, lab / (stem + "_enhanced.txt"))


def make_yaml(variant):
    txt = (SEG / "data/darkset/dark.yaml").read_text(encoding="utf-8").splitlines()
    names = txt[txt.index("names:"):]
    body = [f"path: {OUT.as_posix()}", "train: images/orig", f"val: images/{variant}"] + names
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
        yp = make_yaml(v)
        m = model.val(data=str(yp), imgsz=640, conf=0.001, iou=0.7, split="val",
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


def metrics(levels):
    out = []
    for lv in levels:
        name = lv["name"]
        for variant in (name, f"{name}_base", f"{name}_final"):
            vals = []
            for p in sorted(glob.glob(str(OUT / "images" / "orig" / "*.jpg"))):
                stem = Path(p).stem
                g = imread(p)
                vp = find(OUT / "images" / variant, stem)
                if vp is None:
                    continue
                v = imread(vp)
                vals.append(dict(bright=ML.brightness(v), chroma=ML.chroma_noise_global(v),
                                 f_raw=ML.boundary_f(v, g)["f"], f_norm=ML.boundary_f(v, g, normalize=True)["f"],
                                 pe_a=ML.artificial_edges(v), pe_b=ML.artificial_edges(v, dc=6.0, dy=3.0),
                                 blob=ML.colored_blob_share(v), psnr=ML.psnr(v, g), ssim=ML.ssim_rgb(v, g)))
            a = {k: float(np.mean([x[k] for x in vals])) for k in vals[0]}
            a["level"] = name
            a["variant"] = variant.replace(name + "_", "").replace(name, "input")
            a["n"] = len(vals)
            out.append(a)
            print("  met", name, a["variant"], {k: round(v, 3) for k, v in a.items() if isinstance(v, float)}, flush=True)
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261204)
    paths = sorted(glob.glob(str(SOURCE / "*.jpg")))
    origs = [imread(p) for p in paths]
    levels = []
    for name, (tc, tl) in LEVELS.items():
        cal = calibrate(origs, rng, tc, tl)
        levels.append(gen_level(name, origs, rng, tc, tl, cal))
        enhance_all(name)
    seg = seg_eval()
    met = metrics(levels)
    (OUT / "summary.json").write_text(json.dumps({"levels": levels, "seg": seg, "metrics": met},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok]", OUT / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
