# -*- coding: utf-8 -*-
r"""生成"更像真实相机"的合成极暗图：在 xdark（×0.039）基础上加
  ① 光子散粒噪声 + 读出噪声 ② 低频色度斑块噪声 ③ 逐像素色度噪声
  ④ 模拟 ISP 色度降噪的色度平滑 ⑤ JPEG 压缩（q=88）。

目标：把色度噪声从 xdark 的 ~0.17 提到真实暗图的 ~0.9~1.0（用我们的口径测），
亮度仍保持 ~4~6，从而做"脏一点"的对照实验。

输出：
  demo_metrics\_darkset6\images\dirty\<stem>.jpg
  demo_metrics\_darkset6\calib.json

用法：
  .\.venv\Scripts\python.exe scripts\make_dirty_dark.py
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

SRC = os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "orig")
OUT = os.path.join(ROOT, "demo_metrics", "_darkset6")
DARK_SCALE = 0.039
TARGET_CHROMA = 0.95
TARGET_LUMA = 0.90
JPEG_Q = 88


def imread(p: str) -> np.ndarray:
    u8 = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def darken(u8: np.ndarray) -> np.ndarray:
    f = u8.astype(np.float32) * DARK_SCALE
    return np.clip(f, 0, 255)


def add_noise(img: np.ndarray, rng: np.random.Generator, shot: float, read: float,
              high_c: float, low_c: float, y_h: float = 4.0, low_ratio: int = 8) -> np.ndarray:
    h, w = img.shape[:2]
    # 散粒+读出（逐通道独立）
    sigma = np.sqrt(shot * np.maximum(img, 0) + read)
    out = img + rng.normal(0, 1, img.shape).astype(np.float32) * sigma
    # 低频色度斑块（模拟 ISP 色度噪声成块）
    lh, lw = max(2, h // low_ratio), max(2, w // low_ratio)
    low = rng.normal(0, 1, (lh, lw, 2)).astype(np.float32) * low_c
    low = cv2.resize(low, (w, h), interpolation=cv2.INTER_LINEAR)
    ycc = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    hi = rng.normal(0, 1, (h, w, 2)).astype(np.float32) * high_c
    ycc[:, :, 1:] += low + hi
    out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    # 亮度去噪（模拟 ISP 的亮度降噪，把 luma 噪声压回目标水平）
    ycc = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    if y_h > 0:
        ycc[:, :, 0] = cv2.fastNlMeansDenoising(ycc[:, :, 0], None, h=y_h, templateWindowSize=7, searchWindowSize=15)
    # ISP 色度平滑（只动色度，模拟相机降噪后的色度涂抹）
    ch = ycc[:, :, 1:].astype(np.float32)
    for _i in (0, 1):
        ch[:, :, _i] = cv2.bilateralFilter(ch[:, :, _i], 3, 16, 3)
    ycc = np.dstack([ycc[:, :, 0], ch[:, :, 0], ch[:, :, 1]])
    out = cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    # JPEG
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
    out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out


def measure(imgs: list[np.ndarray]) -> tuple[float, float]:
    ch, lu = [], []
    for u8 in imgs:
        ch.append(ML.chroma_noise_global(u8))
        f, _ = ML.luma_noise_flat(u8, u8)
        lu.append(f)
    return float(np.mean(ch)), float(np.mean(lu))


def main() -> int:
    rng = np.random.default_rng(20261203)
    paths = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    if not paths:
        raise SystemExit(f"没有原图：{SRC}")
    origs = [imread(p) for p in paths]
    darks = [darken(o) for o in origs]
    print(f"[info] {len(paths)} 张原图；xdark 基线色度噪声 = {measure([d.astype(np.uint8) for d in darks])}")

    best = None
    for high_c in (8.0, 12.0, 16.0, 20.0, 24.0):
        for y_h in (4.0, 8.0, 12.0):
            imgs = [add_noise(d, rng, shot=0.6, read=1.6, high_c=high_c, low_c=4.0, y_h=y_h) for d in darks]
            c, l = measure(imgs)
            score = abs(c - TARGET_CHROMA) / TARGET_CHROMA + abs(l - TARGET_LUMA) / TARGET_LUMA
            print(f"  hi={high_c:<5} y_h={y_h:<5} -> chroma={c:.3f} luma={l:.3f} score={score:.3f}")
            if best is None or score < best[0]:
                best = (score, high_c, y_h, imgs, c, l)
    assert best is not None
    score, high_c, y_h, imgs, c, l = best
    shot, low_c = 0.6, 4.0
    print(f"[best] hi={high_c} y_h={y_h} chroma={c:.3f} luma={l:.3f}")

    out_dir = os.path.join(OUT, "images", "dirty")
    os.makedirs(out_dir, exist_ok=True)
    for p, u8 in zip(paths, imgs):
        stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            os.path.join(out_dir, stem + ".jpg"))
    # 同时把 orig 复制过来，方便 yaml 统一路径
    orig_dir = os.path.join(OUT, "images", "orig")
    os.makedirs(orig_dir, exist_ok=True)
    for p, o in zip(paths, origs):
        stem = os.path.splitext(os.path.basename(p))[0]
        cv2.imencode(".jpg", cv2.cvtColor(o, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])[1].tofile(
            os.path.join(orig_dir, stem + ".jpg"))
    # 标签：沿用 darkset5 的 orig 标签
    lab_src = os.path.join(ROOT, "demo_metrics", "_darkset5", "labels", "orig")
    for v in ("orig", "dirty"):
        lab_dst = os.path.join(OUT, "labels", v)
        os.makedirs(lab_dst, exist_ok=True)
        for f in glob.glob(os.path.join(lab_src, "*.txt")):
            stem = os.path.splitext(os.path.basename(f))[0]
            if os.path.isfile(os.path.join(OUT, "images", v, stem + ".jpg")):
                open(os.path.join(lab_dst, stem + ".txt"), "w").write(open(f).read())
    calib = {
        "source": SRC, "dark_scale": DARK_SCALE, "jpeg_q": JPEG_Q,
        "shot": shot, "read": 1.6, "high_chroma": high_c, "low_chroma": low_c, "low_ratio": 8,
        "measured": {"chroma_global": c, "luma_flat": l},
        "target": {"chroma_global": TARGET_CHROMA, "luma_flat": TARGET_LUMA},
        "n": len(paths),
    }
    io.open(os.path.join(OUT, "calib.json"), "w", encoding="utf-8").write(
        json.dumps(calib, ensure_ascii=False, indent=2))
    print("[ok] ->", out_dir, ";calib:", os.path.join(OUT, "calib.json"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
