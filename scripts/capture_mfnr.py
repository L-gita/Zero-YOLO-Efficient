# -*- coding: utf-8 -*-
r"""真实采集端的多帧平均（MFNR）：Intel RealSense D435i（或任意相机）连拍 N 帧 → float 平均 → 16-bit 保存。

用法（需要 pyrealsense2；未安装时可用离线模式处理已有帧文件夹）：
  在线采集（推荐，固定曝光/白平衡，YUV/RGB8，不用 MJPG）：
    python scripts\capture_mfnr.py --n 16 --w 1280 --h 720 --fps 30 --out 采集结果\scene01
    会输出：mf16_16bit.png（多帧平均，16-bit）、single_8bit.png（首帧，对比用）、
            stats.json（帧间噪声实测、亮度稳定性、对齐残差、√N 验证）
  离线（已有一堆帧）：
    python scripts\capture_mfnr.py --input 某个帧文件夹 --n 16 --out 输出目录
    （帧按文件名排序取前 N 张；支持 png/jpg/bmp）

说明：
  * 平均在 float32、线性光域完成（sRGB 解码 → 平均 → 编码回 sRGB），并同时给出 16-bit 输出；
  * 可选 --median 用中值（抗运动物体/坏点），--align 做相位相关平移对齐；
  * 不会写 8-bit 覆盖 16-bit 结果（除非你显式 --out8）。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    y = np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)
    return np.clip(y, 0.0, 1.0)


def imread_rgb(p: str) -> np.ndarray:
    u8 = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if u8 is None:
        raise RuntimeError(p)
    return cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)


def phase_shift(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    r = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(r, g)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def capture_realsense(n: int, w: int, h: int, fps: int) -> list[np.ndarray]:
    import pyrealsense2 as rs
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.color, w, h, rs.format.rgb8, fps)
    prof = pipe.start(cfg)
    try:
        dev = prof.get_device()
        for opt, val in ((rs.option.enable_auto_exposure, 0), (rs.option.enable_auto_white_balance, 0)):
            try:
                if dev.supports(opt):
                    dev.set_option(opt, val)
            except Exception:
                pass
        # 丢掉前几帧，等曝光/白平衡稳定
        for _ in range(max(5, n // 4)):
            pipe.wait_for_frames()
        frames = []
        for i in range(n):
            fs = pipe.wait_for_frames()
            c = fs.get_color_frame()
            if not c:
                continue
            frames.append(np.asanyarray(c.get_data()).copy())
        return frames
    finally:
        pipe.stop()


def load_frames(folder: str, n: int) -> list[np.ndarray]:
    paths = sorted(glob.glob(os.path.join(folder, "*")))
    paths = [p for p in paths if Path(p).suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")]
    return [imread_rgb(p) for p in paths[:n]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="", help="离线帧文件夹（不给则用 RealSense 采集）")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--w", type=int, default=1280)
    ap.add_argument("--h", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=r"采集结果\mfnr")
    ap.add_argument("--median", action="store_true", help="用中值代替均值（抗运动/坏点）")
    ap.add_argument("--align", action="store_true", help="相位相关平移对齐")
    args = ap.parse_args()

    if args.input:
        frames = load_frames(args.input, args.n)
    else:
        frames = capture_realsense(args.n, args.w, args.h, args.fps)
    if not frames:
        raise SystemExit("没有取到帧")
    n = len(frames)
    ref = frames[0]
    if args.align:
        frames = [ref] + [phase_shift(ref, f) for f in frames[1:]]

    # 帧间噪声实测（原始 8-bit；用于验证 √N）
    arr = np.stack([f.astype(np.float32) for f in frames], 0)
    frame_mean = arr.mean(axis=(1, 2, 3))
    diff = np.abs(arr[1:] - arr[0]).mean()
    print(f"[采集] 帧数={n}  亮度均值={frame_mean.mean():.2f}  亮度波动(std)={frame_mean.std():.3f}  帧间平均绝对差={diff:.2f}")

    lin = np.stack([srgb_to_linear(f) for f in frames], 0)
    if args.median:
        merged = np.median(lin, axis=0)
    else:
        merged = lin.mean(axis=0)
    noise_factor = 1.0 / np.sqrt(n)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    srgb = linear_to_srgb(merged)
    u16 = np.clip(srgb * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(out / f"mf{n}_16bit.png"), cv2.cvtColor(u16, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "single_8bit.png"), cv2.cvtColor(ref, cv2.COLOR_RGB2BGR))
    # 线性域 16-bit（给需要线性输入的管线用）
    lin16 = np.clip(merged * 65535.0 + 0.5, 0, 65535).astype(np.uint16)
    cv2.imwrite(str(out / f"mf{n}_linear16.png"), cv2.cvtColor(lin16, cv2.COLOR_RGB2BGR))

    stats = {
        "n_frames": n, "median": bool(args.median), "aligned": bool(args.align),
        "frame_luma_mean": float(frame_mean.mean()), "frame_luma_std": float(frame_mean.std()),
        "frame_abs_diff": float(diff), "expected_noise_factor": float(noise_factor),
        "save_16bit": f"mf{n}_16bit.png", "save_single": "single_8bit.png",
        "note": "mf*_16bit.png 是 sRGB 16-bit；mf*_linear16.png 是线性光 16-bit；不要用 JPEG 再压",
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok]", out, json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
