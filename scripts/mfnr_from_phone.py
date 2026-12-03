# -*- coding: utf-8 -*-
r"""手机固定连拍 → 多帧平均（MFNR）：把手机拍的一串帧合成一张干净的 16-bit 图。

支持输入：jpg / png / bmp / tif / dng（DNG 需要 rawpy；没有 rawpy 时自动跳过 DNG）
输出：mfN_16bit.png（sRGB 16-bit）、mfN_linear16.png（线性光 16-bit）、single_8bit.png（首帧）、
      stats.json（帧数、亮度稳定性、帧间差、√N 预期、实测噪声下降比）

用法：
  python scripts\mfnr_from_phone.py --input 手机帧目录 --n 16 --out 输出目录
  可选：--align（相位相关平移对齐）、--median（中值，抗运动）、--max-shift 30

说明：
  * 手机 JPEG 通常已做降噪/锐化/夜景多帧，直接用会削弱 √N 效果——建议 Pro/RAW 模式（DNG）或
    至少关闭夜景/HDR/美颜，锁 ISO/快门/白平衡/对焦；
  * 平均在 float32 线性域完成；输出同时给 16-bit，避免回压 8-bit 丢精度。
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dng")


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055), 0.0, 1.0)


def read_any(p: str) -> np.ndarray:
    ext = Path(p).suffix.lower()
    if ext == ".dng":
        import rawpy  # noqa: F401
        with rawpy.imread(p) as raw:
            rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, gamma=(1, 1), output_bps=8)
        return np.ascontiguousarray(rgb)  # RGB 8-bit, 近似线性（gamma=(1,1)）
    b = np.fromfile(p, np.uint8)
    im = cv2.imdecode(b, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"读图失败: {p}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def shift_align(ref: np.ndarray, img: np.ndarray, max_shift: float = 30.0) -> np.ndarray:
    r = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), resp = cv2.phaseCorrelate(r, g)
    if abs(dx) > max_shift or abs(dy) > max_shift:
        dx = dy = 0.0
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default="")
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--median", action="store_true")
    ap.add_argument("--max-shift", type=float, default=30.0)
    args = ap.parse_args()

    paths = [p for p in sorted(glob.glob(os.path.join(args.input, "*")))
             if Path(p).suffix.lower() in IMG_EXT]
    paths = paths[: args.n]
    if len(paths) < 2:
        raise SystemExit("至少给 2 帧；建议 8~16 帧")
    frames = [read_any(p) for p in paths]
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    frames = [f[:h, :w] for f in frames]

    if args.align:
        frames = [frames[0]] + [shift_align(frames[0], f, args.max_shift) for f in frames[1:]]

    arr = np.stack([f.astype(np.float32) for f in frames], 0)
    luma = arr.mean(axis=(1, 2, 3))
    d = np.abs(arr[1:] - arr[0]).mean()
    print(f"[读入] 帧数={len(frames)} 尺寸={w}x{h} 亮度均值={luma.mean():.2f} 亮度std={luma.std():.3f} 帧间平均绝对差={d:.2f}")

    lin = np.stack([srgb_to_linear(f) for f in frames], 0)
    merged = np.median(lin, axis=0) if args.median else lin.mean(axis=0)

    out = Path(args.out) if args.out else Path(args.input).parent / "mfnr_out"
    out.mkdir(parents=True, exist_ok=True)
    srgb = linear_to_srgb(merged)
    cv2.imwrite(str(out / f"mf{len(frames)}_16bit.png"),
                cv2.cvtColor((srgb * 65535 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / f"mf{len(frames)}_linear16.png"),
                cv2.cvtColor((np.clip(merged, 0, 1) * 65535 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "single_8bit.png"), cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR))

    # 噪声估计：用两帧差（同场景时差分的方差 = 2σ²）估单帧噪声；再用"两半平均之差"估平均后噪声
    def sigma_from_pair(a: np.ndarray, b: np.ndarray) -> float:
        ya = cv2.cvtColor(a, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
        yb = cv2.cvtColor(b, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
        return float(np.std(ya - yb) / np.sqrt(2.0))

    def hf_noise(img_rgb: np.ndarray) -> float:
        y = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
        return float(np.mean(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0))))

    half = len(frames) // 2
    a1 = np.mean(lin[:half], axis=0)
    a2 = np.mean(lin[half:], axis=0)
    s1 = linear_to_srgb(a1)
    s2 = linear_to_srgb(a2)
    sigma_single = sigma_from_pair(frames[0], frames[1])
    sigma_avg = sigma_from_pair((s1 * 255 + 0.5).astype(np.uint8), (s2 * 255 + 0.5).astype(np.uint8))

    stats = {
        "n_frames": len(frames), "size": [w, h], "aligned": bool(args.align), "median": bool(args.median),
        "frame_luma_mean": float(luma.mean()), "frame_luma_std": float(luma.std()),
        "frame_abs_diff": float(d),
        "hf_noise_single": hf_noise(frames[0]),
        "hf_noise_averaged": hf_noise((srgb * 255 + 0.5).astype(np.uint8)),
        "sigma_single_est": sigma_single,
        "sigma_half_avg_est": sigma_avg,
        "sigma_full_avg_est": sigma_avg / np.sqrt(2.0),
        "expected_factor": float(1 / np.sqrt(len(frames))),
        "save_16bit": f"mf{len(frames)}_16bit.png", "save_linear16": f"mf{len(frames)}_linear16.png",
    }
    stats["measured_factor"] = (sigma_avg / np.sqrt(2.0)) / max(sigma_single, 1e-6)
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok]", out, json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
