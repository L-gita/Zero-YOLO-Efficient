# -*- coding: utf-8 -*-
r"""多帧融合（MFNR）+ 最终版增强：把同一场景的连拍帧先对齐、在线性域平均成一张"多帧融合"图，
再送进去马赛克最终版（enhance.py --preprocess auto）。

用法（入口 4_多帧融合.bat 走的就是这个脚本）：
  python scripts\mfnr_enhance.py 帧目录 -o 输出目录
  python scripts\mfnr_enhance.py 帧1.png 帧2.png 帧3.png -o 输出目录
  可选：--no-align（不对齐，默认对齐）  --median（中值，抗运动）  --n 16（最多用前 N 帧）
        --no-enhance（只融合不增强）  --preprocess auto|none（默认 auto=最终版）

输出（输出目录内）：
  mfN_16bit.png / mfN_8bit.png   融合结果（16-bit sRGB / 8-bit 供增强用）
  single_8bit.png                首帧（对照）
  single_8bit_enhanced.png       首帧增强
  mfN_8bit_enhanced.png          融合后增强
  compare.png                    四联对比（单帧输入 / 单帧增强 / 融合输入 / 融合增强）
  stats.json                     帧数、对齐位移、噪声下降、指标
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import metrics_lib as ML  # noqa: E402
from mfnr_from_phone import linear_to_srgb, read_any, shift_align, srgb_to_linear  # noqa: E402

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".dng")
SKIP_RE = r"(_enhanced|_compare|_16bit|_8bit|^mf\d+|^single_8bit|^reference|^ref_)"
FONT = r"C:\Windows\Fonts\msyh.ttc"


def collect_frames(inputs, n: int = 0):
    out = []
    for p in inputs:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                fp = os.path.join(p, f)
                if os.path.isfile(fp) and os.path.splitext(f)[1].lower() in IMG_EXT:
                    out.append(fp)
        elif os.path.isfile(p):
            out.append(p)
    import re
    out = [f for f in out if not re.search(SKIP_RE, os.path.splitext(os.path.basename(f))[0])]
    out = sorted(out)
    if n and len(out) > n:
        out = out[:n]
    return out


def hf_luma(img_u8: np.ndarray) -> float:
    y = cv2.cvtColor(img_u8, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    return float(np.std(y - cv2.GaussianBlur(y, (0, 0), 1.2)))


def sigma_from_pair(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    ya = cv2.cvtColor(a_u8, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    yb = cv2.cvtColor(b_u8, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32)
    return float(np.std(ya - yb) / np.sqrt(2.0))


def to_u8(rgb_lin: np.ndarray) -> np.ndarray:
    return (linear_to_srgb(np.clip(rgb_lin, 0, 1)) * 255.0 + 0.5).astype(np.uint8)


def enhance_one(src: str, outdir: str, preprocess: str) -> int:
    cmd = [sys.executable, os.path.join(ROOT, "enhance.py"), src, "-o", outdir, "--preprocess", preprocess]
    r = subprocess.run(cmd, cwd=ROOT)
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="多帧融合（MFNR）+ 去马赛克最终版增强")
    ap.add_argument("inputs", nargs="+", help="连拍帧（文件夹或文件列表）")
    ap.add_argument("-o", "--out", default="", help="输出目录")
    ap.add_argument("--n", type=int, default=0, help="最多使用前 N 帧（0=全部）")
    ap.add_argument("--no-align", action="store_true", help="不做平移对齐")
    ap.add_argument("--median", action="store_true", help="用中值代替平均（抗运动，上限约 8 帧）")
    ap.add_argument("--max-shift", type=float, default=30.0)
    ap.add_argument("--no-enhance", action="store_true", help="只融合，不跑增强")
    ap.add_argument("--preprocess", choices=["auto", "none"], default="auto")
    args = ap.parse_args()

    paths = collect_frames(args.inputs, args.n)
    if len(paths) < 2:
        raise SystemExit("至少需要 2 帧同一场景的连拍；建议 8~16 帧。")
    outdir = os.path.abspath(args.out) if args.out else os.path.join(os.path.dirname(paths[0]), "多帧融合结果")
    os.makedirs(outdir, exist_ok=True)

    frames = [read_any(p) for p in paths]
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    frames = [f[:h, :w] for f in frames]
    n = len(frames)

    shifts = [(0.0, 0.0)]
    if not args.no_align:
        ref = frames[0]
        aligned = [ref]
        for f in frames[1:]:
            r = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
            g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
            (dx, dy), _resp = cv2.phaseCorrelate(r, g)
            if abs(dx) > args.max_shift or abs(dy) > args.max_shift:
                dx = dy = 0.0
            shifts.append((float(dx), float(dy)))
            aligned.append(shift_align(ref, f, args.max_shift))
        frames = aligned
    max_shift = max(abs(a) for s in shifts for a in s)
    print(f"[读入] {n} 帧 {w}x{h}  对齐={'开' if not args.no_align else '关'}（最大位移 {max_shift:.2f}px）")

    lin = np.stack([srgb_to_linear(f) for f in frames], 0)
    luma = lin.mean(axis=(1, 2, 3))
    merged = np.median(lin, axis=0) if args.median else lin.mean(axis=0)
    fused8 = to_u8(merged)
    single8 = frames[0]

    # 噪声估计：首帧高频 luma 噪声 / 两半平均之差（√N 验证）；色度噪声用 ΔE00 口径
    half = max(1, n // 2)
    s1 = to_u8(lin[:half].mean(axis=0))
    s2 = to_u8(lin[half:].mean(axis=0)) if n - half >= 1 else s1
    sig_single = sigma_from_pair(single8, frames[1] if n > 1 else single8)
    sig_half = sigma_from_pair(s1, s2)
    sig_avg = sig_half / np.sqrt(2.0)
    stats = {
        "n_frames": n, "size": [w, h], "aligned": not args.no_align, "median": bool(args.median),
        "shifts_px": shifts, "luma_mean_frames": float(luma.mean()), "luma_std_frames": float(luma.std()),
        "hf_luma_single": hf_luma(single8), "hf_luma_fused": hf_luma(fused8),
        "sigma_single_est": sig_single, "sigma_full_avg_est": float(sig_avg),
        "expected_factor": float(1 / np.sqrt(n)),
        "measured_factor": float(sig_avg / max(sig_single, 1e-6)),
        "chroma_noise_de_single": float(ML.chroma_noise_deltaE(single8)),
        "chroma_noise_de_fused": float(ML.chroma_noise_deltaE(fused8)),
        "brightness_single": float(ML.brightness(single8)),
        "brightness_fused": float(ML.brightness(fused8)),
    }

    # 写融合结果
    f16 = os.path.join(outdir, f"mf{n}_16bit.png")
    f8 = os.path.join(outdir, f"mf{n}_8bit.png")
    cv2.imencode(".png", cv2.cvtColor((linear_to_srgb(np.clip(merged, 0, 1)) * 65535.0 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR))[1].tofile(f16)
    cv2.imencode(".png", cv2.cvtColor(fused8, cv2.COLOR_RGB2BGR))[1].tofile(f8)
    sp = os.path.join(outdir, "single_8bit.png")
    cv2.imencode(".png", cv2.cvtColor(single8, cv2.COLOR_RGB2BGR))[1].tofile(sp)
    print(f"[融合] 噪声σ 单帧≈{sig_single:.2f} → 融合≈{sig_avg:.2f}（实测 ×{stats['measured_factor']:.2f}，√N 预期 ×{stats['expected_factor']:.2f}）")
    print(f"[融合] ΔE00 色度噪声 单帧 {stats['chroma_noise_de_single']:.3f} → 融合 {stats['chroma_noise_de_fused']:.3f} | 亮度 {stats['brightness_single']:.1f} → {stats['brightness_fused']:.1f}")

    if not args.no_enhance:
        # 注意：enhance.py 会跳过"输出目录"里的图（目录名以 结果 结尾会被当作上次输出）；
        # 所以把待增强的单帧/融合图拷到临时目录再送进去，输出仍写到 outdir。
        tmpd = tempfile.mkdtemp(prefix="mfnr_in_")
        try:
            ts = os.path.join(tmpd, "single_8bit.png")
            tf = os.path.join(tmpd, f"mf{n}_8bit.png")
            shutil.copyfile(sp, ts)
            shutil.copyfile(f8, tf)
            if enhance_one(ts, outdir, args.preprocess) != 0:
                print("[warn] 单帧增强失败")
            if enhance_one(tf, outdir, args.preprocess) != 0:
                print("[warn] 融合图增强失败")
        finally:
            shutil.rmtree(tmpd, ignore_errors=True)
        se = os.path.join(outdir, "single_8bit_enhanced.png")
        fe = os.path.join(outdir, f"mf{n}_8bit_enhanced.png")
        if os.path.isfile(se) and os.path.isfile(fe):
            u_se = cv2.cvtColor(cv2.imdecode(np.fromfile(se, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            u_fe = cv2.cvtColor(cv2.imdecode(np.fromfile(fe, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            stats["single_enhanced"] = {"chroma_noise_de": float(ML.chroma_noise_deltaE(u_se)), "brightness": float(ML.brightness(u_se))}
            stats["fused_enhanced"] = {"chroma_noise_de": float(ML.chroma_noise_deltaE(u_fe)), "brightness": float(ML.brightness(u_fe))}
            print(f"[增强] ΔE00 色度噪声：单帧增强 {stats['single_enhanced']['chroma_noise_de']:.3f} → 融合增强 {stats['fused_enhanced']['chroma_noise_de']:.3f}")
            # compare.png：单帧输入 | 单帧增强 | 融合输入 | 融合增强
            panels = [
                (f"单帧输入  S={ML.saturation(single8):.0f} 色噪={stats['chroma_noise_de_single']:.2f}", single8),
                (f"单帧增强  S={ML.saturation(u_se):.0f} 色噪={stats['single_enhanced']['chroma_noise_de']:.2f}", u_se),
                (f"融合输入({n}帧)  S={ML.saturation(fused8):.0f} 色噪={stats['chroma_noise_de_fused']:.2f}", fused8),
                (f"融合增强  S={ML.saturation(u_fe):.0f} 色噪={stats['fused_enhanced']['chroma_noise_de']:.2f}", u_fe),
            ]
            H = 420
            cells = []
            for lab, rgb in panels:
                ww = int(rgb.shape[1] * H / rgb.shape[0])
                small = cv2.resize(rgb, (ww, H), interpolation=cv2.INTER_AREA)
                canvas = Image.new("RGB", (ww, H + 56), (24, 24, 24))
                canvas.paste(Image.fromarray(small), (0, 56))
                dr = ImageDraw.Draw(canvas)
                dr.text((6, 4), lab, font=ImageFont.truetype(FONT, 18), fill=(255, 228, 140))
                cells.append(np.array(canvas))
            sheet = np.full((H + 56 + 12, sum(c.shape[1] for c in cells) + 8 * (len(cells) + 1), 3), 14, np.uint8)
            x = 8
            for c in cells:
                sheet[6:6 + c.shape[0], x:x + c.shape[1]] = c
                x += c.shape[1] + 8
            cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))[1].tofile(os.path.join(outdir, "compare.png"))
            print("[ok] 对比图:", os.path.join(outdir, "compare.png"))

    (Path(outdir) / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[ok] 输出目录:", outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
