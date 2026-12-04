# -*- coding: utf-8 -*-
r"""手机「近黑」成对实验（第 2 组）：单帧 / MF4 / MF8 × 原版基线 / 去马赛克最终版。

数据（桌面）：
  近黑暗图8张\*.dng    （8 帧，近黑）
  近黑正常光\*.dng/.jpg （同构图正常光参考；优先 DNG）

流程：
  1) rawpy 解码（sRGB 8-bit 预览口径）；校验 8 帧能否解码、尺寸是否一致；
  2) 线性化 → 按中位数曝光归一化 → 相位相关对齐 → 平均，得到 MF4 / MF8；
  3) 生成 6 个变体：{single, mf4, mf8} × {base=-m sice, final=-m sice --preprocess auto}；
  4) 对参考图算指标（亮度/色噪/细节/伪边A、B/彩块/PSNR/SSIM/F_b/边缘 P·R/饱和度/CNR&D_eff）；
  5) 输出 demo_phone\case2\{variants,metrics.csv,metrics.json,summary.md,verify.json}。

用法：
  python scripts\phone_case2_nearblack.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import rawpy

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
DARK_DIR = os.path.expanduser(r"~\Desktop\近黑暗图8张")
REF_DIR = os.path.expanduser(r"~\Desktop\近黑正常光")
SEG_NPZ = os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain", "reference_masks.npz")
OUT = os.path.join(ROOT, "demo_phone", "case2")
VAR_DIR = os.path.join(OUT, "variants")
os.makedirs(VAR_DIR, exist_ok=True)

sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

RAW_KW = dict(use_camera_wb=True, no_auto_bright=True, gamma=(2.222, 4.5), output_bps=8)


def load_raw(path: str) -> np.ndarray:
    with rawpy.imread(path) as raw:
        return raw.postprocess(**RAW_KW)


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055), 0.0, 1.0)


def imwrite(path: str, rgb: np.ndarray, bit16: bool = False) -> None:
    if bit16:
        bgr = cv2.cvtColor((np.clip(rgb, 0, 1) * 65535 + 0.5).astype(np.uint16), cv2.COLOR_RGB2BGR)
        cv2.imencode(".png", bgr)[1].tofile(path)
    else:
        arr = np.asarray(rgb, np.float32)
        if arr.max() <= 1.5:
            arr = arr * 255.0
        bgr = cv2.cvtColor(np.clip(arr + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imencode(".png", bgr)[1].tofile(path)


def imread_any(p: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def gray_f32(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0


def match_display_mean(linear_img: np.ndarray, target_mean: float) -> float:
    """二分搜索线性增益，使编码后的平均亮度等于目标（保持线性平均的物理正确性，只补偿显示端变暗）。"""
    lo, hi = 1e-4, 20.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        m = float(linear_to_srgb(np.clip(linear_img * mid, 0, 1)).mean())
        if m < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def frame_exposure(srgb: np.ndarray) -> float:
    """用 99.5 分位亮度估计该帧曝光（近黑图不能用中位数：大量像素为 0，中位数≈0）。"""
    g = cv2.cvtColor(srgb, cv2.COLOR_RGB2GRAY)
    p = float(np.percentile(g, 99.5))
    if p <= 0:
        return 1e-6
    lin = float(srgb_to_linear(np.array([p], np.uint8))[0])
    return max(lin, 1e-6)


def align_shift(src: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    """相位相关求 (dx, dy) 与峰值响应，供核对机位稳定性。"""
    a, b = gray_f32(src), gray_f32(ref)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(resp)


def warp(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    M = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def y_stats(img: np.ndarray) -> dict:
    y = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)[:, :, 0]
    return {
        "y_mean": round(float(y.mean()), 2),
        "y_p50": float(np.percentile(y, 50)),
        "y_p90": float(np.percentile(y, 90)),
        "y_p99": float(np.percentile(y, 99)),
        "y_max": int(y.max()),
        "levels": int(len(np.unique(y))),
        "le2": round(100.0 * float((y <= 2).mean()), 2),
        "le5": round(100.0 * float((y <= 5).mean()), 2),
        "le10": round(100.0 * float((y <= 10).mean()), 2),
    }


def run_enhance(inp: str, out: str, model: str, preprocess: str | None) -> str:
    cmd = [PY, ENH, inp, "-o", out, "-m", model]
    if preprocess:
        cmd += ["--preprocess", preprocess]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败: {r.stdout[-800:]} {r.stderr[-800:]}")
    log = []
    for ln in (r.stdout or "").splitlines():
        if "[判定]" in ln or "[auto]" in ln:
            log.append(ln.strip())
    return " | ".join(log)


def measure(u8: np.ndarray, ref: np.ndarray, masks: np.ndarray | None) -> dict:
    out = {
        "brightness": round(ML.brightness(u8), 2),
        "chroma_noise": round(ML.chroma_noise_global(u8), 3),
        "detail_std8": round(ML.detail_std8(u8), 2),
        "pe_a": round(ML.artificial_edges(u8, dc=3.0, dy=1.0), 2),
        "pe_b": round(ML.artificial_edges(u8, dc=6.0, dy=3.0), 2),
        "colored_blob": round(ML.colored_blob_share(u8), 2),
        "saturation": round(ML.saturation(u8), 1),
        "psnr": round(ML.psnr(u8, ref), 2) if u8.shape == ref.shape else None,
        "ssim": round(ML.ssim_rgb(u8, ref), 4) if u8.shape == ref.shape else None,
        "f_b_raw": round(ML.boundary_f(u8, ref)["f"], 4),
        "f_b_norm": round(ML.boundary_f(u8, ref, normalize=True)["f"], 4),
    }
    ep, er, n_pe, n_ge = ML.edge_stats(u8, ref)
    out.update({"edge_p": round(ep, 4), "edge_r": round(er, 4),
                "n_edges_pred": n_pe, "n_edges_gt": n_ge})
    if masks is not None:
        c = ML.cnr_masks(u8, masks, ring=20, chroma=True)
        out.update({"cnr_c": round(c["cnr_mean"], 4), "d_eff_c": round(c["d_eff_mean"], 4),
                    "n_obj": c["n"]})
    return out


def main() -> int:
    # ---------- 参考图 ----------
    ref_dngs = sorted(glob.glob(os.path.join(REF_DIR, "*.dng")))
    ref_jpgs = sorted(glob.glob(os.path.join(REF_DIR, "*.jpg")))
    if not ref_dngs:
        raise SystemExit("缺少正常光 DNG")
    ref = load_raw(ref_dngs[0])
    imwrite(os.path.join(OUT, "reference.png"), ref)
    h, w = ref.shape[:2]
    verify = {"reference": {"file": os.path.basename(ref_dngs[0]), "size": [w, h], **y_stats(ref)}}
    if ref_jpgs:
        jpg = imread_any(ref_jpgs[0])
        if jpg.shape[:2] != (h, w):
            jpg = cv2.resize(jpg, (w, h), interpolation=cv2.INTER_AREA)
        verify["reference_jpg"] = {
            "file": os.path.basename(ref_jpgs[0]),
            "y_mean": round(ML.brightness(jpg), 2),
            "mean_abs_diff_vs_dng": round(float(np.mean(np.abs(jpg.astype(np.float32) - ref.astype(np.float32)))), 2),
        }

    # ---------- 暗帧 ----------
    files = sorted(glob.glob(os.path.join(DARK_DIR, "*")))
    frames, bad = [], []
    for p in files:
        try:
            img = load_raw(p)
            frames.append((os.path.basename(p), img))
        except Exception as e:  # noqa: BLE001
            bad.append((os.path.basename(p), str(e)[:80]))
    print(f"[读入] 文件 {len(files)} 个，有效暗帧 {len(frames)}，损坏 {len(bad)}: {bad}")
    frames = [(n, f) for n, f in frames if f.shape[:2] == (h, w)]
    if not frames:
        raise SystemExit("没有可用暗帧")

    per_frame = []
    for name, img in frames:
        dx, dy, resp = align_shift(img, ref)
        per_frame.append({"file": name, **y_stats(img), "dx": round(dx, 2), "dy": round(dy, 2),
                          "align_resp": round(resp, 4)})
    print("[对齐] " + ", ".join(f"{d['dx']:.2f}/{d['dy']:.2f}" for d in per_frame))

    # ---------- 线性域 + 曝光归一化 + 对齐平均 ----------
    brightest = max(range(len(frames)), key=lambda i: float(np.mean(frames[i][1])))
    single_rgb = frames[brightest][1]
    lin = [srgb_to_linear(f) for _, f in frames]
    exps = [frame_exposure(f) for _, f in frames]
    target = max(exps)
    print("[曝光] 逐帧 p99.5 线性曝光: " + ", ".join(f"{e:.5f}" for e in exps) + f" | 目标 {target:.5f}")
    scaled = []
    for (name, f), l, e in zip(frames, lin, exps):
        dx, dy, _ = align_shift(f, ref)
        scaled.append(warp(l * (target / e), dx, dy))
    merged_all = np.clip(np.mean(scaled, axis=0), 0, 1)
    merged4 = np.clip(np.mean(scaled[: min(4, len(scaled))], axis=0), 0, 1)

    # 线性域平均后再编码会比单帧暗（gamma 域均值 ≠ 线性域均值），做一次均值亮度的曝光对齐，
    # 只缩放增益、不改变噪声结构，保证"单帧 vs 多帧"比的是噪声而不是亮度。
    target_disp = float(single_rgb.mean()) / 255.0
    gain8 = match_display_mean(merged_all, target_disp)
    gain4 = match_display_mean(merged4, target_disp)
    mf8_rgb = linear_to_srgb(np.clip(merged_all * gain8, 0, 1))
    mf4_rgb = linear_to_srgb(np.clip(merged4 * gain4, 0, 1))
    print(f"[亮度对齐] 显示域均值 {target_disp:.2f}；gains: mf4 x{gain4:.3f}, mf8 x{gain8:.3f}")

    print(f"[样本] 单帧取最亮帧 = {frames[brightest][0]}")
    imwrite(os.path.join(OUT, "single_8bit.png"), single_rgb)
    imwrite(os.path.join(OUT, "mf4_8bit.png"), mf4_rgb)
    imwrite(os.path.join(OUT, "mf8_8bit.png"), mf8_rgb)
    imwrite(os.path.join(OUT, "mf8_16bit.png"), mf8_rgb, bit16=True)
    def _u8(x):
        return np.clip(x.astype(np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    verify["inputs_y"] = {"single": y_stats(single_rgb), "mf4": y_stats(_u8(mf4_rgb)),
                          "mf8": y_stats(_u8(mf8_rgb))}

    # ---------- MFNR 噪声核对 ----------
    single_u8 = np.clip(single_rgb.astype(np.float32), 0, 255).astype(np.uint8) if single_rgb.dtype != np.uint8 else single_rgb
    mf8_u8 = np.clip(mf8_rgb.astype(np.float32) * 255 + 0.5, 0, 255).astype(np.uint8)
    g_single = gray_f32(single_u8)
    g_mf8 = gray_f32(mf8_u8)
    hf_single = float(np.mean(np.abs(g_single - cv2.GaussianBlur(g_single, (0, 0), 1.2))))
    hf_mf8 = float(np.mean(np.abs(g_mf8 - cv2.GaussianBlur(g_mf8, (0, 0), 1.2))))
    theory = 1.0 / np.sqrt(len(frames))
    verify["mfnr"] = {
        "n_frames": len(frames),
        "hf_single": round(hf_single * 255, 3),
        "hf_mf8": round(hf_mf8 * 255, 3),
        "measured_ratio": round(hf_mf8 / max(hf_single, 1e-9), 4),
        "theory_ratio": round(float(theory), 4),
    }
    verify["frames"] = per_frame

    # ---------- 变体 ----------
    variants = {
        "single_base": (os.path.join(OUT, "single_8bit.png"), "sice", None),
        "single_final": (os.path.join(OUT, "single_8bit.png"), "sice", "auto"),
        "mf4_base": (os.path.join(OUT, "mf4_8bit.png"), "sice", None),
        "mf4_final": (os.path.join(OUT, "mf4_8bit.png"), "sice", "auto"),
        "mf8_base": (os.path.join(OUT, "mf8_8bit.png"), "sice", None),
        "mf8_final": (os.path.join(OUT, "mf8_8bit.png"), "sice", "auto"),
    }
    masks = None
    if os.path.isfile(SEG_NPZ):
        masks = np.load(SEG_NPZ, allow_pickle=True)["masks"]
    rows = []
    for key, (inp, model, pre) in variants.items():
        log = run_enhance(inp, VAR_DIR, model, pre)
        enh_path = os.path.join(VAR_DIR, os.path.splitext(os.path.basename(inp))[0] + "_enhanced.png")
        if not os.path.isfile(enh_path):
            cand = sorted(glob.glob(os.path.join(VAR_DIR, "*_enhanced.*")))
            raise FileNotFoundError(enh_path)
        shutil.copy2(enh_path, os.path.join(VAR_DIR, key + ".png"))
        out = imread_any(enh_path)
        row = {"variant": key, "input": os.path.basename(inp), "log": log, **measure(out, ref, masks)}
        rows.append(row)
        print("[variant]", json.dumps(row, ensure_ascii=False))

    with open(os.path.join(OUT, "metrics.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "verify": verify}, f, ensure_ascii=False, indent=2)

    # ---------- summary.md ----------
    cols = ["variant", "brightness", "chroma_noise", "detail_std8", "pe_a", "pe_b", "colored_blob",
            "saturation", "psnr", "ssim", "f_b_raw", "f_b_norm", "edge_p", "edge_r", "cnr_c", "d_eff_c"]
    lines = ["# 手机近黑成对实验（第 2 组）", "",
             f"- 参考图：`{verify['reference']['file']}`（{w}x{h}，亮度 {verify['reference']['y_mean']}）",
             f"- 暗帧：{len(frames)} 张，均值区间 {min(d['y_mean'] for d in per_frame):.2f}~{max(d['y_mean'] for d in per_frame):.2f}",
             f"- MFNR 核对：单帧 hf {verify['mfnr']['hf_single']} → MF8 {verify['mfnr']['hf_mf8']}，"
             f"实测比 {verify['mfnr']['measured_ratio']}（理论 1/√N={verify['mfnr']['theory_ratio']}）", "",
             "## 指标", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    lines += ["", "## 逐帧", "", "| 文件 | Y均值 | p99 | 灰阶 | 色噪 | 位移(dx,dy) |", "|---|---|---|---|---|---|"]
    for d in per_frame:
        lines.append(f"| {d['file']} | {d['y_mean']} | {d['y_p99']} | {d['levels']} | {d['chroma_noise'] if 'chroma_noise' in d else ''} | ({d['dx']}, {d['dy']}) |")
    lines += ["", "## 判定日志", ""] + [f"- {r['variant']}: {r['log']}" for r in rows]
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "verify.json"), "w", encoding="utf-8") as f:
        json.dump(verify, f, ensure_ascii=False, indent=2)

    print(f"[完成] {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
