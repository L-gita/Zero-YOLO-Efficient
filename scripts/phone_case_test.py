# -*- coding: utf-8 -*-
r"""手机暗光成对实验：单帧 vs 多帧平均（MFNR），原版基线 vs 去马赛克最终版。

数据（用户桌面）：
  暗图8张\*.dng（8 张，其中 3 张百度云未下完→自动跳过）
  对应正常光图\*.dng（1 张，作 GT/参考）

流程：
  1) rawpy 解码 DNG（线性化 → 曝光归一化 → 平均）得到 MFNR 16-bit 图；
  2) 选一帧作单帧样本；
  3) 对 {单帧, MFNR} × {原版基线(-m sice), 最终版(--preprocess auto)} 调 enhance.py；
  4) 对参考图算指标：亮度/色噪/彩色块/伪边缘/PSNR/SSIM/F_b(对参考)；CNR 用 seg 伪 GT 掩码；
  5) 输出 demo_phone\case1\{variants,metrics.csv,metrics.json,summary.md}。

用法：
  python scripts\phone_case_test.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import subprocess
import sys

import cv2
import numpy as np
import rawpy

ROOT = r"C:\Users\12983\Documents\repro"
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
ENH = os.path.join(ROOT, "enhance.py")
DARK_DIR = os.path.expanduser(r"~\Desktop\暗图8张")
REF_DIR = os.path.expanduser(r"~\Desktop\对应正常光图")
OUT = os.path.join(ROOT, "demo_phone", "case1")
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
        if arr.max() <= 1.5:  # 0~1 浮点
            arr = arr * 255.0
        bgr = cv2.cvtColor(np.clip(arr, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imencode(".png", bgr)[1].tofile(path)


def run_enhance(inp: str, out: str, model: str, preprocess: str | None) -> None:
    cmd = [PY, ENH, inp, "-o", out, "-m", model]
    if preprocess:
        cmd += ["--preprocess", preprocess]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败: {r.stdout[-800:]} {r.stderr[-800:]}")
    for ln in (r.stdout or "").splitlines():
        if "[判定]" in ln or "[auto]" in ln:
            print("   ", ln.strip())


def find_enhanced(d: str, stem: str) -> str:
    for cand in (stem + "_enhanced.png", stem + "_enhanced.jpg", stem + ".png"):
        p = os.path.join(d, cand)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(os.path.join(d, stem))


def imread_any(p: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def main() -> int:
    dark_files = sorted(glob.glob(os.path.join(DARK_DIR, "*")))
    ref_files = sorted(glob.glob(os.path.join(REF_DIR, "*.dng")))
    ref = load_raw(ref_files[0])
    imwrite(os.path.join(OUT, "reference.png"), ref)
    h, w = ref.shape[:2]

    frames, bad = [], []
    for p in dark_files:
        try:
            frames.append((os.path.basename(p), load_raw(p)))
        except Exception as e:
            bad.append(os.path.basename(p))
    print(f"[读入] 有效暗帧 {len(frames)} 张，损坏 {len(bad)} 张：{bad}")
    frames = [(n, f) for n, f in frames if f.shape[:2] == (h, w)]
    print(f"[尺寸] {w}x{h}")

    lin = [srgb_to_linear(f) for _, f in frames]
    med = [float(np.median(l)) for l in lin]
    target = max(med)
    scaled = [l * (target / max(md, 1e-6)) for l, md in zip(lin, med)]  # 曝光归一化到最亮一帧
    merged = np.clip(np.mean(scaled, axis=0), 0, 1)
    mf_rgb = linear_to_srgb(merged)

    single_name, single_rgb = max(frames, key=lambda nf: float(np.median(nf[1])))
    imwrite(os.path.join(OUT, "single_8bit.png"), single_rgb)
    imwrite(os.path.join(OUT, "mf%d_16bit.png" % len(frames)), mf_rgb, bit16=True)
    imwrite(os.path.join(OUT, "mf%d_8bit.png" % len(frames)), mf_rgb)

    variants = {
        "single_base": (os.path.join(OUT, "single_8bit.png"), "sice", None),
        "single_final": (os.path.join(OUT, "single_8bit.png"), "sice", "auto"),
        "mf_base": (os.path.join(OUT, "mf%d_8bit.png" % len(frames)), "sice", None),
        "mf_final": (os.path.join(OUT, "mf%d_8bit.png" % len(frames)), "sice", "auto"),
    }
    outs = {}
    for key, (inp, model, pp) in variants.items():
        print(f"[enhance] {key}  model={model} preprocess={pp}")
        run_enhance(inp, VAR_DIR, model, pp)
        outs[key] = find_enhanced(VAR_DIR, os.path.splitext(os.path.basename(inp))[0])
        # 输出名是输入 stem + _enhanced，四个变体输入不同 → 名字不同，直接复制一份规范名
        dst = os.path.join(VAR_DIR, key + ".png")
        cv2.imencode(".png", cv2.cvtColor(imread_any(outs[key]), cv2.COLOR_RGB2BGR))[1].tofile(dst)
        outs[key] = dst

    # 伪 GT 掩码（seg 在参考图上跑，plain 模式）—— 由 phone_seg_eval.py 复用
    meta = {
        "n_frames": len(frames), "bad_frames": bad, "size": [w, h], "single_frame": single_name,
        "frames": [n for n, _ in frames], "target_median_linear": target,
        "median_linear": dict(zip([n for n, _ in frames], med)),
        "variants": {k: os.path.relpath(v, ROOT) for k, v in outs.items()},
    }
    with open(os.path.join(OUT, "case_meta.json"), "w", encoding="utf-8") as fm:
        fm.write(json.dumps(meta, ensure_ascii=False, indent=2))

    # 指标（对参考图）
    ref_u8 = np.clip(ref, 0, 255).astype(np.uint8)
    rows = []
    for key, path in outs.items():
        u8 = imread_any(path)
        m = ML.measure_all(u8, None, ref_u8)
        pe_a = ML.artificial_edges(u8, dc=3.0, dy=1.0)
        pe_b = ML.artificial_edges(u8, dc=6.0, dy=3.0)
        blob = ML.colored_blob_share(u8)
        fb_raw = ML.boundary_f(u8, ref_u8, tol=2)
        fb_norm = ML.boundary_f(u8, ref_u8, tol=2, normalize=True)
        row = {
            "variant": key, "path": os.path.relpath(path, ROOT),
            "brightness": round(float(m["brightness"]), 3),
            "chroma_noise": round(float(m["chroma_noise_global"]), 4),
            "detail_std8": round(float(m["detail_std8"]), 3),
            "pe_a": round(float(pe_a), 3), "pe_b": round(float(pe_b), 3),
            "colored_blob": round(float(blob), 2),
            "psnr": round(float(m["psnr_vs_ref"]), 3), "ssim": round(float(m["ssim_vs_ref"]), 4),
            "f_b_raw": round(float(fb_raw["f"]), 4), "f_b_norm": round(float(fb_norm["f"]), 4),
            "f_b_raw_P": round(float(fb_raw["p"]), 4), "f_b_raw_R": round(float(fb_raw["r"]), 4),
            "edge_P_vs_ref": round(float(m["edge_precision"]), 4),
            "edge_R_vs_ref": round(float(m["edge_recall"]), 4),
            "saturation": round(float(m["saturation"]), 3),
        }
        rows.append(row)
        print("[metrics]", json.dumps(row, ensure_ascii=False))

    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "metrics.csv"), "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("[ok]", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
