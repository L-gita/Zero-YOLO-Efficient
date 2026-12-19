# -*- coding: utf-8 -*-
r"""路线 A：文献值对比——我们的最终版与各变体在 LOL eval15 上的统一指标
==========================================================================
产出：demo_metrics\_bench_lit\ours_eval15.csv, ours_eval15.json, ours_nr.csv
口径统一说明：
  · PSNR_Y / SSIM_Y ：BT.601 Y = 0.299R+0.587G+0.114B；PSNR 用浮点 Y（0~255），SSIM 用 11×11 高斯窗（σ=1.5）在 Y 上计算
  · PSNR_RGB / SSIM_RGB ：逐通道（3 通道 MSE / 每通道 SSIM 取平均）
  · LPIPS / GMSD / VIF(p) ：pyiqa（LPIPS 默认 AlexNet；VIF 为像素域 VIF-P）
  · NIQE / BRISQUE / PI ：pyiqa 无参考指标（PI 为 pyiqa 的 perceptual index 定义）
  · RMSE_Y ：Y 通道 RMSE（0~255）
运行：python scripts\bench_lit_run.py [--only eval15]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
import torch

REPRO = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(REPRO, "demo_metrics", "_bench_lit")
PY = os.path.join(REPRO, ".venv", "Scripts", "python.exe")
ENH = os.path.join(REPRO, "enhance.py")
sys.path.insert(0, os.path.join(REPRO, "scripts"))
import metrics_lib as ML  # noqa: E402


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败: {p}")
    return img[:, :, ::-1].copy()  # RGB


def y601(u8: np.ndarray) -> np.ndarray:
    f = u8.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def psnr_y(a: np.ndarray, b: np.ndarray) -> float:
    ya, yb = y601(a), y601(b)
    mse = float(np.mean((ya - yb) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def rmse_y(a: np.ndarray, b: np.ndarray) -> float:
    ya, yb = y601(a), y601(b)
    return float(np.sqrt(np.mean((ya - yb) ** 2)))


def ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    ya = np.clip(np.rint(y601(a)), 0, 255).astype(np.uint8)
    yb = np.clip(np.rint(y601(b)), 0, 255).astype(np.uint8)
    return float(ML.ssim_rgb(np.stack([ya] * 3, -1), np.stack([yb] * 3, -1)))


def to_t(u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(u8.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).cuda()


def enhance_dir(low_dir: str, out_dir: str, model: str, preprocess: str | None) -> int:
    """调用与 .bat 完全一致的 enhance.py 子进程。"""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [PY, ENH, low_dir, "-o", out_dir, "-m", model]
    if preprocess:
        cmd += ["--preprocess", preprocess]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run(cmd, cwd=REPRO, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"enhance 失败 {model}/{preprocess}: {r.stderr[-500:]}")
    return len([f for f in os.listdir(out_dir) if "_enhanced." in f])


def find_enh(out_dir: str, stem: str) -> str:
    for ext in (".png", ".jpg"):
        p = os.path.join(out_dir, stem + "_enhanced" + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(os.path.join(out_dir, stem + "_enhanced.*"))


def build_metrics():
    import pyiqa

    names = ["lpips", "gmsd", "vif", "niqe", "brisque", "pi"]
    m = {n: pyiqa.create_metric(n, device="cuda") for n in names}
    return m


def calc_full(pa: np.ndarray, pb: np.ndarray, m: dict) -> dict:
    """pa/pb 为 RGB uint8 的预测/参考；返回全指标。"""
    d = {
        "psnr_y": psnr_y(pa, pb),
        "ssim_y": ssim_y(pa, pb),
        "psnr_rgb": ML.psnr(pa, pb),
        "ssim_rgb": ML.ssim_rgb(pa, pb),
        "rmse_y": rmse_y(pa, pb),
    }
    ta, tb = to_t(pa), to_t(pb)
    with torch.no_grad():
        d["lpips"] = float(m["lpips"](ta, tb).mean())
        d["gmsd"] = float(m["gmsd"](ta, tb).mean())
        d["vif_p"] = float(m["vif"](ta, tb).mean())
        d["niqe"] = float(m["niqe"](ta).mean())
        d["brisque"] = float(m["brisque"](ta).mean())
        d["pi"] = float(m["pi"](ta).mean())
    return d


def calc_nr(pa: np.ndarray, m: dict) -> dict:
    ta = to_t(pa)
    with torch.no_grad():
        return {
            "niqe": float(m["niqe"](ta).mean()),
            "brisque": float(m["brisque"](ta).mean()),
            "pi": float(m["pi"](ta).mean()),
        }


VARIANTS = [
    ("official", "official", None, "Zero-DCE 官方权重 Epoch99（无预处理）"),
    ("sice", "sice", None, "复现原版 SICE Epoch50（无预处理）"),
    ("edge", "edge", None, "边缘损失版（-m edge，无预处理）"),
    ("final", "sice", "auto", "去马赛克最终版（当前默认 fuse2_50）"),
]


def run_eval15(m: dict) -> list[dict]:
    low_d = os.path.join(REPRO, "lol_test", "eval15", "low")
    high_d = os.path.join(REPRO, "lol_test", "eval15", "high")
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(low_d) if f.lower().endswith(".png"))
    rows = []
    for key, model, pre, desc in [("input", None, None, "低照输入（未处理）")] + VARIANTS:
        out_dir = os.path.join(OUT, "ev15", key)
        if model is not None:
            t0 = time.time()
            n = enhance_dir(low_d, out_dir, model, pre)
            print(f"[eval15] {key}: enhance 完成 {n} 张, {time.time()-t0:.1f}s", flush=True)
        for i, s in enumerate(stems, 1):
            low = imread(os.path.join(low_d, s + ".png"))
            high = imread(os.path.join(high_d, s + ".png"))
            img = low if model is None else imread(find_enh(out_dir, s))
            d = calc_full(img, high, m)
            d.update({"dataset": "eval15", "variant": key, "stem": s})
            rows.append(d)
            if i % 5 == 0 or i == len(stems):
                print(f"[eval15] {key} {i}/{len(stems)}", flush=True)
    return rows


def run_nr(dataset: str, img_dir: str, exts: tuple[str, ...], m: dict) -> list[dict]:
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(exts))
    rows = []
    for key, model, pre, desc in [("input", None, None, "低照输入（未处理）")] + VARIANTS:
        out_dir = os.path.join(OUT, dataset, key)
        if model is not None:
            t0 = time.time()
            n = enhance_dir(img_dir, out_dir, model, pre)
            print(f"[{dataset}] {key}: enhance 完成 {n} 张, {time.time()-t0:.1f}s", flush=True)
        for i, f in enumerate(files, 1):
            stem, ext = os.path.splitext(f)
            img = imread(os.path.join(img_dir, f)) if model is None else imread(find_enh(out_dir, stem))
            d = calc_nr(img, m)
            d.update({"dataset": dataset, "variant": key, "stem": stem})
            rows.append(d)
            if i % 10 == 0 or i == len(files):
                print(f"[{dataset}] {key} {i}/{len(files)}", flush=True)
    return rows


def summarize(rows: list[dict], keys: list[str]) -> dict:
    out = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rr = [r for r in rows if r["variant"] == v]
        out[v] = {"n": len(rr), **{k: {"mean": float(np.mean([r[k] for r in rr])), "std": float(np.std([r[k] for r in rr]))} for k in keys}}
    return out


def write_csv(rows: list[dict], path: str):
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["eval15", "lime", "dicm", "all"], default="all")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    m = build_metrics()
    summary = {}

    if a.only in ("eval15", "all"):
        rows = run_eval15(m)
        write_csv(rows, os.path.join(OUT, "ours_eval15.csv"))
        json.dump(rows, open(os.path.join(OUT, "ours_eval15.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        keys = ["psnr_y", "ssim_y", "psnr_rgb", "ssim_rgb", "lpips", "gmsd", "vif_p", "niqe", "brisque", "pi", "rmse_y"]
        summary["eval15"] = summarize(rows, keys)
        print("[eval15] 摘要:", json.dumps({k: {kk: round(vv["mean"], 4) for kk, vv in v.items() if kk != "n"} for k, v in summary["eval15"].items()}, ensure_ascii=False))

    nr_rows = []
    if a.only in ("lime", "all"):
        nr_rows += run_nr("lime", os.path.join(REPRO, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "LIME"), (".bmp", ".png", ".jpg"), m)
    if a.only in ("dicm", "all"):
        nr_rows += run_nr("dicm", os.path.join(REPRO, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "DICM"), (".jpg", ".jpeg", ".png"), m)
    if nr_rows:
        write_csv(nr_rows, os.path.join(OUT, "ours_nr.csv"))
        json.dump(nr_rows, open(os.path.join(OUT, "ours_nr.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        for ds in ("lime", "dicm"):
            rr = [r for r in nr_rows if r["dataset"] == ds]
            if rr:
                summary[ds] = summarize(rr, ["niqe", "brisque", "pi"])
                print(f"[{ds}] 摘要:", json.dumps({k: {kk: round(vv["mean"], 4) for kk, vv in v.items() if kk != "n"} for k, v in summary[ds].items()}, ensure_ascii=False))

    json.dump(summary, open(os.path.join(OUT, "ours_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[done] ->", OUT)


if __name__ == "__main__":
    main()
