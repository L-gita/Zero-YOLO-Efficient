# -*- coding: utf-8 -*-
r"""边缘损失 × fuse2_50 实验（2026-12-19）。

变体（全部通过 enhance.py CLI 子进程生成 = 产品真实路径）：
  base      : -m sice --preprocess none        原版（无预处理/后处理）
  edge      : -m edge --preprocess none        边缘损失权重（无预处理/后处理）
  fuse      : -m sice --preprocess auto        当前默认（统一近黑门控 Y<8 + 近黑区色度 fuse2_50）
  edge_fuse : -m edge --preprocess auto        边缘损失权重 + 当前默认

数据集：eval15(15 对，GT=high) / darkset(30，GT=orig) / xdark(30，GT=orig) / case2(3，GT=reference.png) / 126_3_(1，无 GT)
输入统一转 PNG（避免 jpg 输出再压缩影响指标）；输出 PNG。
输出：demo_metrics/_edge_fuse/
  inputs/<ds>/*.png、inputs/_refs/<ds>/*.png
  outputs/<ds>/<variant>/*_enhanced.png
  metrics.csv / summary.md / summary.json
  seg_inputs/{case2,xdark}/<variant>__<stem>.png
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
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

PY = sys.executable
OUT = os.path.join(ROOT, "demo_metrics", "_edge_fuse")
INP = os.path.join(OUT, "inputs")
REFS = os.path.join(INP, "_refs")
OUTP = os.path.join(OUT, "outputs")
SEGIN = os.path.join(OUT, "seg_inputs")

VARIANTS = OrderedDict([
    ("base", dict(model="sice", pre="none")),
    ("edge", dict(model="edge", pre="none")),
    ("fuse", dict(model="sice", pre="auto")),
    ("edge_fuse", dict(model="edge", pre="auto")),
])


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("读图失败: " + p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_png(p: str, rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tofile(p)


def list_imgs(d: str) -> list[str]:
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))


def build_inputs() -> None:
    """把所有数据集统一转 PNG（输入），参考图放 inputs/_refs/<ds>/。幂等。"""
    # eval15
    low_d = os.path.join(ROOT, "lol_test", "eval15", "low")
    high_d = os.path.join(ROOT, "lol_test", "eval15", "high")
    low = {os.path.splitext(f)[0]: os.path.join(low_d, f) for f in list_imgs(low_d)}
    high = {os.path.splitext(f)[0]: os.path.join(high_d, f) for f in list_imgs(high_d)}
    stems = sorted(set(low) & set(high))
    for s in stems:
        imwrite_png(os.path.join(INP, "eval15", s + ".png"), imread(low[s]))
        imwrite_png(os.path.join(REFS, "eval15", s + ".png"), imread(high[s]))
    # darkset (GT=orig)
    d4 = os.path.join(ROOT, "demo_metrics", "_darkset4", "images")
    for s in [os.path.splitext(f)[0] for f in list_imgs(os.path.join(d4, "dark"))]:
        imwrite_png(os.path.join(INP, "darkset", s + ".png"), imread(os.path.join(d4, "dark", s + ".jpg")))
        imwrite_png(os.path.join(REFS, "darkset", s + ".png"), imread(os.path.join(d4, "orig", s + ".jpg")))
    # xdark (GT=orig)
    x5 = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
    for s in [os.path.splitext(f)[0] for f in list_imgs(os.path.join(x5, "xdark"))]:
        imwrite_png(os.path.join(INP, "xdark", s + ".png"), imread(os.path.join(x5, "xdark", s + ".jpg")))
        imwrite_png(os.path.join(REFS, "xdark", s + ".png"), imread(os.path.join(x5, "orig", s + ".jpg")))
    # case2
    c2 = os.path.join(ROOT, "demo_phone", "case2")
    c2a = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2")
    ref = None
    for cand in (os.path.join(c2, "reference.png"), os.path.join(c2a, "reference.png")):
        if os.path.isfile(cand):
            ref = cand
    for tag, cands in (("single", (os.path.join(c2, "single_8bit.png"),)),
                       ("mf4", (os.path.join(c2, "mf4_8bit.png"), os.path.join(c2a, "mf4_8bit.png"))),
                       ("mf8", (os.path.join(c2, "mf8_8bit.png"),))):
        for p in cands:
            if os.path.isfile(p):
                imwrite_png(os.path.join(INP, "case2", tag + ".png"), imread(p))
                break
    if ref:
        imwrite_png(os.path.join(REFS, "case2", "reference.png"), imread(ref))
    # 126_3_ (无 GT)
    p126 = os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png")
    imwrite_png(os.path.join(INP, "126_3_", "126_3_.png"), imread(p126))


def run_cli() -> None:
    """对每个数据集 × 变体，调 enhance.py 子进程（真实产品路径）。"""
    datasets = ["eval15", "darkset", "xdark", "case2", "126_3_"]
    for ds in datasets:
        for vname, vdef in VARIANTS.items():
            src = os.path.join(INP, ds)
            dst = os.path.join(OUTP, ds, vname)
            os.makedirs(dst, exist_ok=True)
            # 清掉上次输出（避免 _enhanced_enhanced 之类的遗留）
            for f in os.listdir(dst):
                os.remove(os.path.join(dst, f))
            cmd = [PY, os.path.join(ROOT, "enhance.py"), src, "-o", dst,
                   "-m", vdef["model"], "--preprocess", vdef["pre"]]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            n = len([f for f in os.listdir(dst) if "_enhanced" in f])
            print(f"[run] {ds:8s} {vname:9s} rc={r.returncode} n={n} {time.time()-t0:5.1f}s", flush=True)
            if r.returncode != 0 or n == 0:
                print(r.stdout[-800:], r.stderr[-800:], flush=True)
                raise RuntimeError("CLI 失败: " + ds + " " + vname)


def grain(rgb: np.ndarray) -> float:
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    return float((y - cv2.GaussianBlur(y, (0, 0), 2.0)).std())


def measure(outp: str, lowp: str, refp: str | None) -> dict:
    u8 = imread(outp)
    low = imread(lowp)
    ref = imread(refp) if refp else None
    m = OrderedDict()
    m["brightness"] = float(ML.brightness(u8))
    m["saturation"] = float(ML.saturation(u8))
    m["chroma_noise"] = float(ML.chroma_noise_global(u8))
    m["blob"] = float(ML.colored_blob_share(u8))
    m["pe_a"] = float(ML.artificial_edges(u8, 3.0, 1.0))
    m["pe_b"] = float(ML.artificial_edges(u8, 6.0, 3.0))
    m["grain"] = grain(u8)
    m["detail_std8"] = float(ML.detail_std8(u8))
    m["detail_std3"] = float(ML.detail_std3(u8))
    if ref is not None and ref.shape[:2] == u8.shape[:2]:
        m["psnr"] = float(ML.psnr(u8, ref))
        m["ssim"] = float(ML.ssim_rgb(u8, ref))
        m["rmse"] = float(np.sqrt(np.mean((u8.astype(np.float32) - ref.astype(np.float32)) ** 2)))
        m["f_b_raw"] = float(ML.boundary_f(u8, ref, tol=2, normalize=False)["f"])
        m["f_b_norm"] = float(ML.boundary_f(u8, ref, tol=2, normalize=True, lo=50, hi=120)["f"])
    else:
        for k in ("psnr", "ssim", "rmse", "f_b_raw", "f_b_norm"):
            m[k] = float("nan")
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-run", action="store_true", help="只算指标（输出已存在）")
    ap.add_argument("--no-std", action="store_true", help="跳过 pyiqa 标准指标（快）")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if not args.no_run:
        build_inputs()
        # 刷新输入（幂等覆盖）
        run_cli()
    else:
        build_inputs()

    datasets = ["eval15", "darkset", "xdark", "case2", "126_3_"]
    std = None
    if not args.no_std:
        import exp_ab_fuse as ABF
        std = ABF.StdMetrics()

    rows = []
    for ds in datasets:
        for vname in VARIANTS:
            src = os.path.join(INP, ds)
            dst = os.path.join(OUTP, ds, vname)
            for f in list_imgs(dst):
                if "_enhanced" not in f:
                    continue
                stem = os.path.splitext(f)[0].replace("_enhanced", "")
                outp = os.path.join(dst, f)
                lowp = os.path.join(src, stem + ".png")
                refp = None
                if ds in ("eval15", "darkset", "xdark"):
                    refp = os.path.join(REFS, ds, stem + ".png")
                elif ds == "case2":
                    refp = os.path.join(REFS, "case2", "reference.png")
                m = measure(outp, lowp, refp)
                m["dataset"] = ds
                m["variant"] = vname
                m["image"] = stem
                if std is not None:
                    u8 = imread(outp)
                    if refp is not None:
                        ref = imread(refp)
                        if ds == "case2":
                            r = 1024 / max(u8.shape[:2])
                            u8s = cv2.resize(u8, (round(u8.shape[1] * r), round(u8.shape[0] * r)), interpolation=cv2.INTER_AREA)
                            refs = cv2.resize(ref, (u8s.shape[1], u8s.shape[0]), interpolation=cv2.INTER_AREA)
                        else:
                            u8s, refs = u8, ref
                        m.update(std(u8s, refs))
                        m.update(std.nr(u8s))
                    else:
                        m.update(std.nr(u8))
                rows.append(m)
            print(f"[metrics] {ds:8s} {vname:9s} n={sum(1 for r in rows if r['dataset']==ds and r['variant']==vname)}", flush=True)

    # seg inputs（case2 + xdark），统一存 PNG
    for ds in ("case2", "xdark"):
        for vname in VARIANTS:
            dst = os.path.join(OUTP, ds, vname)
            sdst = os.path.join(SEGIN, ds)
            os.makedirs(sdst, exist_ok=True)
            for f in list_imgs(dst):
                if "_enhanced" not in f:
                    continue
                stem = os.path.splitext(f)[0].replace("_enhanced", "")
                shutil.copy2(os.path.join(dst, f), os.path.join(sdst, f"{vname}__{stem}.png"))

    cols = sorted({k for r in rows for k in r}, key=lambda k: (list(rows[0].keys()).index(k) if k in rows[0] else 99, k))
    with open(os.path.join(OUT, "metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, ensure_ascii=False, indent=1)

    def avg(ds, v, k):
        vals = [r[k] for r in rows if r["dataset"] == ds and r["variant"] == v and r.get(k) is not None and not (isinstance(r.get(k), float) and np.isnan(r[k]))]
        return float(np.mean(vals)) if vals else float("nan")

    keys = ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "pe_b", "grain", "detail_std8",
            "psnr", "ssim", "rmse", "f_b_raw", "f_b_norm", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]
    lines = ["# 边缘损失 × fuse2_50：4 变体标准指标", ""]
    for ds in datasets:
        lines += [f"## {ds}", "", "| 指标 | " + " | ".join(VARIANTS) + " |", "|" + "---|" * (len(VARIANTS) + 1)]
        for k in keys:
            if not any(k in r for r in rows if r["dataset"] == ds):
                continue
            lines.append("| " + k + " | " + " | ".join(f"{avg(ds, v, k):.4f}" for v in VARIANTS) + " |")
        lines.append("")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("[ok]", OUT, "rows=", len(rows), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
