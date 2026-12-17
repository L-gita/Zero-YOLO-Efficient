# -*- coding: utf-8 -*-
r"""默认档切换验证：新默认（统一门控 Y<8 + 近黑区色度 fuse2_50）在 4 个数据集 + 126_3_ 上的
标准指标 + 色度读数（对照 base / reg / y8）。

变体：base（原版 DCE）、reg（常规输出，无门控）、y8（旧默认，色度中性）、fuse2_50（新默认 = 当前 enhance.py 默认）
数据：eval15(15 对) / darkset(30) / xdark(30) / case2(3) / 126_3_(1，无 GT→无参考指标)
输出：demo_metrics/_default_fuse2_50/default_metrics.csv / default_summary.md
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import enhance as EN  # noqa: E402
import metrics_lib as ML  # noqa: E402
import exp_ab_fuse as ABF  # noqa: E402

P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_default_fuse2_50")
G = ABF.GATE
VARIANTS = OrderedDict([
    ("base", dict(kind="base")),
    ("reg", dict(kind="reg")),
    ("y8", dict(kind="gate", chroma=dict(chroma_mode="neutral"))),
    ("fuse2_50", dict(kind="gate", chroma=dict(chroma_mode="fuse", chroma_cap=2.0, chroma_k=0.50, chroma_w=0.5))),
])


def list_stems(d):
    out = set()
    for f in os.listdir(d):
        if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
            out.add(os.path.splitext(f)[0])
    return sorted(out)


def build_all():
    ds = []
    low_d = os.path.join(ROOT, "lol_test", "eval15", "low")
    high_d = os.path.join(ROOT, "lol_test", "eval15", "high")
    low = {s: os.path.join(low_d, s + ".png") for s in list_stems(low_d)}
    high = {s: os.path.join(high_d, s + ".png") for s in list_stems(high_d)}
    stems = sorted(set(low) & set(high))
    ds.append(dict(name="eval15", items=[(s, low[s], high[s]) for s in stems]))
    d4 = os.path.join(ROOT, "demo_metrics", "_darkset4", "images")
    ds.append(dict(name="darkset", items=[(s, os.path.join(d4, "dark", s + ".jpg"), os.path.join(d4, "orig", s + ".jpg"))
                                          for s in list_stems(os.path.join(d4, "dark"))]))
    x5 = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
    ds.append(dict(name="xdark", items=[(s, os.path.join(x5, "xdark", s + ".jpg"), os.path.join(x5, "orig", s + ".jpg"))
                                        for s in list_stems(os.path.join(x5, "xdark"))]))
    ds.append(dict(name="case2", items=[(t, p, r) for t, p, r in ABF.build_case2()]))
    ds.append(dict(name="126_3_", items=[("126_3_", os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png"), None)]))
    return ds


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    net = EN.get_net(EN.MODELS["sice"])
    std = ABF.StdMetrics()
    rows = []
    for ds in build_all():
        name = ds["name"]
        for key, inp, refp in ds["items"]:
            im = ABF.imread(inp)
            ref = ABF.imread(refp) if refp else None
            cn_in = float(P.estimate_chroma_noise(im))
            raw_img, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
            raw_u8 = np.asarray(raw_img).copy()
            reg_u8 = ABF.normal_post(raw_u8, im, cn_in)
            y_in = P.y601_u8(im)
            y_dce = P.y601_u8(raw_u8)
            w, wi = P.tile_gate_mask(y_in, y_dce, grid=G["grid"], dark_thr=G["dark_thr"], dark_frac=G["dark_frac"],
                                     gain_thr=G["gain_thr"], feather=G["feather"])
            for vname, vdef in VARIANTS.items():
                if vname == "base":
                    u8 = raw_u8
                elif vname == "reg":
                    u8 = reg_u8
                else:
                    u8 = reg_u8
                    if wi["n_tiles_selected"] > 0:
                        ldg = P.quantize8(P.limit_dark_gain(reg_u8, im, l0=G["l0"], l1=G["l1"], gamma=G["gamma"],
                                                           strength=G["strength"], smooth_radius=G["smooth_radius"],
                                                           gain_cap=G["gain_cap"], **vdef["chroma"]))
                        bl = w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg_u8.astype(np.float32)
                        u8 = P.quantize8(bl)
                m = OrderedDict([("dataset", name), ("variant", vname), ("image", key)])
                m["brightness"] = float(ML.brightness(u8))
                m["saturation"] = float(ML.saturation(u8))
                m["chroma_noise"] = float(ML.chroma_noise_global(u8))
                m["blob"] = float(ML.colored_blob_share(u8))
                m["pe_a"] = float(ML.artificial_edges(u8))
                m["sel_ratio"] = float(wi["sel_area_ratio"])
                if ref is not None:
                    if name == "case2":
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
            print(f"[{name}/{key}] sel={wi['sel_area_ratio']*100:.1f}% done", flush=True)

    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(OUT, "default_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    def avg(ds, v, k):
        vals = [r[k] for r in rows if r["dataset"] == ds and r["variant"] == v and r.get(k) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    lines = ["# 新默认（fuse2_50）验证：4 数据集 + 126_3_", ""]
    for ds, keys in [("eval15", ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]),
                     ("darkset", ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]),
                     ("xdark", ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]),
                     ("case2", ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]),
                     ("126_3_", ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "niqe", "pi"])]:
        lines += [f"## {ds}", "", "| 指标 | " + " | ".join(VARIANTS) + " |", "|" + "---|" * (len(VARIANTS) + 1)]
        for k in keys:
            lines.append("| " + k + " | " + " | ".join(f"{avg(ds, v, k):.4f}" for v in VARIANTS) + " |")
        lines.append("")
    with open(os.path.join(OUT, "default_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "default_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": rows}, fh, ensure_ascii=False, indent=1)
    print("[done]", round(time.time() - t0, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
