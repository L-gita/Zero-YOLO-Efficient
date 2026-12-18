# -*- coding: utf-8 -*-
"""阴影补偿（--shadow-lift 自动 +4）在当前默认 fuse2_50 管线上的 A/B 实测。

对每个输入：u8 = 当前默认（fuse2_50，不含阴影补偿）→ 两个变体：
  no_lift  : 不抬（= --shadow-lift 0）
  lift4    : 输入均值<15 时 Y 通道暗部抬 4 级（= 当前默认 auto）
输出：demo_metrics/_shadow_lift_ab/{shadow_lift_ab.csv, summary.md}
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
import exp_default_fuse2_50_eval as DE  # noqa: E402

P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_shadow_lift_ab")
G = DE.G
CH = dict(chroma_mode="fuse", chroma_cap=2.0, chroma_k=0.50, chroma_w=0.5)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    net = EN.get_net(EN.MODELS["sice"])
    std = ABF.StdMetrics()
    rows = []
    for ds in DE.build_all():
        name = ds["name"]
        for key, inp, refp in ds["items"]:
            im = ABF.imread(inp)
            ref = ABF.imread(refp) if refp else None
            gray_mean = float(np.mean(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)))
            cn_in = float(P.estimate_chroma_noise(im))
            raw_img, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
            raw_u8 = np.asarray(raw_img).copy()
            reg_u8 = ABF.normal_post(raw_u8, im, cn_in)
            y_in = P.y601_u8(im)
            y_dce = P.y601_u8(raw_u8)
            w, wi = P.tile_gate_mask(y_in, y_dce, grid=G["grid"], dark_thr=G["dark_thr"], dark_frac=G["dark_frac"],
                                     gain_thr=G["gain_thr"], feather=G["feather"])
            u8 = reg_u8
            if wi["n_tiles_selected"] > 0:
                ldg = P.quantize8(P.limit_dark_gain(reg_u8, im, l0=G["l0"], l1=G["l1"], gamma=G["gamma"],
                                                   strength=G["strength"], smooth_radius=G["smooth_radius"],
                                                   gain_cap=G["gain_cap"], **CH))
                bl = w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg_u8.astype(np.float32)
                u8 = P.quantize8(bl)
            lift_on = gray_mean < 15.0
            for vname, u in (("no_lift", u8), ("lift4", P.shadow_lift(u8, lift=4.0) if lift_on else u8)):
                m = OrderedDict([("dataset", name), ("variant", vname), ("image", key), ("gray_mean", round(gray_mean, 2))])
                m["brightness"] = float(ML.brightness(u))
                m["saturation"] = float(ML.saturation(u))
                m["chroma_noise"] = float(ML.chroma_noise_global(u))
                m["blob"] = float(ML.colored_blob_share(u))
                m["pe_a"] = float(ML.artificial_edges(u))
                if ref is not None:
                    if name == "case2":
                        r = 1024 / max(u.shape[:2])
                        us = cv2.resize(u, (round(u.shape[1] * r), round(u.shape[0] * r)), interpolation=cv2.INTER_AREA)
                        rs = cv2.resize(ref, (us.shape[1], us.shape[0]), interpolation=cv2.INTER_AREA)
                    else:
                        us, rs = u, ref
                    m.update(std(us, rs))
                    m.update(std.nr(us))
                else:
                    m.update(std.nr(u))
                rows.append(m)
            print(f"[{name}/{key}] gray={gray_mean:.1f} lift={'on' if lift_on else 'off'}", flush=True)
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(os.path.join(OUT, "shadow_lift_ab.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    def avg(ds, v, k):
        vals = [r[k] for r in rows if r["dataset"] == ds and r["variant"] == v and r.get(k) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    keys = ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]
    lines = ["# 阴影补偿（Y+4）在当前默认 fuse2_50 上的 A/B", ""]
    for ds in ["eval15", "darkset", "xdark", "case2", "126_3_"]:
        lines += [f"## {ds}", "", "| 指标 | no_lift | lift4 | Δ |", "|---|---|---|---|"]
        for k in keys:
            a, b = avg(ds, "no_lift", k), avg(ds, "lift4", k)
            if np.isnan(a):
                continue
            lines.append(f"| {k} | {a:.4f} | {b:.4f} | {b - a:+.4f} |")
        lines.append("")
    lines += ["## 逐图亮度变化（lift4 - no_lift）", "", "| 数据集 | 图数 | 触发 lift 数 | Δ亮度均值 | Δ亮度范围 |", "|---|---|---|---|---|"]
    for ds in ["eval15", "darkset", "xdark", "case2", "126_3_"]:
        items = [r for r in rows if r["dataset"] == ds and r["variant"] == "lift4"]
        no = [r for r in rows if r["dataset"] == ds and r["variant"] == "no_lift"]
        if not items:
            continue
        d = [b["brightness"] - a["brightness"] for a, b in zip(no, items)]
        trig = sum(1 for r in items if r["gray_mean"] < 15)
        lines.append(f"| {ds} | {len(items)} | {trig} | {np.mean(d):+.3f} | {min(d):+.3f} ~ {max(d):+.3f} |")
    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": rows}, fh, ensure_ascii=False, indent=1)
    print("[done]", round(time.time() - t0, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
