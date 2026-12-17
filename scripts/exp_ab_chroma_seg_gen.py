# -*- coding: utf-8 -*-
r"""A/B 保色实验 — 生成 case2 三个输入的 10 个变体图，供分割 mAP 评测。

输出：demo_metrics/_ab_chroma/seg_inputs/case2/<variant>__<single|mf4|mf8>.png
算法与 scripts/exp_ab_chroma.py 完全一致（直接 import 复用）。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import enhance as EN  # noqa: E402
import exp_ab_chroma as AB  # noqa: E402

P = EN.pp


def main() -> int:
    net = EN.get_net(EN.MODELS["sice"])
    c2 = os.path.join(ROOT, "demo_phone", "case2")
    c2a = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2")
    items = []
    for tag, cands in (("single", (os.path.join(c2, "single_8bit.png"),)),
                       ("mf4", (os.path.join(c2, "mf4_8bit.png"), os.path.join(c2a, "mf4_8bit.png"))),
                       ("mf8", (os.path.join(c2, "mf8_8bit.png"),))):
        for p in cands:
            if os.path.isfile(p):
                items.append((tag, p))
                break
    outd = os.path.join(AB.OUT, "seg_inputs", "case2")
    os.makedirs(outd, exist_ok=True)
    G = AB.GATE
    for tag, p in items:
        im = AB.imread(p)
        cn_in = float(P.estimate_chroma_noise(im))
        raw_img, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
        raw_u8 = np.asarray(raw_img).copy()
        reg_u8 = AB.normal_post(raw_u8, im, cn_in)
        w, wi = P.tile_gate_mask(P.y601_u8(im), P.y601_u8(raw_u8), grid=G["grid"], dark_thr=G["dark_thr"],
                                 dark_frac=G["dark_frac"], gain_thr=G["gain_thr"], feather=G["feather"])
        print(f"[{tag}] sel={wi['sel_area_ratio']*100:.1f}%", flush=True)
        for vname, vdef in AB.VARIANTS.items():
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
            AB.imwrite(os.path.join(outd, f"{vname}__{tag}.png"), u8)
    print("[ok] ->", outd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
