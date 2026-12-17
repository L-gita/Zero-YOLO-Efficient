# -*- coding: utf-8 -*-
r"""分区/逐像素门控的近黑限增益实验（回答"把 A/B 条件放到几十个分块里、只处理满足条件的小块"）。

思路：
  - 每个像素都有"是否暗"(A) 与"模型增益是否过大"(B)。
  - 把图切成 grid×grid 个分块（几十个）：块内 A=暗像素(Y<12)占比>=dark_frac；B=暗区平均增益>gain_thr；
    只有 A 且 B 的块才用"近黑限增益(ldg)"的结果；块掩码高斯羽化后混合 ldg 与常规(reg)结果。
  - 另有逐像素版 pix：像素级暗 + 局部增益过高才替换。
对比：base（原版）/ reg（当前默认）/ ldg（整图替换）/ tile6/8/10/12 / pix。
数据集：eval15、darkset、xdark、case2（true 指标），并对 case2/xdark 出分割输入供 mAP 评测。
输出：demo_metrics/_tile_gate/{tile_metrics.csv, tile_summary.json, seg_inputs/, fig_tile_gate.png, coverage.csv}
"""
from __future__ import annotations

import argparse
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
import exp_unified_ablation as UA  # noqa: E402

P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_tile_gate")


# ------------------------------ 门控掩码 ------------------------------
def _tile_bounds(H: int, W: int, grid: int):
    th, tw = int(np.ceil(H / grid)), int(np.ceil(W / grid))
    for i in range(grid):
        for j in range(grid):
            y0, y1 = i * th, min((i + 1) * th, H)
            x0, x1 = j * tw, min((j + 1) * tw, W)
            if y0 >= y1 or x0 >= x1:
                continue
            yield i, j, (slice(y0, y1), slice(x0, x1))


def tile_gate_mask(y_in: np.ndarray, y_dce: np.ndarray, grid: int,
                   dark_thr: float = 12.0, dark_frac: float = 0.80,
                   gain_thr: float = 8.0, feather: float = 0.25):
    """返回 (w, info)：w∈[0,1] (H,W) 羽化后权重；info: 选中块数/占比等。"""
    H, W = y_in.shape
    w = np.zeros((H, W), np.float32)
    n_sel = 0
    sel_px = 0
    th = int(np.ceil(H / grid))
    for i, j, sl in _tile_bounds(H, W, grid):
        yi, ye = y_in[sl], y_dce[sl]
        m = yi < dark_thr
        area = m.size
        if m.mean() < dark_frac:
            continue
        yim = float(yi[m].mean())
        if yim <= 1e-3:
            continue
        g = float(ye[m].mean()) / yim
        if g > gain_thr:
            w[sl] = 1.0
            n_sel += 1
            sel_px += area
    if n_sel > 0 and feather > 0:
        k = max(1, int(round(th * feather * 2)) * 2 + 1)
        w = cv2.GaussianBlur(w, (k, k), sigmaX=max(0.8, th * feather * 0.5))
    info = dict(n_tiles_selected=n_sel, n_tiles_total=grid * grid,
                sel_area_ratio=sel_px / float(H * W),
                w_mean=float(w.mean()))
    return w, info


def pix_gate_mask(y_in: np.ndarray, y_dce: np.ndarray,
                  dark_thr: float = 12.0, gain_thr: float = 8.0,
                  local_win: int = 15, feather: float = 2.0, max_dark: float = 20.0):
    """像素级：局部窗口内平均增益>gain_thr 且像素本身暗 → 替换权重；再羽化。"""
    ki = max(3, int(local_win) | 1)
    s_in = cv2.boxFilter(y_in.astype(np.float32), -1, (ki, ki))
    s_out = cv2.boxFilter(y_dce.astype(np.float32), -1, (ki, ki))
    g = s_out / np.maximum(s_in, 1.0)
    g_soft = np.clip((g - (gain_thr - 2.0)) / 4.0, 0.0, 1.0)          # gain 6→8 线性
    d_soft = np.clip((dark_thr - y_in) / max(1.0, dark_thr * 0.5), 0.0, 1.0)  # 暗权重
    d_soft = np.where(y_in >= dark_thr, 0.0, d_soft)
    w = g_soft * d_soft
    if feather > 0:
        k = int(round(feather * 2)) * 2 + 1
        w = cv2.GaussianBlur(w, (k, k), sigmaX=feather * 0.5)
    return np.clip(w, 0.0, 1.0).astype(np.float32), dict(w_mean=float(w.mean()),
                                                         sel_area_ratio=float((w > 0.5).mean()))


def _y601(u8: np.ndarray) -> np.ndarray:
    f = u8.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


# ------------------------------ 变体 ------------------------------
# (名字, 类型)  base/reg/ldg 之外动态生成 tile*/pix
GRIDS = [6, 8, 10, 12]
CFG = dict(
    dark_thr=12.0,
    dark_frac=0.80,
    gain_thr=8.0,
    pix_gain_thr=8.0,
)


def build_variants(im: np.ndarray, cn_in: float, u8_dce: np.ndarray):
    """返回 OrderedDict name -> (u8, info)"""
    reg = UA.apply_post(u8_dce, im, cn_in, ["regchroma"])
    ldg = UA.apply_post(u8_dce, im, cn_in, ["regchroma", "ldg"])
    y_in = _y601(im)
    y_dce = _y601(u8_dce)
    out = OrderedDict()
    out["base"] = (u8_dce.copy(), {})
    out["reg"] = (reg.copy(), {})
    out["ldg"] = (ldg.copy(), {})
    for g in GRIDS:
        w, info = tile_gate_mask(y_in, y_dce, grid=g,
                                 dark_thr=CFG["dark_thr"], dark_frac=CFG["dark_frac"],
                                 gain_thr=CFG["gain_thr"])
        blend = (w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg.astype(np.float32))
        u8 = P.quantize8(blend)
        out[f"tile{g}"] = (u8, info)
    w, info = pix_gate_mask(y_in, y_dce, dark_thr=CFG["dark_thr"],
                            gain_thr=CFG["pix_gain_thr"])
    blend = (w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg.astype(np.float32))
    out["pix"] = (P.quantize8(blend), info)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="case2,eval15,darkset,xdark 逗号分隔")
    args = ap.parse_args()
    only = set(x.strip() for x in args.only.split(",") if x.strip())
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, "seg_inputs", "case2"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "seg_inputs", "xdark"), exist_ok=True)
    print("[load] sice net ...", flush=True)
    net = EN.get_net(EN.MODELS["sice"])
    ds_list = UA.build_datasets()
    if only:
        ds_list = [d for d in ds_list if d["name"] in only]
    print("[datasets]", [(d["name"], len(d["items"])) for d in ds_list], flush=True)

    rows = []
    cov_rows = []
    for ds in ds_list:
        name = ds["name"]
        for key, inp_path, ref_path, masks_path in ds["items"]:
            im = UA.imread(inp_path)
            ref = UA.imread(ref_path) if ref_path else None
            masks = None
            if masks_path and os.path.isfile(masks_path):
                masks = [np.asarray(v) > 0 for v in np.load(masks_path)["masks"]]
            cn_in = float(P.estimate_chroma_noise(im))
            pil = Image.fromarray(im)
            img_out, _mode = EN.enhance_image(net, pil, False, return_float=False)
            u8_dce = np.asarray(img_out).copy()
            variants = build_variants(im, cn_in, u8_dce)
            for vname, (u8, info) in variants.items():
                m = UA.make_metrics(u8, ref, masks)
                row = OrderedDict([("dataset", name), ("variant", vname), ("image", key),
                                   ("in_brightness", float(ML.brightness(im))),
                                   ("in_chroma_noise", cn_in)])
                row.update(m)
                rows.append(row)
                if vname.startswith("tile") or vname == "pix" or vname in ("base", "reg", "ldg"):
                    cov_rows.append(OrderedDict([("dataset", name), ("variant", vname), ("image", key),
                                                 ("n_tiles_selected", info.get("n_tiles_selected", "")),
                                                 ("sel_area_ratio", round(float(info.get("sel_area_ratio", 0.0)), 4)),
                                                 ("w_mean", round(float(info.get("w_mean", 0.0)), 4))]))
                if name == "case2" and vname in ("tile6", "tile8", "tile10", "tile12", "pix"):
                    UA.imwrite(os.path.join(OUT, "seg_inputs", "case2", f"{vname}__{key}.png"), u8)
                if name == "xdark" and vname in ("tile6", "tile8", "tile10", "tile12", "pix"):
                    UA.imwrite(os.path.join(OUT, "seg_inputs", "xdark", f"{vname}__{key}.jpg"), u8)
                if name in ("eval15",) and vname in ("tile6", "tile8", "tile10", "tile12", "pix"):
                    UA.imwrite(os.path.join(OUT, "images", "eval15", vname, key + ".png"), u8)
            print(f"[{name}] {key} ok ({time.time()-t0:.0f}s)", flush=True)
        # partial save per dataset
        with open(os.path.join(OUT, "tile_metrics_partial.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
        print(f"[{name}] done ({time.time()-t0:.0f}s) rows={len(rows)}", flush=True)

    # ---- CSV ----
    with open(os.path.join(OUT, "tile_metrics.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(OUT, "coverage.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
        w.writeheader()
        for r in cov_rows:
            w.writerow(r)

    # ---- 汇总 ----
    import statistics as st
    ds_names = [d["name"] for d in ds_list]
    vnames = ["base", "reg", "ldg"] + [f"tile{g}" for g in GRIDS] + ["pix"]
    cols = [c for c in rows[0].keys() if c not in ("dataset", "variant", "image")]
    agg = OrderedDict()
    for dn in ds_names:
        agg[dn] = OrderedDict()
        for vn in vnames:
            sr = [r for r in rows if r["dataset"] == dn and r["variant"] == vn]
            if not sr:
                continue
            d = OrderedDict()
            for c in cols:
                vals = [r[c] for r in sr if c in r and r[c] is not None]
                d[c] = float(st.mean(vals)) if vals else None
            agg[dn][vn] = d
    with open(os.path.join(OUT, "tile_summary.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, ensure_ascii=False, indent=2)

    # ---- 覆盖率（每个数据集每个变体的平均选中面积占比）----
    cov_sum = {}
    for dn in ds_names:
        cov_sum[dn] = {}
        for vn in vnames:
            sr = [r for r in cov_rows if r["dataset"] == dn and r["variant"] == vn]
            if sr:
                cov_sum[dn][vn] = round(float(st.mean([r["sel_area_ratio"] for r in sr])), 3)
    with open(os.path.join(OUT, "tile_summary.json"), "r", encoding="utf-8") as f:
        s = json.load(f)
    s["_coverage"] = cov_sum
    s["_config"] = CFG
    with open(os.path.join(OUT, "tile_summary.json"), "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    print("[ok] tile_metrics.csv / tile_summary.json / coverage.csv", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
