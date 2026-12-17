# -*- coding: utf-8 -*-
r"""A/B 保色实验：在"统一近黑门控 Y<8（当前默认）"基础上，比较近黑区色度处理方式，
并用**标准图像质量指标**（PSNR/SSIM/RMSE/NIQE/PI/VIFP/LPIPS/GMS/GMSD）为主判据。

变体（全部 = DCE-Net 输出 + 对应输出侧处理；输入侧不做任何预处理）：
  base      : 原版 DCE 输出（无后处理）
  reg       : 常规 = 色度平坦区去噪（当前默认的常规输出）
  y8        : 当前默认 = reg + 统一近黑门控（Y<8 块，色度置中性）→ 偏灰的现状
  keep1/15/2/3 : A 保色上限：中性抬亮只改 Y；色度保"输入"幅度 ×min(cap, g)
  blend25/50/75: B 中和比例：色度 = 128 + k·(C_reg − 128)（C_reg 来自 reg 输出）
                k=0.25 → 保留 25% 常规色度（75% 中性）

标准指标（全部来自公开实现）：
  PSNR/SSIM/VIFP/LPIPS/GMSD 与 NIQE/PI：`pyiqa` 0.1.17（SSIM/VIF/LPIPS/GMSD 为全参考；NIQE/PI 为无参考）
  RMSE：sqrt(mean((out_gt)²))，0~255 灰阶
  GMS：梯度幅值相似图均值（GMSD 论文同款 map；pyiqa 的 gmsd 为 std）
另外保留我们自己的操作指标作参考：饱和度(S)、色噪、彩块%、伪边A、亮度。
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
import torch
from PIL import Image

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import enhance as EN  # noqa: E402
import metrics_lib as ML  # noqa: E402

P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_ab_chroma")

VARIANTS = OrderedDict([
    ("base",     dict(kind="base")),
    ("reg",      dict(kind="reg")),
    ("y8",       dict(kind="gate", chroma=dict(chroma_mode="neutral"))),
    ("keep1",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=1.0))),
    ("keep15",   dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=1.5))),
    ("keep2",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=2.0))),
    ("keep3",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=3.0))),
    ("blend25",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.25))),
    ("blend50",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.50))),
    ("blend75",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.75))),
])

GATE = dict(grid=8, dark_thr=8.0, dark_frac=0.80, gain_thr=8.0, feather=0.25,
            l0=2.0, l1=8.0, gamma=0.45, strength=0.8, smooth_radius=8, gain_cap=8.0)


def imread(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("读图失败: " + path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite(path: str, u8: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("写图失败: " + path)
    buf.tofile(path)


def list_stems(dirp: str, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> list:
    if not os.path.isdir(dirp):
        return []
    return sorted(os.path.splitext(f)[0] for f in os.listdir(dirp) if f.lower().endswith(exts))


def build_datasets():
    ds = []
    low_d = os.path.join(ROOT, "lol_test", "eval15", "low")
    high_d = os.path.join(ROOT, "lol_test", "eval15", "high")
    low = {s: os.path.join(low_d, s + ".png") for s in list_stems(low_d)}
    high = {s: os.path.join(high_d, s + ".png") for s in list_stems(high_d)}
    stems = sorted(set(low) & set(high))
    ds.append(dict(name="eval15", items=[(s, low[s], high[s], None) for s in stems]))

    d4 = os.path.join(ROOT, "demo_metrics", "_darkset4", "images")
    if os.path.isdir(os.path.join(d4, "dark")):
        ds.append(dict(name="darkset", items=[(s, os.path.join(d4, "dark", s + ".jpg"), os.path.join(d4, "orig", s + ".jpg"), None)
                                              for s in list_stems(os.path.join(d4, "dark"))]))
    x5 = os.path.join(ROOT, "demo_metrics", "_darkset5", "images")
    if os.path.isdir(os.path.join(x5, "xdark")):
        ds.append(dict(name="xdark", items=[(s, os.path.join(x5, "xdark", s + ".jpg"), os.path.join(x5, "orig", s + ".jpg"), None)
                                            for s in list_stems(os.path.join(x5, "xdark"))]))
    c2 = os.path.join(ROOT, "demo_phone", "case2")
    c2a = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2")
    ref = None
    for cand in (os.path.join(c2, "reference.png"), os.path.join(c2a, "reference.png")):
        if os.path.isfile(cand):
            ref = cand
    items = []
    for tag, cands in (("single", (os.path.join(c2, "single_8bit.png"),)),
                       ("mf4", (os.path.join(c2, "mf4_8bit.png"), os.path.join(c2a, "mf4_8bit.png"))),
                       ("mf8", (os.path.join(c2, "mf8_8bit.png"),))):
        for p in cands:
            if os.path.isfile(p):
                items.append((tag, p, ref, None))
                break
    if items and ref:
        ds.insert(0, dict(name="case2", items=items))
    return ds


# ---------------- 标准指标 ----------------
def _to_t(u8: np.ndarray, size: int | None = None) -> torch.Tensor:
    x = u8
    if size is not None and max(x.shape[:2]) > size:
        r = size / max(x.shape[:2])
        x = cv2.resize(x, (max(1, round(x.shape[1] * r)), max(1, round(x.shape[0] * r))), interpolation=cv2.INTER_AREA)
    a = x.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).cuda()


class StdMetrics:
    def __init__(self):
        import pyiqa
        self.pyiqa = pyiqa
        self.m = {}
        for name in ("psnr", "ssim", "vif", "lpips", "gmsd", "niqe", "pi"):
            self.m[name] = pyiqa.create_metric(name, device="cuda")

    @staticmethod
    def gms_map(out: np.ndarray, ref: np.ndarray, c: float = 170.0):
        """GMS 图（Xue et al. 2014）：亮度梯度幅值相似性，返回 (GMS=均值, GMSD=标准差)。"""
        def grad(img):
            y = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
            gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3) / 8.0
            gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3) / 8.0
            return np.sqrt(gx * gx + gy * gy) * 255.0
        g1, g2 = grad(out), grad(ref)
        m = (2.0 * g1 * g2 + c) / (g1 * g1 + g2 * g2 + c)
        return float(m.mean()), float(m.std())

    def __call__(self, u8: np.ndarray, ref: np.ndarray) -> OrderedDict:
        o = OrderedDict()
        A, B = _to_t(u8), _to_t(ref)
        o["psnr"] = float(self.m["psnr"](A, B))
        o["ssim"] = float(self.m["ssim"](A, B))
        o["vifp"] = float(self.m["vif"](A, B))
        o["lpips"] = float(self.m["lpips"](A, B))
        o["gmsd_pyiqa"] = float(self.m["gmsd"](A, B))
        o["niqe"] = float(self.m["niqe"](A))
        o["pi"] = float(self.m["pi"](A))
        d = u8.astype(np.float32) - ref.astype(np.float32)
        o["rmse"] = float(np.sqrt(np.mean(d * d)))
        gms, gmsd = self.gms_map(u8, ref)
        o["gms"] = gms
        o["gmsd"] = gmsd
        return o


def normal_post(u8: np.ndarray, im: np.ndarray, cn_in: float) -> np.ndarray:
    s = float(P.chroma_light_strength(cn_in))
    if s > 0:
        noise = float(P.estimate_noise(u8))
        u8 = P.chroma_denoise_flat(u8, im, noise, strength=s, target_amp=None)
        u8 = P.quantize8(np.asarray(u8, dtype=np.float32))
    return u8


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑指定数据集，逗号分隔")
    ap.add_argument("--limit", type=int, default=0, help="每个数据集最多跑 N 张（调试用）")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("[load] sice net ...", flush=True)
    net = EN.get_net(EN.MODELS["sice"])
    std = StdMetrics()
    ds_list = build_datasets()
    if only:
        ds_list = [d for d in ds_list if d["name"] in only]
    print("[datasets]", [(d["name"], len(d["items"])) for d in ds_list], flush=True)

    rows = []
    for ds in ds_list:
        name = ds["name"]
        items = ds["items"][: args.limit] if args.limit else ds["items"]
        for key, inp_path, ref_path, masks_path in items:
            im = imread(inp_path)
            ref = imread(ref_path) if ref_path else None
            cn_in = float(P.estimate_chroma_noise(im))
            raw_img, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
            raw_u8 = np.asarray(raw_img).copy()
            reg_u8 = normal_post(raw_u8, im, cn_in)
            y_in = P.y601_u8(im)
            y_dce = P.y601_u8(raw_u8)
            w, wi = P.tile_gate_mask(y_in, y_dce, grid=GATE["grid"], dark_thr=GATE["dark_thr"],
                                     dark_frac=GATE["dark_frac"], gain_thr=GATE["gain_thr"],
                                     feather=GATE["feather"])
            gated = {}
            for vname, vdef in VARIANTS.items():
                if vname == "base":
                    u8 = raw_u8
                elif vname == "reg":
                    u8 = reg_u8
                else:
                    u8 = reg_u8
                    if wi["n_tiles_selected"] > 0:
                        ldg = P.quantize8(P.limit_dark_gain(reg_u8, im, l0=GATE["l0"], l1=GATE["l1"],
                                                           gamma=GATE["gamma"], strength=GATE["strength"],
                                                           smooth_radius=GATE["smooth_radius"],
                                                           gain_cap=GATE["gain_cap"], **vdef["chroma"]))
                        bl = w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg_u8.astype(np.float32)
                        u8 = P.quantize8(bl)
                gated[vname] = u8
                m = OrderedDict([("dataset", name), ("variant", vname), ("image", key)])
                m["brightness"] = float(ML.brightness(u8))
                m["saturation"] = float(ML.saturation(u8))
                m["chroma_noise"] = float(ML.chroma_noise_global(u8))
                m["blob"] = float(ML.colored_blob_share(u8))
                m["pe_a"] = float(ML.artificial_edges(u8))
                m["sel_ratio"] = float(wi["sel_area_ratio"])
                # 标准指标：case2 4096 太大 → 统一缩到长边 1024 算标准指标
                sz = 1024 if name == "case2" else None
                if ref is not None:
                    if sz:
                        r = sz / max(u8.shape[:2])
                        u8s = cv2.resize(u8, (round(u8.shape[1] * r), round(u8.shape[0] * r)), interpolation=cv2.INTER_AREA)
                        refs = cv2.resize(ref, (u8s.shape[1], u8s.shape[0]), interpolation=cv2.INTER_AREA)
                    else:
                        u8s, refs = u8, ref
                    m.update(std(u8s, refs))
                rows.append(m)
                # 实图保存
                if key in VISUAL_KEYS.get(name, set()):
                    imwrite(os.path.join(OUT, "visual", name, key, vname + ".png"), u8)
            print(f"[{name}] {key}: sel={wi['sel_area_ratio']*100:4.1f}% ({time.time()-t0:5.0f}s)", flush=True)
        # 增量落盘
        cols = list(rows[0].keys())
        with open(os.path.join(OUT, "ab_metrics.partial.csv"), "w", encoding="utf-8", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            wr.writerows(rows)
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "ab_metrics.csv"), "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    # 汇总
    import statistics as st
    summary = OrderedDict()
    for ds in ds_list:
        name = ds["name"]
        summary[name] = OrderedDict()
        sub = [r for r in rows if r["dataset"] == name]
        for vname in VARIANTS:
            srows = [r for r in sub if r["variant"] == vname]
            if not srows:
                continue
            mm = OrderedDict()
            for c in cols:
                if c in ("dataset", "variant", "image"):
                    continue
                vals = [r[c] for r in srows if r.get(c) is not None]
                mm[c] = float(st.mean(vals)) if vals else None
            summary[name][vname] = mm
    with open(os.path.join(OUT, "ab_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    lines = ["# A/B 保色实验汇总（由 scripts/exp_ab_chroma.py 生成）", ""]
    for name, vv in summary.items():
        lines += ["", f"## {name}", "", "| 变体 | 亮度 | 饱和S | 色噪 | 彩块% | PSNR↑ | SSIM↑ | RMSE↓ | VIFP↑ | LPIPS↓ | GMS↑ | GMSD↓ | NIQE↓ | PI↓ |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v, mm in vv.items():
            def f(k, fmt="{:.3f}"):
                val = mm.get(k)
                return "—" if val is None else fmt.format(val)
            lines.append(f"| {v} | {f('brightness','{:.1f}')} | {f('saturation','{:.1f}')} | {f('chroma_noise','{:.2f}')} | {f('blob','{:.1f}')} | "
                         f"{f('psnr','{:.2f}')} | {f('ssim')} | {f('rmse','{:.2f}')} | {f('vifp')} | {f('lpips')} | {f('gms')} | {f('gmsd')} | {f('niqe','{:.2f}')} | {f('pi','{:.2f}')} |")
    with open(os.path.join(OUT, "ab_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[ok] rows={len(rows)} time={time.time()-t0:.0f}s", flush=True)
    return 0


VISUAL_KEYS = {
    "eval15": {"1", "493", "748"},
    "darkset": {"000000000009", "000000000030", "000000000089"},
    "xdark": {"000000000009", "000000000030", "000000000089"},
    "case2": {"single", "mf8"},
}

if __name__ == "__main__":
    raise SystemExit(main())
