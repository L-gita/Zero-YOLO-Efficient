# -*- coding: utf-8 -*-
r"""A/B 融合实验：在"统一近黑门控 Y<8"基础上，把 A（保色）和 B（混合）按权重 w 融合。

融合公式：C_out = 128 + w·min(g, cap)·(C_in − 128) + (1−w)·k·(C_reg − 128)
  - w=0.5，cap∈{2,3}，k∈{0.25,0.50} → fuse2_25 / fuse2_50 / fuse3_25 / fuse3_50

同时跑 126_3_（真实夜间路，均值~3）单独对比。
数据：case2（手机真实近黑 3 输入，带正常光参考）、126_3_（无 GT，用无参考指标 + 自定色度读数）。
输出：demo_metrics/_ab_fuse/{fuse_metrics.csv, fuse_summary.md, visual/..., seg_inputs/case2/...}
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
OUT = os.path.join(ROOT, "demo_metrics", "_ab_fuse")

GATE = dict(grid=8, dark_thr=8.0, dark_frac=0.80, gain_thr=8.0, feather=0.25,
            l0=2.0, l1=8.0, gamma=0.45, strength=0.8, smooth_radius=8, gain_cap=8.0)

VARIANTS = OrderedDict([
    ("base",     dict(kind="base")),
    ("reg",      dict(kind="reg")),
    ("y8",       dict(kind="gate", chroma=dict(chroma_mode="neutral"))),
    ("keep1",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=1.0))),
    ("keep2",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=2.0))),
    ("keep3",    dict(kind="gate", chroma=dict(chroma_mode="keep", chroma_cap=3.0))),
    ("blend25",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.25))),
    ("blend50",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.50))),
    ("blend75",  dict(kind="gate", chroma=dict(chroma_mode="blend", chroma_k=0.75))),
    ("fuse2_25", dict(kind="gate", chroma=dict(chroma_mode="fuse", chroma_cap=2.0, chroma_k=0.25, chroma_w=0.5))),
    ("fuse2_50", dict(kind="gate", chroma=dict(chroma_mode="fuse", chroma_cap=2.0, chroma_k=0.50, chroma_w=0.5))),
    ("fuse3_25", dict(kind="gate", chroma=dict(chroma_mode="fuse", chroma_cap=3.0, chroma_k=0.25, chroma_w=0.5))),
    ("fuse3_50", dict(kind="gate", chroma=dict(chroma_mode="fuse", chroma_cap=3.0, chroma_k=0.50, chroma_w=0.5))),
])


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


def normal_post(u8: np.ndarray, im: np.ndarray, cn_in: float) -> np.ndarray:
    s = float(P.chroma_light_strength(cn_in))
    if s > 0:
        noise = float(P.estimate_noise(u8))
        u8 = P.chroma_denoise_flat(u8, im, noise, strength=s, target_amp=None)
        u8 = P.quantize8(np.asarray(u8, dtype=np.float32))
    return u8


def _to_t(u8: np.ndarray, size: int | None = None) -> torch.Tensor:
    x = u8
    if size is not None and max(x.shape[:2]) > size:
        r = size / max(x.shape[:2])
        x = cv2.resize(x, (max(1, round(x.shape[1] * r)), max(1, round(x.shape[0] * r))), interpolation=cv2.INTER_AREA)
    a = x.astype(np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).cuda()


class StdMetrics:
    """标准指标：pyiqa（psnr/ssim/vif/lpips/gmsd/niqe/pi）+ 自算 RMSE 与 GMS 图均值。"""

    def __init__(self):
        import pyiqa
        self.pyiqa = pyiqa
        self.m = {}
        self.m_nr = {}

    def _mk(self, name):
        return self.pyiqa.create_metric(name, device="cuda")

    @staticmethod
    def gms_map(out: np.ndarray, ref: np.ndarray, c: float = 170.0):
        o = out.astype(np.float32)
        r = ref.astype(np.float32)
        oy = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY).astype(np.float32)
        ry = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY).astype(np.float32)
        go = np.sqrt(cv2.Sobel(oy, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(oy, cv2.CV_32F, 0, 1, ksize=3) ** 2)
        gr = np.sqrt(cv2.Sobel(ry, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ry, cv2.CV_32F, 0, 1, ksize=3) ** 2)
        gms = (2 * go * gr + c) / (go ** 2 + gr ** 2 + c)
        return float(gms.mean()), float(gms.std())

    def __call__(self, u8: np.ndarray, ref: np.ndarray) -> OrderedDict:
        o = OrderedDict()
        to, tr = _to_t(u8), _to_t(ref)
        with torch.no_grad():
            o["psnr"] = float(self._mk("psnr")(to, tr).item())
            o["ssim"] = float(self._mk("ssim")(to, tr).item())
            o["vifp"] = float(self._mk("vif")(to, tr).item())
            o["lpips"] = float(self._mk("lpips")(to, tr).item())
            o["gmsd"] = float(self._mk("gmsd")(to, tr).item())
        d = u8.astype(np.float32) - ref.astype(np.float32)
        o["rmse"] = float(np.sqrt(np.mean(d * d)))
        gms, gmsd = self.gms_map(u8, ref)
        o["gms"] = gms
        o["gmsd_map"] = gmsd
        return o

    def nr(self, u8: np.ndarray) -> OrderedDict:
        o = OrderedDict()
        t = _to_t(u8, size=1024)
        with torch.no_grad():
            o["niqe"] = float(self._mk("niqe")(t).item())
            o["pi"] = float(self._mk("pi")(t).item())
        return o


def build_case2():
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
                items.append((tag, p, ref))
                break
    return items


def run_variants(net, im, std, ref, want_std=True, want_nr=False):
    cn_in = float(P.estimate_chroma_noise(im))
    raw_img, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
    raw_u8 = np.asarray(raw_img).copy()
    reg_u8 = normal_post(raw_u8, im, cn_in)
    y_in = P.y601_u8(im)
    y_dce = P.y601_u8(raw_u8)
    w, wi = P.tile_gate_mask(y_in, y_dce, grid=GATE["grid"], dark_thr=GATE["dark_thr"],
                             dark_frac=GATE["dark_frac"], gain_thr=GATE["gain_thr"],
                             feather=GATE["feather"])
    out = OrderedDict()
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
        m = OrderedDict([("variant", vname)])
        m["brightness"] = float(ML.brightness(u8))
        m["saturation"] = float(ML.saturation(u8))
        m["chroma_noise"] = float(ML.chroma_noise_global(u8))
        m["blob"] = float(ML.colored_blob_share(u8))
        m["pe_a"] = float(ML.artificial_edges(u8))
        m["pe_b"] = float(ML.artificial_edges(u8, dc=6.0, dy=3.0))
        m["sel_ratio"] = float(wi["sel_area_ratio"])
        if want_std and ref is not None:
            r = 1024 / max(u8.shape[:2])
            u8s = cv2.resize(u8, (round(u8.shape[1] * r), round(u8.shape[0] * r)), interpolation=cv2.INTER_AREA)
            refs = cv2.resize(ref, (u8s.shape[1], u8s.shape[0]), interpolation=cv2.INTER_AREA)
            m.update(std(u8s, refs))
            m.update(std.nr(u8s))
        elif want_nr:
            m.update(std.nr(u8))
        out[vname] = (u8, m)
    return out, cn_in, wi


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-std", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("[load] sice net ...", flush=True)
    net = EN.get_net(EN.MODELS["sice"])
    std = StdMetrics()

    # ---- case2 ----
    items = build_case2()
    rows = []
    for tag, p, refp in items:
        im = imread(p)
        ref = imread(refp) if refp else None
        res, cn_in, wi = run_variants(net, im, std, ref, want_std=not args.skip_std)
        print(f"[case2/{tag}] gate sel={wi['sel_area_ratio']*100:.1f}%  cn_in={cn_in:.3f}", flush=True)
        for vname, (u8, m) in res.items():
            m2 = OrderedDict([("dataset", "case2"), ("image", tag)])
            m2.update(m)
            rows.append(m2)
            imwrite(os.path.join(OUT, "visual", "case2", tag, vname + ".png"), u8)
            if vname in ("keep2", "keep3", "blend50", "fuse2_25", "fuse2_50", "fuse3_25", "fuse3_50"):
                imwrite(os.path.join(OUT, "seg_inputs", "case2", f"{vname}__{tag}.png"), u8)
        del im, ref, res

    # ---- 126_3_ ----
    p126 = os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png")
    im = imread(p126)
    res, cn_in, wi = run_variants(net, im, std, None, want_std=False, want_nr=True)
    print(f"[126_3_] gate sel={wi['sel_area_ratio']*100:.1f}%  cn_in={cn_in:.3f}", flush=True)
    rows126 = []
    for vname, (u8, m) in res.items():
        m2 = OrderedDict([("dataset", "126_3_"), ("image", "126_3_")])
        m2.update(m)
        rows126.append(m2)
        imwrite(os.path.join(OUT, "visual", "126_3_", vname + ".png"), u8)

    # ---- write csv ----
    all_rows = rows + rows126
    cols = []
    for r in all_rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    csvp = os.path.join(OUT, "fuse_metrics.csv")
    with open(csvp, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in all_rows:
            wr.writerow(r)
    print("[csv]", csvp, len(all_rows), "rows", flush=True)

    # ---- summary md ----
    def avg(ds, v, k):
        vals = [r[k] for r in all_rows if r["dataset"] == ds and r["variant"] == v and r.get(k) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    lines = ["# A/B 融合实验（case2 3 输入均值 + 126_3_；共 %d 行）" % len(all_rows), ""]
    lines += ["## case2（手机真实近黑，3 输入均值）", ""]
    hdr = "| 变体 | 饱和S | 色噪 | 彩块% | PSNR | SSIM | RMSE | VIFP | LPIPS | GMS | GMSD | NIQE | PI |"
    lines += [hdr, "|" + "---|" * 13]
    for v in VARIANTS:
        lines.append("| " + v + " | " + " | ".join(
            f"{avg('case2', v, k):.3f}" for k in
            ["saturation", "chroma_noise", "blob", "psnr", "ssim", "rmse", "vifp", "lpips", "gms", "gmsd", "niqe", "pi"]
        ) + " |")
    lines += ["", "## 126_3_（真实夜间路，无 GT；无参考 NIQE/PI + 色度读数）", ""]
    hdr2 = "| 变体 | 亮度 | 饱和S | 色噪 | 彩块% | 伪边A | NIQE | PI |"
    lines += [hdr2, "|" + "---|" * 8]
    for v in VARIANTS:
        lines.append("| " + v + " | " + " | ".join(
            f"{avg('126_3_', v, k):.3f}" for k in ["brightness", "saturation", "chroma_noise", "blob", "pe_a", "niqe", "pi"]
        ) + " |")
    s = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "fuse_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(s)
    with open(os.path.join(OUT, "fuse_summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"rows": all_rows}, fh, ensure_ascii=False, indent=1)
    print("[done]", round(time.time() - t0, 1), "s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
