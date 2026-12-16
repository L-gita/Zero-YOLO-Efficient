# -*- coding: utf-8 -*-
r"""消融实验：在“用哪个分支/哪些步骤”上逐项拆解，量化每一步对"常规图片"的伤害与对"极暗图片"的收益。

设计（真实新跑、不引用旧数字）：
  变体（在 DCE-Net 输出上组合）：
    base         : 原版 Zero-DCE（不加任何预处理/后处理）
    reg          : 当前默认 = 色度平坦区去噪（chroma_denoise_flat）
    lumaNLM      : + 亮度 NLM（auto_preprocess 的那一步）
    deblock      : + 去块（auto_preprocess 的那一步）
    prelift      : + 暗部轻抬（auto_preprocess 的那一步）
    guided       : + 引导滤波平滑色度（近黑分支用的那一步）
    cap6 / cap8  : + 抬亮上限保护（limit_dark_gain_cap，6×/8×）
    ygain        : + 亮度 gamma 提亮（y_gamma_from_gain 1.2）
    ldg_nocap    : + 近黑限增益、无上限（limit_dark_gain cap=0）
    ldg          : + 近黑限增益、上限 8×
    ldg_ygain    : ldg + ygain
    ldg_guided   : ldg + guided
    nb_full      : 现行“近黑支线”整条（预处理三件 + guided + ldg + ygain）——强制所有图像都走
    pre_dce      : 仅预处理三件 + DCE（无后处理），拆“预处理”的贡献

数据集（全部对 GT 算指标）：
  eval15   : lol_test/eval15  low vs high（15 对，真实低照）
  darkset  : _darkset4       dark vs orig（30 对，合成常规暗光）
  xdark    : _darkset5       xdark vs orig（30 对，合成极暗）
  case2    : demo_phone/case2  single_8bit / mf4_8bit / mf8_8bit vs reference（真实手机近黑，附伪 GT 掩码算 CNR）

输出（demo_metrics/_unified_ablation/）：
  ablation_metrics.csv          每图每变体全部指标
  ablation_summary.csv/json     每个数据集×变体 的均值与相对 reg/base 的变化
  seg_inputs/case2/<variant>__<input>.png     供分割评测
  seg_inputs/xdark/<variant>__<stem>.jpg      供分割评测
  seg_inputs/darkset/<variant>__<stem>.jpg    供分割评测（可选，默认不做）
  images/<dataset>/<variant>/... 小图（eval15 全部存 png，便于看图）
"""
from __future__ import annotations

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

P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_unified_ablation")

# --------------------------------------------------------------------------
# 变体定义：pre = 预处理步骤, post = 后处理步骤（顺序执行）
# --------------------------------------------------------------------------
VARIANTS = OrderedDict([
    ("base",        dict(pre=[], post=[])),
    ("reg",         dict(pre=[], post=["regchroma"])),
    ("lumaNLM",     dict(pre=["luma"], post=["regchroma"])),
    ("deblock",     dict(pre=["deblock"], post=["regchroma"])),
    ("prelift",     dict(pre=["prelift"], post=["regchroma"])),
    ("guided",      dict(pre=[], post=["regchroma", "guided"])),
    ("cap6",        dict(pre=[], post=["regchroma", "cap6"])),
    ("cap8",        dict(pre=[], post=["regchroma", "cap8"])),
    ("ygain",       dict(pre=[], post=["regchroma", "ygain"])),
    ("ldg_nocap",   dict(pre=[], post=["regchroma", "ldg_nocap"])),
    ("ldg",         dict(pre=[], post=["regchroma", "ldg"])),
    ("ldg_guided",  dict(pre=[], post=["regchroma", "ldg", "guided"])),
    ("ldg_ygain",   dict(pre=[], post=["regchroma", "ldg", "ygain"])),
    ("pre_dce",     dict(pre=["deblock", "luma", "prelift"], post=[])),
    ("nb_full",     dict(pre=["deblock", "luma", "prelift"], post=["guided", "ldg", "ygain"])),
])


# --------------------------------------------------------------------------
# 步骤实现：与 enhance.py / preprocess.py 现有代码保持一致（参数默认值）
# --------------------------------------------------------------------------
def apply_pre(im: np.ndarray, stages: list) -> np.ndarray:
    """预处理步骤（与 preprocess.auto_preprocess 的默认参数一致）"""
    x = im.copy()
    if not stages:
        return x
    gray_mean = float(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).mean())
    noise = float(P.estimate_noise(im))
    blk = float(P.estimate_blockiness(im))
    k = float(np.clip(noise / 2.0, 0.35, 1.6))
    if "deblock" in stages and blk > 1.03:
        x = P.deblock(x, strength=float(min(1.0, (blk - 1.0) * 6.0)))
    if "luma" in stages and gray_mean >= 5.0:
        x = P.luma_denoise(x, h=1.5 + 0.5 * k, strength=1.0)
    if "prelift" in stages and gray_mean < 4.0:
        x = P.prelift(x, amount=0.08)
    return x


def apply_post(u8: np.ndarray, im: np.ndarray, cn_in: float, stages: list) -> np.ndarray:
    u8 = np.ascontiguousarray(u8).copy()
    for st in stages:
        if st == "regchroma":
            s = float(P.chroma_light_strength(cn_in))
            if s > 0:
                noise = float(P.estimate_noise(u8))
                u8 = P.chroma_denoise_flat(u8, im, noise, strength=s)
                u8 = P.quantize8(np.asarray(u8, dtype=np.float32))
        elif st == "guided":
            u8 = P.chroma_guided_smooth(u8, luma_guide=u8, radius=2, eps=1e-3, strength=0.5)
            u8 = P.quantize8(np.asarray(u8, dtype=np.float32))
        elif st == "cap6":
            u8 = P.quantize8(P.limit_dark_gain_cap(u8, im, l0=3.0, l1=12.0, gain_cap=6.0, strength=0.8, smooth_radius=8))
        elif st == "cap8":
            u8 = P.quantize8(P.limit_dark_gain_cap(u8, im, l0=3.0, l1=12.0, gain_cap=8.0, strength=0.8, smooth_radius=8))
        elif st == "ygain":
            u8 = P.y_gamma_from_gain(u8, 1.2)
        elif st in ("ldg", "ldg_nocap"):
            u8 = P.quantize8(P.limit_dark_gain(u8, im, l0=3.0, l1=12.0, gamma=0.45,
                                               strength=0.8, smooth_radius=8,
                                               gain_cap=8.0 if st == "ldg" else 0.0))
    return u8


# --------------------------------------------------------------------------
# 数据与指标
# --------------------------------------------------------------------------
def imread(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("读图失败: " + path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite(path: str, u8: np.ndarray, jpg_quality: int = 95) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if path.lower().endswith((".jpg", ".jpeg")):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpg_quality])
        if not ok:
            raise RuntimeError("写图失败 " + path)
        buf.tofile(path)
    else:
        ok, buf = cv2.imencode(".png", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError("写图失败 " + path)
        buf.tofile(path)


def list_stems(dirp: str, exts=(".png", ".jpg", ".jpeg", ".bmp")) -> list:
    if not os.path.isdir(dirp):
        return []
    out = []
    for f in os.listdir(dirp):
        if f.lower().endswith(exts):
            out.append(os.path.splitext(f)[0])
    return sorted(out)


def build_datasets():
    """返回 [{name, items:[(key, input_path, ref_path_or_None, masks_or_None)]}]"""
    ds = []

    # case2 放最前：它的变体图要尽早交给分割评测
    c2_items = []
    # eval15
    low = {s: os.path.join(ROOT, "lol_test", "eval15", "low", s + ".png") for s in list_stems(os.path.join(ROOT, "lol_test", "eval15", "low"))}
    high = {s: os.path.join(ROOT, "lol_test", "eval15", "high", s + ".png") for s in list_stems(os.path.join(ROOT, "lol_test", "eval15", "high"))}
    stems = sorted(set(low) & set(high))
    ds.append(dict(name="eval15", gt=True, items=[(s, low[s], high[s], None) for s in stems]))

    # darkset
    d_dark = os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "dark")
    d_orig = os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "orig")
    if os.path.isdir(d_dark):
        ds.append(dict(name="darkset", gt=True,
                       items=[(s, os.path.join(d_dark, s + ".jpg"), os.path.join(d_orig, s + ".jpg"), None)
                              for s in list_stems(d_dark)]))

    # xdark
    x_dark = os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark")
    x_orig = os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig")
    if os.path.isdir(x_dark):
        ds.append(dict(name="xdark", gt=True,
                       items=[(s, os.path.join(x_dark, s + ".jpg"), os.path.join(x_orig, s + ".jpg"), None)
                              for s in list_stems(x_dark)]))

    # case2
    c2 = os.path.join(ROOT, "demo_phone", "case2")
    c2a = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case2")
    ref = None
    for cand in (os.path.join(c2, "reference.png"), os.path.join(c2a, "reference.png")):
        if os.path.isfile(cand):
            ref = cand
    masks = None
    for cand in (os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "reference", "plain", "reference_masks.npz"),
                 os.path.join(ROOT, "demo_phone", "seg_ref_case2", "reference", "plain", "reference_masks.npz")):
        if os.path.isfile(cand):
            masks = cand
    items = []
    for tag, cands in (("single", (os.path.join(c2, "single_8bit.png"),)),
                       ("mf4", (os.path.join(c2, "mf4_8bit.png"), os.path.join(c2a, "mf4_8bit.png"))),
                       ("mf8", (os.path.join(c2, "mf8_8bit.png"),))):
        for p in cands:
            if os.path.isfile(p):
                items.append((tag, p, ref, masks))
                break
    if items and ref:
        ds.insert(0, dict(name="case2", gt=True, items=items))

    return ds


def make_metrics(u8: np.ndarray, ref: np.ndarray | None, masks: list | None) -> OrderedDict:
    m = OrderedDict()
    m["brightness"] = float(ML.brightness(u8))
    m["chroma_noise"] = float(ML.chroma_noise_global(u8))
    m["detail_std8"] = float(ML.detail_std8(u8))
    m["blob"] = float(ML.colored_blob_share(u8))
    m["saturation"] = float(ML.saturation(u8))
    m["pe_a"] = float(ML.artificial_edges(u8))
    m["pe_b"] = float(ML.artificial_edges(u8, dc=6.0, dy=3.0))
    if ref is not None:
        m["psnr"] = float(ML.psnr(u8, ref))
        m["ssim"] = float(ML.ssim_rgb(u8, ref))
        fb = ML.boundary_f(u8, ref)
        m["f_b_raw"] = float(fb["f"])
        fn = ML.boundary_f(u8, ref, normalize=True)
        m["f_b_norm"] = float(fn["f"])
        ep, er, _, _ = ML.edge_stats(u8, ref)
        m["edge_p"] = float(ep)
        m["edge_r"] = float(er)
    if masks is not None:
        c = ML.cnr_masks(u8, masks, ring=20, chroma=True)
        m["cnr_c"] = float(c["cnr_mean"])
        m["d_eff_c"] = float(c["d_eff_mean"])
        c2 = ML.cnr_masks(u8, masks, ring=20, chroma=False)
        m["cnr_y"] = float(c2["cnr_mean"])
        m["d_eff_y"] = float(c2["d_eff_mean"])
    return m


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑指定数据集，逗号分隔，如 case2 或 eval15,darkset,xdark")
    args = ap.parse_args()
    only = [x.strip() for x in args.only.split(",") if x.strip()]
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    print("[load] sice net ...", flush=True)
    net = EN.get_net(EN.MODELS["sice"])
    ds_list = build_datasets()
    if only:
        ds_list = [d for d in ds_list if d["name"] in only]
    tag = ("_" + "-".join(only)) if only else ""
    print("[datasets]", [(d["name"], len(d["items"])) for d in ds_list], flush=True)

    rows = []
    for ds in ds_list:
        name = ds["name"]
        for vi, (vname, vdef) in enumerate(VARIANTS.items()):
            for key, inp_path, ref_path, masks_path in ds["items"]:
                im = imread(inp_path)
                ref = imread(ref_path) if ref_path else None
                masks = None
                if masks_path and os.path.isfile(masks_path):
                    masks = [np.asarray(v) > 0 for v in np.load(masks_path)["masks"]]
                cn_in = float(P.estimate_chroma_noise(im))

                pre = apply_pre(im, vdef["pre"])
                pil = Image.fromarray(pre)
                img_out, _mode = EN.enhance_image(net, pil, False, return_float=False)
                u8_dce = np.asarray(img_out).copy()          # 仅用于 base 变体
                if vname == "base":
                    u8 = u8_dce
                else:
                    u8 = apply_post(u8_dce, im, cn_in, vdef["post"])

                m = make_metrics(u8, ref, masks)
                row = OrderedDict([
                    ("dataset", name), ("variant", vname), ("image", key),
                    ("in_brightness", float(ML.brightness(im))),
                    ("in_chroma_noise", cn_in),
                ])
                row.update(m)
                rows.append(row)

                # 保存供分割评测 / 看图
                if name == "case2":
                    imwrite(os.path.join(OUT, "seg_inputs", "case2", f"{vname}__{key}.png"), u8)
                elif name == "xdark":
                    imwrite(os.path.join(OUT, "seg_inputs", "xdark", f"{vname}__{key}.jpg"), u8)
                elif name == "darkset":
                    imwrite(os.path.join(OUT, "seg_inputs", "darkset", f"{vname}__{key}.jpg"), u8)

                if key == ds["items"][0][0]:
                    print(f"[{name}] {vname:<11s} first ok  {time.time()-t0:6.1f}s", flush=True)
            print(f"[{name}] variant {vname} done ({time.time()-t0:.0f}s)", flush=True)
        # 增量落盘：每个数据集结束写一次（进程中断也不丢）
        import csv as _csv
        _cols = list(rows[0].keys()) if rows else []
        if _cols:
            with open(os.path.join(OUT, f"ablation_metrics{tag}.partial.csv"), "w", encoding="utf-8", newline="") as _f:
                _w = _csv.DictWriter(_f, fieldnames=_cols)
                _w.writeheader()
                for _r in rows:
                    _w.writerow(_r)
            print(f"[partial] rows={len(rows)} -> ablation_metrics{tag}.partial.csv", flush=True)

    # ---- CSV ----
    import csv
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, f"ablation_metrics{tag}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- 汇总 ----
    import statistics as st
    numeric = [c for c in cols if c not in ("dataset", "variant", "image")]
    summary = OrderedDict()
    for ds in ds_list:
        name = ds["name"]
        summary[name] = OrderedDict()
        sub = [r for r in rows if r["dataset"] == name]
        for vname in VARIANTS:
            srows = [r for r in sub if r["variant"] == vname]
            if not srows:
                continue
            m = OrderedDict()
            for c in numeric:
                vals = [r[c] for r in srows if c in r and r[c] is not None]
                m[c] = float(st.mean(vals)) if vals else None
            summary[name][vname] = m

    def delta(v, ref, key):
        a, b = summary[name][v].get(key), summary[name][ref].get(key)
        if a is None or b is None:
            return None
        pct = (a - b) / b * 100.0 if abs(b) > 1e-12 else None
        return [round(a, 5), round(pct, 2) if pct is not None else None]

    out = OrderedDict()
    for name in summary:
        out[name] = OrderedDict()
        for v in summary[name]:
            d = OrderedDict()
            for key in ("brightness", "chroma_noise", "blob", "psnr", "ssim", "f_b_raw", "f_b_norm",
                        "pe_a", "pe_b", "cnr_c", "d_eff_c", "cnr_y", "d_eff_y", "detail_std8", "saturation"):
                d[key] = summary[name][v].get(key)
            d["d_reg"] = {k: delta(v, "reg", k) for k in ("brightness", "chroma_noise", "blob", "psnr", "ssim",
                                                          "f_b_raw", "f_b_norm", "pe_a", "cnr_c", "d_eff_c",
                                                          "cnr_y", "d_eff_y", "detail_std8", "saturation")
                          if summary[name][v].get(k) is not None and summary[name]["reg"].get(k) is not None}
            d["d_base"] = {k: delta(v, "base", k) for k in ("brightness", "chroma_noise", "blob", "psnr", "ssim",
                                                            "f_b_raw", "f_b_norm", "pe_a", "cnr_c", "d_eff_c",
                                                            "cnr_y", "d_eff_y", "detail_std8", "saturation")
                           if summary[name][v].get(k) is not None and summary[name]["base"].get(k) is not None}
            out[name][v] = d
    with open(os.path.join(OUT, f"ablation_summary{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 文字摘要 md ----
    lines = ["# 统一近黑支线消融实验 — 汇总（由 scripts/exp_unified_ablation.py 生成）", ""]
    lines.append("说明：所有数字均为本次重新运行得到；相对 `reg`（当前默认=基线条+色度去噪）与 `base`（原版）的变化。")
    for name in summary:
        lines.append("")
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| variant | 亮度 | 色噪 | PSNR | SSIM | F_b(raw) | F_b(norm) | 伪边A | 彩块% |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for v in summary[name]:
            m = summary[name][v]
            def f(k, fmt="{:.3f}"):
                val = m.get(k)
                return "—" if val is None else fmt.format(val)
            lines.append(f"| {v} | {f('brightness','{:.1f}')} | {f('chroma_noise','{:.2f}')} | {f('psnr','{:.2f}')} | "
                         f"{f('ssim')} | {f('f_b_raw')} | {f('f_b_norm')} | {f('pe_a','{:.1f}')} | {f('blob','{:.1f}')} |")
    with open(os.path.join(OUT, f"ablation_summary{tag}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[ok] rows={len(rows)} time={time.time()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
