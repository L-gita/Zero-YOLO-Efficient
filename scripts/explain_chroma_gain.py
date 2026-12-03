# -*- coding: utf-8 -*-
r"""解释「普通暗图只做轻微色度优化，为什么色度可见度(CNR)和伪边缘会下降这么多」。

三个问题分开量化：
  1) CNR(CbCr) 的提升，是「信号(目标-背景色差)变强」还是「噪声(σ)变小」？
     分解：CNR = Δμ / σ_eff，σ_eff = sqrt((σo²+σb²)/2)；
     报告 Δμ 比值(信号保真)、σ 比值(噪声下降)、以及两者乘积。
  2) 伪边缘下降，是「去掉了噪声跳变」还是「把真实色彩边缘也抹了」？
     用 GT 参考图做对照：GT 本身也有伪边缘（真实彩色物体），
     如果 final 比 GT 还低很多，说明这个指标主要在量噪声，不能当作"质量绝对标尺"。
  3) 色度平滑到底动了多少色度（不是"没动"）？
     报告全局/平坦区色度噪声、平均饱和度、以及 base→final 的色相/饱和度变化。

用 `demo_metrics/evidence_eval15_v2` 里已缓存的 base/final 图 + GT 掩码（yolov8seg 在 GT 图上预测的伪 GT）。
输出：JSON + 控制台表 + 可选 markdown 片段。
"""
from __future__ import annotations

import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics_lib as ML  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV15 = os.path.join(ROOT, "lol_test", "eval15")
V2 = os.path.join(ROOT, "demo_metrics", "evidence_eval15_v2")
OUT = os.path.join(ROOT, "demo_metrics", "explain_chroma_gain.json")


def load_u8(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def masks_of(stem: str) -> np.ndarray:
    """读取 GT 图上 seg 得到的伪 GT 掩码：(N,H,W) uint8。"""
    p = os.path.join(V2, "_cache", "seg", stem, "patch", f"{stem}_masks.npz")
    if not os.path.isfile(p):
        return np.zeros((0, 1, 1), np.uint8)
    return np.load(p)["masks"]


def chroma_plane(u8: np.ndarray) -> np.ndarray:
    ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    return ycc[..., 1:] - 128.0  # (H,W,2) Cb,Cr


def cnr_parts(u8: np.ndarray, mask: np.ndarray, ring: int = 20):
    """单个目标：返回 (Δμ 向量, |Δμ|, σo, σb, cnr)。色度平面内。"""
    c = chroma_plane(u8)
    m = mask.astype(bool)
    if m.sum() < 100:
        return None
    ring_m = ML._ring(m, ring) & ~m if hasattr(ML, "_ring") else None
    if ring_m is None or ring_m.sum() < 50:
        return None
    vo = c[m]           # (n,2)
    vb = c[ring_m]
    d = vo.mean(0) - vb.mean(0)                     # 方向
    nd = np.linalg.norm(d)
    if nd < 1e-6:
        return None
    e = d / nd
    po = vo @ e
    pb = vb @ e
    sig = np.sqrt((po.var(ddof=1) + pb.var(ddof=1)) / 2.0) if po.size > 1 and pb.size > 1 else np.nan
    cnr = abs(po.mean() - pb.mean()) / max(sig, 1e-6)
    return dict(dmu=float(abs(po.mean() - pb.mean())), sigma=float(sig),
                sigma_o=float(po.std(ddof=1)), sigma_b=float(pb.std(ddof=1)),
                cnr=float(cnr))


def main() -> int:
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(os.path.join(EV15, "low"))
                   if f.lower().endswith((".png", ".jpg", ".bmp")))
    base_dir = os.path.join(V2, "_cache", "enhanced_base")
    final_dir = os.path.join(V2, "_cache", "enhanced")

    # ---------------- 1) CNR 分解 ----------------
    per_img = []
    for s in stems:
        low = load_u8(os.path.join(EV15, "low", s + ".png"))
        base = load_u8(os.path.join(base_dir, s + "_enhanced.png"))
        final = load_u8(os.path.join(final_dir, s + "_enhanced.png"))
        gt = load_u8(os.path.join(EV15, "high", s + ".png"))
        ms = masks_of(s)
        objs = []
        for i in range(ms.shape[0]):
            m = ms[i]
            rb = cnr_parts(base, m)
            rf = cnr_parts(final, m)
            if rb and rf:
                objs.append((rb, rf))
        if objs:
            dmu_b = np.mean([o[0]["dmu"] for o in objs])
            dmu_f = np.mean([o[1]["dmu"] for o in objs])
            sg_b = np.mean([o[0]["sigma"] for o in objs])
            sg_f = np.mean([o[1]["sigma"] for o in objs])
            per_img.append(dict(
                image=s, n_obj=len(objs),
                dmu_base=dmu_b, dmu_final=dmu_f, dmu_ratio=dmu_f / dmu_b if dmu_b else np.nan,
                sigma_base=sg_b, sigma_final=sg_f,
                sigma_ratio=sg_f / sg_b if sg_b else np.nan,
                cnr_base=np.mean([o[0]["cnr"] for o in objs]),
                cnr_final=np.mean([o[1]["cnr"] for o in objs]),
                sat_base=ML.saturation(base), sat_final=ML.saturation(final),
                chroma_noise_base=ML.chroma_noise_global(base),
                chroma_noise_final=ML.chroma_noise_global(final),
            ))

    def mean_of(k):
        v = [p[k] for p in per_img if np.isfinite(p[k])]
        return float(np.mean(v)) if v else float("nan")

    cnr_summary = None
    if per_img:
        cnr_summary = dict(
            n_images=len(per_img),
            n_objects=int(sum(p["n_obj"] for p in per_img)),
            dmu_ratio=mean_of("dmu_ratio"),
            sigma_ratio=mean_of("sigma_ratio"),
            cnr_ratio=mean_of("cnr_final") / mean_of("cnr_base") if mean_of("cnr_base") else float("nan"),
            cnr_base=mean_of("cnr_base"), cnr_final=mean_of("cnr_final"),
            sat_base=mean_of("sat_base"), sat_final=mean_of("sat_final"),
            chroma_noise_base=mean_of("chroma_noise_base"),
            chroma_noise_final=mean_of("chroma_noise_final"),
        )

    # ---------------- 2) 伪边缘：low/base/final/GT ----------------
    pe = {"low": [], "base": [], "final": [], "gt": []}
    for s in stems:
        for k, folder in (("low", os.path.join(EV15, "low")),
                          ("base", base_dir), ("final", final_dir),
                          ("gt", os.path.join(EV15, "high"))):
            fname = s + ".png" if k in ("low", "gt") else s + "_enhanced.png"
            p = os.path.join(folder, fname)
            if not os.path.isfile(p):
                continue
            u8 = load_u8(p)
            pe[k].append((ML.artificial_edges(u8), ML.artificial_edges(u8, dc=6.0, dy=3.0),
                          ML.chroma_noise_global(u8), ML.saturation(u8), ML.brightness(u8)))
    pe_summary = {k: dict(
        pe_a=float(np.mean([x[0] for x in v])) if v else float("nan"),
        pe_b=float(np.mean([x[1] for x in v])) if v else float("nan"),
        chroma_noise=float(np.mean([x[2] for x in v])) if v else float("nan"),
        sat=float(np.mean([x[3] for x in v])) if v else float("nan"),
        bright=float(np.mean([x[4] for x in v])) if v else float("nan"),
    ) for k, v in pe.items()}

    result = dict(cnr_summary=cnr_summary, per_image=per_img, pseudo_edge=pe_summary)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------------- 打印 ----------------
    if cnr_summary:
        print("== CNR(CbCr) 分解（eval15，伪 GT 掩码） ==")
        print(f"图 {cnr_summary['n_images']} 张 / 目标 {cnr_summary['n_objects']} 个")
        print(f"CNR 均值        : {cnr_summary['cnr_base']:.3f} → {cnr_summary['cnr_final']:.3f} "
              f"(×{cnr_summary['cnr_ratio']:.3f})")
        print(f"信号 Δμ 比值    : {cnr_summary['dmu_ratio']:.3f}  (1.0=色差完全保留)")
        print(f"噪声 σ 比值     : {cnr_summary['sigma_ratio']:.3f}  (越小=噪声降得越多)")
        print(f"乘积预测 CNR 比 : {cnr_summary['dmu_ratio'] / cnr_summary['sigma_ratio']:.3f}")
        print(f"平均饱和度      : {cnr_summary['sat_base']:.1f} → {cnr_summary['sat_final']:.1f}")
        print(f"全局色度噪声    : {cnr_summary['chroma_noise_base']:.3f} → {cnr_summary['chroma_noise_final']:.3f}")
    print("\n== 伪边缘 / 色度噪声（eval15，A=dc3/dy1, B=dc6/dy3） ==")
    print(f"{'版本':>6} {'伪边缘A':>10} {'伪边缘B':>10} {'色度噪声':>10} {'饱和度':>8} {'亮度':>8}")
    for k in ("low", "base", "final", "gt"):
        d = pe_summary.get(k, {})
        print(f"{k:>6} {d.get('pe_a', float('nan')):>10.2f} {d.get('pe_b', float('nan')):>10.2f} "
              f"{d.get('chroma_noise', float('nan')):>10.3f} {d.get('sat', float('nan')):>8.1f} "
              f"{d.get('bright', float('nan')):>8.1f}")
    print("\n[ok] saved", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
