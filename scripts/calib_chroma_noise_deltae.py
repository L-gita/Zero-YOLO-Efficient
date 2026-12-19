# -*- coding: utf-8 -*-
r"""标定/复核：CIEDE2000 色噪（ΔE00）口径下的常规分支色度平滑强度分档。

输入 352 张：低照图库 153（01 真实 64 / 02 LIME 10 / 03 DICM 64 / 04 eval15 15）
           + eval15 low 15 + darkset4 dark/orig 30+30 + darkset5 xdark/orig 30+30。
对每张算 旧灰阶口径（Cb/Cr 高频残差 std 均值）与新 ΔE00 口径（平坦区 ΔE00(像素,σ1.5 模糊) 的 std），
拟合 old→new 映射；按"最优等价阈值"与"旧分档等分位"给候选阈值；输出新旧分档一致性、强度差异。
2026-12-19 用户要求把所有口径切到 CIEDE2000 标准；本脚本用于生成 docs 里的换算表。
"""
from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

OUT = os.path.join(ROOT, "demo_metrics", "_chroma_calib")
os.makedirs(OUT, exist_ok=True)
LIBS = os.path.join(ROOT, "低照图库")
GROUPS = [
    ("01_真实拍摄_ZeroDCEpp", os.path.join(LIBS, "01_真实拍摄_ZeroDCEpp")),
    ("02_LIME", os.path.join(LIBS, "02_LIME")),
    ("03_DICM", os.path.join(LIBS, "03_DICM")),
    ("04_LOL评估集", os.path.join(LIBS, "04_LOL评估集")),
]

# 旧口径（灰阶，0~255）：Cb/Cr 高频残差 std 均值（全图）
def old_gray(u8):
    ycc = cv2.cvtColor(u8.astype(np.float32), cv2.COLOR_RGB2YCrCb)
    vals = []
    for c in (1, 2):
        ch = ycc[..., c]
        vals.append(float(np.std(ch - cv2.GaussianBlur(ch, (0, 0), 1.5))))
    return float(np.mean(vals))


def read(p):
    im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def collect():
    rows = []
    for g, d in GROUPS:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue
            im = read(os.path.join(d, f))
            if im is not None:
                rows.append((g, f, im))
    ev15 = os.path.join(ROOT, "lol_test", "eval15", "low")
    for f in sorted(os.listdir(ev15)):
        if f.lower().endswith(".png"):
            im = read(os.path.join(ev15, f))
            if im is not None:
                rows.append(("eval15_low", f, im))
    for tag, d in [("darkset4_dark", os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "dark")),
                   ("darkset4_orig", os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "orig")),
                   ("darkset5_xdark", os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark")),
                   ("darkset5_orig", os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig"))]:
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png")):
                    im = read(os.path.join(d, f))
                    if im is not None:
                        rows.append((tag, f, im))
    return rows


def old_strength(cn):
    if cn < 0.3:
        return 0.0
    if cn < 0.6:
        return float(max(0.15, 0.35 * cn))
    if cn < 1.0:
        return float(0.5 * cn)
    return float(min(0.7, 0.7 * cn))


def new_strength(de, t1=0.28, t2=0.53, t3=0.70):
    if de < t1:
        return 0.0
    if de < t2:
        return float(0.15 + 0.60 * (de - t1))
    if de < t3:
        return float(0.30 + (0.50 - 0.30) / (t3 - t2) * (de - t2))
    return 0.70


def tier(cn, t1, t2, t3):
    return 0 if cn < t1 else 1 if cn < t2 else 2 if cn < t3 else 3


def main():
    rows = collect()
    print(f"n = {len(rows)}")
    olds, news = [], []
    for g, f, im in rows:
        olds.append(old_gray(im))
        news.append(ML.chroma_noise_deltaE(im))
    olds = np.array(olds, dtype=np.float64)
    news = np.array(news, dtype=np.float64)
    print(f"old: mean {olds.mean():.3f} median {np.median(olds):.3f} p5 {np.percentile(olds,5):.3f} p95 {np.percentile(olds,95):.3f} max {olds.max():.3f}")
    print(f"new: mean {news.mean():.3f} median {np.median(news):.3f} p5 {np.percentile(news,5):.3f} p95 {np.percentile(news,95):.3f} max {news.max():.3f}")
    r = np.corrcoef(olds, news)[0, 1]
    slope, intercept = np.polyfit(olds, news, 1)
    print(f"Pearson r = {r:.3f}; linear fit: new = {slope:.3f}*old + {intercept:.3f}")
    print("old thresholds 0.3/0.6/1.0 -> new:", [round(slope * t + intercept, 3) for t in (0.3, 0.6, 1.0)])
    # 旧分档在 new 上的分位
    for i, (lo, hi) in enumerate([(0, 0.3), (0.3, 0.6), (0.6, 1.0), (1.0, 99)], 1):
        m = (olds >= lo) & (olds < hi)
        if m.sum():
            print(f"old tier {i}: n={m.sum():3d}  new median={np.median(news[m]):.3f} p90={np.percentile(news[m],90):.3f} max={news[m].max():.3f}")
    # 找最优等价阈值：最大化 tier 一致率（网格搜索三阈值）
    best = None
    for t1 in np.arange(0.20, 0.45, 0.005):
        for t2 in np.arange(0.42, 0.62, 0.005):
            for t3 in np.arange(0.60, 0.85, 0.005):
                if not (t1 < t2 < t3):
                    continue
                agree = np.mean([tier(o, 0.3, 0.6, 1.0) == tier(n, t1, t2, t3) for o, n in zip(olds, news)])
                if best is None or agree > best[0]:
                    best = (agree, t1, t2, t3)
    print("best tier agreement: %.1f%% at thresholds %.3f / %.3f / %.3f" % (best[0] * 100, best[1], best[2], best[3]))
    # 新旧分档变化（用当前脚本所用阈值 t1=0.28,t2=0.53,t3=0.70）
    T = (0.28, 0.53, 0.70)
    changed = 0
    up = down = 0
    ds = []
    for o, n in zip(olds, news):
        to = tier(o, 0.3, 0.6, 1.0)
        tn = tier(n, *T)
        if to != tn:
            changed += 1
            up += tn > to
            down += tn < to
        ds.append(new_strength(n, *T) - old_strength(o))
    ds = np.array(ds)
    print(f"tier changed: {changed}/{len(rows)} (up {up}, down {down}); strength |Δ| mean={np.abs(ds).mean():.3f} max={np.abs(ds).max():.3f}")
    # 分位匹配阈值：保持旧分档在各档的样本占比
    qs = [float((olds < t).mean()) for t in (0.3, 0.6, 1.0)]
    qthr = [float(np.quantile(news, q)) for q in qs]
    print("quantile-match thresholds (same tier shares %.1f%% / %.1f%% / %.1f%%): %.3f / %.3f / %.3f" % (qs[0]*100, qs[1]*100, qs[2]*100, *qthr))
    for cand in [(0.28, 0.52, 0.60), (0.28, 0.53, 0.70), tuple(round(x, 3) for x in qthr)]:
        ag = np.mean([tier(o, 0.3, 0.6, 1.0) == tier(n, *cand) for o, n in zip(olds, news)])
        print("candidate", [round(c, 3) for c in cand], "agreement %.1f%%" % (ag * 100))
    # 各图库（153）分档/强度明细
    lib = [(g, f, o, n) for (g, f, im), o, n in zip(rows, olds, news) if g in {gg for gg, _ in GROUPS}]
    out_rows = []
    print("\n-- 低照图库 153 张：分档/强度变化（仅列有变化的） --")
    for g, f, o, n in lib:
        to = tier(o, 0.3, 0.6, 1.0)
        tn = tier(n, *T)
        so = old_strength(o)
        sn = new_strength(n, *T)
        out_rows.append(dict(group=g, file=f, old_gray=round(o, 4), deltae=round(n, 4), tier_old=to, tier_new=tn,
                             strength_old=round(so, 3), strength_new=round(sn, 3)))
    ch = [r for r in out_rows if r["tier_old"] != r["tier_new"]]
    for rr in ch:
        print(f"  {rr['group']}/{rr['file']}: old={rr['old_gray']:.3f} ΔE00={rr['deltae']:.3f} tier {rr['tier_old']}->{rr['tier_new']} strength {rr['strength_old']:.2f}->{rr['strength_new']:.2f}")
    print(f"lib tier changed: {len(ch)}/153")
    # 新档分布
    from collections import Counter
    print("lib new tier counts:", dict(Counter(x["tier_new"] for x in out_rows)))
    print("lib old tier counts:", dict(Counter(x["tier_old"] for x in out_rows)))
    all_rows = [dict(group=g, file=f, old_gray=round(float(o), 4), deltae=round(float(n), 4)) for (g, f, _), o, n in zip(rows, olds, news)]
    json.dump(dict(all_rows=all_rows, n=len(rows), old_mean=float(olds.mean()), new_mean=float(news.mean()), pearson=float(r),
                   slope=float(slope), intercept=float(intercept),
                   old_thr_to_new=[float(slope * t + intercept) for t in (0.3, 0.6, 1.0)],
                   best_agreement=dict(agree=float(best[0]), t1=float(best[1]), t2=float(best[2]), t3=float(best[3])),
                   thresholds=list(T), changed=changed, lib_changed=len(ch), lib_rows=out_rows),
              open(os.path.join(OUT, "calib.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("[ok] ->", os.path.join(OUT, "calib.json"))


if __name__ == "__main__":
    main()
