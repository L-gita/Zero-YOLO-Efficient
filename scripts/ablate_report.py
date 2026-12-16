# -*- coding: utf-8 -*-
r"""汇总消融实验：合并 CSV → 均值表（相对 reg / base 变化）→ 图 + report.md。

读：demo_metrics/_unified_ablation/ablation_metrics*.csv（自动发现，按 dataset+variant+image 去重）
写：ablation_merged.csv / ablation_report.md / fig_ablation_normal.png / fig_ablation_xdark.png
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics as st
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
OUT = os.path.join(ROOT, "demo_metrics", "_unified_ablation")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

KEYM = ["brightness", "chroma_noise", "blob", "psnr", "ssim", "f_b_raw", "f_b_norm", "pe_a", "pe_b",
        "detail_std8", "saturation", "edge_p", "edge_r", "cnr_c", "d_eff_c", "cnr_y", "d_eff_y"]
VORDER = ["base", "reg", "deblock", "lumaNLM", "prelift", "guided", "cap6", "cap8", "ygain",
          "ldg_nocap", "ldg", "ldg_guided", "ldg_ygain", "pre_dce", "nb_full"]


def load_rows():
    rows = OrderedDict()
    for p in sorted(glob.glob(os.path.join(OUT, "ablation_metrics*.csv"))):
        if p.endswith("ablation_merged.csv"):
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            k = (r["dataset"], r["variant"], r["image"])
            rows[k] = r
    return list(rows.values())


def main() -> int:
    rows = load_rows()
    if not rows:
        print("[!] 没有 ablation_metrics*.csv")
        return 1
    for r in rows:
        for k in KEYM:
            if k in r and r[k] not in ("", "None"):
                r[k] = float(r[k])
    # merged csv
    cols = list(rows[0].keys())
    with open(os.path.join(OUT, "ablation_merged.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})

    ds_names = []
    for r in rows:
        if r["dataset"] not in ds_names:
            ds_names.append(r["dataset"])
    summary = OrderedDict()
    for ds in ds_names:
        sub = [r for r in rows if r["dataset"] == ds]
        summary[ds] = OrderedDict()
        for v in VORDER:
            vs = [r for r in sub if r["variant"] == v]
            if not vs:
                continue
            m = OrderedDict()
            for k in KEYM:
                vals = [r[k] for r in vs if isinstance(r.get(k), float)]
                m[k] = float(st.mean(vals)) if vals else None
            m["_n"] = len(vs)
            summary[ds][v] = m
    with open(os.path.join(OUT, "ablation_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ---------------- figures ----------------
    def pct(v, r, k):
        a, b = v.get(k), (r.get(k) if r else None)
        if a is None or b is None or abs(b) < 1e-9:
            return None
        return (a - b) / b * 100.0

    def barpanel(ax, ds, ref, metrics, title, legend=None):
        vs = [v for v in VORDER if v in summary[ds]]
        x = np.arange(len(vs))
        met_colors = {"chroma_noise": "#4C78A8", "blob": "#F58518", "pe_a": "#54A24B",
                      "detail_std8": "#B279A2", "psnr": "#E45756", "ssim": "#72B7B2", "f_b_raw": "#EECA3B"}
        names = {"chroma_noise": "色噪", "blob": "彩块%", "pe_a": "伪边A", "detail_std8": "细节std8",
                 "psnr": "PSNR", "ssim": "SSIM", "f_b_raw": "F_b(raw)"}
        w = 0.8 / len(metrics)
        refm = summary[ds].get(ref) if isinstance(ref, str) else ref
        for i, k in enumerate(metrics):
            vals = [pct(summary[ds][v], refm, k) for v in vs]
            vals = [0.0 if x is None else x for x in vals]
            ax.bar(x + (i - (len(metrics) - 1) / 2) * w, vals, w, label=names[k], color=met_colors[k])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(vs, rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("相对变化 %（正=更高）")
        ax.legend(fontsize=7, ncol=len(metrics))
        ax.grid(axis="y", alpha=0.3)

    # fig: normal datasets vs reg
    normal = [d for d in ("eval15", "darkset") if d in summary]
    if normal:
        fig, axes = plt.subplots(len(normal), 1, figsize=(13, 4.2 * len(normal)), squeeze=False)
        for i, d in enumerate(normal):
            barpanel(axes[i][0], d, "reg", ["chroma_noise", "blob", "pe_a", "detail_std8", "psnr", "ssim", "f_b_raw"],
                     f"{d}：各步骤相对当前默认 reg·变化（n={summary[d]['reg']['_n']}）")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_ablation_normal.png"), dpi=110)
        plt.close(fig)
        print("[ok] fig_ablation_normal.png")

    if "xdark" in summary:
        fig, ax = plt.subplots(figsize=(13, 4.6))
        barpanel(ax, "xdark", "base", ["chroma_noise", "blob", "pe_a", "detail_std8", "psnr", "ssim", "f_b_raw"],
                 f"极暗 xdark：各步骤相对原版 base·变化（n={summary['xdark']['base']['_n']}）")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_ablation_xdark.png"), dpi=110)
        plt.close(fig)
        print("[ok] fig_ablation_xdark.png")

    # ---------------- markdown ----------------
    L = ["# 统一近黑支线消融实验（真实重跑）", ""]
    L.append("脚本：`scripts/exp_unified_ablation.py`（预处理/后处理与 `enhance.py` 同一份 `preprocess.py` 实现与默认参数）。")
    L.append("")
    L.append("对照组：`base` = 原版 Zero-DCE；`reg` = 当前默认（基线条 + 平坦区色度去噪，不动亮度）。")
    for d in ds_names:
        if d not in summary:
            continue
        n = summary[d][list(summary[d])[0]]["_n"]
        L.append("")
        L.append(f"## {d}（n={n}）")
        L.append("")
        L.append("| 变体 | 亮度 | 色噪 | 彩块% | PSNR | SSIM | F_b raw | F_b norm | 伪边A | 细节std8 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for v in VORDER:
            if v not in summary[d]:
                continue
            m = summary[d][v]
            def f(k, fmt="{:.3f}"):
                val = m.get(k)
                return "—" if val is None else fmt.format(val)
            L.append(f"| {v} | {f('brightness','{:.1f}')} | {f('chroma_noise','{:.2f}')} | {f('blob','{:.1f}')} | "
                     f"{f('psnr','{:.2f}')} | {f('ssim')} | {f('f_b_raw')} | {f('f_b_norm')} | {f('pe_a','{:.1f}')} | {f('detail_std8','{:.2f}')} |")
        # delta vs reg table
        L.append("")
        L.append("相对 `reg` 的百分比变化（正=数值更高；色噪/彩块/伪边越低越好）：")
        L.append("")
        L.append("| 变体 | 色噪 | 彩块 | 伪边A | 细节 | PSNR | SSIM | F_b raw |")
        L.append("|---|---|---|---|---|---|---|---|")
        for v in VORDER:
            if v not in summary[d] or v == "reg":
                continue
            vv, rr = summary[d][v], summary[d]["reg"]
            def p(k):
                x = pct(vv, rr, k)
                return "—" if x is None else f"{x:+.1f}%"
            L.append(f"| {v} | {p('chroma_noise')} | {p('blob')} | {p('pe_a')} | {p('detail_std8')} | {p('psnr')} | {p('ssim')} | {p('f_b_raw')} |")
    # case2 special table
    if "case2" in summary:
        L.append("")
        L.append("case2（真实手机近黑，3 输入：single/mf4/mf8；均值口径）")
        L.append("")
        L.append("| 变体 | 亮度 | 色噪 | 彩块% | SSIM | PSNR | CNR(CbCr) | D_eff(CbCr) | 伪边A |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for v in VORDER:
            if v not in summary["case2"]:
                continue
            m = summary["case2"][v]
            def f(k, fmt="{:.3f}"):
                val = m.get(k)
                return "—" if val is None else fmt.format(val)
            L.append(f"| {v} | {f('brightness','{:.1f}')} | {f('chroma_noise','{:.2f}')} | {f('blob','{:.1f}')} | "
                     f"{f('ssim')} | {f('psnr','{:.2f}')} | {f('cnr_c')} | {f('d_eff_c')} | {f('pe_a','{:.1f}')} |")
    # seg
    seg_lines = []
    for fn, label in (("seg_case2.json", "case2 分割 mAP（伪 GT）"), ("seg_xdark.json", "xdark 分割 mAP（伪 GT）")):
        p = os.path.join(OUT, fn)
        if not os.path.isfile(p):
            continue
        dat = json.load(open(p, encoding="utf-8"))
        seg_lines.append("")
        seg_lines.append(f"## {label}")
        if fn == "seg_case2.json":
            seg_lines.append("")
            seg_lines.append("| 变体 | 输入 | mask mAP50 | mask mAP50-95 | mask P | mask R |")
            seg_lines.append("|---|---|---|---|---|---|")
            for r in dat["rows"]:
                seg_lines.append(f"| {r['variant']} | {r['input']} | {r['mask_mAP50']:.4f} | {r['mask_mAP50_95']:.4f} | {r['mask_P']:.4f} | {r['mask_R']:.4f} |")
        else:
            seg_lines.append("")
            seg_lines.append("| 变体 | mask mAP50 | mask mAP50-95 | mask P | mask R |")
            seg_lines.append("|---|---|---|---|---|")
            for r in dat["rows"]:
                seg_lines.append(f"| {r['variant']} | {r['mask_mAP50']:.4f} | {r['mask_mAP50_95']:.4f} | {r['mask_P']:.4f} | {r['mask_R']:.4f} |")
    L.extend(seg_lines)
    with open(os.path.join(OUT, "ablation_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("[ok] ablation_report.md / .json / merged.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
