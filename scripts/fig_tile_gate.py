# -*- coding: utf-8 -*-
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
ROOT = r"C:\Users\12983\Documents\repro"
FONT = r"C:\Windows\Fonts\msyh.ttc"
fontManager.addfont(FONT)
FP = FontProperties(fname=FONT)
plt.rcParams["font.family"] = FP.get_name()
plt.rcParams["axes.unicode_minus"] = False
TG = os.path.join(ROOT, "demo_metrics", "_tile_gate")
TS = os.path.join(ROOT, "demo_metrics", "_tile_gate_sens")
s = json.load(open(os.path.join(TG, "tile_summary.json"), encoding="utf-8"))
cov = s["_coverage"]
V = ["base", "reg", "ldg", "tile6", "tile8", "tile10", "tile12", "pix"]
labels = ["原版", "常规(reg)", "ldg整图", "tile6", "tile8", "tile10", "tile12", "pix"]
DS = ["eval15", "darkset", "xdark", "case2"]

# ---- fig 1: 覆盖率 ----
fig, ax = plt.subplots(figsize=(10, 4.2))
x = np.arange(len(DS)); w = 0.15
for i, v in enumerate(["tile6", "tile8", "tile10", "tile12", "pix"]):
    vals = [cov[d].get(v, 0) for d in DS]
    ax.bar(x + (i - 2) * w, vals, w, label=v)
    for xi, vi in zip(x + (i - 2) * w, vals):
        ax.text(xi, vi + 0.012, f"{vi:.0%}", ha="center", fontsize=7)
ax.set_xticks(x); ax.set_xticklabels(["eval15(15)", "darkset(30)", "xdark(30)", "case2(3)"])
ax.set_ylabel("被近黑限增益处理的面积占比"); ax.set_ylim(0, 1.12)
ax.set_title("分区/逐像素门控的覆盖率：常规图只处理 15–28%，近黑图仍处理 88–99%"); ax.legend(ncol=5, fontsize=8, loc="upper left")
ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "fig_tile_gate_coverage.png"), dpi=150); plt.close(fig)

# ---- fig 2: 指标（常规图 vs 近黑图，相对 reg 的变化%）----
cols = ["chroma_noise", "blob", "ssim", "detail_std8", "pe_a"]
cn = ["色噪↓", "彩块↓", "SSIM↑", "细节↑", "伪边A↓"]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, dn, title in [(axes[0], "eval15", "eval15（常规暗光，15 张）：相对 reg 的变化%"), (axes[1], "darkset", "darkset（常规暗光，30 张）：相对 reg 的变化%")]:
    reg = s[dn]["reg"]
    vv = ["ldg", "tile6", "tile8", "tile10", "tile12", "pix"]
    xx = np.arange(len(cols)); ww = 0.13
    for i, v in enumerate(vv):
        vals = [(s[dn][v][c] - reg[c]) / reg[c] * 100 for c in cols]
        ax.bar(xx + (i - 2.5) * ww, vals, ww, label=v)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(xx); ax.set_xticklabels(cn); ax.set_ylabel("相对 reg 变化 %")
    ax.set_title(title, fontsize=10); ax.legend(ncol=3, fontsize=7); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "fig_tile_gate_metrics_normal.png"), dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
for ax, dn, title in [(axes[0], "case2", "case2（真实近黑，3 张）：相对 reg 的变化%"), (axes[1], "xdark", "xdark（合成极暗，30 张）：相对 reg 的变化%")]:
    reg = s[dn]["reg"]
    vv = ["ldg", "tile6", "tile8", "tile10", "tile12", "pix"]
    xx = np.arange(len(cols)); ww = 0.13
    for i, v in enumerate(vv):
        vals = [(s[dn][v][c] - reg[c]) / reg[c] * 100 for c in cols]
        ax.bar(xx + (i - 2.5) * ww, vals, ww, label=v)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(xx); ax.set_xticklabels(cn); ax.set_ylabel("相对 reg 变化 %")
    ax.set_title(title, fontsize=10); ax.legend(ncol=3, fontsize=7); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "fig_tile_gate_metrics_nearblack.png"), dpi=150); plt.close(fig)

# ---- fig 3: 分割 mask mAP50-95 ----
ABL = os.path.join(ROOT, "demo_metrics", "_unified_ablation")
c2 = {r["variant"] + "__" + r["input"]: r["mask_mAP50_95"] for r in json.load(open(os.path.join(ABL, "seg_case2.json"), encoding="utf-8"))["rows"]}
xd = {r["variant"]: r["mask_mAP50_95"] for r in json.load(open(os.path.join(ABL, "seg_xdark.json"), encoding="utf-8"))["rows"]}
for src, c2v, xdv in [(TG, "seg_case2.json", "seg_xdark.json"), (TS, "seg_case2.json", "seg_xdark.json")]:
    c2.update({r["variant"] + "__" + r["input"]: r["mask_mAP50_95"] for r in json.load(open(os.path.join(src, c2v), encoding="utf-8"))["rows"]})
    xd.update({r["variant"]: r["mask_mAP50_95"] for r in json.load(open(os.path.join(src, xdv), encoding="utf-8"))["rows"]})
fig, ax = plt.subplots(figsize=(13, 4.4))
groups = ["single", "mf4", "mf8", "xdark"]
vg = ["reg", "ldg", "tile8", "tile12", "pix", "tile8_g9", "tile8_g10"]
xx = np.arange(len(groups)); ww = 0.11
for i, v in enumerate(vg):
    vals = [c2.get(f"{v}__{g}", 0) if g != "xdark" else xd.get(v, 0) for g in groups]
    ax.bar(xx + (i - 3) * ww, vals, ww, label=v)
    for xi, vi in zip(xx + (i - 3) * ww, vals):
        ax.text(xi, vi + 0.008, f"{vi:.2f}", ha="center", fontsize=6, rotation=90)
ax.set_xticks(xx); ax.set_xticklabels(["case2 单帧", "case2 MF4", "case2 MF8", "xdark(30)"])
ax.set_ylabel("mask mAP50-95"); ax.set_ylim(0, 0.95)
ax.set_title("分割 mask mAP50-95：base/reg = case2 .51/.64/.66、xdark .059；整图 ldg 与分区版对比（含增益阈值 g9/g10）", fontsize=10)
ax.legend(ncol=7, fontsize=7, loc="upper right"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "docs", "fig_tile_gate_seg.png"), dpi=150); plt.close(fig)
print("[ok] figs")