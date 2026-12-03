
# -*- coding: utf-8 -*-
"""图：原版基线 vs 去马赛克最终版 的 F_b / CNR / D_eff 对比。"""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = Path(r"C:\Users\12983\Documents\repro")
SETS = [
    ("eval15", R / "demo_metrics/evidence_eval15_v2/metrics_evidence.csv", "base", "final"),
    ("darkset", R / "demo_metrics/evidence_darkset4_v2/metrics_evidence.csv", "base", "final"),
    ("极暗 xdark", R / "demo_metrics/evidence_xdark_v2/metrics_evidence.csv", "base_x", "final_x"),
]
METRICS = [("f_raw", "F_b（原始阈值，越高越好）"), ("f_norm", "F_b（亮度归一化）"),
           ("cnr_y_mean", "CNR(Y)"), ("d_eff_c", "D_eff(CbCr)")]


def load(p, va, vb):
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    by = {}
    for r in rows:
        by.setdefault(r["image"], {})[r["version"]] = r
    return {k: (v[va], v[vb]) for k, v in by.items() if va in v and vb in v}


fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
for ax, (key, name) in zip(axes.ravel(), METRICS):
    groups = []
    for title, p, va, vb in SETS:
        d = load(p, va, vb)
        # CNR/D_eff：无有效目标的图不参与平均（与 compare_base_final.py / summary 口径一致）
        if key.startswith(("cnr", "d_eff")):
            d = {k: v for k, v in d.items()
                 if int(float(v[0].get("n_valid_obj", 1))) > 0 and int(float(v[1].get("n_valid_obj", 1))) > 0}
        a = np.mean([float(x[0][key]) for x in d.values()])
        b = np.mean([float(x[1][key]) for x in d.values()])
        groups.append((title, a, b))
    x = np.arange(len(groups)); w = 0.36
    ax.bar(x - w/2, [g[1] for g in groups], w, label="原版基线", color="#4C72B0")
    ax.bar(x + w/2, [g[2] for g in groups], w, label="去马赛克最终版", color="#DD8452")
    for i, g in enumerate(groups):
        ax.text(i - w/2, g[1] + 0.015, f"{g[1]:.3f}", ha="center", fontsize=8)
        ax.text(i + w/2, g[2] + 0.015, f"{g[2]:.3f}", ha="center", fontsize=8)
        d = (g[2] - g[1]) / max(abs(g[1]), 1e-9) * 100
        ax.text(i, max(g[1], g[2]) + 0.075, f"{d:+.1f}%", ha="center", fontsize=8.5,
                color="#C44E52" if d < -3 else "#2E7D32", fontweight="bold")
    ax.set_title(name, fontsize=11)
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 1.15); ax.grid(axis="y", alpha=0.3)
    if key == "f_raw":
        ax.legend(fontsize=8, loc="lower left")
plt.suptitle("原版基线 vs 去马赛克最终版：F_b / CNR / D_eff（掩码来自 GT 正常光，yolov8seg）", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.95))
out = R / "demo_metrics" / "base_vs_final_evidence.png"
plt.savefig(out, dpi=130)
print("[ok]", out)
