# -*- coding: utf-8 -*-
"""默认档 fuse2_50 核对文档生成 + 历史文档加口径提示。"""
import csv
import io
import json
import os

ROOT = r"C:\Users\12983\Documents\repro"
DOC = os.path.join(ROOT, "docs", "默认档fuse2_50_核对_20261218.md")

rows = list(csv.DictReader(open(os.path.join(ROOT, "demo_metrics", "_final_results_fuse2_50", "17dark", "metrics_17dark.csv"), encoding="utf-8")))
L = []
L.append("# 默认档 fuse2_50 核对与重跑（2026-12-18）")
L.append("")
L.append("## 1. 结论")
L.append("")
L.append("- 当前默认（`3_去马赛克最终版.bat` → `--preprocess auto`）= **统一近黑门控 Y<8 + 近黑区色度 `fuse2_50`**（`--tile-chroma-mode fuse --tile-chroma-cap 2.0 --tile-chroma-k 0.50 --tile-chroma-w 0.5`）。")
L.append("- **产品 = 实验**：CLI 默认输出与实验脚本 `fuse2_50` 逐像素一致（126_3_、case2 single/mf4/mf8，`max_abs_diff = 0`）。")
L.append("- 入口参数核对：`3_去马赛克最终版.bat` → `scripts\\entry.ps1` 传 `--preprocess auto`；`enhance.py` 默认即 unified gate + fuse2_50。")
L.append("")
L.append("## 2. 重跑：17 张极端暗光图（新默认 vs 原版 vs 旧默认 y8）")
L.append("")
L.append("命令：`python enhance.py demo_final_vs_base\\input -o <out> -m sice --preprocess auto`（新默认）/ `--tile-chroma-mode neutral`（旧默认）/ 不传 `--preprocess`（原版 DCE）。输出：`demo_metrics\\_final_results_fuse2_50\\17dark\\{base,y8,default}`，数值：`metrics_17dark.csv`。")
L.append("")
L.append("| 图 | 输入均值 | 原版 base 亮度/色噪/彩块 | 旧默认 y8 亮度/色噪/彩块 | **新默认** 亮度/色噪/彩块/伪边 |")
L.append("|---|---|---|---|---|")
for r in rows:
    L.append("| {} | {} | {}/{}/{} | {}/{}/{} | **{}/{}/{}/{}** |".format(
        r["image"], r["mean_in"], r["base_bright"], r["base_ch"], r["base_blob"],
        r["y8_bright"], r["y8_ch"], r["y8_blob"], r["default_bright"], r["default_ch"], r["default_blob"], r["default_pe"]))
L.append("")
L.append("图：`docs\\fig_17dark_new_default.png`（8 张代表图 × 输入/原版/旧默认/新默认）。")
L.append("")
L.append("## 3. 数据集级重跑（新默认 vs base/reg/y8，`demo_metrics\\_default_fuse2_50\\`）")
L.append("")
L.append("| 数据集 | 指标 | base | reg | y8 | **fuse2_50(默认)** |")
L.append("|---|---|---|---|---|---|")
d = json.load(open(os.path.join(ROOT, "demo_metrics", "_default_fuse2_50", "default_summary.json"), encoding="utf-8"))
rows2 = d["rows"]
cols = ["base", "reg", "y8", "fuse2_50"]
for ds in ("eval15", "darkset", "xdark", "case2", "126_3_"):
    for k in ("brightness", "saturation", "chroma_noise", "blob", "pe_a", "psnr", "ssim", "lpips", "niqe", "pi"):
        vals = []
        for c in cols:
            v = [r[k] for r in rows2 if r["dataset"] == ds and r["variant"] == c and r.get(k) is not None]
            vals.append("{:.4f}".format(sum(v) / len(v)) if v else "—")
        if any(x != "—" for x in vals):
            L.append("| {} | {} | ".format(ds, k) + " | ".join(vals) + " |")
L.append("")
L.append("分割 mAP（YOLOv8s-seg，伪 GT，`demo_metrics\\_ab_fuse\\seg_case2.json`）：case2 单帧 mask50-95：base .5136 / reg .5199 / y8 .4577 / **fuse2_50 .4891**；MF4：.6374/.6623/.5985/**.5985**；MF8：.6570/.6570/.5783/**.6234**。")
L.append("")
L.append("## 4. 文档与产物更新清单")
L.append("")
L.append("- 已更新：`README.md` §8.37/§8.38、`docs\\零-DCE_使用指南.md` §15、`docs\\A-B融合与126图实验_20261218.md` §7、`docs\\Y阈值下移实验_20261218.md` 附注。")
L.append("- 重跑产物：`demo_metrics\\_default_fuse2_50\\`（4 数据集+126）、`demo_metrics\\_final_results_fuse2_50\\17dark\\`（17 张）、`docs\\fig_default_fuse2_50.png`、`docs\\fig_17dark_new_default.png`。")
L.append("- 历史记录（撰写时的旧口径，已加顶部提示）：见各文档顶部 ⚠ 行。")
L.append("")
L.append("## 5. 口径提醒")
L.append("")
L.append("- `pe_a`（自定伪边缘：色度跳变≥3 且亮度跳变<1 的边界/千像素）会随「色度恢复」单调上升（fuse2_50 的 pe_a 高于 y8/reg）；这是定义把暗部色度起伏计作伪边缘，不代表图像质量变差。")
L.append("- 融合档 vs 常规 reg：饱和从 104.6 回到 94.8（eval15）、117→164（case2），代价是 seg mAP 略低（见上）。")
L.append("- `126_3_` 的 niqe/pi 是新默认略差于 y8（4.895 vs 4.884；4.161 vs 4.149），属「更饱和」的代价；其它标准指标（PSNR/SSIM/LPIPS/GMSD）在 y8/fuse2_50 之间基本持平。")

io.open(DOC, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("[ok]", DOC)

banner = "> ⚠ **口径提示（2026-12-18 03:44 起）**：当前默认 = 统一近黑门控 Y<8 + 近黑区色度 `fuse2_50`（`--preprocess auto`）。本文数字基于撰写时的旧默认/实验档，仅作历史记录；最新默认说明见 `README §8.37/§8.38` 与 `docs\\默认档fuse2_50_核对_20261218.md`。\n\n"
for fn in ["A-B保色实验_20261218.md", "亮度与近黑方案实验_γ0.45_vs_cap.md", "分支分组_真实数据对比.md", "图像增强总览_方法与结果.md",
           "多帧平均_真实采集与效果.md", "对识别抓取的有效性评估.md", "工作总览_问题与方案.md", "指标定义与算法.md",
           "最终版vs原版_两项指标对比.md", "统一近黑支线_消融实验_20261216.md", "近黑分支_亮度口径与抬亮上限.md",
           "近黑分支阈值实验_5到10.md", "近黑图变脏_mask_mAP实验.md", "零-DCE_马赛克预处理方案.md",
           "项目总览_我们做了什么.md", "马赛克改进记录.md"]:
    p = os.path.join(ROOT, "docs", fn)
    if not os.path.isfile(p):
        continue
    t = io.open(p, encoding="utf-8").read()
    if "口径提示（2026-12-18 03:44 起）" in t:
        continue
    io.open(p, "w", encoding="utf-8", newline="\n").write(banner + t)
print("[ok] banners added")
