# -*- coding: utf-8 -*-
"""更新文档：撤销第 4 入口的标注 + 生成极暗合成图 mask mAP 的数据文档与图。"""
from __future__ import annotations

import io
import json
import os

ROOT = r"C:\Users\12983\Documents\repro"
DOCS = os.path.join(ROOT, "docs")


def patch(path: str, pairs: list[tuple[str, str]], must_exist: bool = True) -> None:
    t = io.open(path, encoding="utf-8").read()
    for old, new in pairs:
        if old in t:
            t = t.replace(old, new)
        elif must_exist:
            raise SystemExit(f"[miss] {path}: {old[:40]}...")
    io.open(path, "w", encoding="utf-8", newline="\n").write(t)
    print("[ok]", path)


def main() -> int:
    # ---- 1. README §8.25 标注为已否决 ----
    patch(os.path.join(ROOT, "README.md"), [
        ("### 8.25 第四通道：带边缘损失的去马赛克版（2026-12-03）",
         "### 8.25 第四通道：带边缘损失的去马赛克版（2026-12-03）——**已否决，不启用**"),
        ("- 结论：edge_final 更亮更干净（PSNR 最高、伪边缘A 最低 45.93、彩色块最低 43.50%），但轮廓保真/分割精度不如最终版 → **默认识别/抓取仍用最终版，本通道作可选/论文对比**",
         "- 结论：edge_final 更亮更干净（PSNR 最高、伪边缘A 最低 45.93、彩色块最低 43.50%），但轮廓保真/分割精度不如最终版 → **2026-12-03 决定：不采用**；`4_带边缘损失的去马赛克版.bat` 已移入 `_archive\\旧入口_20261203\\`，`scripts\\entry.ps1` 回退为 1/2/3 三入口，以下内容仅作实验记录"),
    ], must_exist=False)

    # ---- 2. 使用指南 §15 标注 ----
    patch(os.path.join(DOCS, "零-DCE_使用指南.md"), [
        ("### 15. 第四个入口：带边缘损失的去马赛克版",
         "### 15. 第四个入口：带边缘损失的去马赛克版（**2026-12-03 已否决，不启用**）"),
    ], must_exist=False)
    g = io.open(os.path.join(DOCS, "零-DCE_使用指南.md"), encoding="utf-8").read()
    marker = "### 15. 第四个入口"
    idx = g.find(marker)
    if idx >= 0:
        nxt = g.find("\n### ", idx + 5)
        body = g[idx:nxt if nxt > 0 else len(g)]
        new_body = """### 15. 第四个入口：带边缘损失的去马赛克版（**2026-12-03 已否决，不启用**）

该入口已撤销：`4_带边缘损失的去马赛克版.bat` 移入 `_archive\\旧入口_20261203\\`，`scripts\\entry.ps1` 只保留 1/2/3 三个入口。
原因：它更亮、PSNR 更高，但轮廓保真（F_b）与真实成对分割 mAP 都不如 3 号"去马赛克最终版"；默认识别/抓取请用 3 号。
实验记录：`docs\\带边缘损失的去马赛克版_实验报告.md`。
"""
        g = g[:idx] + new_body + g[nxt if nxt > 0 else len(g):]
        io.open(os.path.join(DOCS, "零-DCE_使用指南.md"), "w", encoding="utf-8", newline="\n").write(g)
        print("[ok] 指南 §15 已改写为已否决")

    # ---- 3. 实验报告顶部加否决横幅 ----
    rp = os.path.join(DOCS, "带边缘损失的去马赛克版_实验报告.md")
    t = io.open(rp, encoding="utf-8").read()
    if "不采用" not in t[:400]:
        banner = ("> **结论（2026-12-03 定稿）：不采用。** 该通道保留为实验记录；正式入口只有 1/2/3 三个，"
                  "默认识别/抓取用“去马赛克最终版”。\n\n")
        io.open(rp, "w", encoding="utf-8", newline="\n").write(banner + t)
        print("[ok] 报告已加否决横幅")

    # ---- 4. 极暗合成图 mask mAP 文档 ----
    rows = json.load(io.open(os.path.join(ROOT, "demo_metrics", "_xdark_eval", "xdark_eval.json"), encoding="utf-8"))
    label = {"orig": "正常光 orig（参考上限）", "xdark": "极暗 xdark 输入（未增强）",
             "base_x": "原版基线增强（-m sice）", "final_x": "去马赛克最终版（--preprocess auto）"}
    lines = []
    lines.append("# 极暗合成图（xdark）的实例分割 mask mAP 实测\n")
    lines.append("> 数据集：`C:\\Users\\12983\\Documents\\repro\\demo_metrics\\_darkset5\\images\\xdark`，30 张，"
                 "由 darkset 的 30 张 COCO 图线性压暗（×0.039）+ 轻微高斯噪声合成，输入亮度均值 **4.09**；"
                 "标签沿用 COCO 实例标签（345 个实例）。模型：你部署的 `yolov8seg`，权重 `runs/exp/exp_orig/weights/best.pt`，"
                 "`imgsz=640, conf=0.001, iou=0.7`（与 `scripts/eval_xdark_variants.py` 一致）。\n")
    lines.append("## 结果\n")
    lines.append("| 版本 | mask mAP50 | mask mAP50-95 | box mAP50 | 查准 P | 查全 R |")
    lines.append("|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {label.get(r['variant'], r['variant'])} | **{r['mask50']:.4f}** | {r['mask5095']:.4f} | "
                     f"{r['box50']:.4f} | {r['P']:.4f} | {r['R']:.4f} |")
    chain = " → ".join(f"{r['mask50']:.4f}" for r in rows)
    lines.append("")
    lines.append("## 怎么读\n")
    lines.append(f"- mask mAP50 链条：{chain}。")
    lines.append(f"- 极暗让 mask mAP50 从 0.5883 掉到 0.0570（**−90.3%**）——几乎不可用；")
    lines.append(f"- 原版增强把它拉回 0.1001（补回暗光损失 72.9% 中的 **7.5%**），最终版拉回 0.1398（补回 **14.4%**，"
                 f"相对原版 +39.7%）；")
    lines.append("- 代价是查全率下降（0.2558→0.1206）：最终版在近黑区把图像变得更暗更中性，模型只对“确实像目标”的区域高置信预测，"
                 "所以 P 从 0.088 升到 0.593、R 下降——这是**用召回换精度**，与“宁可漏检也不错检”的设计一致；")
    lines.append("- 注意 mask mAP50-95 更严格：0.3832（orig）、0.0276（xdark）、0.0528（原版增强）、0.0766（最终版）。")
    lines.append("")
    lines.append("## 局限\n")
    lines.append("- xdark 是**合成**极暗：没有真实传感器的读出噪声、ISP 色度相关、降噪涂抹与低光 JPEG，"
                 "绝对数值只能做相对比较；")
    lines.append("- 30 张 COCO 桌面场景、15 类目标，与抓取场景不同；")
    lines.append("- 结论方向（最终版 > 原版增强 > 未增强极暗图）可保留，具体数值需用 D435i 真实近黑成对数据复测。")
    lines.append("")
    lines.append("## 复现\n")
    lines.append("```powershell")
    lines.append(r"C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe scripts\eval_xdark_variants.py")
    lines.append("```")
    lines.append("原始数据：`demo_metrics\\_xdark_eval\\xdark_eval.json`；曲线/柱状图：`docs\\fig_xdark_mask_map.png`。")
    out = os.path.join(DOCS, "极暗合成图_mask_mAP实测.md")
    io.open(out, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print("[ok]", out)

    # ---- 5. 图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for f in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc"):
        if os.path.isfile(f):
            font_manager.fontManager.addfont(f)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    names = [label[r["variant"]].split("（")[0] for r in rows]
    mask50 = [r["mask50"] for r in rows]
    mask5095 = [r["mask5095"] for r in rows]
    box50 = [r["box50"] for r in rows]
    P = [r["P"] for r in rows]
    R = [r["R"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    x = range(len(names))
    w = 0.26
    b1 = ax.bar([i - w for i in x], mask50, w, label="mask mAP50", color="#2f6fd0")
    b2 = ax.bar(list(x), mask5095, w, label="mask mAP50-95", color="#6fa8dc")
    b3 = ax.bar([i + w for i in x], box50, w, label="box mAP50", color="#f0a24b")
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.006, f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("mAP（越高越好）")
    ax.set_ylim(0, 0.72)
    ax.set_title("极暗合成图（30 张，输入亮度均值 4.09）的分割 mAP", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    x2 = range(len(names))
    w2 = 0.34
    p1 = ax2.bar([i - w2 / 2 for i in x2], P, w2, label="查准 P", color="#4c9a52")
    p2 = ax2.bar([i + w2 / 2 for i in x2], R, w2, label="查全 R", color="#c05252")
    for bars in (p1, p2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}",
                     ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(list(x2))
    ax2.set_xticklabels(names, fontsize=9)
    ax2.set_ylabel("P / R")
    ax2.set_ylim(0, 0.72)
    ax2.set_title("查准与查全：最终版用召回换精度", fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    fig.suptitle("极暗合成图 xdark：原版 vs 最终版 的实例分割指标（掩码来自 COCO 标签，权重 exp_orig）", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    figp = os.path.join(DOCS, "fig_xdark_mask_map.png")
    fig.savefig(figp, dpi=150)
    print("[ok]", figp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
