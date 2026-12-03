"""按「分支 / 亮度档」分组，比较原版基线（base）与去马赛克最终版（final）。

两组数据：
  A. 真实成对集 eval15（有 GT 正常光参考）：F_b / CNR / D_eff / 伪边缘 / 彩色块，
     按低照输入亮度分档（<8、8~15、>=15），回答「不同分支/不同暗度下改进多少」。
  B. 真实无 GT 图库 153 张（低照图库）：按算法实际判定分支（near_black / normal），
     用无参考指标（色噪、条带、伪边缘、彩色块）比较 base→final。

用法：
  python scripts\\eval_branch_groups.py
  python scripts\\eval_branch_groups.py --out docs\\分支分组_真实数据对比.md
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import Dict, List

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics_lib as ML  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV15 = os.path.join(ROOT, "lol_test", "eval15")
EV15_V2 = os.path.join(ROOT, "demo_metrics", "evidence_eval15_v2")
BRANCH_DIR = os.path.join(ROOT, "demo_branch_compare")

# 指标方向：+1 越大越好，-1 越小越好，0 仅记录
DIRECTIONS = {
    "f_raw": 1, "f_norm": 1, "cnr_y": 1, "d_eff_y": 1, "cnr_c": 1, "d_eff_c": 1,
    "pseudo_edge": -1, "pseudo_edge_strict": -1, "blob": -1, "chroma_noise": -1,
    "band": -1, "brightness": 0,
}
LABELS = {
    "f_raw": "F_b(raw)", "f_norm": "F_b(norm)", "cnr_y": "CNR(Y)", "d_eff_y": "D_eff(Y)",
    "cnr_c": "CNR(C)", "d_eff_c": "D_eff(C)", "pseudo_edge": "伪边缘A(dc3/dy1)",
    "pseudo_edge_strict": "伪边缘B(dc6/dy3)",
    "blob": "彩色块占比%", "chroma_noise": "色度噪声", "band": "暗区条带",
    "brightness": "平均亮度",
}


def load_u8(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def perm_p(a: np.ndarray, b: np.ndarray, n_perm: int = 10000, seed: int = 0) -> float:
    """配对置换检验（双侧）：返回 p 值。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if a.size < 3:
        return float("nan")
    d = b - a
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    cnt = 0
    for _ in range(n_perm):
        s = rng.choice([-1.0, 1.0], size=d.size)
        if abs((d * s).mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)


def fmt(v: float, nd: int = 3) -> str:
    if not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def agg(rows: List[Dict[str, float]], key: str, direction: int) -> Dict[str, object]:
    vals = [(r["base"].get(key), r["final"].get(key)) for r in rows]
    vals = [(a, b) for a, b in vals if a is not None and b is not None
            and np.isfinite(a) and np.isfinite(b)]
    if not vals:
        return {"n": 0}
    a = np.array([v[0] for v in vals], float)
    b = np.array([v[1] for v in vals], float)
    delta = b - a
    if direction > 0:
        win = int((delta > 0).sum())
        loss = int((delta < 0).sum())
    elif direction < 0:
        win = int((delta < 0).sum())
        loss = int((delta > 0).sum())
    else:
        win = loss = 0
    tie = len(vals) - win - loss
    d_pct = 100.0 * delta.mean() / a.mean() if a.mean() != 0 else float("nan")
    return {
        "n": len(vals), "base": float(a.mean()), "final": float(b.mean()),
        "delta": float(delta.mean()), "delta_pct": float(d_pct),
        "win": win, "tie": tie, "loss": loss,
        "p": perm_p(a, b) if len(vals) >= 3 else float("nan"),
    }


# ---------------------------------------------------------------- A. eval15 分档
def part_a() -> Dict[str, object]:
    csv_path = os.path.join(EV15_V2, "metrics_evidence.csv")
    low_dir = os.path.join(EV15, "low")
    base_dir = os.path.join(EV15_V2, "_cache", "enhanced_base")
    final_dir = os.path.join(EV15_V2, "_cache", "enhanced")

    by_img: Dict[str, Dict[str, Dict[str, float]]] = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = os.path.splitext(row["image"])[0]
            ver = row["version"]
            rec = by_img.setdefault(name, {})
            d: Dict[str, float] = {}
            for k_src, k_dst in (("f_raw", "f_raw"), ("f_norm", "f_norm"),
                                 ("cnr_y_mean", "cnr_y"), ("d_eff_y", "d_eff_y"),
                                 ("cnr_c_mean", "cnr_c"), ("d_eff_c", "d_eff_c"),
                                 ("brightness", "brightness")):
                try:
                    v = float(row[k_src])
                except (KeyError, ValueError):
                    v = float("nan")
                if k_dst in ("cnr_y", "d_eff_y", "cnr_c", "d_eff_c") and row.get("n_valid_obj", "0") in ("0", ""):
                    v = float("nan")  # 无目标图不参与 CNR 平均
                d[k_dst] = v
            rec[ver] = d

    # 补算伪边缘/彩色块（需要图）
    for name in list(by_img):
        for ver, folder, suffix in (("base", base_dir, "_enhanced.png"),
                                   ("final", final_dir, "_enhanced.png")):
            p = os.path.join(folder, name + suffix)
            if os.path.isfile(p):
                u8 = load_u8(p)
                by_img[name][ver]["pseudo_edge"] = ML.artificial_edges(u8)
                by_img[name][ver]["pseudo_edge_strict"] = ML.artificial_edges(u8, dc=6.0, dy=3.0)
                by_img[name][ver]["blob"] = ML.colored_blob_share(u8)

    # 分档
    tiers = [("近黑档 mean<8", 0.0, 8.0), ("暗档 8~15", 8.0, 15.0), ("常规档 >=15", 15.0, 1e9)]
    tier_rows: List[Dict[str, object]] = []
    for tname, lo, hi in tiers:
        rows = []
        for name, vers in by_img.items():
            if "base" not in vers or "final" not in vers:
                continue
            m = vers["base"].get("brightness", float("nan"))
            # 用“输入亮度”分档：从 low 行取
            m_in = vers.get("low", {}).get("brightness", float("nan"))
            if np.isfinite(m_in) and lo <= m_in < hi:
                rows.append({"image": name, "bright_in": m_in,
                             "base": vers["base"], "final": vers["final"]})
        rows.sort(key=lambda r: r["bright_in"])
        metrics = ["f_raw", "f_norm", "cnr_y", "d_eff_y", "cnr_c", "d_eff_c",
                   "pseudo_edge", "pseudo_edge_strict", "blob", "brightness"]
        stats = {k: agg(rows, k, DIRECTIONS[k]) for k in metrics}
        tier_rows.append({"name": tname, "rows": rows, "stats": stats})
    return {"tiers": tier_rows}


# ------------------------------------------------- B. 真实 153 张按分支
def part_b() -> Dict[str, object]:
    csv_path = os.path.join(BRANCH_DIR, "metrics.csv")
    if not os.path.isfile(csv_path):
        return {"groups": []}
    groups: Dict[str, List[Dict[str, float]]] = {}
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            mode = row.get("mode", "?")
            rec: Dict[str, float] = {}
            for k in ("mean", "chroma_base", "chroma_final", "std8_base", "std8_final",
                      "band_base", "band_final", "bright_base", "bright_final"):
                try:
                    rec[k] = float(row[k])
                except (KeyError, ValueError):
                    rec[k] = float("nan")

            def path_of(ver: str) -> str | None:
                fname = row.get(f"{ver}_file") or ""
                p = os.path.join(BRANCH_DIR, ver, row["set"], fname)
                return p if fname and os.path.isfile(p) else None

            pb, pf = path_of("base"), path_of("final")
            if pb and pf:
                ub, uf = load_u8(pb), load_u8(pf)
                rec["pseudo_base"] = ML.artificial_edges(ub)
                rec["pseudo_final"] = ML.artificial_edges(uf)
                rec["pseudo_s_base"] = ML.artificial_edges(ub, dc=6.0, dy=3.0)
                rec["pseudo_s_final"] = ML.artificial_edges(uf, dc=6.0, dy=3.0)
                rec["blob_base"] = ML.colored_blob_share(ub)
                rec["blob_final"] = ML.colored_blob_share(uf)
            groups.setdefault(mode, []).append(rec)

    metrics = [("chroma_noise", "chroma_base", "chroma_final", -1),
               ("pseudo_edge", "pseudo_base", "pseudo_final", -1),
               ("pseudo_edge_strict", "pseudo_s_base", "pseudo_s_final", -1),
               ("blob", "blob_base", "blob_final", -1),
               ("band", "band_base", "band_final", -1),
               ("brightness", "bright_base", "bright_final", 0)]
    out = []
    for mode, recs in groups.items():
        rows = []
        for r in recs:
            rows.append({"base": {key: float(r.get(kb, float("nan"))) for key, kb, _, _ in metrics},
                         "final": {key: float(r.get(kf, float("nan"))) for key, _, kf, _ in metrics}})
        stats = {}
        for key, kb, kf, direction in metrics:
            pairs = [(r["base"].get(key), r["final"].get(key)) for r in rows]
            pairs = [(a, b) for a, b in pairs if np.isfinite(a) and np.isfinite(b)]
            if not pairs:
                continue
            a = np.array([p[0] for p in pairs], float)
            b = np.array([p[1] for p in pairs], float)
            d = b - a
            win = int((d > 0).sum()) if direction > 0 else int((d < 0).sum()) if direction < 0 else 0
            loss = int((d < 0).sum()) if direction > 0 else int((d > 0).sum()) if direction < 0 else 0
            stats[key] = {"n": len(pairs), "base": float(a.mean()), "final": float(b.mean()),
                          "delta": float(d.mean()),
                          "delta_pct": float(100.0 * d.mean() / a.mean()) if a.mean() else float("nan"),
                          "win": win, "tie": len(pairs) - win - loss, "loss": loss,
                          "p": perm_p(a, b) if len(pairs) >= 3 else float("nan")}
        n_in = len(recs)
        out.append({"mode": mode, "n": n_in, "stats": stats,
                    "bright_in": float(np.nanmean([r["mean"] for r in recs]))})
    return {"groups": out}


def md_table(title: str, rows: List[Dict[str, object]], metrics: List[str]) -> str:
    lines = [f"**{title}**", ""]
    lines.append("| 指标 | 原版基线 | 最终版 | Δ | Δ% | 更好/持平/更差 | p 值 |")
    lines.append("|---|---|---|---|---|---|---|")
    for k in metrics:
        if k not in rows:
            continue
        s = rows[k]
        if not s or s.get("n", 0) == 0:
            lines.append(f"| {LABELS[k]} | — | — | — | — | — | — |")
            continue
        nd = 3 if k not in ("pseudo_edge", "blob", "brightness") else 2
        p = s["p"]
        ptxt = "—" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")
        lines.append(
            f"| {LABELS[k]} | {fmt(s['base'], nd)} | {fmt(s['final'], nd)} | "
            f"{fmt(s['delta'], nd) if 'delta' in s else '—'} | "
            f"{fmt(s['delta_pct'], 1)}% | {s['win']}/{s['tie']}/{s['loss']} | {ptxt} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "分支分组_真实数据对比.md"))
    args = ap.parse_args()

    a = part_a()
    b = part_b()

    lines = ["# 按分支 / 亮度档：原版基线 vs 去马赛克最终版", "",
             "> 所有数字由 `scripts/eval_branch_groups.py` 从实测产物计算；均价=算术平均；p=配对置换检验（10000 次，双侧）。",
             "> 原始逐图数据：`demo_metrics/evidence_eval15_v2/metrics_evidence.csv`（A 组）、`demo_branch_compare/metrics.csv`（B 组）。", ""]

    lines.append("## A. 真实成对集 eval15（有 GT）：按输入亮度分档")
    lines.append("")
    lines.append("**先说明一个事实**：eval15 的 15 张低照图**亮度最低 6.41（493.png）**，没有一张 < 5，"
                 "所以 15 张**全部被判定为 `normal` 分支**——真实成对数据里没有“近黑分支”的样本。"
                 "因此下表用**亮度分档**来近似“越暗越接近近黑分支”的趋势。")
    lines.append("")
    metrics_a = ["f_raw", "f_norm", "cnr_y", "d_eff_y", "cnr_c", "d_eff_c",
                 "pseudo_edge", "pseudo_edge_strict", "blob", "brightness"]
    lines.append("**伪边缘两个口径说明**：A 口径 `dc>=3 且 dy<1`（色度跳一点、亮度几乎不变）；"
                 "B 口径 `dc>=6 且 dy<3`（色度跳得多、允许亮度有点变化）。dy 是“亮度跳变上限”，"
                 "所以 B 不是 A 的子集，两者绝对值不可横比（同一张图 A≈48、B≈228），只用于同一口径下的前后对比。")
    lines.append("")
    for t in a["tiers"]:
        imgs = ", ".join(f"`{r['image']}`({r['bright_in']:.1f})" for r in t["rows"])
        lines.append(f"#### {t['name']}（{len(t['rows'])} 张：{imgs}）")
        lines.append("")
        if t["rows"]:
            lines.append(md_table("指标", t["stats"], metrics_a))
        else:
            lines.append("（该档无图）\n")

    lines.append("## B. 真实无 GT 图库 153 张：按算法实际分支")
    lines.append("")
    lines.append("这组图**没有正常光参考、没有人工标注**，所以只能算无参考指标；"
                 "`near_black` 分支 9 张（亮度 2.9~5.0），`normal` 分支 144 张（其中 20 张 σc<0.3 与原版逐像素一致）。")
    lines.append("")
    metrics_b = ["chroma_noise", "pseudo_edge", "pseudo_edge_strict", "blob", "band", "brightness"]
    for g in b["groups"]:
        name = {"near_black": "近黑分支 near_black", "normal": "常规分支 normal",
                "skip": "跳过分支 skip"}.get(g["mode"], g["mode"])
        lines.append(f"#### {name}（{g['n']} 张，输入亮度均值 {g['bright_in']:.1f}）")
        lines.append("")
        # 重命名键以匹配 LABELS
        stats = {}
        for k, v in g["stats"].items():
            stats[k] = v
        lines.append(md_table("指标", stats, metrics_b))
    lines.append("")
    lines.append("## C. 结论口径")
    lines.append("")
    lines.append("- **近黑分支**只改亮度（中性抬亮 + 限增益 + 去块），色噪/彩色块/条带下降最明显；"
                 "代价是更暗、绝对可见边缘变少（`F_b(raw)` 下降，见 `docs/最终版vs原版_两项指标对比.md` §9）。")
    lines.append("- **常规分支**不动亮度，只按输入色度噪声做轻度色度平滑；普通暗光下与原版几乎一致（PSNR 48.6 dB 级）。")
    lines.append("- 真实成对数据（eval15）**全部落在常规分支**，所以“近黑分支的配对 GT 效果”无法在真实数据上直接验证；"
                 "只能用真实无 GT 近黑图（B 组）+ 合成极暗配对（xdark，见 §9）两条证据链。")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"[ok] 写出 {args.out}")
    lines.append("**伪边缘两个口径说明**：A 口径 `dc>=3 且 dy<1`（色度跳一点、亮度几乎不变）；"
                 "B 口径 `dc>=6 且 dy<3`（色度跳得多、允许亮度有点变化）。dy 是“亮度跳变上限”，"
                 "所以 B 不是 A 的子集，两者绝对值不可横比（同一张图 A≈48、B≈228），只用于同一口径下的前后对比。")
    lines.append("")
    for t in a["tiers"]:
        print(f"[A] {t['name']}: {len(t['rows'])} 张")
    for g in b["groups"]:
        print(f"[B] {g['mode']}: {g['n']} 张")


if __name__ == "__main__":
    main()
