# -*- coding: utf-8 -*-
"""对比 CSV 中两个版本（默认 base vs final）在证据指标上的差异，输出 markdown + 图。

用法：
  python scripts/compare_base_final.py demo_metrics/bf_eval15/metrics_evidence.csv ^
      --a base --b final --out demo_metrics/bf_eval15/compare.md --title "LOL eval15"
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
METRICS = [
    ("f_raw", "F_b(raw)", True), ("f_norm", "F_b(norm)", True),
    ("cnr_y_mean", "CNR(Y)", True), ("d_eff_y", "D_eff(Y)", True),
    ("cnr_c_mean", "CNR(CbCr)", True), ("d_eff_c", "D_eff(CbCr)", True),
    ("brightness", "亮度", False),
]


def load(p: Path) -> dict[tuple[str, str], dict]:
    d = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            d[(row["image"], row["version"])] = row
    return d


def align(data: dict[tuple[str, str], dict], a: str, b: str) -> list[tuple[str, float, float]]:
    """按"两张图都在"的 stem 对齐，返回 [(stem, key_a, key_b)]，按 stem 排序。

    修复旧实现：A、B 各自过滤后按位置切片，缺一张图就会错位配对。
    """
    stems = sorted({k[0] for k in data})
    out = []
    for s in stems:
        ra, rb = data.get((s, a)), data.get((s, b))
        if ra is None or rb is None:
            continue
        out.append((s, ra, rb))
    return out


def paired_perm(x: np.ndarray, y: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    """配对置换检验（双侧），返回 p 值。x=处理后，y=对照。"""
    d = x - y
    if np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, d.size))
    null = np.abs((signs * d).mean(axis=1))
    return float((null >= obs).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--a", default="base")
    ap.add_argument("--b", default="final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    args = ap.parse_args()
    data = load(Path(args.csv))
    stems = sorted({k[0] for k in data})
    lines = [f"# {args.title or args.csv}", "",
             f"- 对照 A = `{args.a}`，处理 B = `{args.b}`；样本 {len(stems)} 张",
             "- 显著性：配对置换检验（10000 次，双侧）", ""]
    table = ["| 指标 | A 均值±标准差 | B 均值±标准差 | Δ(B−A) | 相对 | B 更好/持平/更差 | p 值 |",
             "|---|---|---|---|---|---|---|"]
    for key, name, higher_better in METRICS:
        vals_a, vals_b = [], []
        for s in stems:
            ra, rb = data.get((s, args.a)), data.get((s, args.b))
            if ra is None or rb is None:
                continue
            try:
                va, vb = float(ra[key]), float(rb[key])
            except (KeyError, TypeError, ValueError):
                continue
            if not (np.isfinite(va) and np.isfinite(vb)):
                continue
            # CNR/D_eff：无有效目标的图不参与平均（否则被当 0）
            if key in ("cnr_y_mean", "d_eff_y", "cnr_c_mean", "d_eff_c"):
                if int(ra.get("n_valid_obj", 1)) <= 0 or int(rb.get("n_valid_obj", 1)) <= 0:
                    continue
            vals_a.append(va)
            vals_b.append(vb)
        a, b = np.array(vals_a, np.float64), np.array(vals_b, np.float64)
        n = len(a)
        if n == 0:
            table.append(f"| {name} | - | - | - | - | - | - |")
            continue
        delta = b.mean() - a.mean()
        rel = (delta / a.mean() * 100) if abs(a.mean()) > 1e-9 else float("nan")
        diff = b - a
        win = int((diff > 1e-9).sum()) if higher_better else int((diff < -1e-9).sum())
        loss = int((diff < -1e-9).sum()) if higher_better else int((diff > 1e-9).sum())
        tie = n - win - loss
        p = paired_perm(b, a)
        table.append(f"| {name} | {a.mean():.3f}±{a.std(ddof=1):.3f} | {b.mean():.3f}±{b.std(ddof=1):.3f} "
                     f"| {delta:+.3f} | {rel:+.1f}% | {win}/{tie}/{loss} | {p:.4f} |")
    lines += table + [""]
    per = ["| 图像 | F_b(raw) A→B | F_b(norm) A→B | CNR(Y) A→B | D_eff(CbCr) A→B |", "|---|---|---|---|---|"]
    for s in stems:
        if (s, args.a) not in data or (s, args.b) not in data:
            continue
        ra, rb = data[(s, args.a)], data[(s, args.b)]
        per.append(f"| {s} | {float(ra['f_raw']):.3f}→{float(rb['f_raw']):.3f} "
                   f"| {float(ra['f_norm']):.3f}→{float(rb['f_norm']):.3f} "
                   f"| {float(ra['cnr_y_mean']):.3f}→{float(rb['cnr_y_mean']):.3f} "
                   f"| {float(ra['d_eff_c']):.3f}→{float(rb['d_eff_c']):.3f} |")
    lines += ["", "## 逐图", ""] + per
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(table))
    print(f"[out] {out}")


if __name__ == "__main__":
    main()