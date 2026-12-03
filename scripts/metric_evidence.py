#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""证据指标：边界保真 F_b + 目标-背景对比信噪比 CNR/D_eff。

用法：
  # 1) 成对数据（有正常光 GT）：低照 vs 最终版增强
  python scripts/metric_evidence.py --mode pairs \
      --low lol_test/eval15/low --high lol_test/eval15/high

  # 2) yolo_seg 的 darkset（30 个桌面场景 × 4 种光照），GT = orig
  python scripts/metric_evidence.py --mode darkset \
      --darkset "C:\\Users\\12983\\Documents\\yolov8seg\\data\\darkset" \
      --versions orig,dark,sice,edge

口径（详见 docs/指标定义与算法.md）：
  F_b   ：参考边界 = GT 图 Canny；预测边界 = 待测图 Canny；容差 2 px；F=2PR/(P+R)。
          `f_raw` 用绝对阈值（含亮度影响），`f_norm` 先把两图 2~98% 拉伸（只比结构）。
  CNR   ：CNR = |μ_obj − μ_bg| / sqrt((σ_obj²+σ_bg²)/2)，背景 = 掩码外扩 20 px 的环带；
          亮度版在 Y 上算，`cnr_c` 在 Cb/Cr 平面算；D_eff = CNR × (1 − 截断比例)。
  掩码 ：用正常光 GT 图 + exp_orig（正常光训练）权重 + patch 后端推理得到（避免循环论证）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib as ML  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEG_ROOT = Path(r"C:\Users\12983\Documents\yolov8seg")
SEG_PY = SEG_ROOT / ".venv" / "Scripts" / "python.exe"
WEIGHTS = "runs/exp/exp_orig/weights/best.pt"
IMG_EXT = ML.IMG_EXT


def imread(p: Path) -> np.ndarray:
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"读图失败：{p}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite(p: Path, img_rgb: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"写图失败：{p}")
    buf.tofile(str(p))


def run_seg(ref_paths: list[Path], cache: Path, conf: float, batch: bool) -> dict[str, Path]:
    """调 yolo_seg 的 patch 推理，返回 {stem: masks.npz}。"""
    manifest = cache / "manifest.json"
    want = {"weights": WEIGHTS, "conf": conf, "backend": "patch", "seg_py": str(SEG_PY)}
    ok_cache = False
    if cache.exists() and manifest.exists():
        try:
            got = json.loads(manifest.read_text(encoding="utf-8"))
            ok_cache = (got.get("weights") == want["weights"]
                        and abs(float(got.get("conf", -1)) - float(conf)) < 1e-9
                        and got.get("backend") == want["backend"])
        except Exception:  # noqa: BLE001
            ok_cache = False
    if ok_cache:
        print(f"[seg] 复用缓存 {cache} (conf={conf}, weights={WEIGHTS})")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        cmd = [str(SEG_PY), str(SEG_ROOT / "tools" / "seg_patch_infer.py"),
               *[str(p) for p in ref_paths],
               "--weights", WEIGHTS, "--mode", "patch", "--conf", str(conf),
               "--out", str(cache), "--device", "0"]
        if batch:
            cmd.append("--batch")
        print("[seg] " + " ".join(cmd[:6]) + f" ... ({len(ref_paths)} 张)")
        r = subprocess.run(cmd, cwd=str(SEG_ROOT), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout[-3000:])
            print(r.stderr[-3000:], file=sys.stderr)
            raise RuntimeError("seg 推理失败")
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "[seg] done")
        manifest.write_text(json.dumps(want, ensure_ascii=False, indent=2), encoding="utf-8")
    out = {}
    for p in ref_paths:
        stem = p.stem
        npz = cache / stem / "patch" / f"{stem}_masks.npz"
        if npz.exists():
            out[stem] = npz
    return out


def load_masks(npz: Path) -> tuple[list[np.ndarray], list[int], list[float]]:
    z = np.load(str(npz))
    masks = [np.asarray(m).astype(bool) for m in z["masks"]]
    cls = [int(c) for c in z["cls_ids"]] if "cls_ids" in z else [0] * len(masks)
    sc = [float(s) for s in z["scores"]] if "scores" in z else [0.0] * len(masks)
    return masks, cls, sc


def enhance_folder(low_dir: Path, out_dir: Path, preprocess: str = "auto") -> None:
    """用 enhance.py 处理一个文件夹（结果按 preprocess 缓存）。"""
    marker = out_dir / f".done_{preprocess}"
    if marker.exists():
        print(f"[enhance] 复用缓存 {out_dir} ({preprocess})")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    cmd = [str(py), str(ROOT / "enhance.py"), str(low_dir), "-o", str(out_dir)]
    if preprocess and preprocess.lower() != "none":
        cmd += ["--preprocess", preprocess]
    print("[enhance] " + " ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:]); print(r.stderr[-2000:], file=sys.stderr)
        raise RuntimeError("enhance 失败")
    marker.write_text(preprocess, encoding="utf-8")


def collect_pairs(low_dir: Path, high_dir: Path) -> list[tuple[str, Path, Path]]:
    rows = []
    lows = {p.stem: p for p in sorted(low_dir.iterdir()) if p.suffix.lower() in IMG_EXT}
    highs = {p.stem: p for p in sorted(high_dir.iterdir()) if p.suffix.lower() in IMG_EXT}
    for stem, lp in lows.items():
        hp = highs.get(stem)
        if hp is not None:
            rows.append((stem, lp, hp))
    return rows


def find_by_stem(folder: Path, stem: str) -> Path | None:
    """按 stem 找图：优先精确名，其次 '<stem>_enhanced'；不接受 '111' 匹配到 '1'。"""
    cands = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT]
    for p in cands:
        if p.stem == stem:
            return p
    for p in cands:
        if p.stem == stem + "_enhanced":
            return p
    for p in cands:                                 # 其它后缀约定：stem 后必须紧跟分隔符
        if p.stem.startswith(stem + "_") or p.stem.startswith(stem + "-"):
            return p
    return None


def metrics_row(stem: str, version: str, img: np.ndarray, ref: np.ndarray,
                masks, cls, scores, args) -> dict:
    fb_raw = ML.boundary_f(img, ref, tol=args.tol, normalize=False)
    fb_norm = ML.boundary_f(img, ref, tol=args.tol, normalize=True)
    cy = ML.cnr_masks(img, masks, ring=args.ring)
    cc = ML.cnr_masks(img, masks, ring=args.ring, chroma=True)
    return {
        "image": stem, "version": version,
        "brightness": round(ML.brightness(img), 2),
        "n_objects": len(masks),
        "f_raw": round(fb_raw["f"], 4), "f_raw_p": round(fb_raw["p"], 4),
        "f_raw_r": round(fb_raw["r"], 4),
        "f_norm": round(fb_norm["f"], 4), "f_norm_p": round(fb_norm["p"], 4),
        "f_norm_r": round(fb_norm["r"], 4),
        "n_pred_edge": fb_raw["n_pred"], "n_gt_edge": fb_raw["n_ref"],
        "cnr_y_mean": round(cy["cnr_mean"], 3), "cnr_y_med": round(cy["cnr_med"], 3),
        "d_eff_y": round(cy["d_eff_mean"], 3), "clip_y": round(cy["clip_mean"], 4),
        "cnr_c_mean": round(cc["cnr_mean"], 3), "d_eff_c": round(cc["d_eff_mean"], 3),
        "n_valid_obj": cy["n"],
    }


CNR_KEYS = ("cnr_y_mean", "d_eff_y", "cnr_c_mean", "d_eff_c")


def aggregate(rows: list[dict]) -> dict[str, dict]:
    """按版本汇总。CNR/D_eff 只对有有效目标的图求平均（n_valid_obj>0），
    避免"seg 一张没检出的图"被当成 0 拉低均值。返回 {version: {key: mean, ...}}。"""
    out: dict[str, dict] = {}
    versions = sorted({r["version"] for r in rows})
    for v in versions:
        sub = [r for r in rows if r["version"] == v]
        valid = [r for r in sub if int(r.get("n_valid_obj", 0)) > 0]
        d: dict = {"n": len(sub), "n_obj_imgs": len(valid)}
        for k in ("f_raw", "f_norm", "f_raw_p", "f_raw_r", "f_norm_p", "f_norm_r",
                  "brightness", "n_pred_edge", "n_gt_edge"):
            vals = [float(r[k]) for r in sub if isinstance(r.get(k), (int, float)) and np.isfinite(float(r[k]))]
            d[k] = float(np.mean(vals)) if vals else float("nan")
        for k in CNR_KEYS + ("cnr_y_med", "clip_y"):
            vals = [float(r[k]) for r in valid if isinstance(r.get(k), (int, float)) and np.isfinite(float(r[k]))]
            d[k] = float(np.mean(vals)) if vals else float("nan")
        out[v] = d
    return out


def summarize(rows: list[dict], out_dir: Path) -> None:
    agg = aggregate(rows)
    lines = ["| 版本 | 张数 | 有目标图数 | F_b(raw) | F_b(norm) | CNR(Y) | D_eff(Y) | CNR(CbCr) | D_eff(CbCr) | 亮度 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v, d in agg.items():
        def f(k):
            x = d.get(k, float("nan"))
            return f"{x:.3f}" if isinstance(x, float) and np.isfinite(x) else "-"
        lines.append(f"| {v} | {d['n']} | {d['n_obj_imgs']} | {f('f_raw')} | {f('f_norm')} | "
                     f"{f('cnr_y_mean')} | {f('d_eff_y')} | {f('cnr_c_mean')} | {f('d_eff_c')} | {f('brightness')} |")
    lines += ["", "> CNR/D_eff 只在「seg 检出了至少一个有效目标」的图上求平均（见`有目标图数`列），"
                  "无目标的图不当作 0 计入；F_b 在全部图上平均。", ""]
    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="证据指标：F_b + CNR/D_eff")
    ap.add_argument("--mode", choices=["pairs", "darkset"], required=True)
    ap.add_argument("--low", help="低照图目录（pairs 模式）")
    ap.add_argument("--high", help="正常光 GT 目录（pairs 模式）")
    ap.add_argument("--darkset", help="darkset 根目录（含 images/<version>/）")
    ap.add_argument("--versions", default="orig,dark,sice,edge",
                    help="darkset 的版本子目录名，逗号分隔")
    ap.add_argument("--out", default="demo_metrics/evidence")
    ap.add_argument("--conf", type=float, default=0.25, help="seg 置信度阈值")
    ap.add_argument("--tol", type=int, default=2, help="F_b 容差像素")
    ap.add_argument("--ring", type=int, default=20, help="CNR 背景环带宽度")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", action="store_true", help="seg 切片批量推理")
    ap.add_argument("--also-base", action="store_true",
                    help="pairs 模式额外跑一版原版基线（--preprocess none）")
    args = ap.parse_args()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / "_cache"

    if args.mode == "pairs":
        pairs = collect_pairs(Path(args.low), Path(args.high))
        if args.limit:
            pairs = pairs[: args.limit]
        refs = [(stem, hp) for stem, _, hp in pairs]
        enhance_folder(Path(args.low), cache / "enhanced", "auto")
        if args.also_base:
            enhance_folder(Path(args.low), cache / "enhanced_base", "none")
        masks_map = run_seg([hp for _, hp in refs], cache / "seg", args.conf, args.batch)
        rows = []
        for stem, lp, hp in pairs:
            ref = imread(hp)
            masks, cls, scores = ([], [], [])
            if stem in masks_map:
                masks, cls, scores = load_masks(masks_map[stem])
            ver_paths = [("low", lp), ("final", find_by_stem(cache / "enhanced", stem))]
            if args.also_base:
                ver_paths.insert(1, ("base", find_by_stem(cache / "enhanced_base", stem)))
            for ver, path in ver_paths:
                if path is None or not path.exists():
                    print(f"[跳过] {stem}/{ver}")
                    continue
                img = imread(path)
                if img.shape[:2] != ref.shape[:2]:
                    print(f"[warn] {stem}/{ver} 尺寸 {img.shape[:2]} != GT {ref.shape[:2]}，已 resize 到 GT 尺寸")
                    img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
                rows.append(metrics_row(stem, ver, img, ref, masks, cls, scores, args))
            print(f"  {stem}: obj={len(masks)} ok")
    else:
        ds = Path(args.darkset)
        versions = [v.strip() for v in args.versions.split(",") if v.strip()]
        img_dir = ds / "images"
        stems = sorted(p.stem for p in (img_dir / versions[0]).iterdir()
                       if p.suffix.lower() in IMG_EXT)
        if args.limit:
            stems = stems[: args.limit]
        refs = [img_dir / versions[0] / next(q.name for q in (img_dir / versions[0]).iterdir()
                                            if q.stem == s and q.suffix.lower() in IMG_EXT)
                for s in stems]
        masks_map = run_seg(refs, cache / "seg", args.conf, args.batch)
        rows = []
        for stem in stems:
            ref = imread(img_dir / versions[0] / next(
                q.name for q in (img_dir / versions[0]).iterdir()
                if q.stem == stem and q.suffix.lower() in IMG_EXT))
            masks, cls, scores = ([], [], [])
            if stem in masks_map:
                masks, cls, scores = load_masks(masks_map[stem])
            for ver in versions:
                vp = find_by_stem(img_dir / ver, stem)  # 兼容 xxx_enhanced.png
                if not vp or not vp.exists():
                    continue
                img = imread(vp)
                if img.shape[:2] != ref.shape[:2]:
                    print(f"[warn] {stem}/{ver} 尺寸 {img.shape[:2]} != GT {ref.shape[:2]}，已 resize 到 GT 尺寸")
                    img = cv2.resize(img, (ref.shape[1], ref.shape[0]))
                rows.append(metrics_row(stem, ver, img, ref, masks, cls, scores, args))
            print(f"  {stem}: obj={len(masks)} ok")

    csv_path = out_dir / "metrics_evidence.csv"
    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    (out_dir / "metrics_evidence.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {csv_path}")
    summarize(rows, out_dir)


if __name__ == "__main__":
    main()
