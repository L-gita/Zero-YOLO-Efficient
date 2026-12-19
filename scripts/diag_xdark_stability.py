# -*- coding: utf-8 -*-
r"""xdark 稳定性测试 + 暗部马赛克残差诊断（2026-12-19）。

三步：
  A. 管线可复现性：同一批 xdark 输入，默认 CLI 跑两遍 → 逐文件 sha256 / 最大逐像素差。
  B. xdark 输入本身可复现性：make_xdark.py(--seed 0) 重新生成 → 与 _darkset5/images/xdark 比 sha256。
  C. 暗部马赛克残差：对 base / fuse(默认) / edge / edge_fuse 的 xdark 输出做平坦块/彩色块/台阶/块效应统计
     （flat_patch_stats / chroma_patch_stats / band_metrics / blockiness / artificial_edges / blob）。

输出：demo_metrics/_xdark_stab/{stability.json, mosaic.csv, mosaic_summary.json}
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402

PY = sys.executable
OUT = os.path.join(ROOT, "demo_metrics", "_xdark_stab")
XD = os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "xdark")
ORIG5 = os.path.join(ROOT, "demo_metrics", "_darkset5", "images", "orig")
ORIG4 = os.path.join(ROOT, "demo_metrics", "_darkset4", "images", "orig")
EF = os.path.join(ROOT, "demo_metrics", "_edge_fuse", "outputs", "xdark")


def sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def imread(p: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(p)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def part_a() -> dict:
    """默认管线两次运行是否逐字节一致。"""
    res = {}
    for tag in ("run1", "run2"):
        d = os.path.join(OUT, tag)
        if os.path.isdir(d):
            shutil.rmtree(d)
        t0 = time.time()
        cmd = [PY, os.path.join(ROOT, "enhance.py"), XD, "-o", d, "-m", "sice", "--preprocess", "auto"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        res[tag] = {"rc": r.returncode, "sec": round(time.time() - t0, 1),
                    "n": len([f for f in os.listdir(d) if "_enhanced" in f]) if os.path.isdir(d) else 0,
                    "log_tail": r.stdout[-300:]}
        print(f"[A] {tag} rc={r.returncode} n={res[tag]['n']} {res[tag]['sec']}s", flush=True)
    o1, o2 = os.path.join(OUT, "run1"), os.path.join(OUT, "run2")
    f1 = sorted(f for f in os.listdir(o1) if "_enhanced" in f)
    f2 = sorted(f for f in os.listdir(o2) if "_enhanced" in f)
    same = 0
    maxdiff = 0.0
    diffs = []
    for f in sorted(set(f1) & set(f2)):
        a, b = imread(os.path.join(o1, f)), imread(os.path.join(o2, f))
        d = float(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())
        maxdiff = max(maxdiff, d)
        if sha(os.path.join(o1, f)) == sha(os.path.join(o2, f)):
            same += 1
        else:
            diffs.append(f)
    res.update({"n_files": len(f1), "identical_sha256": same, "max_abs_diff": maxdiff,
                "differing": diffs[:10]})
    print(f"[A] identical {same}/{len(f1)} maxdiff {maxdiff}", flush=True)
    return res


def part_b() -> dict:
    """xdark 输入生成是否可复现。"""
    gd = os.path.join(OUT, "gen_xdark")
    if os.path.isdir(gd):
        shutil.rmtree(gd)
    src = ORIG4 if os.path.isdir(ORIG4) else ORIG5
    cmd = [PY, os.path.join(ROOT, "scripts", "make_xdark.py"), src, gd, "--scale", "0.039", "--noise", "1.5", "--seed", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    print("[B] make_xdark rc=", r.returncode, r.stdout[-200:], flush=True)
    # _darkset5/images/xdark 是 jpg 还是 png？
    exts = sorted(set(os.path.splitext(f)[1].lower() for f in os.listdir(XD)))
    same_ext = exts[0] if exts else ".jpg"
    src_files = sorted(f for f in os.listdir(gd) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    same = 0
    diff = []
    for f in src_files:
        a = os.path.join(gd, f)
        b = os.path.join(XD, f)
        if os.path.isfile(b) and sha(a) == sha(b):
            same += 1
        else:
            diff.append(f)
    print(f"[B] regen identical {same}/{len(src_files)} ext={exts} (target ext {same_ext})", flush=True)
    return {"regen_n": len(src_files), "identical": same, "diff": diff[:10],
            "xdark_ext": exts, "regen_cmd": cmd}


def dark_stats(u8: np.ndarray) -> dict:
    """暗部马赛克相关统计：平坦块 / 彩色块 / 台阶 / 块效应 / 伪边。"""
    fp = ML.flat_patch_stats(u8)
    cp = ML.chroma_patch_stats(u8)
    bj, nl = ML.band_metrics(u8)
    y = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    dm = float((y < 40).mean() * 100)
    return {
        "flat_max_patch_pct": fp["max_patch_pct"],
        "flat_total_patch_pct": fp["total_patch_pct"],
        "flat_n_patches": fp["n_patches"],
        "plateau_edge_pct": fp["plateau_edge_pct"],
        "chroma_patch_max_pct": cp["max_patch_pct"],
        "chroma_patch_total_pct": cp["total_patch_pct"],
        "chroma_patch_amp": cp["mean_patch_amp"],
        "band_jump": bj,
        "n_levels": nl,
        "blockiness": float(ML.blockiness(u8)),
        "pe_a": float(ML.artificial_edges(u8, 3.0, 1.0)),
        "pe_b": float(ML.artificial_edges(u8, 6.0, 3.0)),
        "blob": float(ML.colored_blob_share(u8)),
        "dark_area_pct": dm,
        "grain": float((y - cv2.GaussianBlur(y, (0, 0), 2.0)).std()),
        "brightness": float(y.mean()),
    }


def part_c() -> tuple[list[dict], dict]:
    """对 4 个变体的 xdark 输出 + 输入做暗部马赛克统计。"""
    variants = {
        "input": None,
        "base": os.path.join(EF, "base"),
        "edge": os.path.join(EF, "edge"),
        "fuse": os.path.join(EF, "fuse"),
        "edge_fuse": os.path.join(EF, "edge_fuse"),
    }
    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(XD) if f.lower().endswith((".jpg", ".png")))
    rows = []
    for v, d in variants.items():
        for s in stems:
            if v == "input":
                p = os.path.join(XD, s + ".jpg")
            else:
                p = os.path.join(d, s + "_enhanced.png")
            u8 = imread(p)
            st = dark_stats(u8)
            st.update({"variant": v, "image": s})
            rows.append(st)
        print(f"[C] {v} done {len(stems)}", flush=True)
    # 汇总
    summary = {}
    for v in variants:
        sub = [r for r in rows if r["variant"] == v]
        summary[v] = {k: round(float(np.mean([r[k] for r in sub])), 4) for k in sub[0] if k not in ("variant", "image")}
    return rows, summary


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    a = part_a()
    b = part_b()
    rows, summary = part_c()
    with open(os.path.join(OUT, "stability.json"), "w", encoding="utf-8") as fh:
        json.dump({"A_pipeline_determinism": a, "B_xdark_regen": b, "C_mosaic_summary": summary}, fh, ensure_ascii=False, indent=1)
    import csv
    with open(os.path.join(OUT, "mosaic.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("\n=== C summary ===")
    for v, s in summary.items():
        print(v, {k: s[k] for k in ("brightness", "chroma_patch_max_pct", "chroma_patch_total_pct", "flat_max_patch_pct",
                                    "flat_total_patch_pct", "plateau_edge_pct", "band_jump", "n_levels", "blockiness",
                                    "pe_a", "pe_b", "blob", "dark_area_pct", "grain")})
    print("[ok]", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
