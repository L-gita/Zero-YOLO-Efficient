# -*- coding: utf-8 -*-
"""测试集色噪（ΔE00 口径）：低照原图 vs 原版基线 vs 官方权重。

输出：demo_metrics\_chroma_baseline\deltae_input_baseline.csv / .json
基线 = -m sice --preprocess none（SICE Epoch50 纯 DCE）；官方 = -m official（Epoch99）。
"""
import os, sys, json, csv
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import metrics_lib as ML  # noqa: E402


def imread(p):
    a = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise RuntimeError("read fail " + p)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def find_enh(d, stem):
    for ext in (".png", ".jpg"):
        p = os.path.join(d, stem + "_enhanced" + ext)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(d + " " + stem)


def main():
    bl = os.path.join(ROOT, "demo_metrics", "_bench_lit")
    rows = []

    def add(ds, variant, stem, path):
        img = imread(path)
        rows.append(dict(dataset=ds, variant=variant, stem=stem,
                         deltae=float(ML.chroma_noise_deltaE(img)),
                         old=float(ML.chroma_noise_global(img))))

    for ds, ddir, img_dir, exts in [
        ("eval15", "ev15", os.path.join(ROOT, "lol_test", "eval15", "low"), (".png",)),
        ("lime", "lime", os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "LIME"), (".bmp", ".png", ".jpg")),
        ("dicm", "dicm", os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code", "data", "test_data", "DICM"), (".jpg", ".png", ".jpeg", ".bmp")),
    ]:
        for f in sorted(os.listdir(img_dir)):
            if not f.lower().endswith(exts):
                continue
            s = os.path.splitext(f)[0]
            add(ds, "input", s, os.path.join(img_dir, f))
            add(ds, "sice", s, find_enh(os.path.join(bl, ddir, "sice"), s))
            add(ds, "official", s, find_enh(os.path.join(bl, ddir, "official"), s))

    out = os.path.join(ROOT, "demo_metrics", "_chroma_baseline")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "deltae_input_baseline.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "variant", "stem", "deltae", "old"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    agg = {}
    for k in sorted({(r["dataset"], r["variant"]) for r in rows}):
        v = np.array([r["deltae"] for r in rows if (r["dataset"], r["variant"]) == k])
        agg[f"{k[0]}|{k[1]}"] = {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std())}
    with open(os.path.join(out, "deltae_input_baseline.json"), "w", encoding="utf-8") as fh:
        json.dump(agg, fh, ensure_ascii=False, indent=1)
    for k, v in agg.items():
        print(f"{k:16s} n={v['n']:3d} mean={v['mean']:.3f} std={v['std']:.3f}")


if __name__ == "__main__":
    main()