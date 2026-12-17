# -*- coding: utf-8 -*-
r"""Y 阈值下移实验：tile8 门控（A=暗占比、B=增益>8×）下，把"暗"的界定从 Y<12 下移到 Y<8 / Y<5，
看常规图覆盖率/伤害是否进一步下降、近黑图收益是否保留；并保存 126_3_ 与两轮手机图的实际输出。
"""
import os, sys, json, csv, time
from collections import OrderedDict
import numpy as np, cv2
from PIL import Image
ROOT = r"C:\Users\12983\Documents\repro"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import enhance as EN, metrics_lib as ML, exp_unified_ablation as UA, exp_tile_gate as TG
P = EN.pp
OUT = os.path.join(ROOT, "demo_metrics", "_tile_y_thr")
os.makedirs(os.path.join(OUT, "seg_inputs", "case2"), exist_ok=True)
os.makedirs(os.path.join(OUT, "seg_inputs", "xdark"), exist_ok=True)
os.makedirs(os.path.join(OUT, "visual", "126_3_"), exist_ok=True)
os.makedirs(os.path.join(OUT, "visual", "case1"), exist_ok=True)
os.makedirs(os.path.join(OUT, "visual", "case2"), exist_ok=True)

# (name, dark_thr, l0, l1)
CFGS = [("y12", 12.0, 3.0, 12.0), ("y8", 8.0, 2.0, 8.0), ("y5", 5.0, 2.0, 5.0), ("y5b", 5.0, 1.0, 5.0)]
GRID = 8
GAIN_THR = 8.0
DARK_FRAC = 0.80


def ldg_cfg(u8, im, l0, l1):
    return P.quantize8(P.limit_dark_gain(u8, im, l0=l0, l1=l1, gamma=0.45, strength=0.8,
                                         smooth_radius=8, gain_cap=8.0))


def make_cfg_outputs(im, cn_in, u8_dce):
    reg = UA.apply_post(u8_dce, im, cn_in, ["regchroma"])
    y_in, y_dce = TG._y601(im), TG._y601(u8_dce)
    out = OrderedDict()
    out["base"] = (u8_dce.copy(), {})
    out["reg"] = (reg.copy(), {})
    out["ldg"] = (ldg_cfg(reg, im, 3.0, 12.0), {})
    for name, dthr, l0, l1 in CFGS:
        ldg = ldg_cfg(reg, im, l0, l1)
        w, info = TG.tile_gate_mask(y_in, y_dce, grid=GRID, dark_thr=dthr,
                                    dark_frac=DARK_FRAC, gain_thr=GAIN_THR)
        blend = w[..., None] * ldg.astype(np.float32) + (1.0 - w[..., None]) * reg.astype(np.float32)
        out[name] = (P.quantize8(blend), info)
    return out


def main():
    t0 = time.time()
    print("[load] sice net ...", flush=True)
    net = EN.get_net(EN.MODELS["sice"])
    ds_list = UA.build_datasets()
    rows, covs = [], []
    for ds in ds_list:
        name = ds["name"]
        for key, inp, refp, mkp in ds["items"]:
            im = UA.imread(inp)
            ref = UA.imread(refp) if refp else None
            masks = None
            if mkp and os.path.isfile(mkp):
                masks = [np.asarray(v) > 0 for v in np.load(mkp)["masks"]]
            cn_in = float(P.estimate_chroma_noise(im))
            pil = Image.fromarray(im)
            img_out, _ = EN.enhance_image(net, pil, False, return_float=False)
            u8_dce = np.asarray(img_out).copy()
            outs = make_cfg_outputs(im, cn_in, u8_dce)
            for vname, (u8, info) in outs.items():
                m = UA.make_metrics(u8, ref, masks)
                rows.append(OrderedDict([("dataset", name), ("variant", vname), ("image", key),
                                         ("in_brightness", float(ML.brightness(im))), ("in_chroma_noise", cn_in)] + list(m.items())))
                if vname not in ("base", "reg", "ldg"):
                    covs.append(OrderedDict([("dataset", name), ("variant", vname), ("image", key),
                                             ("n_sel", info.get("n_tiles_selected", 0)), ("sel_area", round(float(info.get("sel_area_ratio", 0.0)), 4))]))
                if name == "case2" and vname in ("y12", "y8", "y5", "y5b"):
                    UA.imwrite(os.path.join(OUT, "seg_inputs", "case2", f"{vname}__{key}.png"), u8)
                    UA.imwrite(os.path.join(OUT, "visual", "case2", f"{key}__{vname}.png"), u8)
                if name == "xdark" and vname in ("y12", "y8", "y5", "y5b"):
                    UA.imwrite(os.path.join(OUT, "seg_inputs", "xdark", f"{vname}__{key}.jpg"), u8)
                if name == "case2" and vname in ("base", "reg", "ldg"):
                    UA.imwrite(os.path.join(OUT, "visual", "case2", f"{key}__{vname}.png"), u8)
            print(f"[{name}] {key} ok ({time.time()-t0:.0f}s)", flush=True)

    # ---- 额外：126_3_ 与 case1 可视化（不参与汇总指标）----
    extra = []
    lib126 = os.path.join(ROOT, "低照图库", "01_真实拍摄_ZeroDCEpp", "126_3_.png")
    extra.append(("126", "126_3_", lib126, None, os.path.join(OUT, "visual", "126_3_")))
    c1 = os.path.join(ROOT, "demo_phone", "case1")
    ref1 = os.path.join(ROOT, "_archive", "artifacts_20261213", "demo_phone", "case1", "reference.png")
    for k in ("single", "mf5"):
        p = os.path.join(c1, k + "_8bit.png")
        if os.path.isfile(p):
            extra.append(("case1", k, p, ref1 if os.path.isfile(ref1) else None, os.path.join(OUT, "visual", "case1")))
    for tag, key, inp, refp, vdir in extra:
        im = UA.imread(inp)
        ref = UA.imread(refp) if refp else None
        cn_in = float(P.estimate_chroma_noise(im))
        img_out, _ = EN.enhance_image(net, Image.fromarray(im), False, return_float=False)
        u8_dce = np.asarray(img_out).copy()
        outs = make_cfg_outputs(im, cn_in, u8_dce)
        for vname, (u8, info) in outs.items():
            UA.imwrite(os.path.join(vdir, f"{key}__{vname}.png"), u8)
            m = UA.make_metrics(u8, ref, None)
            rows.append(OrderedDict([("dataset", "extra_" + tag), ("variant", vname), ("image", key),
                                     ("in_brightness", float(ML.brightness(im))), ("in_chroma_noise", cn_in)] + list(m.items())))
        print(f"[extra] {tag}/{key} ok ({time.time()-t0:.0f}s)", flush=True)

    # CSV
    with open(os.path.join(OUT, "ythr_metrics.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); [w.writerow(r) for r in rows]
    with open(os.path.join(OUT, "ythr_coverage.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(covs[0].keys())); w.writeheader(); [w.writerow(r) for r in covs]
    import statistics as st
    agg = {"_config": {"grid": GRID, "gain_thr": GAIN_THR, "dark_frac": DARK_FRAC,
                       "cfgs": {n: dict(dark_thr=d, l0=a, l1=b) for n, d, a, b in CFGS}},
           "coverage": {}}
    for dn in sorted({r["dataset"] for r in rows}):
        agg[dn] = {}
        for vn in ["base", "reg", "ldg", "y12", "y8", "y5", "y5b"]:
            sr = [r for r in rows if r["dataset"] == dn and r["variant"] == vn]
            if not sr: continue
            cols = [c for c in rows[0] if c not in ("dataset", "variant", "image", "in_brightness", "in_chroma_noise")]
            agg[dn][vn] = {c: (round(float(st.mean([r[c] for r in sr])), 5) if all(r.get(c) is not None for r in sr) else None) for c in cols}
        c0 = [c for c in covs if c["dataset"] == dn]
        agg["coverage"][dn] = {vn: round(float(st.mean([float(c["sel_area"]) for c in c0 if c["variant"] == vn])), 3) for vn in ["y12", "y8", "y5", "y5b"]}
    json.dump(agg, open(os.path.join(OUT, "ythr_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("[ok] done", flush=True)


if __name__ == "__main__":
    main()