# -*- coding: utf-8 -*-
r"""指标代码正确性审计：用"已知答案"的合成图逐个检验可疑点。

在修复前运行应看到 FAIL；修复后应全部 PASS。
用法：python scripts\audit_metrics_correctness.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics_lib as ML  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


def chk(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    print(("  [PASS] " if cond else "  [FAIL] ") + name + ("" if cond else f"   <- {detail}"))


def main() -> int:
    print("=" * 78)
    print("指标实现审计（合成图，已知答案）")
    print("=" * 78)

    # ---------------- 1. 伪边缘：必须两个方向都统计 ----------------
    print("\n[1] 伪边缘 artificial_edges 是否同时统计水平/垂直边界")
    # 构造"亮度相同、色度不同"的两块：在 YCrCb 空间直接给定，再转回 RGB
    def luma_of(rgb):
        r, g, b = [int(v) for v in rgb]
        return 0.299 * r + 0.587 * g + 0.114 * b

    cand = None
    for r in range(40, 220, 2):
        for g in range(40, 220, 2):
            for b in range(40, 220, 2):
                if abs(luma_of((r, g, b)) - 128.0) < 0.6:
                    cand = (r, g, b)
                    break
            if cand:
                break
        if cand:
            break
    assert cand is not None
    # 左右（色度沿 x 变化）与上下（色度沿 y 变化）
    img_x = np.full((120, 120, 3), 128, np.uint8)
    img_x[:, 60:] = cand
    img_y = np.full((120, 120, 3), 128, np.uint8)
    img_y[60:, :] = cand
    ex = ML.artificial_edges(img_x, dc=3.0, dy=2.0)
    ey = ML.artificial_edges(img_y, dc=3.0, dy=2.0)
    chk("左右色度台阶被统计", ex > 0.5, f"got {ex:.2f}")
    chk("上下色度台阶被统计（修复前会漏）", ey > 0.5, f"got {ey:.2f}")
    chk("两个方向幅度接近", abs(ex - ey) / max(ex, ey, 1e-9) < 0.35, f"{ex:.2f} vs {ey:.2f}")

    # ---------------- 2. 块效应：两个方向都要能识别 8px 网格 ----------------
    print("\n[2] blockiness 是否在垂直/水平两个方向都能识别 8px 网格")
    grid_x = np.full((128, 128, 3), 100, np.uint8)   # 竖线（列 7,15,... 暗）
    grid_x[:, 7::8] = 60
    grid_y = np.full((128, 128, 3), 100, np.uint8)   # 横线（行 7,15,... 暗）
    grid_y[7::8, :] = 60
    bx, by = ML.blockiness(grid_x), ML.blockiness(grid_y)
    chk("竖线网格 blockiness > 1.5", bx > 1.5, f"got {bx:.2f}")
    chk("横线网格 blockiness > 1.5（修复前会漏）", by > 1.5, f"got {by:.2f}")
    flat = np.full((128, 128, 3), 128, np.uint8)
    chk("纯色图 blockiness ≈ 1", abs(ML.blockiness(flat) - 1.0) < 1e-6, f"{ML.blockiness(flat)}")

    # ---------------- 3. 色度 CNR：同幅度不同色相必须可分 ----------------
    print("\n[3] CNR(chroma) 是否区分'幅度相同、色相不同'的目标")
    base = np.full((240, 320, 3), 128, np.uint8)
    mask = np.zeros((240, 320), bool)
    mask[80:160, 120:200] = True
    # 背景中性；目标：色度幅度 30，但在色相上与背景不同（背景幅度为 0，则必分）
    img_hue = base.copy()
    img_hue[mask] = [200, 128, 128]        # 偏红：Cb/Cr 有明显方向
    c_hue = ML.cnr_masks(img_hue, [mask], chroma=True)["cnr_mean"]
    chk("色度目标 vs 中性背景：CNR 明显 >1", c_hue > 1.0, f"got {c_hue:.2f}")

    img_a = base.copy()
    img_a[mask] = [170, 100, 100]
    img_b = base.copy()
    img_b[mask] = [100, 100, 170]
    ca = ML.cnr_masks(img_a, [mask], chroma=True)["cnr_mean"]
    cb = ML.cnr_masks(img_b, [mask], chroma=True)["cnr_mean"]
    chk("两种不同色相目标都应 >1（幅度法会被骗）", ca > 1.0 and cb > 1.0, f"{ca:.2f} / {cb:.2f}")

    # ---------------- 4. 无目标图：CNR 不能算 0 参与平均 ----------------
    print("\n[4] 无有效目标时 cnr_masks 的返回是否可被平均逻辑正确排除")
    empty = ML.cnr_masks(np.full((64, 64, 3), 128, np.uint8), [np.zeros((64, 64), bool)])
    chk("空掩码返回 n==0", empty["n"] == 0, str(empty))
    tiny = np.zeros((64, 64), bool)
    tiny[0:3, 0:3] = True
    tiny_r = ML.cnr_masks(np.full((64, 64, 3), 128, np.uint8), [tiny])
    chk("过小掩码被拒绝(n==0)", tiny_r["n"] == 0, str(tiny_r))

    # ---------------- 5. 平坦区色噪：与全局版同口径（std） ----------------
    print("\n[5] chroma_noise_flat / global 口径一致性")
    rng = np.random.default_rng(7)
    flat_img = np.full((256, 256, 3), 90, np.uint8)
    noisy = np.clip(flat_img.astype(np.int16) + rng.normal(0, 6, flat_img.shape), 0, 255).astype(np.uint8)
    g = ML.chroma_noise_global(noisy)
    f = ML.chroma_noise_flat(noisy, noisy)[0]
    chk("全局版与平坦版都在合理量级 (0.1~20)", 0.1 < g < 20 and 0.1 < f < 20, f"g={g:.2f} f={f:.2f}")
    chk("两者差异 < 3 倍（同口径）", max(g, f) / max(min(g, f), 1e-6) < 3.0, f"g={g:.2f} f={f:.2f}")

    # ---------------- 6. F_b：退化情形与不变量 ----------------
    print("\n[6] F_b 退化与不变量")
    img = cv2.GaussianBlur(rng.integers(0, 255, (160, 200, 3), np.uint8), (5, 5), 0)
    chk("同图 F_b==1", abs(ML.boundary_f(img, img)["f"] - 1.0) < 1e-9, "")
    black = np.zeros_like(img)
    r = ML.boundary_f(black, img)
    chk("全黑预测 F_b==0 且 p==0", r["f"] == 0.0 and r["p"] == 0.0, str(r))
    empty_ref = ML.boundary_f(img, black)
    chk("空参考时不返回 NaN（避免污染平均）", np.isfinite(empty_ref["f"]), str(empty_ref))
    bright = np.clip(img.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)
    fn = ML.boundary_f(bright, img, normalize=True)["f"]
    chk("F_b(norm) 对线性亮度缩放接近不变", fn > 0.85, f"got {fn:.3f}")

    # ---------------- 7. CNR：亮度噪声 4 倍 → CNR 约 1/4 ----------------
    print("\n[7] CNR 对噪声的标定")
    base = np.full((240, 320, 3), 30, np.uint8)
    m2 = np.zeros((240, 320), bool)
    m2[80:160, 120:200] = True
    base[m2] = 110
    lo_n = np.clip(base.astype(np.int16) + rng.normal(0, 5, base.shape), 0, 255).astype(np.uint8)
    hi_n = np.clip(base.astype(np.int16) + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8)
    c_lo = ML.cnr_masks(lo_n, [m2])["cnr_mean"]
    c_hi = ML.cnr_masks(hi_n, [m2])["cnr_mean"]
    chk("噪声×4 → CNR 约 ÷4", 2.8 < c_lo / max(c_hi, 1e-6) < 5.2, f"{c_lo:.2f}/{c_hi:.2f}")

    # ---------------- 8. 汇总：空目标图必须从 CNR 平均里剔除 ----------------
    print("\n[8] 汇总函数是否排除 n_valid_obj==0 的图")
    rows = [
        dict(image="a", version="v", f_raw=0.5, f_norm=0.5, cnr_y_mean=2.0, d_eff_y=2.0,
             cnr_c_mean=2.0, d_eff_c=2.0, brightness=50, n_valid_obj=1),
        dict(image="b", version="v", f_raw=0.4, f_norm=0.4, cnr_y_mean=0.0, d_eff_y=0.0,
             cnr_c_mean=0.0, d_eff_c=0.0, brightness=60, n_valid_obj=0),
    ]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metric_evidence as ME  # noqa: E402
    agg = ME.aggregate(rows) if hasattr(ME, "aggregate") else None
    chk("metric_evidence 提供 aggregate()（修复后新增）", agg is not None, "缺少 aggregate()")
    if agg:
        chk("CNR(Y) 均值 = 2.0（剔除空目标）", abs(agg["v"]["cnr_y_mean"] - 2.0) < 1e-9, str(agg["v"]))
        chk("记录有效目标图数 n_obj_imgs=1", agg["v"].get("n_obj_imgs") == 1, str(agg["v"]))

    # ---------------- 9. 配对比较：缺一张时不能错位 ----------------
    print("\n[9] compare_base_final 配对逻辑（缺图不错位）")
    import compare_base_final as CB  # noqa: E402
    chk("提供 align() 对齐函数（修复后新增）", hasattr(CB, "align"), "缺少 align()")
    if hasattr(CB, "align"):
        data = {("a", "A"): 1.0, ("b", "A"): 2.0, ("c", "A"): 3.0,
                ("a", "B"): 1.5, ("c", "B"): 3.5}
        al = CB.align(data, "A", "B")
        chk("对齐后只剩共同图像 a,c", [k[0] for k in al] == ["a", "c"], str([k[0] for k in al]))
        chk("对齐后 a: 1.0→1.5, c: 3.0→3.5", al[0][1:] == (1.0, 1.5) and al[1][1:] == (3.0, 3.5), str(al))

    # ---------------- 10. 端到端：与增强一致、可复现 ----------------
    print("\n[10] 指标可复现性：同一图跑两次结果一致")
    once = ML.measure_all(noisy, noisy)
    twice = ML.measure_all(noisy, noisy)

    def _same(a, b):
        fa, fb = float(a), float(b)
        if np.isnan(fa) and np.isnan(fb):
            return True
        return fa == fb

    same = all(_same(once[k], twice[k]) for k in once)
    chk("measure_all 幂等（NaN 视为相同）", same, "")

    print()
    fails = [r for r in RESULTS if not r[1]]
    print("=" * 78)
    print(f"共 {len(RESULTS)} 项，失败 {len(fails)} 项")
    for n, _, d in fails:
        print(f"  [FAIL] {n}  {d}")
    print("=" * 78)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
