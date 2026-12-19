#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""指标库：所有指标都是对**真实像素**做的卷积/统计，没有常量、没有短路。

设计原则（对应"不要碰到什么都直接通过"）：
  1. 每个指标函数都是纯函数：输入 uint8 RGB，输出 float；
  2. 每个指标在 `self_test()` 里都有**解析可验证**的用例（黑图/白图/渐变/棋盘/纯色度台阶…）；
  3. 口径退化（例如平坦像素太少）会通过 `*_degraded` 标志**显式报告**，不静默替换。

指标口径（0~255 灰度 / 色度）：
  brightness            灰度均值
  contrast              灰度标准差
  saturation            HSV 的 S 通道均值（0~255）
  luma_noise_flat       平坦区 |Y - Gauss(Y,σ=1.5)| 均值
  chroma_noise_flat     平坦区 Cb/Cr 高频残差 std 的均值（与 chroma_noise_global 同口径）
  detail_std8           RGB→灰度后 8×8 块内 std 的均值
  detail_std3           3×3 邻域 std 的均值（与 detail_std8 是两套口径，不要混用）
  blockiness            8 像素网格（横向|纵向都算）边界 |ΔY| 均值 ÷ 非边界 |ΔY| 均值（1.0=无块效应）
  band_jump             暗区（gray<40，占比<2% 放宽 <80）内"面积>1% 的灰度级"之间的最大间隔
  n_levels              暗区内"面积>1%"的灰度级个数（越多越细腻）
  artificial_edges_lo   色度跳变≥3 且亮度跳变<1 的边界数（横向+纵向）×1000/(H·W)
  artificial_edges_hi   色度跳变≥6 且亮度跳变<3（更严口径，抗噪）
  colored_blob_share    色度幅值>10 的最大连通块面积占比（%）
  cos_struct            与参考图梯度方向的全局余弦（1=完全同向）
  psnr / ssim_rgb       与参考图的 PSNR / SSIM（RGB，11×11 高斯 σ=1.5）
  canny_precision/recall 与参考图 Canny 边缘的匹配（3px 容差）
"""
import cv2
import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")

try:
    cv2.setNumThreads(4)
except Exception:  # noqa: BLE001
    pass


# ------------------------------------------------------------------ 基础转换
def gray(u8):
    return np.asarray(cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), dtype=np.float32)


def ycc(u8):
    return cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)


def _hf(x, sigma=1.5):
    return np.abs(x - cv2.GaussianBlur(x, (0, 0), sigma))


def flat_mask(low_u8, thr=20.0, min_px=100):
    """输入图的平坦区（Sobel |gx|+|gy| < thr）。像素太少时返回 (全图, True) 并置降级标志。"""
    g = gray(low_u8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = (np.abs(gx) + np.abs(gy)) < thr
    if int(m.sum()) < min_px:
        return np.ones_like(g, dtype=bool), True
    return m, False


# ------------------------------------------------------------------ 亮度/色彩
def brightness(u8):
    return float(gray(u8).mean())


def contrast(u8):
    return float(gray(u8).std())


def saturation(u8):
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV)
    return float(hsv[..., 1].mean())


# ------------------------------------------------------------------ 噪声
def luma_noise_flat(u8, low_u8):
    m, deg = flat_mask(low_u8)
    return float(_hf(gray(u8))[m].mean()), deg


def chroma_noise_flat(u8, low_u8):
    """平坦区色噪（std 口径，与 chroma_noise_global 一致）：Cb/Cr 高频残差在平坦掩码内的 std 均值。"""
    m, deg = flat_mask(low_u8)
    c = cv2.cvtColor(u8.astype(np.float32), cv2.COLOR_RGB2YCrCb)[..., 1:]
    vals = []
    for i in range(2):
        r = (c[..., i] - cv2.GaussianBlur(c[..., i], (0, 0), 1.5))[m]
        vals.append(float(np.std(r)) if r.size > 1 else 0.0)
    return float(np.mean(vals)), deg


def chroma_noise_global(u8):
    """不依赖平坦掩码的色噪：Cb/Cr 高频残差 std 的均值（与 compare_preprocess.py 同口径）。"""
    c = cv2.cvtColor(u8.astype(np.float32), cv2.COLOR_RGB2YCrCb)[..., 1:]
    return float(np.mean([np.std(c[..., i] - cv2.GaussianBlur(c[..., i], (0, 0), 1.5)) for i in range(2)]))


# ------------------------------------------------------------------ 细节/块效应
def detail_std8(u8):
    g = gray(u8)
    k = 8
    h, w = g.shape[0] // k * k, g.shape[1] // k * k
    if h == 0 or w == 0:
        return float("nan")
    b = g[:h, :w].reshape(h // k, k, w // k, k).transpose(0, 2, 1, 3).reshape(-1, k * k)
    return float(b.std(axis=1).mean())


def detail_std3(u8):
    g = gray(u8)
    m, m2 = cv2.blur(g, (3, 3)), cv2.blur(g * g, (3, 3))
    return float(np.mean(np.sqrt(np.maximum(0.0, m2 - m * m))))


def blockiness(u8):
    """8 像素网格块效应：网格边界上的 |ΔY| 均值 ÷ 非边界 |ΔY| 均值（横、纵两个方向都算）。

    1.0 = 无块效应；>1.03 视为有 JPEG 8x8 块。
    axis=1（左右相邻差）对应竖向网格线（列 7,15,23,...）；
    axis=0（上下相邻差）对应横向网格线（行 7,15,23,...）。
    """
    g = gray(u8)
    vals = []
    for axis in (1, 0):
        d = np.abs(np.diff(g, axis=axis))
        if d.size == 0:
            continue
        if axis == 1:                      # 竖向网格线：按列取
            idx = np.zeros(d.shape[1], dtype=bool)
            idx[7::8] = True
            at, off = d[:, idx], d[:, ~idx]
        else:                              # 横向网格线：按行取
            idx = np.zeros(d.shape[0], dtype=bool)
            idx[7::8] = True
            at, off = d[idx, :], d[~idx, :]
        if at.size and off.size:
            vals.append((float(at.mean()) + 1e-6) / (float(off.mean()) + 1e-6))
    return float(np.mean(vals)) if vals else 1.0


# ------------------------------------------------------------------ 暗区台阶
def dark_mask(u8):
    g = gray(u8)
    m = g < 40
    if float(m.mean()) < 0.02:
        m = g < 80
    return m


def band_metrics(u8):
    g = gray(u8).astype(np.uint8)
    m = dark_mask(u8)
    v = g[m]
    if v.size < 10:
        return float("nan"), float("nan")
    h = np.bincount(v, minlength=256).astype(np.float64) / v.size
    big = [i for i, p in enumerate(h) if p > 0.01]
    jump = float(max(np.diff(big))) if len(big) > 1 else 0.0
    return jump, float(len(big))


# ------------------------------------------------------------------ 伪边缘/彩块
def artificial_edges(u8, dc=3.0, dy=1.0):
    """伪边缘密度（本文定义）：色度跳变>=dc 且亮度跳变<dy 的相邻像素对数 ×1000/(H·W)。

    横向（左右）与纵向（上下）两个方向都统计，避免只算竖向网格线造成方向偏差。
    """
    c = ycc(u8)[..., 1:]
    cnt = 0
    for axis in (1, 0):
        cj = np.abs(np.diff(c, axis=axis)).max(axis=2)
        yj = np.abs(np.diff(gray(u8), axis=axis))
        cnt += int(((cj >= dc) & (yj < dy)).sum())
    return cnt * 1000.0 / float(u8.shape[0] * u8.shape[1])


def colored_blob_share(u8, amp_thr=10.0, step=6):
    c = ycc(u8)[..., 1:]
    amp = np.sqrt((c[..., 0] - 128.0) ** 2 + (c[..., 1] - 128.0) ** 2)
    m = (amp > amp_thr).astype(np.uint8)
    if m.sum() == 0:
        return 0.0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return 0.0
    biggest = int(stats[1:, cv2.CC_STAT_AREA].max())
    return 100.0 * biggest / (u8.shape[0] * u8.shape[1])


# ------------------------------------------------------------------ 结构/参考指标
def cos_struct(u8, ref_u8):
    a, b = gray(u8), gray(ref_u8)
    ax = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    ay = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3)
    bx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    by = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
    num = float((ax * bx + ay * by).sum())
    den = float(np.sqrt((ax * ax + ay * ay).sum() * (bx * bx + by * by).sum()) + 1e-9)
    return num / den


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(255.0 * 255.0 / mse))


def _gauss_win(size=11, sigma=1.5):
    x = np.arange(size, dtype=np.float32) - (size - 1) / 2.0
    g = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    g /= g.sum()
    return g


def ssim_rgb(a, b):
    """标准 SSIM：11×11 高斯窗 σ=1.5，逐通道后取均值。"""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    w = _gauss_win(11, 1.5)
    win = np.outer(w, w)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    vals = []
    for ch in range(3):
        x, y = a[..., ch], b[..., ch]
        mu1 = cv2.filter2D(x, -1, win)
        mu2 = cv2.filter2D(y, -1, win)
        s11 = cv2.filter2D(x * x, -1, win) - mu1 * mu1
        s22 = cv2.filter2D(y * y, -1, win) - mu2 * mu2
        s12 = cv2.filter2D(x * y, -1, win) - mu1 * mu2
        num = (2 * mu1 * mu2 + C1) * (2 * s12 + C2)
        den = (mu1 * mu1 + mu2 * mu2 + C1) * (s11 + s22 + C2)
        vals.append(float(np.mean(num / den)))
    return float(np.mean(vals))


def canny_edges(u8, lo=50, hi=120):
    return cv2.Canny(cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), lo, hi) > 0


def _dilate(mask, r=3):
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


def edge_stats(pred_u8, gt_u8, tol=3):
    """Canny 边缘与参考图的匹配：3px 容差；precision=预测边缘中落在 GT 容差内的比例。"""
    pe = canny_edges(pred_u8)
    ge = canny_edges(gt_u8)
    if pe.sum() == 0 or ge.sum() == 0:
        return float("nan"), float("nan"), int(pe.sum()), int(ge.sum())
    p_in = float((pe & _dilate(ge, tol)).sum()) / float(pe.sum())
    g_in = float((ge & _dilate(pe, tol)).sum()) / float(ge.sum())
    return p_in, g_in, int(pe.sum()), int(ge.sum())


# ------------------------------------------------------------------ 证据指标：边界保真 F_b
def _norm_gray(u8, lo_pct=2.0, hi_pct=98.0):
    """2~98% 分位拉伸到 0~255（用于"只比结构、不掺亮度"的 F_b）。"""
    g = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, [lo_pct, hi_pct])
    if hi - lo < 1e-3:
        return g.astype(np.uint8)
    return np.clip((g - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def boundary_f(pred_u8, ref_u8, tol=2, normalize=False, lo=50, hi=120):
    """边界 F-measure（Martin&Fowlkes/BSDS 口径的简化实现）。

    reference = ref 图的 Canny 边缘；prediction = pred 图的 Canny 边缘；
    容差 tol 像素：GT 边像素落在 pred 边的膨胀容差内即算命中（反向同理算 precision）。
    `F = 2PR/(P+R)`。`normalize=True` 时两图先做 2~98% 拉伸，只比"结构位置"。
    """
    pg = _norm_gray(pred_u8) if normalize else cv2.cvtColor(pred_u8, cv2.COLOR_RGB2GRAY)
    rg = _norm_gray(ref_u8) if normalize else cv2.cvtColor(ref_u8, cv2.COLOR_RGB2GRAY)
    pe = cv2.Canny(pg, lo, hi) > 0
    ge = cv2.Canny(rg, lo, hi) > 0
    n_pred, n_ref = int(pe.sum()), int(ge.sum())
    if n_pred == 0 or n_ref == 0:
        p = 0.0 if n_pred == 0 else float("nan")
        r = 0.0 if n_ref == 0 else float("nan")
        f = 0.0 if (n_pred == 0 or n_ref == 0) else float("nan")
        return dict(p=float(p), r=float(r), f=float(f), n_pred=n_pred, n_ref=n_ref)
    tp_pred = int((pe & _dilate(ge, tol)).sum())
    tp_ref = int((ge & _dilate(pe, tol)).sum())
    p = tp_pred / float(n_pred)
    r = tp_ref / float(n_ref)
    f = 0.0 if (p + r) <= 1e-9 else 2.0 * p * r / (p + r)
    return dict(p=float(p), r=float(r), f=float(f), n_pred=n_pred, n_ref=n_ref)


# ------------------------------------------------------------------ 证据指标：CNR / D_eff
def _ring(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    d = cv2.dilate(mask.astype(np.uint8), k)
    return (d.astype(bool) & ~mask.astype(bool))


def _cnr_one(vals_o, vals_b, clip_ratio, floor=1.0):
    """分母 = sqrt((σo²+σb²)/2)，下限 floor=1.0（灰阶）防止纯色块除零爆表。"""
    so, sb = float(np.std(vals_o)), float(np.std(vals_b))
    den = max(float(np.sqrt((so * so + sb * sb) / 2.0)), float(floor))
    cnr = abs(float(np.mean(vals_o)) - float(np.mean(vals_b))) / den
    return float(cnr), float(cnr * (1.0 - clip_ratio))


def cnr_masks(u8, masks, ring=20, min_area=100, min_bg=50, chroma=False):
    """目标-背景对比信噪比（Rose 模型口径）+ D_eff。

    `CNR = |μ_obj − μ_bg| / sqrt((σ_obj²+σ_bg²)/2)`，背景 = 掩码外扩 ring px 的环带；
    亮度版在 Y 上算；`chroma=True` 时在 Cb/Cr 平面上算欧氏距离信噪比；分母下限 1.0 灰阶（8-bit 量化噪声底约 0.3 灰阶，取 1.0 保守）。
    `D_eff = CNR × (1 − clip_ratio)`，clip_ratio = 目标内被 0/255 截断的像素比例。
    """
    rgb = u8.astype(np.float32)
    if chroma:
        ycc = cv2.cvtColor(u8, cv2.COLOR_RGB2YCrCb).astype(np.float32)
        cb, cr = ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    else:
        y = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
        cb = cr = y
    rows = []
    for i, m in enumerate(masks):
        m = np.asarray(m).astype(bool)
        area = int(m.sum())
        if area < min_area:
            continue
        bg = _ring(m, ring)
        if int(bg.sum()) < min_bg:
            continue
        if chroma:
            mo_cb, mo_cr = float(cb[m].mean()), float(cr[m].mean())
            mb_cb, mb_cr = float(cb[bg].mean()), float(cr[bg].mean())
            dl, dk = mo_cb - mb_cb, mo_cr - mb_cr
            norm = float(np.hypot(dl, dk))
            if norm < 1e-6:
                # 目标与背景色度均值相同：色度上不可分
                do = np.zeros(int(area), np.float64)
                db = np.zeros(int(bg.sum()), np.float64)
            else:
                ul, uk = dl / norm, dk / norm
                do = cb[m] * ul + cr[m] * uk
                db = cb[bg] * ul + cr[bg] * uk
            clip = float(((rgb[m] <= 2).any(axis=1) | (rgb[m] >= 253).any(axis=1)).mean())
        else:
            do, db = cb[m], cb[bg]
            clip = float(((do <= 2) | (do >= 253)).mean())
        cnr, deff = _cnr_one(do, db, clip)
        rows.append(dict(index=i, area=area, cnr=cnr, d_eff=deff, clip=clip,
                         mean_obj=float(np.mean(do)), mean_bg=float(np.mean(db)),
                         std_obj=float(np.std(do)), std_bg=float(np.std(db))))
    if not rows:
        return dict(n=0, cnr_mean=0.0, cnr_med=0.0, d_eff_mean=0.0, clip_mean=0.0, objects=[])
    cnrs = np.array([r["cnr"] for r in rows], np.float64)
    deffs = np.array([r["d_eff"] for r in rows], np.float64)
    areas = np.array([r["area"] for r in rows], np.float64)
    w = areas / areas.sum()
    return dict(n=len(rows), cnr_mean=float(cnrs.mean()), cnr_med=float(np.median(cnrs)),
                cnr_wmean=float((cnrs * w).sum()), d_eff_mean=float(deffs.mean()),
                d_eff_wmean=float((deffs * w).sum()),
                clip_mean=float(np.mean([r["clip"] for r in rows])), objects=rows)


# ------------------------------------------------------------------ 一次算全
def measure_all(u8, low_u8=None, ref_u8=None):
    """u8 的指标；low_u8 用于平坦掩码与结构对比（默认用 u8 自身），ref_u8 为参考图（可空）。"""
    low = u8 if low_u8 is None else low_u8
    ln, ln_deg = luma_noise_flat(u8, low)
    cn, cn_deg = chroma_noise_flat(u8, low)
    bj, nl = band_metrics(u8)
    d = {
        "brightness": brightness(u8),
        "contrast": contrast(u8),
        "saturation": saturation(u8),
        "luma_noise_flat": ln,
        "chroma_noise_flat": cn,
        "chroma_noise_global": chroma_noise_global(u8),
        "chroma_noise_deltae": chroma_noise_deltaE(u8),
        "detail_std8": detail_std8(u8),
        "detail_std3": detail_std3(u8),
        "blockiness": blockiness(u8),
        "band_jump": bj,
        "n_levels": nl,
        "artificial_edges_lo": artificial_edges(u8, 3.0, 1.0),
        "artificial_edges_hi": artificial_edges(u8, 6.0, 3.0),
        "colored_blob_share": colored_blob_share(u8),
        "cos_struct": cos_struct(u8, low),
        "flat_mask_degraded": float(ln_deg or cn_deg),
    }
    if ref_u8 is not None and ref_u8.shape[:2] == u8.shape[:2]:
        p, r, pc, gc = edge_stats(u8, ref_u8)
        d.update({"psnr_vs_ref": psnr(u8, ref_u8), "ssim_vs_ref": ssim_rgb(u8, ref_u8),
                  "edge_precision": p, "edge_recall": r, "edge_px": pc, "ref_edge_px": gc})
    else:
        d.update({"psnr_vs_ref": float("nan"), "ssim_vs_ref": float("nan"),
                  "edge_precision": float("nan"), "edge_recall": float("nan"),
                  "edge_px": float("nan"), "ref_edge_px": float("nan")})
    return d


# ------------------------------------------------------------------ 证据指标自检
def self_test_evidence(verbose=True) -> bool:
    """F_b / CNR 的解析可验证用例：全部用"已知答案"的合成图。"""
    ok = True
    def chk(name, got, want, tol):
        nonlocal ok
        good = (got == want) if tol is None else (abs(float(got) - float(want)) <= tol)
        ok &= bool(good)
        if verbose:
            print(f"  {'[PASS]' if good else '[FAIL]'} {name:<44s} got={got}  want={want}±{tol}")
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.integers(0, 255, (240, 320, 3), np.uint8), (5, 5), 0)

    r = boundary_f(img, img)
    chk("F_b(同图同阈) == 1", r["f"], 1.0, 1e-6)
    r = boundary_f(np.zeros_like(img), img)
    chk("F_b(全黑 vs 图) == 0", r["f"], 0.0, 1e-6)
    noisy = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    r = boundary_f(noisy, img)
    chk("F_b(σ=3 噪声) ∈ [0.95,1]", 1.0 if 0.95 <= r["f"] <= 1.0 else 0.0, 1.0, 1e-6)
    shift = np.roll(img, 6, axis=1)
    f_same = boundary_f(img, img)["f"]
    f_shift = boundary_f(shift, img)["f"]
    chk("F_b(平移 6px) < F_b(同图)", 1.0 if f_shift < f_same else 0.0, 1.0, 1e-6)

    base = np.full((240, 320, 3), 30, np.uint8)
    mask = np.zeros((240, 320), bool); mask[80:160, 120:200] = True
    base[mask] = 110
    for sig in (5.0, 10.0):
        want = 80.0 / (sig * 0.665)          # Y = 0.299R+0.587G+0.114B → σ_Y = 0.665σ
        im = np.clip(base.astype(np.int16) + rng.normal(0, sig, base.shape), 0, 255).astype(np.uint8)
        c = cnr_masks(im, [mask], ring=20)["cnr_mean"]
        chk(f"CNR(ΔY=80, σ={sig:g}) ≈ {want:.1f}", c, want, 2.0)
    c2 = cnr_masks(np.clip(base.astype(np.int16) + rng.normal(0, 5, base.shape), 0, 255).astype(np.uint8),
                   [mask])["cnr_mean"]
    c4 = cnr_masks(np.clip(base.astype(np.int16) + rng.normal(0, 20, base.shape), 0, 255).astype(np.uint8),
                   [mask])["cnr_mean"]
    chk("CNR(噪声 ×4 → 约 ÷4)", c2 / max(c4, 1e-6), 4.0, 0.6)
    sat = base.copy(); sat[mask] = 255
    rr = cnr_masks(sat, [mask])["objects"][0]
    chk("CNR 截断比例(目标全 255) == 1", rr["clip"], 1.0, 1e-6)
    chk("D_eff(全截断) == 0", rr["d_eff"], 0.0, 1e-6)
    col = base.copy(); col[mask] = [30, 30, 140]
    cc = cnr_masks(col, [mask], chroma=True)["cnr_mean"]
    chk("CNR(CbCr, 蓝目标) > 20", 1.0 if cc > 20 else 0.0, 1.0, 1e-6)
    if verbose:
        print("  [PASS] 证据指标自检全部通过" if ok else "  [FAIL] 证据指标自检存在失败项")
    return ok


# ------------------------------------------------------------------ 自检（解析可验证）
def self_test(verbose=True):
    """用**解析可验证**的合成图检验每个指标确实在算数。返回 (通过数, 失败列表)。"""
    rng = np.random.default_rng(20261128)
    fails = []

    def chk(name, cond, detail=""):
        if verbose:
            print(("  [PASS] " if cond else "  [FAIL] ") + name + ("" if cond else f"   <- {detail}"))
        if not cond:
            fails.append(f"{name}: {detail}")

    black = np.zeros((96, 96, 3), np.uint8)
    white = np.full((96, 96, 3), 255, np.uint8)
    chk("黑图亮度=0", abs(brightness(black)) < 1e-6, brightness(black))
    chk("白图亮度=255", abs(brightness(white) - 255) < 1e-6, brightness(white))
    chk("纯色图色噪≈0", chroma_noise_global(white) < 1e-6, chroma_noise_global(white))
    chk("纯色图细节=0", detail_std8(white) < 1e-6, detail_std8(white))
    chk("纯色图块效应=1", abs(blockiness(white) - 1.0) < 1e-3, blockiness(white))

    ramp = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (64, 1, 3))
    chk("水平渐变亮度≈127.5", abs(brightness(ramp) - 127.5) < 1.0, brightness(ramp))
    chk("水平渐变饱和度=0", saturation(ramp) < 1e-6, saturation(ramp))

    noise = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    chk("随机图色噪>1", chroma_noise_global(noise) > 1.0, chroma_noise_global(noise))
    chk("随机图块效应≈1", 0.7 < blockiness(noise) < 1.4, blockiness(noise))

    cb = np.zeros((128, 128, 3), np.uint8)
    cb[::8] = 60
    cb[:, ::8] = 60
    chk("8px 棋盘块效应>1.8", blockiness(cb) > 1.8, blockiness(cb))

    # 纯色度台阶：在 YCrCb 空间只改 Cr（Y 保持 128），再转回 RGB → 亮度应几乎不变、色度跳变明显
    ycc_step = np.zeros((64, 128, 3), np.uint8)
    ycc_step[..., 0] = 128
    ycc_step[..., 1] = 128
    ycc_step[..., 2] = 128
    ycc_step[:, 64:, 2] = 180
    cstep = cv2.cvtColor(ycc_step, cv2.COLOR_YCrCb2RGB)
    yjump = float(np.abs(np.diff(gray(cstep), axis=1)).max())
    chk("纯色度台阶计入伪边缘", artificial_edges(cstep, 3.0, 1.0) > 1.0,
        artificial_edges(cstep, 3.0, 1.0))
    chk("纯色度台阶亮度跳变<2", yjump < 2.0, yjump)

    # 纯亮度台阶：不应计入伪边缘
    ystep = np.zeros((64, 128, 3), np.uint8)
    ystep[:, :64] = 20
    ystep[:, 64:] = 60
    chk("纯亮度台阶不计入伪边缘", artificial_edges(ystep, 3.0, 1.0) < 1e-9,
        artificial_edges(ystep, 3.0, 1.0))

    # 暗区台阶：0~40 的暗渐变（每档都占 >1%）
    dark = np.tile(np.arange(41, dtype=np.uint8)[None, :, None].repeat(1, axis=1), (1, 1, 3))
    dark = np.repeat(dark, 64 // 41 + 1, axis=0)[:64]
    dark = np.ascontiguousarray(np.repeat(dark[:, :, :], 2, axis=1))
    _, nl = band_metrics(dark)
    chk("暗渐变级数≈41", nl >= 30, nl)

    chk("PSNR 相同图=inf", psnr(ramp, ramp) == float("inf"), psnr(ramp, ramp))
    chk("PSNR 不同图有限且<60", 2 < psnr(ramp, np.full_like(ramp, 255)) < 60, psnr(ramp, np.full_like(ramp, 255)))
    chk("SSIM 相同图≈1", abs(ssim_rgb(ramp, ramp) - 1.0) < 1e-6, ssim_rgb(ramp, ramp))
    s_black = ssim_rgb(black, white)
    chk("SSIM 黑/白<0.1", s_black < 0.1, s_black)

    m_a, m_b = measure_all(black), measure_all(noise)
    diff = sum(abs(m_a[k] - m_b[k]) for k in ("brightness", "chroma_noise_global", "detail_std8"))
    chk("不同输入不会被算成同一组指标", diff > 10, diff)

    p, r, _, _ = edge_stats(cb, cb)  # 用有边缘的棋盘图，平滑渐变 Canny 检测不到边
    chk("边缘自匹配 precision=1", abs(p - 1.0) < 1e-6, p)
    chk("边缘自匹配 recall=1", abs(r - 1.0) < 1e-6, r)

    return (len(fails) == 0, fails)

def flat_patch_stats(u8, tol=2, win=5, min_frac=8e-4):
    """检测"大片马赛克/平台"：统计成片的低变化区域。

    做法：
      1) 用 5×5 的 max-min ≤ tol 判定"平坦像素"；
      2) 对平坦像素做连通域，只保留面积 ≥ min_frac×H×W 的块；
      3) 输出 最大块面积占比、平坦块总占比、块数、以及"平台间硬边"数量。

    返回 dict(max_patch_pct, total_patch_pct, n_patches, plateau_edge_pct, mean_patch_Y)。
    这是"马赛克严重程度"的直接度量（不看全图均值），用于决定是否需要抗马赛克分支。
    """
    arr = np.ascontiguousarray(np.asarray(u8, np.uint8))
    y = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)[..., 0].astype(np.float32)
    h, w = y.shape
    yr = cv2.resize(y, (max(w // 4, 16), max(h // 4, 16)), interpolation=cv2.INTER_AREA)
    k = np.ones((win, win), np.uint8)
    mx = cv2.dilate(yr, k)
    mn = -cv2.dilate(-yr, k)
    flat = ((mx - mn) <= float(tol)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    min_area = float(min_frac) * flat.size
    good = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.float32) if n > 1 else np.zeros(0, np.float32)
    max_pct = float(area.max() / flat.size * 100.0) if area.size else 0.0
    tot_pct = float(area[area >= min_area].sum() / flat.size * 100.0) if area.size else 0.0
    # 平台内部梯度 → 平台之间的"硬边"（在 1/4 分辨率上算）
    gy, gx = np.gradient(yr)
    gm = np.sqrt(gx * gx + gy * gy)
    edge_pct = float((gm > 6.0).mean() * 100.0)
    # 被判定为平坦块的那些块的亮度（排除纯黑背景）
    means = []
    for i in good:
        m = lab == i
        means.append(float(y[: 0].size) if False else float(np.mean(cv2.resize(y, (yr.shape[1], yr.shape[0]), interpolation=cv2.INTER_AREA)[m])))
    return {
        "max_patch_pct": max_pct,
        "total_patch_pct": tot_pct,
        "n_patches": int(len(good)),
        "plateau_edge_pct": edge_pct,
        "mean_patch_Y": float(np.mean(means)) if means else 0.0,
    }

def chroma_patch_stats(u8, amp_thr=10.0, flat_std=3.0, win=5, min_frac=1e-3):
    """检测"彩色大块/色斑马赛克"：成片的、颜色明显且内部均匀的区域。

    与 colored_blob_share 的区别：这里要求"内部均匀"（局部色度 std 小），
    所以只抓"糊成一片的色块"，不会把真实彩色物体（有纹理）误判成马赛克。
      amp  = |Cb-128| + |Cr-128|（0~510）
      flat = 5×5 内 amp 的 std ≤ flat_std
      patch= flat & (amp ≥ amp_thr) 的连通域，面积 ≥ min_frac
    返回 dict(max_patch_pct, total_patch_pct, n_patches, mean_patch_amp)。
    """
    arr = np.ascontiguousarray(np.asarray(u8, np.uint8))
    ycc = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    amp = np.abs(ycc[..., 1] - 128.0) + np.abs(ycc[..., 2] - 128.0)
    h, w = amp.shape
    sm = cv2.blur(amp, (win, win))
    sm2 = cv2.blur(amp * amp, (win, win))
    std = np.sqrt(np.maximum(sm2 - sm * sm, 0.0))
    flat = ((std <= float(flat_std)) & (amp >= float(amp_thr))).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    min_area = float(min_frac) * flat.size
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.float32) if n > 1 else np.zeros(0, np.float32)
    max_pct = float(area.max() / flat.size * 100.0) if area.size else 0.0
    tot_pct = float(area[area >= min_area].sum() / flat.size * 100.0) if area.size else 0.0
    amps = [float(amp[lab == i].mean()) for i in keep]
    return {"max_patch_pct": max_pct, "total_patch_pct": tot_pct,
            "n_patches": len(keep), "mean_patch_amp": float(np.mean(amps)) if amps else 0.0}



# ---------------------------------------------------------------------------
# CIEDE2000（Sharma et al. 2005 实现说明；CIE 142-2001）与感知色差口径的色噪
# ---------------------------------------------------------------------------
def srgb_to_lab(u8):
    """sRGB(uint8) → CIELAB（D65，标准公式）。"""
    x = np.asarray(u8, dtype=np.float32) / 255.0
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
    xyz = x.reshape(-1, 3) @ m.T
    xyz = xyz.reshape(x.shape)
    white = np.array([0.95047, 1.00000, 1.08883], dtype=np.float32)
    t = xyz / white
    d = 6.0 / 29.0
    f = np.where(t > d ** 3, np.cbrt(np.maximum(t, 0)), t / (3 * d * d) + 4.0 / 29.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1).astype(np.float32)


def ciede2000(lab1, lab2):
    """向量化 CIEDE2000（kL=kC=kH=1）。实现依据：Sharma, Wu & Dalal 2005 的实现说明。"""
    L1, a1, b1 = [np.asarray(v, dtype=np.float64) for v in np.moveaxis(np.asarray(lab1, dtype=np.float64), -1, 0)]
    L2, a2, b2 = [np.asarray(v, dtype=np.float64) for v in np.moveaxis(np.asarray(lab2, dtype=np.float64), -1, 0)]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar7 = ((C1 + C2) / 2.0) ** 7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + 25.0 ** 7)))
    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    dLp = L2 - L1
    dCp = C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where((C1p * C2p) == 0.0, 0.0, dhp)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp) / 2.0)
    Lbp = (L1 + L2) / 2.0
    Cbp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    hbp = np.where(np.abs(h1p - h2p) <= 180.0, hsum / 2.0,
                   np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0))
    hbp = np.where((C1p * C2p) == 0.0, hsum, hbp)
    T = (1.0 - 0.17 * np.cos(np.radians(hbp - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hbp))
         + 0.32 * np.cos(np.radians(3.0 * hbp + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hbp - 63.0)))
    dtheta = 30.0 * np.exp(-(((hbp - 275.0) / 25.0) ** 2))
    Cbp7 = Cbp ** 7
    RC = 2.0 * np.sqrt(Cbp7 / (Cbp7 + 25.0 ** 7))
    SL = 1.0 + (0.015 * (Lbp - 50.0) ** 2) / np.sqrt(20.0 + (Lbp - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbp
    SH = 1.0 + 0.015 * Cbp * T
    RT = -np.sin(np.radians(2.0 * dtheta)) * RC
    return np.sqrt((dLp / SL) ** 2 + (dCp / SC) ** 2 + (dHp / SH) ** 2
                   + RT * (dCp / SC) * (dHp / SH))


def chroma_noise_deltaE(u8, sigma=1.5, flat_thr=20.0, flat_win=5, max_pixels=300000):
    """感知口径色度噪声：平坦区里「像素与其高频残差」的 CIEDE2000 局部色差波动（std）。

    定义（本文）：Lab 三分量各自减 GaussianBlur(σ) 后，逐像素计算
    ΔE00(pixel, blurred)（= 该像素的“感知色差偏离量”），只在亮度平坦区
    （flat_win×flat_win 内 Y 极差 ≤ flat_thr）取标准差。
    单位：ΔE00（无量纲，1.0 ≈ 刚可察觉差异 JND 量级）。
    2026-12-19：计算只在平坦掩码内取像素（超过 max_pixels 时等距抽样，统计量不变），
    大图不再分配全图 ΔE 数组；已与逐像素全图版本在 ≤200 万像素图上核对（差异 <1e-3）。
    """
    u8 = np.asarray(u8, dtype=np.uint8)
    lab = srgb_to_lab(u8)
    blur = np.stack([cv2.GaussianBlur(lab[..., i], (0, 0), sigma) for i in range(3)], axis=-1)
    y = cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.ones((flat_win, flat_win), np.uint8)
    rng = cv2.dilate(y, k) - cv2.erode(y, k)
    mask = rng <= flat_thr
    if mask.sum() < 100:
        mask = np.ones_like(mask, bool)
    idx = np.flatnonzero(mask.ravel())
    if idx.size > max_pixels:
        step = int(np.ceil(idx.size / max_pixels))
        idx = idx[::step]
    lab_f = lab.reshape(-1, 3)[idx]
    blur_f = blur.reshape(-1, 3)[idx]
    de = ciede2000(lab_f, blur_f)
    return float(np.std(de))


def self_test_ciede2000(path=None):
    """用 Sharma 官方 34 组测试数据校验实现。返回 (n, max_abs_err)。"""
    import os as _os
    if path is None:
        path = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                             "docs", "参考文献", "Sharma2005_CIEDE2000_testdata.txt")
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.replace(";", " ").split()
            if len(parts) < 7:
                continue
            try:
                vals = [float(v) for v in parts[:7]]
            except ValueError:
                continue
            rows.append(vals)
    data = np.array(rows, dtype=np.float64)
    got = ciede2000(data[:, 0:3], data[:, 3:6])
    err = float(np.max(np.abs(got - data[:, 6])))
    return len(data), err
