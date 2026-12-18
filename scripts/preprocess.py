#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""预处理 / 输出侧后处理（2026-12-19 精简版：只保留最终版实际使用的函数）。

最终版 = `enhance.py --preprocess auto`（= 3_去马赛克最终版.bat 的调用）实际用到的函数：
    统计       : estimate_chroma_noise, estimate_noise
    常规输出   : chroma_light_strength, flat_signal_mask, chroma_denoise_flat（平坦区色度双边平滑 + 幅度还原）
    近黑门控   : _luma601, y601_u8, _smooth_luma, limit_dark_gain（中性抬亮 + 增益上限 + 近黑区色度 keep/blend/fuse）
                 tile_gate_mask（8×8 块级门控：块内 Y<8 占比≥0.80 且 暗区平均增益>8× 才选中）
    量化       : quantize8
    可选开关   : y_gamma_from_gain / y_gamma_to_mean（--y-gain / --target-mean）
                 shadow_lift / shadow_lift_float（--shadow-lift，默认关）
                 save_16bit（--bit16）
    统计兼容   : auto_decision（只返回 mean / chroma_noise / mode="unified"，供旧对比脚本读取）

已删除（2026-12-19，用户确认；见 docs/待清理清单_20261219.md）：
    旧 E5~E10 预处理链：denoise_chroma, deblock, prelift, post_smooth, guided_filter, _box, chroma_guided_smooth,
      luma_denoise, suppress_low_snr, neutral_lift, chroma_boost, chroma_denoise_hf, masked_chroma_denoise,
      limit_dark_luma, limit_dark_gain_cap, preprocess(), auto_preprocess(), mosaic_score(), estimate_blockiness(),
      chroma_amp(); 以及 dehaze 的 black_point_clamp_u8() 与旧"整图均值/σc 分流"的 near_black/skip 分支字段。
    这些函数的源码可在 git 历史（≤ fdf43aa）中找回。

所有函数吃/吐 uint8 RGB（HxWx3, np.uint8），便于和 enhance.py / 批量脚本共用。
"""
import cv2
import numpy as np

try:  # OpenCV 的 NLM 在多核上会互相抢线程，批量跑时限制一下更稳
    cv2.setNumThreads(4)
except Exception:  # noqa: BLE001
    pass


# ----------------------------------------------------------------------------
# 色度幅度工具
# ----------------------------------------------------------------------------
def _chroma_amp(ycc):
    return float(np.sqrt((ycc[..., 1] - 128.0) ** 2 + (ycc[..., 2] - 128.0) ** 2).mean())


def _rescale_chroma(img_ycc, target_amp, max_gain=1.8):
    """把 img_ycc 的色度幅度缩放到 target_amp（保色调、只调饱和），避免滤波把颜色洗白。"""
    cur = _chroma_amp(img_ycc)
    if cur < 1e-3:
        return img_ycc
    k = float(np.clip(target_amp / cur, 1.0, max_gain))
    if abs(k - 1.0) < 1e-3:
        return img_ycc
    out = img_ycc.copy()
    out[..., 1] = 128.0 + (out[..., 1] - 128.0) * k
    out[..., 2] = 128.0 + (out[..., 2] - 128.0) * k
    return np.clip(out, 0, 255)


# ----------------------------------------------------------------------------
# 亮度（BT.601 Y'）与平滑
# ----------------------------------------------------------------------------
def _luma601(rgb):
    """BT.601 luma Y'（0~255 float32）：0.299R + 0.587G + 0.114B。

    与 cv2.COLOR_RGB2YCrCb 的 Y 通道一致（仅差舍入），也与指标口径一致。
    出处：ITU-R BT.601-7 (2011)；Poynton, Digital Video and HD, 2012。
    """
    a = np.asarray(rgb, np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def y601_u8(u8):
    """RGB u8 的 BT.601 Y'（0~255 float32）。"""
    f = np.asarray(u8, np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _smooth_luma(low, radius=8, passes=2):
    """大核多次 box 模糊近似高斯：专门用来把近黑区的 8bit 台阶/8x8 块抹成连续梯度。"""
    y = _luma601(low) / 255.0
    k = int(radius) * 2 + 1
    for _ in range(max(1, passes)):
        y = cv2.blur(y, (k, k))
    return y


# ----------------------------------------------------------------------------
# 近黑限增益（ldg）：中性抬亮 + 增益上限 + 可选色度策略
# ----------------------------------------------------------------------------
def limit_dark_gain(enh, low, l0=6.0, l1=20.0, gamma=0.40, strength=0.85,
                    smooth_radius=8, gain_cap=8.0,
                    chroma_mode="neutral", chroma_cap=0.0, chroma_k=0.0, chroma_w=0.5):
    """近黑区限增益：近黑区不用模型输出（会有彩色大斑），改用"平滑后亮度 + 中性 gamma 抬亮"，
    并把抬亮倍率封顶到 gain_cap（默认 8×，低于模型暗区增益 10~13×）。

    chroma_mode（近黑区色度，2026-12-18 新增；默认 neutral=旧行为）：
      neutral : 色度置中性（Cb/Cr=128）——去马赛克模式，会偏灰
      keep    : 保输入色度，幅度上限 chroma_cap（0=用 luma 增益 g；1=原幅度；
                C_out = 128 + min(chroma_cap, g) * (C_in - 128)，色度源为输入 low）
      blend   : 保留 reg 输出色度的比例 k（C_out = 128 + k * (C_reg - 128)，色度源为 enh）
      fuse    : A+B 融合（C_out = 128 + w*min(g,cap)*(C_in-128) + (1-w)*k*(C_reg-128)），默认 w=0.5,k=0.5,cap=2
    enh/low: HxWx3 uint8。返回 float32 HxWx3（0~255，未加抖动，抖动在 8bit 量化时加）。
    """
    enh_f = enh.astype(np.float32)
    y = _luma601(low) / 255.0
    ys = _smooth_luma(low, radius=smooth_radius, passes=2)   # 连续化
    _x = np.clip(ys, 0.0, 1.0)
    lifted = (np.power(_x, float(gamma)) * 255.0)
    if gain_cap and float(gain_cap) > 0:
        # 抬亮倍率上限：最暗处 (x 小时) gamma 曲线的 out/in 会超过模型增益（γ0.45 在 x=1 约 21×），
        # 用 gain_cap·x 截断，保证“我们比模型更保守”，同时压掉灰底与最暗处的台阶间距。
        lifted = np.minimum(lifted, float(gain_cap) * _x * 255.0)
    if chroma_mode == "neutral":
        neutral = np.repeat(lifted[..., None], 3, axis=2)
    else:
        # 色度源（BT.601，与 _luma601 同口径）：keep=输入 low；blend=照 enh（reg 输出）
        low_f = low.astype(np.float32)
        r_l, g_l, b_l = low_f[..., 0], low_f[..., 1], low_f[..., 2]
        cb_in = 128.0 - 0.168736 * r_l - 0.331264 * g_l + 0.5 * b_l
        cr_in = 128.0 + 0.5 * r_l - 0.418688 * g_l - 0.081312 * b_l
        r_e, g_e, b_e = enh_f[..., 0], enh_f[..., 1], enh_f[..., 2]
        cb_reg = 128.0 - 0.168736 * r_e - 0.331264 * g_e + 0.5 * b_e
        cr_reg = 128.0 + 0.5 * r_e - 0.418688 * g_e - 0.081312 * b_e
        if chroma_mode == "fuse":
            # 融合：色度 = 128 + w·min(g,cap)·(C_in − 128) + (1−w)·k·(C_reg − 128)
            wgt = float(np.clip(0.5 if chroma_w is None else chroma_w, 0.0, 1.0))
            g = np.clip(lifted / np.maximum(_x * 255.0, 1e-3), 0.0, 12.0)
            if chroma_cap and float(chroma_cap) > 0:
                g = np.minimum(g, float(chroma_cap))
            cb = 128.0 + wgt * g * (cb_in - 128.0) + (1.0 - wgt) * float(chroma_k) * (cb_reg - 128.0)
            cr = 128.0 + wgt * g * (cr_in - 128.0) + (1.0 - wgt) * float(chroma_k) * (cr_reg - 128.0)
        else:
            _cb = cb_in if chroma_mode == "keep" else cb_reg
            _cr = cr_in if chroma_mode == "keep" else cr_reg
            if chroma_mode == "keep":
                g = np.clip(lifted / np.maximum(_x * 255.0, 1e-3), 0.0, 12.0)
                if chroma_cap and float(chroma_cap) > 0:
                    g = np.minimum(g, float(chroma_cap))
                amp = g
            elif chroma_mode == "blend":
                amp = np.full(lifted.shape, float(chroma_k), np.float32)
            else:
                raise ValueError("chroma_mode 未知: " + str(chroma_mode))
            cb = 128.0 + amp * (_cb - 128.0)
            cr = 128.0 + amp * (_cr - 128.0)
        _l = lifted  # 0~255
        _R = _l + 1.402 * (cr - 128.0)
        _G = _l - 0.344136 * (cb - 128.0) - 0.714136 * (cr - 128.0)
        _B = _l + 1.772 * (cb - 128.0)
        neutral = np.clip(np.stack([_R, _G, _B], axis=2), 0.0, 255.0)
    # 羽化掩码：y < l0 全替换，l0~l1 过渡，>l1 用模型
    m = np.clip((l1 / 255.0 - y) / (max(l1 - l0, 1e-3) / 255.0), 0.0, 1.0) * float(strength)
    sigma = max(1.0, (l1 - l0) / 4.0)
    m = cv2.GaussianBlur(m, (0, 0), sigma)                   # 再羽化，去掉过渡带硬轮廓
    out = m[..., None] * neutral + (1.0 - m[..., None]) * enh_f
    return np.clip(out, 0.0, 255.0)


# ----------------------------------------------------------------------------
# 统一近黑门控（8×8 块级）
# ----------------------------------------------------------------------------
def _bilinear_grid_up(s, H, W, grid):
    """把 grid×grid 的块分数按"块中心"双线性铺到 H×W（连续权重场，跨约 2 个块渐变）。"""
    th = int(np.ceil(H / float(grid)))
    tw = int(np.ceil(W / float(grid)))
    yc = (np.arange(H, dtype=np.float32) + 0.5) / th - 0.5
    xc = (np.arange(W, dtype=np.float32) + 0.5) / tw - 0.5
    yc = np.clip(yc, 0.0, grid - 1.0)
    xc = np.clip(xc, 0.0, grid - 1.0)
    y0 = np.floor(yc).astype(np.int32)
    x0 = np.floor(xc).astype(np.int32)
    y1 = np.minimum(y0 + 1, grid - 1)
    x1 = np.minimum(x0 + 1, grid - 1)
    wy = (yc - y0)[:, None]
    wx = (xc - x0)[None, :]
    top = s[y0][:, x0] * (1.0 - wx) + s[y0][:, x1] * wx
    bot = s[y1][:, x0] * (1.0 - wx) + s[y1][:, x1] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def tile_gate_mask(y_in, y_dce, grid=8, dark_thr=8.0, dark_frac=0.80,
                   gain_thr=8.0, feather=0.25, transition="none",
                   ramp_frac=0.70, ramp_gain=6.0):
    """统一近黑门控（Y < dark_thr）：把图切成 grid×grid 块，块内暗像素占比 ≥ dark_frac
    且暗区平均增益 > gain_thr 的块才用"近黑限增益(ldg)"结果；块掩码高斯羽化后混合。
    与 scripts/exp_tile_gate.py 的 tile_gate_mask 同算法（阈值实验已验证过）。
    transition:
      "none"     : 旧版——硬 0/1 选块 + 高斯羽化 feather；
      "bilinear" : 过渡方案第 1+2 步——连续块评分 + 双线性铺图：
                   s_dark = clip((暗占比 − ramp_frac)/(dark_frac − ramp_frac), 0, 1)  # 默认 ramp_frac=0.70
                   s_gain = clip((暗区增益 − ramp_gain)/(gain_thr − ramp_gain), 0, 1)  # 默认 ramp_gain=6.0
                   s = s_dark·s_gain，按块中心双线性上采样为连续权重 w∈[0,1]。
    返回 (w, info)：w∈[0,1] (H,W)；info=选中块数/面积占比。
    """
    y_in = np.asarray(y_in, np.float32)
    y_dce = np.asarray(y_dce, np.float32)
    H, W = y_in.shape
    w = np.zeros((H, W), np.float32)
    th = int(np.ceil(H / float(grid)))
    tw = int(np.ceil(W / float(grid)))
    n_sel = 0
    sel_px = 0
    s = np.zeros((grid, grid), np.float32)
    for i in range(grid):
        for j in range(grid):
            y0, y1 = i * th, min((i + 1) * th, H)
            x0, x1 = j * tw, min((j + 1) * tw, W)
            if y0 >= y1 or x0 >= x1:
                continue
            yi = y_in[y0:y1, x0:x1]
            ye = y_dce[y0:y1, x0:x1]
            m = yi < dark_thr
            df = float(m.mean())
            if transition == "bilinear":
                if not m.any():
                    continue
                yim = float(yi[m].mean())
                if yim <= 1e-3:
                    continue
                g = float(ye[m].mean()) / yim
                s_dark = float(np.clip((df - ramp_frac) / max(dark_frac - ramp_frac, 1e-3), 0.0, 1.0))
                s_gain = float(np.clip((g - ramp_gain) / max(gain_thr - ramp_gain, 1e-3), 0.0, 1.0))
                s[i, j] = s_dark * s_gain
                continue
            if df < dark_frac:
                continue
            yim = float(yi[m].mean())
            if yim <= 1e-3:
                continue
            if float(ye[m].mean()) / yim > gain_thr:
                w[y0:y1, x0:x1] = 1.0
                n_sel += 1
                sel_px += m.size
    if transition == "bilinear":
        w = _bilinear_grid_up(s, H, W, grid)
        n_sel = int((s >= 0.5).sum())
        sel_px = int((w > 0.5).sum())
        return w, dict(n_tiles_selected=n_sel, n_tiles_total=grid * grid,
                       sel_area_ratio=sel_px / float(H * W), w_mean=float(w.mean()),
                       score_mean=float(s.mean()), transition="bilinear")
    if n_sel > 0 and feather > 0:
        k = max(1, int(round(th * feather * 2)) * 2 + 1)
        w = cv2.GaussianBlur(w, (k, k), sigmaX=max(0.8, th * feather * 0.5))
    return w, dict(n_tiles_selected=n_sel, n_tiles_total=grid * grid,
                   sel_area_ratio=sel_px / float(H * W), w_mean=float(w.mean()),
                   transition="none")


# ----------------------------------------------------------------------------
# 常规输出：平坦区色度平滑 + 幅度还原（只动色度，Y 不动）
# ----------------------------------------------------------------------------
def chroma_light_strength(chroma_noise):
    """常规输出的色度轻度平滑强度（分段，按输入色度噪声 σc）。

    σc < 0.3          → 0（跳过，输出等同原版）
    0.3 ≤ σc < 0.6    → 0.35·σc（下限 0.15；101/147/12 这类，保持现状）
    0.6 ≤ σc < 1.0    → 0.5·σc （493=0.74、665=0.94 → 0.37/0.47）
    σc ≥ 1.0          → 0.7·σc，上限 0.7（778=1.13 → 0.70）
    """
    cn = float(chroma_noise)
    if cn < 0.3:
        return 0.0
    if cn < 0.6:
        return float(max(0.15, 0.35 * cn))
    if cn < 1.0:
        return float(0.5 * cn)
    return float(min(0.7, 0.7 * cn))


def estimate_noise(rgb):
    """用暗区拉普拉斯残差的 MAD 估亮度噪声 sigma（0~255 单位）。"""
    g = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    m = g < 40
    if m.mean() < 0.05:
        m = g < 80
    v = lap[m] if m.any() else lap.ravel()
    return float(np.median(np.abs(v)) / 0.6745)


def flat_signal_mask(low, sigma, k_mean=2.0, k_std=0.7, feather=2.0):
    """低信号平坦区掩码：局部均值低于 k_mean*sigma 且局部标准差低于 k_std*sigma。

    这样"暗但有纹理"的区域（例如深色花纹布料）不会被误判成无信号区。
    """
    g = cv2.cvtColor(low, cv2.COLOR_RGB2GRAY).astype(np.float32)
    m = cv2.blur(g, (8, 8))
    m2 = cv2.blur(g * g, (8, 8))
    s = np.sqrt(np.maximum(m2 - m * m, 0.0))
    mask = ((m < k_mean * max(sigma, 1e-3)) & (s < k_std * max(sigma, 1e-3))).astype(np.float32)
    return cv2.GaussianBlur(mask, (0, 0), feather)


def chroma_denoise_flat(img_rgb, low, sigma, strength=1.0, target_amp=None,
                        desat=0.0, radius=5, sigma_color=18):
    """只在"低信号平坦区"平滑色度（bilateral），并把整体色度幅度补回 target_amp。

    - 不动亮度 Y：避免"深色区变黑/变灰、细节被淹"
    - 平坦区才平滑：暗但有纹理的地方（布料花纹等）保持原样
    - target_amp：一般传"增强后未处理图"的色度幅度，防止颜色被洗淡
    """
    if strength <= 0 and desat <= 0:
        return img_rgb
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    m = flat_signal_mask(low, sigma) * float(np.clip(strength, 0.0, 1.5))
    if m.max() > 0:
        for ci in (1, 2):
            sm = cv2.bilateralFilter(ycc[..., ci].astype(np.uint8), radius,
                                     sigma_color, radius).astype(np.float32)
            ycc[..., ci] = ycc[..., ci] * (1.0 - m) + sm * m
    if desat > 0:
        for ci in (1, 2):
            ycc[..., ci] = ycc[..., ci] * (1.0 - desat * m) + 128.0 * (desat * m)
    if target_amp is not None:
        ycc = _rescale_chroma(ycc, target_amp, max_gain=1.15)
    return cv2.cvtColor(np.clip(ycc, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def estimate_chroma_noise(img_rgb):
    """估计色度噪声强度（0~255 单位，Cb/Cr 减高斯(σ=1.5) 的高频残差 std 的均值）。

    用于常规输出的色度平滑强度分段（chroma_light_strength）。注意：这是"色度抖动"指标，
    单位是 0~255 色度灰阶；与 MSE/SSIM 等不是一路，详见 docs/指标定义与算法.md §16。
    """
    ycc = cv2.cvtColor(np.asarray(img_rgb, dtype=np.float32), cv2.COLOR_RGB2YCrCb)
    vals = []
    for c in (1, 2):
        ch = ycc[..., c]
        vals.append(float(np.std(ch - cv2.GaussianBlur(ch, (0, 0), 1.5))))
    return float(np.mean(vals))


# ----------------------------------------------------------------------------
# 可选开关：亮度微调、阴影补偿、16-bit
# ----------------------------------------------------------------------------
def y_gamma_u8(img_u8, gamma):
    """只对 Y 通道做 gamma（gamma<1 变亮、>1 变暗），色度不动。

    注意：OpenCV 的 float32 RGB<->YCrCb 用 0~1 与 0.5 偏置，和 uint8 的
    0~255/128 域不兼容；这里全部在 uint8 域用 LUT 做，避免混域导致整图变亮/变暗。
    """
    g = float(gamma)
    arr = np.ascontiguousarray(np.asarray(img_u8, np.uint8))
    if abs(g - 1.0) < 1e-3:
        return arr
    ycc = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(np.power(np.clip(x, 0.0, 1.0), g) * 255.0, 0, 255).astype(np.uint8)
    ycc = ycc.copy()
    ycc[..., 0] = cv2.LUT(ycc[..., 0], lut)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def y_gamma_from_gain(img_u8, gain):
    """把"曝光增益"换算成 Y gamma：gain>1 提亮，且高光不会被削（255 仍是 255）。"""
    gain = float(max(gain, 1e-3))
    return y_gamma_u8(img_u8, 1.0 / gain)


def y_gamma_to_mean(img_u8, target):
    """二分求 Y gamma，使整图 Y 均值接近 target（软、单调、无裁剪）。"""
    arr = np.ascontiguousarray(np.asarray(img_u8, np.uint8))
    y = cv2.cvtColor(arr, cv2.COLOR_RGB2YCrCb)[:, :, 0].astype(np.float32) / 255.0
    tgt = float(target) / 255.0
    m0 = float(y.mean())
    if m0 <= 0 or tgt <= 0:
        return arr
    lo, hi = 0.20, 5.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        m = float(np.power(y, mid).mean())
        if m < tgt:
            hi = mid      # gamma 太大 → 太暗 → 需要更小的 gamma
        else:
            lo = mid
    g = 0.5 * (lo + hi)
    return y_gamma_u8(arr, g)


def shadow_lift(img_rgb, lift=2.0, lref=60.0):
    """在亮度通道对暗部抬 lift 个灰度级（越暗抬得越多，lref 以上不抬）。"""
    if lift <= 0:
        return img_rgb
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y = ycc[..., 0]
    y = y + float(lift) * np.clip(1.0 - y / float(lref), 0.0, 1.0)
    ycc[..., 0] = np.clip(y, 0.0, 255.0)
    return cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2RGB)


def shadow_lift_float(img01, lift=4.0, lref=60.0):
    """暗部抬亮（浮点版，0~1 输入），给 --bit16 用，避免先压回 8bit 丢精度。"""
    x = np.asarray(img01, dtype=np.float32)
    ycc = cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
    Y = ycc[..., 0] * 255.0
    w = np.clip((lref - Y) / max(lref, 1e-6), 0.0, 1.0)
    ycc[..., 0] = np.clip(Y + float(lift) * w, 0.0, 255.0) / 255.0
    return np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), 0.0, 1.0)


def quantize8(img_float, dither=0.0, seed=0):
    """float(0~255) → uint8，可选加抖动（抑制 8bit 量化条带；默认不加）。"""
    x = np.asarray(img_float, np.float32)
    if dither and dither > 0:
        rng = np.random.default_rng(seed)
        x = x + rng.uniform(-dither, dither, x.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def save_16bit(img_float01, path):
    """把 [0,1] 的 float 图存成 16-bit PNG（避免再被压回 8-bit 丢精度）。

    注意：PIL 不能直接存 3 通道 16-bit，这里用 cv2 编码后自己写字节，
    同时避开 cv2.imwrite 对中文路径的编码问题。
    """
    arr = np.clip(np.asarray(img_float01, dtype=np.float32), 0.0, 1.0)
    arr16 = np.round(arr * 65535.0).astype(np.uint16)
    if arr16.ndim == 3 and arr16.shape[2] == 3:
        arr16 = cv2.cvtColor(arr16, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr16)
    if not ok:
        raise RuntimeError(f"16-bit PNG 编码失败: {path}")
    with open(path, "wb") as fp:
        fp.write(buf.tobytes())


# ----------------------------------------------------------------------------
# 统计兼容（旧对比脚本用）
# ----------------------------------------------------------------------------
def auto_decision(img_rgb, mean=None, chroma_noise=None):
    """返回 dict(mean, chroma_noise, mode="unified")。

    2026-12-19 起最终版不再按整图做二选一（"分段"）：所有图先得常规输出，再由
    `tile_gate_mask` 对"暗且增益大"的 8×8 块做近黑限增益；所以这里只提供统计量，
    mode 固定为 "unified"（旧脚本里 near_black/skip/normal 的分支标签已废弃）。
    """
    arr = np.asarray(img_rgb)
    if mean is None:
        mean = float(np.mean(arr))
    if chroma_noise is None:
        chroma_noise = estimate_chroma_noise(arr)
    return dict(mode="unified", mean=float(mean), chroma_noise=float(chroma_noise))
