r"""用 Zero-DCE 增强自己的照片（最终版 = --preprocess auto）。

用法（Windows，命令行）：
    python enhance.py <照片或文件夹> [选项]

常用选项：
    -o / --out DIR        输出目录（默认：第一张照片旁边的 "enhanced" 文件夹）
    -m / --model NAME     official | sice | edge | lol | 直接给 .pth 路径
                          （默认 sice=论文配方复现；edge=额外加了论文 (4.12) Sobel 边缘损失）
    -c / --compare        额外生成"原图 | 增强"并排对比图
    -j / --jpg            输出 JPEG（默认：输入是 jpg 就存 jpg，其它存 png）
    -s / --scale N        先把长边缩到 N 再处理（默认 0=不缩放）
    --tile                强制分块处理（超大清不了显存时用）
    --bit16               输出 16-bit PNG（--preprocess auto 时保留浮点结果再存）
    --preprocess auto     最终版管线（= 3_去马赛克最终版.bat）：DCE 出图 → 常规输出（只对平坦区色度去噪 +
                          幅度还原，Y 不动）→ 统一近黑门控（8×8 块：块内 Y<8 占比≥0.80 且 暗区平均增益>8× 才选中）
                          → 选中块做近黑限增益（中性抬亮 γ=0.45、增益上限 8×、近黑区色度 fuse2_50）→ 与常规输出按块权重混合
    --preprocess none     不对结果做任何预处理/后处理（纯 DCE 输出；不写 --preprocess 时的默认行为）
    --gate-mode off       走常规输出，不做统一近黑门控（消融用）
    --chroma-mode light   （默认）常规输出的色度平滑方式：light=按输入色度噪声分段平滑；desat=全局去饱和；none=不碰色度
    --shadow-lift 0       暗部补偿（0=关，默认；-1=旧自动：仅 --preprocess auto 且输入均值<15 时 Y+4；或直接给级数）
    --y-gain 1.0 / --target-mean 0   输出亮度微调（默认不动；高光不削）
    --nb-gain-cap 8.0     近黑中性抬亮的倍率上限（out/in；0=不限）
    --tile-*              统一门控与近黑限增益的参数（默认值即最终版；消融实验别改）

已删除（2026-12-19，见 docs/待清理清单_20261219.md）：
    --dehaze / --dehaze-mode、--auto-strength、--v4-* / --preprocess v4、--preprocess mosaic|light|dark|strong、
    --denoise/--deblock/--prelift/--post/--guided/--limit-dark、--dark-gain-cap、--gate-sc/--gate-flat、
    --near-black-mean、--near-black-mode、--nb-y-gain、--nb-black-anchor、--nb-strength 及旧 score/mean 分流分支。

例：
    python enhance.py D:\照片\夜景.jpg
    python enhance.py D:\照片\全家福 -o D:\增强结果 -c
    python enhance.py "D:\照片\夜景.jpg" -m official
    python enhance.py "D:\照片\夜景.jpg" --preprocess auto -c        # 最终版（治马赛克）
"""
import argparse
import glob
import os
import sys
import time
import warnings

import numpy as np
import cv2
import torch
from PIL import Image, ImageOps

if sys.platform == "win32":          # 让控制台能正常显示中文
    try:
        os.system("chcp 65001 >nul")
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:                # noqa: BLE001
        pass

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(ROOT, "Zero-DCE", "Zero-DCE_code")
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
warnings.filterwarnings("ignore")

import model  # noqa: E402
import preprocess as pp  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
_FALLBACK_USED = {}


def _w(rel, backup):
    """权重路径：优先用 Zero-DCE_code 下的训练目录；若不存在（例如换机器只 clone 了仓库），
    回退到仓库里随代码一起提交的 weights/ 目录，保证开箱可用。
    注意：发生回退时会记入 _FALLBACK_USED，main() 启动时会打印 [warn]，避免"以为用了 A 权重其实用了 B"。"""
    p = os.path.join(CODE, rel)
    if os.path.exists(p):
        return p
    q = os.path.join(ROOT, "weights", backup)
    if os.path.exists(q):
        _FALLBACK_USED[rel] = backup
        return q
    return p


def warn_fallbacks():
    for rel, backup in sorted(_FALLBACK_USED.items()):
        print(f"[warn] 训练目录权重缺失：{rel} → 已回退到 weights/{backup}")
        print(f"       （要使用训练目录里的权重，请确认 {os.path.join(CODE, rel)} 存在）")


MODELS = {
    "official": _w(os.path.join("snapshots", "Epoch99.pth"), "official_Epoch99.pth"),
    "sice": _w(os.path.join("snapshots_sice", "Epoch50.pth"), "sice_Epoch50.pth"),
    "edge": _w(os.path.join("snapshots_sice_edge", "Epoch49.pth"), "edge_Epoch49.pth"),
    "lol": _w(os.path.join("snapshots_run", "Epoch199.pth"), "sice_Epoch49.pth"),
}
_net_cache = {}


def get_net(path):
    if path not in _net_cache:
        if not os.path.exists(path):
            raise SystemExit(f"找不到权重文件: {path}")
        net = model.enhance_net_nopool()
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        net.eval()
        if torch.cuda.is_available():
            net = net.cuda()
        _net_cache[path] = net
        print(f"[模型] {path}")
    return _net_cache[path]


def _run_float(net, arr, half=False):
    """arr: HxWx3 float32 [0,1] -> 增强结果 float32 [0,1]"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.no_grad():
        if half and device == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                _, out, _ = net(t)
        else:
            _, out, _ = net(t)
    return out.float().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy()


def _run(net, arr, half=False):
    """arr: HxWx3 float32 [0,1] -> enhanced np.uint8"""
    out = _run_float(net, arr, half=half)
    return (out * 255.0 + 0.5).astype(np.uint8)


def enhance_image(net, pil, force_tile=False, return_float=False):
    """整图处理；显存不够时自动降级 fp16 → 分块。返回 (结果, 模式说明)"""
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    if force_tile:
        return _tiled(net, pil), "tile(force)"
    # 超大图（>6MP）直接分块：整图 fp32 会把中间特征图撑到 GB 级（显存 OOM 后本机内存也会被拖垮）
    W0, H0 = pil.size
    if W0 * H0 > 6_000_000:
        out = _tiled(net, pil)
        return (out if return_float else out), "tile(auto,big)"
    try:
        out = _run_float(net, arr)
        mode = "full/fp32"
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        try:
            out = _run_float(net, arr, half=True)
            mode = "full/fp16"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            return _tiled(net, pil), "tile"
    if return_float:
        return out, mode
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8)), mode


def _tiled(net, pil, tile=1024, overlap=128):
    """分块（带重叠，只取每块内侧）处理超大图，避免显存爆掉。"""
    W, H = pil.size
    out = Image.new("RGB", (W, H))
    step = tile - overlap
    m = overlap // 2
    for y in range(0, H, step):
        for x in range(0, W, step):
            x2, y2 = min(x + tile, W), min(y + tile, H)
            crop = pil.crop((x, y, x2, y2))
            res = Image.fromarray(_run(net, np.asarray(crop, dtype=np.float32) / 255.0, half=True))
            ix1 = x + (0 if x == 0 else m)
            iy1 = y + (0 if y == 0 else m)
            ix2 = x2 - (0 if x2 == W else m)
            iy2 = y2 - (0 if y2 == H else m)
            out.paste(res.crop((ix1 - x, iy1 - y, ix2 - x, iy2 - y)), (ix1, iy1))
    return out


_OUT_SUFFIX = ("_enhanced", "_enhanced16", "_compare")


def _is_prev_output(path):
    """跳过上一次增强的输出（避免"把结果再增强一遍"；对文件夹递归/重复运行时尤其重要）。"""
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem.endswith(_OUT_SUFFIX):
        return True
    parts = os.path.abspath(path).replace("\\", "/").split("/")
    for d in parts[:-1]:
        if d.endswith("结果") or d in ("enhanced", "去马赛克最终版结果", "Zero原版结果", "边缘增强结果"):
            return True
    return False


def collect_inputs(paths):
    files = []
    for p in paths:
        p = os.path.abspath(p.strip('"'))
        if os.path.isdir(p):
            for ext in EXTS:
                files += glob.glob(os.path.join(p, "**", "*" + ext), recursive=True)
                files += glob.glob(os.path.join(p, "**", "*" + ext.upper()), recursive=True)
        elif os.path.isfile(p):
            files.append(p)
        else:
            print(f"[跳过] 找不到: {p}")
    files = [f for f in files if not _is_prev_output(f)]
    return sorted(dict.fromkeys(files))


def _to_u8(raw):
    if isinstance(raw, np.ndarray) and raw.dtype != np.uint8:
        return (np.clip(raw, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return np.asarray(raw).astype(np.uint8)


def _normal_post(u8, im, args, pp, cn_in):
    """常规流程的输出侧：只对色度做轻度平滑（不动亮度/纹理）。
    light=按输入色度噪声分段平滑（最终版默认）；desat=全局去饱和（消融）；none=不碰色度（消融）。"""
    if args.chroma_mode == "light":
        _s = float(pp.chroma_light_strength(cn_in))
        if _s > 0:
            _noise = float(pp.estimate_noise(u8))
            u8 = pp.chroma_denoise_flat(u8, np.asarray(im), _noise, strength=_s, target_amp=None)
            u8 = pp.quantize8(np.asarray(u8, dtype=np.float32))
    elif args.chroma_mode == "desat":
        _ycc = cv2.cvtColor(u8.astype(np.float32), cv2.COLOR_RGB2YCrCb)
        _k = 1.0 - 0.15 * min(1.0, float(pp.chroma_light_strength(cn_in)))
        _ycc[..., 1] = 128 + (_ycc[..., 1] - 128) * _k
        _ycc[..., 2] = 128 + (_ycc[..., 2] - 128) * _k
        u8 = np.clip(cv2.cvtColor(_ycc, cv2.COLOR_YCrCb2RGB), 0, 255).astype(np.uint8)
    return u8


def main():
    ap = argparse.ArgumentParser(description="用 Zero-DCE 增强自己的照片（--preprocess auto = 最终版）")
    ap.add_argument("inputs", nargs="+", help="照片文件或文件夹（可多个）")
    ap.add_argument("-o", "--out", default=None, help="输出目录")
    ap.add_argument("-m", "--model", default="sice", help="official|sice|edge|lol|.pth 路径")
    ap.add_argument("-c", "--compare", action="store_true", help="生成并排对比图")
    ap.add_argument("-j", "--jpg", action="store_true", help="输出 jpg")
    ap.add_argument("-s", "--scale", type=int, default=0, help="长边缩放到 N 像素（0=不缩放）")
    ap.add_argument("--tile", action="store_true", help="强制分块处理")
    ap.add_argument("--preprocess", choices=["auto", "none"], default=None,
                    help="auto=最终版（常规输出 + 统一近黑门控）；none/不写=纯 DCE 输出（无预处理/后处理）")
    ap.add_argument("--chroma-mode", choices=["light", "desat", "none"], default="light",
                    help="常规输出的色度处理：light=按色度噪声分段平滑（默认）；desat=全局去饱和；none=不碰色度")
    ap.add_argument("--gate-mode", choices=["unified", "off"], default="unified",
                    help="统一近黑门控：unified=默认（8×8 块级：Y<8 且 增益>8×）；off=只做常规输出")
    ap.add_argument("--tile-gate-grid", type=int, default=8, help="统一门控分块数（grid×grid，默认 8）")
    ap.add_argument("--tile-dark-thr", type=float, default=8.0, help="统一门控的暗像素阈值 Y（默认 8.0）")
    ap.add_argument("--tile-dark-frac", type=float, default=0.80, help="块内暗像素占比阈值（默认 0.80）")
    ap.add_argument("--tile-gain-thr", type=float, default=8.0, help="块内暗区平均增益阈值（默认 8.0×）")
    ap.add_argument("--tile-ramp-dark", type=float, default=0.70,
                    help="bilinear 过渡：块暗占比从该值到 dark_frac 线性给分（默认 0.70）")
    ap.add_argument("--tile-ramp-gain", type=float, default=6.0,
                    help="bilinear 过渡：块暗区增益从该值到 gain_thr 线性给分（默认 6.0）")
    ap.add_argument("--tile-transition", choices=["none", "bilinear"], default="none",
                    help="块交界过渡：none=旧版硬选块+高斯羽化；bilinear=连续评分+双线性铺图（实验用，尚未设默认）")
    ap.add_argument("--tile-feather", type=float, default=0.25, help="门控块掩码羽化强度（0=硬切换，越大过渡越宽；默认 0.25）")
    ap.add_argument("--tile-l0", type=float, default=2.0, help="ldg 完全替换的亮度上界 l0（默认 2.0）")
    ap.add_argument("--tile-l1", type=float, default=8.0, help="ldg 羽化到不动的亮度上界 l1（默认 8.0）")
    ap.add_argument("--tile-strength", type=float, default=0.80, help="ldg 混合强度（默认 0.80）")
    ap.add_argument("--tile-chroma-mode", choices=["neutral", "keep", "blend", "fuse"], default="fuse",
                    help="近黑门控区的色度处理：fuse=保色+混合融合（默认，等价 fuse2_50：cap=2、k=0.50、w=0.5）；"
                         "neutral=置中性（旧默认，偏灰）；keep=保输入色度；blend=按比例保留常规输出色度")
    ap.add_argument("--tile-chroma-cap", type=float, default=2.0, help="keep/fuse 的输入色度放大上限（默认 2.0）")
    ap.add_argument("--tile-chroma-k", type=float, default=0.50, help="blend/fuse 的常规输出色度比例 k（默认 0.50）")
    ap.add_argument("--tile-chroma-w", type=float, default=0.5, help="fuse 的权重：保色（输入色度）占比 w（默认 0.5）")
    ap.add_argument("--dark-gamma", type=float, default=0.45,
                    help="近黑抬亮的 gamma（越大越暗；0.45=默认，0.55=旧默认，1.0=几乎不提亮）")
    ap.add_argument("--dark-smooth", type=int, default=8,
                    help="近黑区抬亮前对亮度做大模糊的半径（消除 8bit 台阶造成硬灰块）")
    ap.add_argument("--nb-gain-cap", type=float, default=8.0,
                    help="近黑中性抬亮的倍率上限（out/in；0=不限。默认 8，低于模型暗区增益 10~13×）")
    ap.add_argument("--shadow-lift", type=float, default=0.0,
                    help="阴影补偿（Y 通道暗部抬几级）；0=关闭（默认）；-1=旧自动（--preprocess auto 且输入均值<15 时抬 4 级）；或直接给级数")
    ap.add_argument("--y-gain", type=float, default=1.0,
                    help="输出亮度增益（Y 通道 gamma 提亮，>1 提亮、高光不削；默认 1.0 不动）")
    ap.add_argument("--target-mean", type=float, default=0.0,
                    help="把输出 Y 均值拉到目标值（0~255；默认 0=关闭）")
    ap.add_argument("--bit16", action="store_true", help="输出 16-bit PNG")
    args = ap.parse_args()
    warn_fallbacks()

    auto_mode = (args.preprocess or "").lower() == "auto"
    if auto_mode:
        print("[预处理] 最终版（统一近黑门控 Y<8 + 近黑区色度 fuse2_50）："
              "常规输出只动色度 → 暗且增益大的 8×8 块走近黑限增益并羽化混合")

    ckpt = MODELS.get(args.model.lower(), args.model)
    net = get_net(ckpt)

    files = collect_inputs(args.inputs)
    if not files:
        raise SystemExit("没有找到任何图片（支持 jpg/jpeg/png/bmp/tif/webp）")

    first_dir = os.path.dirname(files[0]) if os.path.isfile(files[0]) else files[0]
    outdir = args.out or os.path.join(first_dir, "enhanced")
    os.makedirs(outdir, exist_ok=True)
    print(f"[输入] {len(files)} 张\n[输出] {outdir}\n")

    done = 0
    t_all = time.time()
    for i, f in enumerate(files, 1):
        try:
            im = ImageOps.exif_transpose(Image.open(f))
            im = im.convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(files)}] 读取失败 {os.path.basename(f)}: {e}")
            continue
        if args.scale and max(im.size) > args.scale:
            r = args.scale / max(im.size)
            im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)

        t0 = time.time()
        try:
            # ① Zero-DCE 增强（bit16 时保留 float 结果，避免再被压回 8-bit）
            _need_float = args.bit16
            raw, mode = enhance_image(net, im, args.tile, return_float=_need_float)
            # ② 输出侧处理
            if auto_mode:
                _dec = pp.auto_decision(np.asarray(im))
                _cn_in = float(_dec["chroma_noise"])
                u8 = _normal_post(_to_u8(raw), im, args, pp, _cn_in)
                _gate_src = "常规输出"
                if args.gate_mode == "unified":
                    # 统一近黑门控（默认）：整图跑常规输出 reg，再把"暗且增益过大"的块按 ldg 混合
                    _y_in = pp.y601_u8(np.asarray(im))
                    _y_dce = pp.y601_u8(_to_u8(raw))
                    _w, _wi = pp.tile_gate_mask(
                        _y_in, _y_dce, grid=args.tile_gate_grid,
                        dark_thr=args.tile_dark_thr, dark_frac=args.tile_dark_frac,
                        gain_thr=args.tile_gain_thr, feather=args.tile_feather,
                        transition=args.tile_transition,
                        ramp_frac=args.tile_ramp_dark, ramp_gain=args.tile_ramp_gain)
                    print(f"    [统一门控] Y<{args.tile_dark_thr:g} 增益>{args.tile_gain_thr:g}×："
                          f"选中 {_wi['n_tiles_selected']}/{_wi['n_tiles_total']} 块"
                          f"（{_wi['sel_area_ratio'] * 100:4.1f}% 面积）| 过渡={args.tile_transition}"
                          f" | 近黑区色度={args.tile_chroma_mode}"
                          f"（cap={args.tile_chroma_cap:g}, k={args.tile_chroma_k:g}, w={args.tile_chroma_w:g}）")
                    if _wi["n_tiles_selected"] > 0:
                        _ldg = pp.quantize8(pp.limit_dark_gain(
                            u8, np.asarray(im), l0=args.tile_l0, l1=args.tile_l1,
                            gamma=args.dark_gamma, strength=args.tile_strength,
                            smooth_radius=args.dark_smooth, gain_cap=args.nb_gain_cap,
                            chroma_mode=args.tile_chroma_mode, chroma_cap=args.tile_chroma_cap,
                            chroma_k=args.tile_chroma_k, chroma_w=args.tile_chroma_w))
                        _blend = (_w[..., None] * _ldg.astype(np.float32)
                                  + (1.0 - _w[..., None]) * u8.astype(np.float32))
                        u8 = pp.quantize8(_blend)
                    _gate_src = "统一近黑门控"
                out_f = u8.astype(np.float32) / 255.0
                out = out_f if args.bit16 else Image.fromarray(u8)
                mode = f"{mode}, {_gate_src}"
            else:
                # 纯 DCE（--preprocess none 或不写）：不做任何预处理/后处理
                out_f = raw if isinstance(raw, np.ndarray) else np.asarray(raw, dtype=np.float32) / 255.0
                out = raw if (args.bit16 or isinstance(raw, Image.Image)) else Image.fromarray(raw)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(files)}] 处理失败 {os.path.basename(f)}: {e}")
            continue
        dt = time.time() - t0

        # 阴影补偿（可选，默认关闭）：旧管线用于抵消"去噪后阴影变暗"约 1~4 级；
        # 当前默认经 A/B 验证不再需要，默认 0；--shadow-lift -1 可恢复旧自动行为（auto 且输入均值<15 时 Y+4）。
        _lift = args.shadow_lift
        if _lift < 0:
            _m = float(np.mean(np.asarray(im.convert("L"), dtype=np.float32)))
            _lift = 4.0 if (_m < 15.0 and auto_mode) else 0.0
        if _lift > 0:
            if args.bit16:
                out_f = pp.shadow_lift_float(out_f, lift=_lift)
                out = out_f
            else:
                _u8 = np.asarray(out if isinstance(out, Image.Image) else out, dtype=np.uint8)
                out = Image.fromarray(pp.shadow_lift(_u8, lift=_lift))
        # 亮度微调（默认关闭）：--target-mean 先拉均值，--y-gain 再乘增益（Y gamma，高光不削）
        if args.target_mean > 0 or abs(args.y_gain - 1.0) > 1e-3:
            if args.bit16:
                _u8 = np.clip(np.asarray(out_f, np.float32), 0.0, 1.0)
                _u8 = (np.clip(_u8, 0, 1) * 255.0 + 0.5).astype(np.uint8)
            else:
                _u8 = np.asarray(out if isinstance(out, Image.Image) else out, dtype=np.uint8)
            if args.target_mean > 0:
                _u8 = pp.y_gamma_to_mean(_u8, args.target_mean)
            if abs(args.y_gain - 1.0) > 1e-3:
                _u8 = pp.y_gamma_from_gain(_u8, args.y_gain)
            out = Image.fromarray(_u8)
            if args.bit16:
                out_f = _u8.astype(np.float32) / 255.0
        base = os.path.splitext(os.path.basename(f))[0]
        save_jpg = args.jpg or os.path.splitext(f)[1].lower() in (".jpg", ".jpeg")
        if args.bit16:
            outp = os.path.join(outdir, base + "_enhanced16.png")
            pp.save_16bit(out_f, outp)
            out8 = Image.fromarray((np.clip(out_f, 0, 1) * 255.0 + 0.5).astype(np.uint8))
            ext = ".png"
        else:
            out8 = out if isinstance(out, Image.Image) else Image.fromarray(out)
            ext = ".jpg" if save_jpg else ".png"
            outp = os.path.join(outdir, base + "_enhanced" + ext)
            if save_jpg:
                out8.save(outp, quality=95, subsampling=1)
            else:
                out8.save(outp)

        if args.compare:
            w, h = im.size
            canvas = Image.new("RGB", (w * 2 + 8, h), (20, 20, 20))
            canvas.paste(im, (0, 0))
            canvas.paste(out8, (w + 8, 0))
            cp = os.path.join(outdir, base + "_compare" + (".jpg" if save_jpg else ".png"))
            if save_jpg:
                canvas.save(cp, quality=92, subsampling=1)
            else:
                canvas.save(cp)

        before = float(pp._luma601(np.asarray(im)).mean())
        after = float(pp._luma601(out8).mean())
        print(f"[{i}/{len(files)}] {os.path.basename(f):28s} {im.width}x{im.height}  "
              f"亮度Y {before:5.1f} → {after:5.1f}   {dt:4.1f}s  ({mode})  -> {os.path.basename(outp)}")
        done += 1

    print(f"\n完成 {done}/{len(files)} 张，用时 {time.time() - t_all:.1f}s，输出目录：{outdir}")


if __name__ == "__main__":
    main()
