r"""用 Zero-DCE 增强自己的照片（可选：马赛克预处理 + 16-bit 输出）。

用法（Windows，命令行）：
    & C:\Users\12983\Documents\repro\.venv\Scripts\python.exe C:\Users\12983\Documents\repro\enhance.py <照片或文件夹> [更多...]

常用选项：
    -o / --out DIR        输出目录（默认：第一张照片旁边的 "enhanced" 文件夹）
    -m / --model NAME     official | sice | edge | lol | 直接给 .pth 路径
                          （默认 sice=论文配方复现；edge=额外加了论文 (4.12) Sobel 边缘损失）
    -c / --compare        额外生成"原图 | 增强"并排对比图
    -j / --jpg            输出 JPEG（默认：输入是 jpg 就存 jpg，其它存 png）
    -s / --scale N        先把长边缩到 N 再处理（默认 0=不缩放）
    --tile                强制分块处理（超大清不了显存时用）

马赛克预处理（默认全关，不写就和以前完全一样）：
    --denoise FLOAT       色度优先降噪强度（0=关；1=推荐；2=很强）
    --deblock FLOAT       JPEG 8x8 去块强度（0=关；1=推荐）
    --prelift FLOAT       增强前暗部轻抬（0=关；0.15=推荐）
    --post FLOAT          增强后保边平滑（0=关；1=推荐）
    --bit16               输出 16-bit PNG（避免再被压回 8-bit）
    --preprocess preset   一键预设：auto（推荐，E10 场景自适应）/ mosaic（旧版 E9）/ light / dark

例：
    python enhance.py D:\照片\夜景.jpg
    python enhance.py D:\照片\全家福 -o D:\增强结果 -c
    python enhance.py "D:\照片\夜景.jpg" -m official
    python enhance.py "D:\照片\夜景.jpg" --preprocess auto -c        # 治马赛克（推荐）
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
import preprocess as pp
import preprocess_v4 as ppv4  # noqa: E402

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
# 预处理预设：--preprocess 一键选
PRESETS = {
    # auto = E10 场景自适应：先估噪声/块效应，再决定要不要降噪/去块/轻抬；
    # 后处理只在暗图上做"只动亮度"的近黑限增益 + 近黑区掩码色度降噪
    "auto": dict(denoise=-1.0, deblock=-1.0, prelift=-1.0, guided=0.0, limit_dark=-1.0,
                 dark_gamma=0.60, dark_smooth=8),
    # mosaic（推荐）：轻度预处理 + 亮度引导色度平滑 + 近黑区限增益（消除彩色大斑块）
    "mosaic": dict(denoise=0.5, deblock=0.5, prelift=0.10, guided=0.5, limit_dark=0.80, dark_gamma=0.55, dark_smooth=8),
    # v4：保守预处理 + A+B 色度去噪（色度噪声判据 + 引导羽化），只动色度不动亮度结构
    "v4": dict(denoise=-1.0, deblock=-1.0, prelift=-1.0, guided=0.0, limit_dark=-1.0,
               dark_gamma=0.55, dark_smooth=8),
    # light（温和）：一般夜景，尽量少动细节
    "light": dict(denoise=0.4, deblock=0.0, prelift=0.06, guided=0.3, limit_dark=0.0, dark_gamma=0.70, dark_smooth=8),
    # dark（极暗）：更猛一点
    "dark": dict(denoise=1.0, deblock=1.0, prelift=0.20, guided=0.8, limit_dark=1.0, dark_gamma=0.50, dark_smooth=10),
    # 兼容旧名字
    "strong": dict(denoise=1.0, deblock=1.0, prelift=0.20, guided=0.8, limit_dark=1.0, dark_gamma=0.50, dark_smooth=10),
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
    return sorted(dict.fromkeys(files))



def _to_u8(raw):
    if isinstance(raw, np.ndarray) and raw.dtype != np.uint8:
        return (np.clip(raw, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return np.asarray(raw).astype(np.uint8)


def _normal_post(u8, im, args, pp, cn_in):
    """常规流程的输出侧：只对色度做轻度平滑（不动亮度/纹理）。"""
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


def _near_black_post(u8, im, args, pp):
    """抗马赛克分支的输出侧：色度引导平滑 + 近黑限增益（中性抬亮/保结构）。"""
    _cn_nb = float(pp.estimate_chroma_noise(np.asarray(im)))
    _s_nb = (float(np.clip(0.35 + 0.9 * _cn_nb, 0.35, 1.0))
             if args.nb_strength == "auto" else 1.0)
    if args.near_black_mode == "off":
        print("    [近黑] off：不做任何后处理（等价模型原样输出）")
        return np.asarray(u8, np.uint8)
    if args.near_black_mode == "light":
        print(f"    [近黑] light：只做色度轻平滑（强度 {_s_nb:.2f}），不抬亮")
        u8 = pp.chroma_guided_smooth(u8, luma_guide=u8, radius=2, eps=1e-3, strength=0.35 * _s_nb)
        return pp.quantize8(np.asarray(u8, np.float32))
    print(f"    [近黑] 色度噪声 {_cn_nb:.2f} → 强度 {_s_nb:.2f}（{args.near_black_mode}，"
          f"γ={args.dark_gamma:g}，抬亮上限={args.nb_gain_cap:g}×，近黑提亮={args.nb_y_gain:g}，luma=BT.601 Y'）")
    u8 = pp.chroma_guided_smooth(u8, luma_guide=u8, radius=2, eps=1e-3, strength=0.5 * _s_nb)
    if args.near_black_mode == "cap":
        u8 = pp.quantize8(pp.limit_dark_gain_cap(
            u8, np.asarray(im), l0=3.0, l1=12.0, gain_cap=args.dark_gain_cap,
            strength=0.80 * _s_nb, smooth_radius=args.dark_smooth,
            black_anchor=args.nb_black_anchor),)
    else:
        u8 = pp.quantize8(pp.limit_dark_gain(
            u8, np.asarray(im), l0=3.0, l1=12.0, gamma=args.dark_gamma,
            strength=0.80 * _s_nb, smooth_radius=args.dark_smooth,
            black_anchor=args.nb_black_anchor, gain_cap=args.nb_gain_cap),)
    if args.nb_y_gain and abs(float(args.nb_y_gain) - 1.0) > 1e-6:
        u8 = pp.y_gamma_from_gain(u8, float(args.nb_y_gain))
    return u8

def main():
    ap = argparse.ArgumentParser(description="用 Zero-DCE 增强自己的照片（可选马赛克预处理）")
    ap.add_argument("inputs", nargs="+", help="照片文件或文件夹（可多个）")
    ap.add_argument("-o", "--out", default=None, help="输出目录")
    ap.add_argument("-m", "--model", default="sice", help="official|sice|edge|lol|.pth 路径")
    ap.add_argument("-c", "--compare", action="store_true", help="生成并排对比图")
    ap.add_argument("-j", "--jpg", action="store_true", help="输出 jpg")
    ap.add_argument("-s", "--scale", type=int, default=0, help="长边缩放到 N 像素（0=不缩放）")
    ap.add_argument("--tile", action="store_true", help="强制分块处理")
    # 马赛克预处理
    ap.add_argument("--preprocess", default=None, help="预设：auto（默认入口，统一近黑门控 Y<8）| light | dark | strong（旧预设 mosaic 仍可用）")
    ap.add_argument("--denoise", type=float, default=0.0, help="色度优先降噪强度（0=关, 1=推荐）")
    ap.add_argument("--deblock", type=float, default=0.0, help="JPEG 去块强度（0=关, 1=推荐）")
    ap.add_argument("--prelift", type=float, default=0.0, help="增强前暗部轻抬（0=关, 0.15=推荐）")
    ap.add_argument("--post", type=float, default=0.0, help="增强后双边平滑（旧参数，一般不用）")
    ap.add_argument("--guided", type=float, default=0.0, help="增强后亮度引导的色度平滑（推荐 0.5~0.8）")
    ap.add_argument("--limit-dark", type=float, default=0.0,
                    help="近黑区限增益：0=关，0.85=推荐（用中性抬亮替代彩色放大，消除大色块）")
    ap.add_argument("--dark-gamma", type=float, default=0.45,
                    help="近黑区抬亮的 gamma（越大越暗；0.45=默认，0.55=旧默认，1.0=几乎不提亮）")
    ap.add_argument("--dark-gain-cap", type=float, default=6.0,
                    help="近黑区限增益上限（cap 模式；越小越保守，默认 6.0）")
    ap.add_argument("--dark-smooth", type=int, default=8,
                    help="近黑区抬亮前对亮度做大模糊的半径（消除 8bit 台阶造成的硬灰块）")
    ap.add_argument("--near-black-mean", type=float, default=5.0,
                    help="近黑分支的亮度门槛（默认 5.0；仅消融实验用，正式版勿改）")
    ap.add_argument("--nb-y-gain", type=float, default=1.2,
                    help="近黑分支专用整体提亮增益（只作用于近黑分支；默认 1.2≈+20%%，1.0=不提亮）")
    ap.add_argument("--nb-gain-cap", type=float, default=8.0,
                    help="近黑中性抬亮的倍率上限（out/in；0=不限。默认 8，低于模型暗区增益 10~13×）")
    ap.add_argument("--near-black-mode", choices=["replace", "cap", "light", "off"], default="replace",
                    help="近黑分支处理：replace=中性抬亮替换（默认）；light=只做色度轻平滑、不抬亮；off=不做后处理（等价模型原样）；cap=限增益实验档")
    ap.add_argument("--gate-mode", choices=["unified", "off", "score", "mean"], default="unified",
                    help="输出侧流程：unified=默认，统一近黑门控（tile8 + 增益>8 + Y<8，实验 2026-12-18 推荐）；"
                         "off=保持常规输出（只色度去噪）；score=输出马赛克评分触发（消融用）；mean=按输入 mean<5 硬分流（旧逻辑）")
    ap.add_argument("--tile-gate-grid", type=int, default=8, help="统一门控分块数（grid×grid，默认 8）")
    ap.add_argument("--tile-dark-thr", type=float, default=8.0, help="统一门控的暗像素阈值 Y（默认 8.0）")
    ap.add_argument("--tile-dark-frac", type=float, default=0.80, help="块内暗像素占比阈值（默认 0.80）")
    ap.add_argument("--tile-gain-thr", type=float, default=8.0, help="块内暗区平均增益阈值（默认 8.0×）")
    ap.add_argument("--tile-l0", type=float, default=2.0, help="ldg 完全替换的亮度上界 l0（默认 2.0，配 Y<8）")
    ap.add_argument("--tile-l1", type=float, default=8.0, help="ldg 羽化到不动的亮度上界 l1（默认 8.0，配 Y<8）")
    ap.add_argument("--tile-strength", type=float, default=0.80, help="ldg 混合强度（默认 0.80）")
    ap.add_argument("--tile-chroma-mode", choices=["neutral", "keep", "blend", "fuse"], default="fuse",
                    help="近黑门控区的色度处理：fuse=保色+混合融合（默认，等价 fuse2_50：cap=2、k=0.50、w=0.5）；"
                         "neutral=置中性（偏灰，旧默认）；keep=保输入色度；blend=按比例保留常规输出色度")
    ap.add_argument("--tile-chroma-cap", type=float, default=2.0, help="keep/fuse 的输入色度放大上限（默认 2.0）")
    ap.add_argument("--tile-chroma-k", type=float, default=0.50, help="blend/fuse 的常规输出色度比例 k（默认 0.50）")
    ap.add_argument("--tile-chroma-w", type=float, default=0.5, help="fuse 的权重：保色（输入色度）占比 w（默认 0.5）")
    ap.add_argument("--gate-sc", type=float, default=2.0,
                    help="gate 阈值：输出暗区残余色度高频噪声（默认 2.0）")
    ap.add_argument("--gate-flat", type=float, default=0.03,
                    help="gate 阈值：输出暗区平坦块占比（0~1，默认 0.03）")
    ap.add_argument("--nb-black-anchor", type=float, default=0.0,
                    help="近黑分支黑点重锚（0=关；3~8 灰阶）：把中性抬亮的灰底压掉，减少画面发灰")
    ap.add_argument("--nb-strength", choices=["auto", "fixed"], default="fixed",
                    help="近黑分支强度：fixed=固定 1.0（默认，配合 replace 最优）；auto=按输入色度噪声自适应（cap 实验档用）")
    ap.add_argument("--dehaze-mode", default="knee", choices=["knee", "subtract", "rescale"],
                    help="去灰底方式：subtract 只扣灰位（画面变暗，可再用 --target-mean 提亮）；"
                         "rescale 扣完重拉到 0~255（更亮，强档易过曝）")
    ap.add_argument("--dehaze", type=float, default=0.0,
                    help="去掉灰底/灰蒙感（0=关；0.6~1.0 推荐）= 按 Y 的 p5 灰位扣除并重拉到 0~255，只动亮度")
    ap.add_argument("--y-gain", type=float, default=1.0,
                    help="输出亮度增益（Y 通道 gamma 提亮，>1 提亮、高光不削；默认 1.0 不动）")
    ap.add_argument("--target-mean", type=float, default=0.0,
                    help="把输出 Y 均值拉到目标值（0~255；默认 0=关闭）")
    ap.add_argument("--auto-strength", type=float, default=-1.0,
                    help="auto 模式强度；-1=自动（A 档：非近黑图不做亮度预处理、仅按色度噪声轻平滑；近黑图强处理），1.0=强制全强度，0=完全等价原版，也可给 0~2")
    ap.add_argument("--chroma-mode", choices=["light", "smooth", "desat", "none"], default="light",
                    help="auto 模式下如何处理色度：light=只做轻度色度平滑(不动亮度/纹理，推荐想少噪点又想保颗粒时用)；smooth=局部平滑(更干净但可能出色块边界)；desat=全局等比去饱和；none=完全不碰色度")
    ap.add_argument("--v4-strength", type=float, default=0.9, help="v4 色度去噪强度（默认 0.9）")
    ap.add_argument("--v4-tau", type=float, default=5.0, help="v4 色度噪声阈值（越大越保守）")
    ap.add_argument("--v4-beta", type=float, default=1.6, help="v4 亮度结构保护系数（越大越保护真实彩边）")
    ap.add_argument("--v4-guide", type=int, default=16, help="v4 权重羽化半径（像素）")
    ap.add_argument("--shadow-lift", type=float, default=0.0,
                    help="阴影补偿（Y 通道暗部抬几级）；0=关闭（默认，2026-12-18 起：当前默认管线不再加）；-1=旧自动（启用预处理且输入均值<15 时抬 4 级）；也可直接给级数")
    ap.add_argument("--bit16", action="store_true", help="输出 16-bit PNG")
    args = ap.parse_args()
    warn_fallbacks()
    # 新抖动模式下不再重复做旧抖动（避免双重抖动/混淆）

    # 预设 → 具体参数（显式给出的参数优先）
    if args.preprocess:
        key = args.preprocess.lower()
        if key not in PRESETS:
            raise SystemExit(f"未知预设 {key}，可选：{', '.join(PRESETS)}")
        p = PRESETS[key]
        if args.denoise == 0.0:
            args.denoise = p["denoise"]
        if args.deblock == 0.0:
            args.deblock = p["deblock"]
        if args.prelift == 0.0:
            args.prelift = p["prelift"]
        if args.post == 0.0:
            args.post = 0.0
        if args.guided == 0.0:
            args.guided = p["guided"]
        if args.limit_dark == 0.0:
            args.limit_dark = p["limit_dark"]

    _pp = (args.preprocess or "").lower()
    if _pp and _pp not in PRESETS:
        raise SystemExit(f"未知的 --preprocess 预设：{_pp}（可选：{', '.join(PRESETS)}）")
    v4_mode = _pp == "v4"
    auto_mode = _pp in ("auto", "v4") or args.denoise < 0
    use_pre = (args.denoise > 0 or args.deblock > 0 or args.prelift > 0)
    use_post = (args.post > 0 or args.guided > 0 or args.limit_dark > 0)
    _mode = None
    if auto_mode:
        print("[预处理] auto 场景自适应（E10）" + ("+v4（A+B 色度去噪）" if v4_mode else "") +
              "：先估噪声/块效应，再按需降噪/去块/轻抬；暗图才做近黑限增益")
    elif use_pre or use_post:
        print(f"[预处理] 去块={args.deblock:g}  色度降噪={args.denoise:g}  "
              f"暗部轻抬={args.prelift:g}  | 后处理: 引导平滑={args.guided:g}  "
              f"近黑限增益={args.limit_dark:g}  16bit={args.bit16}")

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
            # ① 输入侧预处理
            #    auto 模式：统一先走"常规流程" pass1（不做亮度预处理）；
            #    是否改用"抗马赛克分支" pass2，由输出侧评分（--gate-mode score）决定，不再看全图均值。
            pre = im
            info = None
            _skipped = False
            _near_black = False
            _cn_in = 0.0
            _dec = None
            if auto_mode:
                pre = im
                _skipped = False
                _dec = pp.auto_decision(np.asarray(im), mean_thr=args.near_black_mean)
                _cn_in = float(_dec["chroma_noise"])
            elif use_pre:
                pre = Image.fromarray(pp.preprocess(
                    np.asarray(im), denoise=args.denoise,
                    deblock_strength=args.deblock, prelift_amount=args.prelift))
            # ② Zero-DCE 增强（bit16 时保留 float 结果，避免再被压回 8-bit）
            _need_float = args.bit16
            raw, mode = enhance_image(net, pre, args.tile, return_float=_need_float)
            # ③ 输出侧处理
            if auto_mode:
                u8 = _normal_post(_to_u8(raw), im, args, pp, _cn_in)
                _gate_src = "常规输出"
                if args.gate_mode == "unified":
                    # 统一近黑门控（默认）：整图跑常规输出 reg，再把"暗且增益过大"的块按 ldg 混合
                    _y_in = pp.y601_u8(np.asarray(im))
                    _y_dce = pp.y601_u8(_to_u8(raw))
                    _w, _wi = pp.tile_gate_mask(
                        _y_in, _y_dce, grid=args.tile_gate_grid,
                        dark_thr=args.tile_dark_thr, dark_frac=args.tile_dark_frac,
                        gain_thr=args.tile_gain_thr, feather=0.25)
                    print(f"    [统一门控] Y<{args.tile_dark_thr:g} 增益>{args.tile_gain_thr:g}×："
                          f"选中 {_wi['n_tiles_selected']}/{_wi['n_tiles_total']} 块"
                          f"（{_wi['sel_area_ratio'] * 100:4.1f}% 面积）| 近黑区色度={args.tile_chroma_mode}"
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
                elif args.gate_mode == "score":
                    _sc = pp.mosaic_score(u8, np.asarray(im),
                                          sc_thr=args.gate_sc, flat_thr=args.gate_flat)
                    print(f"    [gate] 均值 {_dec['mean']:5.1f} 色度噪声 {_cn_in:4.2f} | 输出暗区 "
                          f"{_sc['dark_frac'] * 100:4.1f}%  残余色噪 {_sc['sc_dark']:.2f}  "
                          f"平坦块 {_sc['flat_dark'] * 100:4.2f}%  → "
                          f"{'触发抗马赛克分支' if _sc['trigger'] else '保持常规输出'}")
                    if _sc["trigger"]:
                        _pre2 = pp.auto_preprocess(np.asarray(im), strength=1.0)
                        _raw2, _ = enhance_image(net, Image.fromarray(_pre2["img"]),
                                                 args.tile, return_float=args.bit16)
                        u8 = _near_black_post(_to_u8(_raw2), im, args, pp)
                        _near_black = True
                        _gate_src = "抗马赛克分支"
                elif args.gate_mode == "mean" and _dec["mode"] == "near_black":
                    # 旧逻辑（--gate-mode mean，消融用）：按输入平均亮度硬分流
                    _pre2 = pp.auto_preprocess(np.asarray(im), strength=1.0)
                    _raw2, _ = enhance_image(net, Image.fromarray(_pre2["img"]),
                                             args.tile, return_float=args.bit16)
                    u8 = _near_black_post(_to_u8(_raw2), im, args, pp)
                    _near_black = True
                    _gate_src = "抗马赛克分支(按均值)"
                out_f = u8.astype(np.float32) / 255.0
                out = out_f if args.bit16 else Image.fromarray(u8)
                mode = f"{mode}, {_gate_src}"
            elif use_post:
                if isinstance(raw, np.ndarray) and raw.dtype != np.uint8:
                    u8 = (np.clip(raw, 0, 1) * 255.0 + 0.5).astype(np.uint8)
                else:
                    u8 = np.asarray(raw).astype(np.uint8)
                if args.guided > 0:
                    u8 = pp.chroma_guided_smooth(u8, luma_guide=u8, radius=2, eps=1e-3,
                                                 strength=args.guided)
                if args.limit_dark > 0:
                    u8 = pp.quantize8(
                        pp.limit_dark_gain(u8, np.asarray(im), l0=3.0, l1=12.0,
                                           gamma=args.dark_gamma, strength=args.limit_dark,
                                           smooth_radius=args.dark_smooth),)
                if args.post > 0:
                    u8 = pp.post_smooth(u8, args.post)
                out_f = u8.astype(np.float32) / 255.0
                out = out_f if args.bit16 else Image.fromarray(u8)
            else:
                out_f = raw if isinstance(raw, np.ndarray) else np.asarray(raw, dtype=np.float32) / 255.0
                out = raw if (args.bit16 or isinstance(raw, Image.Image)) else Image.fromarray(raw)
        except Exception as e:  # noqa: BLE001
            print(f"[{i}/{len(files)}] 处理失败 {os.path.basename(f)}: {e}")
            continue
        dt = time.time() - t0

        # 阴影补偿（可选，默认关闭）：旧管线用于抵消"去噪后阴影变暗"约 1~4 级；
        # 当前默认（统一门控 + fuse2_50，不再做亮度降噪）经 A/B 验证不再需要，默认 0；
        # --shadow-lift -1 可恢复旧自动行为（启用预处理且输入均值<15 时 Y+4），也可直接给级数。
        _lift = args.shadow_lift
        if _lift < 0:
            # 只有"启用了预处理"时才自动加暗部补偿；-m sice（纯原版）必须保持原样
            _pre_on = auto_mode or (args.preprocess or "none").lower() != "none"
            _m = float(np.mean(np.asarray(im.convert("L"), dtype=np.float32)))
            # 近黑分支已经做过"近黑限增益（含中性抬亮）"，再叠 +4 级会重复抬暗部 → 跳过
            _lift = 4.0 if (_m < 15.0 and _pre_on and not _near_black) else 0.0
        if _skipped:
            _lift = 0.0        # 跳过改進时必须与 "-m sice" 完全一致
        if _lift > 0:
            if args.bit16:
                out_f = pp.shadow_lift_float(out_f, lift=_lift)
                out = out_f
            else:
                _u8 = np.asarray(out if isinstance(out, Image.Image) else out, dtype=np.uint8)
                out = Image.fromarray(pp.shadow_lift(_u8, lift=_lift))
        # 去灰底（默认关闭）：先把 Y 的 p5 灰位扣掉并重拉到 0~255，再谈提亮
        if args.dehaze > 0:
            if args.bit16:
                _u8 = np.clip(np.asarray(out_f, np.float32), 0.0, 1.0)
                _u8 = (np.clip(_u8, 0, 1) * 255.0 + 0.5).astype(np.uint8)
            else:
                _u8 = np.asarray(out if isinstance(out, Image.Image) else out, dtype=np.uint8)
            _u8 = pp.black_point_clamp_u8(_u8, strength=args.dehaze,
                                        mode=args.dehaze_mode)
            out = Image.fromarray(_u8)
            if args.bit16:
                out_f = _u8.astype(np.float32) / 255.0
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
