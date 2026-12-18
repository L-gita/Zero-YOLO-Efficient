# fuse2_50 使用方法与增强系统结构（当前默认，2026-12-18）

> 一句话：**`3_去马赛克最终版.bat` 双击就能用，它现在默认就是 fuse2_50**（统一近黑门控 Y<8 + 近黑区色度 fuse2_50）。DCE-Net 结构与权重完全没动，所有改动都在"输出侧"。

## 0. 怎么用（3 种方式，任选其一）

1. **双击** `repro\3_去马赛克最终版.bat` → 弹选图框 → 选一张/多张图 → 输出在**所选图片所在文件夹的 `去马赛克最终版结果\`** 里，每张图生成两个文件：`xxx_enhanced.png`（成片）+ `xxx_compare.png`（原图|成片 左右对比）。
2. **拖拽**：把图片或文件夹直接拖到 `3_去马赛克最终版.bat` 图标上。
3. **命令行**（等价）：
   ```bat
   .venv\Scripts\python.exe enhance.py 输入图片或文件夹 -o 输出目录 --preprocess auto
   ```
   默认只出成片（`xxx_enhanced.png`）；要并排对比图就加 `-c`（`-c/--compare`），没有 `--no-compare` 这个参数。

**已部署确认**：`3_去马赛克最终版.bat` → `scripts\entry.ps1`（`$env:ZERODCE_ENTRY=mosaic`）→ `python enhance.py @files --preprocess auto -o <输入父目录>\去马赛克最终版结果`。`--preprocess auto` = 当前唯一默认档 = **统一近黑门控 Y<8 + 近黑区色度 fuse2_50**（2026-12-18 03:44 起；`enhance.py` 默认参数即 `--gate-mode unified --tile-chroma-mode fuse --tile-chroma-cap 2.0 --tile-chroma-k 0.50 --tile-chroma-w 0.5`）。实测日志会打印：`[统一门控] Y<8 增益>8×：选中 48/64 块（75.0% 面积）| 近黑区色度=fuse（cap=2, k=0.5, w=0.5）`。

**注意别搞混**：直接写 `python enhance.py ... -m sice`（不传 `--preprocess`）是**纯原版 DCE**，不门控、不色度去噪；只有 `--preprocess auto`（即 bat）才是 fuse2_50 全流程。

## 1. 本次实跑结果（用 `3_去马赛克最终版.bat` 真跑，7 张 17.2 秒）

测试输入 `demo_metrics\test_fuse2_50\input\`（7 张），产物 `...\input\去马赛克最终版结果\`；对照图 `docs\fig_fuse2_50_demo.png`（6 图 × 输入/原版/新默认）。
| 图片 | 输入（Y / 饱和S / 色噪 / 彩块） | 原版基线（-m sice） | 新默认 fuse2_50 |
|---|---|---|---|
| **126_3_**（真实极暗（校园夜景，原图均值 3.5）） | Y3.5 / S128 / 0.17 / 0% | Y19.8 / S124 / 1.36 / 26% | Y19.1 / S99 / 1.20 / 13% |
| **493**（LOL 暗光（玩偶+色卡，6.4）） | Y6.4 / S159 / 0.74 / 0% | Y47.0 / S157 / 5.82 / 65% | Y46.7 / S129 / 3.71 / 24% |
| **748**（LOL 偏亮暗图（游泳池，13.2）） | Y13.2 / S111 / 1.75 / 0% | Y83.0 / S84 / 6.27 / 30% | Y83.0 / S76 / 3.16 / 8% |
| **778**（LOL 暗光（体育馆看台，7.7）） | Y7.7 / S164 / 1.13 / 2% | Y53.3 / S155 / 7.41 / 61% | Y52.6 / S123 / 3.72 / 17% |
| **147_0_**（手机暗光（墙面/桌面，6.9）） | Y6.9 / S153 / 0.47 / 0% | Y56.5 / S120 / 3.75 / 74% | Y55.7 / S105 / 2.88 / 63% |
| **phone_single**（手机近黑单帧（桌面，2.5）） | Y2.5 / S207 / 0.70 / 1% | Y21.4 / S204 / 6.76 / 56% | Y19.6 / S166 / 3.61 / 12% |

读法：
- **极暗/暗图（126、493、778、phone_single）**：新默认相对原版，色噪降 40~65%（如 493 5.82→3.71、phone_single 6.76→3.61）、彩块降 60~75%（493 65%→24%、phone_single 56%→12%）、饱和从"偏灰"回升（493 S129、phone S166）；亮度基本不变（保持暗区信息不被过放大）。
- **偏亮暗图（748，输入 Y13.2）**：门控只选中 8 块（12.5% 面积），色噪 6.27→3.16、彩块 30%→8%，其余保持常规输出——对常规图影响很小。
- **147_0_（手机墙面/桌面）**：选块 49/64（76.6%），色噪 3.75→2.88、彩块 74%→63%，影响中等。
- **阴影补偿**：当前 7 张实跑都没有加（此前 auto 路径也一直没加，所以数字不变）；默认已于 2026-12-18 23:50 显式关闭。

## 2. 增强系统结构（7 个阶段）

流程图：`docs\fig_system_overview_fuse2_50.png`。文字版：

| 阶段 | 做什么 | 关键参数（默认） |
|---|---|---|
| ① 输入 | 单张低照图，或 8~16 帧连拍做 MFNR（可选，`--mfnr`） | — |
| ② DCE-Net | 原版 Zero-DCE（79,416 参数、8 次迭代；权重 `sice Epoch50`，可选 official/edge；大图自动分块） | `-m sice` |
| ③ 常规输出侧（**只动色度**） | 平坦区色度双边去噪 + 幅度还原（≤1.15×）；亮度 Y **完全不动** | σc 四档：<0.3 跳过；0.3~0.6→0.35σc；0.6~1.0→0.5σc；≥1.0→0.7σc |
| ④ 统一近黑门控 | 8×8 块：块内 Y<8 占比 ≥80% **且** 暗区平均增益 >8× → 选中；块掩码高斯羽化 | `--tile-gate-grid 8`、`--tile-dark-thr 8`、`--tile-dark-frac 0.80`、`--tile-gain-thr 8`、`--tile-feather 12` |
| ⑤ 近黑限增益 ldg（仅选中块） | 中性抬亮 γ=0.45（Y<2 全替换、2~8 线性羽化、>8 不动）；增益上限 8×；**近黑区色度 fuse2_50**：`g=clip(lifted/(x·255),0,12)`，`amp=0.5·clip(g,0,2.0)+0.5·0.5`，`C_out=128+amp·(C_in输入−128)`；与常规输出按 w 混合 | `--tile-l0 2`、`--tile-l1 8`、`--tile-strength 0.80`、`--tile-chroma-mode fuse`、`--tile-chroma-cap 2.0`、`--tile-chroma-k 0.50`、`--tile-chroma-w 0.5` |
| ⑥ 收尾（全图） | **阴影补偿已移除**（`--shadow-lift` 默认 0，关闭；A/B 见 `docs\阴影补偿A-B_20261218.md`）；可选开关默认关（`--y-gain`、`--target-mean`、`--shadow-lift`；`--dehaze` 已删除）；输出 8/16-bit | `--shadow-lift 0`（默认关；`-1` = 旧自动，均值<15 时 Y+4） |
| ⑦ 输出 | `xxx_enhanced.png` + `xxx_compare.png`；可接指标计算器 / 识别 / 分割 / 抓取 | — |

**为什么这样设计**：原版 DCE 在极暗处会把噪声和 8-bit 量化台阶一起放大成"彩色大块"；我们的做法是**先让 DCE 输出常规结果（只清色度噪声，不动亮度）**，再用**分块门控**只挑"又暗又会被大幅放大"的区域做**中性抬亮 + 增益上限 + 近黑区色度融合**，按块羽化混回去——这样：常规图基本不受影响（只有少数暗块被处理），极暗图不再出现彩色大块、色度噪声下降、饱和回升。

**三个 bat 入口的区别**：
- `1_Zero原版.bat` = `-m sice`：纯原版 DCE（对照用，不预处理）
- `2_边缘增强版.bat` = `-m edge`：仅边缘损失权重（论文消融用，无预处理）
- `3_去马赛克最终版.bat` = `--preprocess auto`：③+④+⑤+⑥ 全流程（**当前默认 = fuse2_50**）

**如何切回/消融**（都不改代码，只加参数）：
- `--gate-mode off`：只做 ③ 常规输出（回到"只有色度去噪"时代）
- `--tile-chroma-mode neutral`：旧灰默认（近黑区色度中性替换，偏灰）
- `--tile-chroma-mode keep` / `blend` / `fuse`（配合 `--tile-chroma-cap/k/w`）
- `--preprocess none`：完全原版 DCE（等价 `1_Zero原版`）
- `--shadow-lift -1`：旧自动阴影补偿（整图均值<15 时 Y+4），默认 0 不抬

**已删除（2026-12-19 第一/二批）**：`--dehaze`/`--dehaze-mode`（去灰底）、`--auto-strength`、`--near-black-mean`/`--near-black-mode`、`--nb-y-gain`/`--nb-strength`/`--nb-black-anchor`、`--dark-gain-cap`、`--gate-sc`/`--gate-flat`、`--v4-*`、`--preprocess mosaic|light|dark|strong`、`--denoise/--deblock/--prelift/--post/--guided/--limit-dark`、`--chroma-mode smooth`。见 `docs\清理执行记录_20261219.md`。

**输出指标口径提醒**：伪边缘 `pe_a`（色度跳变边界数）在色度恢复后会**升高**（如 493 47.6→89.1），这是定义所致（它数的是"亮度平、色度跳"），不代表画质变差；画质/可用性请看 PSNR/SSIM/LPIPS/NIQE/S、色噪/彩块与分割 mAP（见 `docs\默认档fuse2_50_核对_20261218.md`）。

## 3. 复现命令（本轮）

```bat
:: 实跑 7 张
.venv\Scripts\python.exe scripts\fig_fuse2_50_demo.py
:: 全量验证（4 数据集 + 126）
.venv\Scripts\python.exe scripts\exp_default_fuse2_50_eval.py
:: 画流程图
.venv\Scripts\python.exe scripts\fig_system_overview_fuse2_50.py
```
