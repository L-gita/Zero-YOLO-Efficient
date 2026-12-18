# Zero-DCE 复现环境（Windows 11 + RTX 4060 Laptop）

本目录是 Li-Chongyi/Zero-DCE 官方代码在本机跑通的完整工作区。

## 0. 从零部署（换电脑 / 重装系统 用这一节）

**这份仓库自带全部能跑的东西**：代码（`enhance.py` + `scripts/` + `Zero-DCE/Zero-DCE_code/model.py`）、
4 个推理权重（`weights/`）、3 个双击入口、官方测试图（LIME 10 张 + DICM 64 张）。数据集不在仓库里（体积原因）。

前提：Windows 10/11，装好 **Python 3.11**（安装时勾选 *Add python.exe to PATH*）。

```bat
git clone https://github.com/L-gita/Zero-YOLO-Efficient.git repro
cd repro
python -m pip install -r requirements.txt
python scripts\verify_install.py
```

最后一步会依次打印版本 / CUDA / 权重、并用自带的 LIME 图跑三条入口；看到 **“部署自检通过”** 就说明系统可用。

日常使用：
- 双击 `3_去马赛克最终版.bat`（弹选图框，可多选；也可把图片/文件夹拖到 bat 上）→ 输出在 `去马赛克最终版结果\`
- 命令行：`python enhance.py 图片或文件夹 -o 输出目录 -m sice --preprocess auto`
- 其它入口：`1_Zero原版.bat`（原版曲线）、`2_边缘增强版.bat`（边缘损失权重）
- 可选工具：`指标计算器.bat`（对任意图片算亮度/色噪/伪边缘等指标，见 `docs\指标计算器使用说明.md`）

说明：
- 没有 NVIDIA 显卡也能跑：自动走 CPU，慢 5~10 倍；有 N 卡时 `pip install torch==2.5.1` 默认就是 CUDA 12.4 构建。
- `enhance.py` 会自动到 `weights/` 找权重（训练目录缺失时回退），不需要手动指定路径。
- 大图（>6MP）自动分块，8GB 显存即可处理 12MP；`--bit16` 可输出 16-bit PNG。

## 1. 目录结构

```
C:\Users\12983\Documents\repro\
├─ py311\python\python.exe        # 绿色版 CPython 3.11.17（python-build-standalone）
├─ .venv\                         # 虚拟环境：numpy 1.26.4 / pillow 11.1.0 /
│                                 #   opencv-python 4.10.0.84 / torch 2.5.1+cu124 /
│                                 #   torchvision 0.20.1+cu124
├─ PortableGit\                   # 便携版 git 2.56.0
├─ wheels\                        # 离线 torch 轮子（2.4 GB，留作备份）
├─ installers\                    # VSCode 安装包
├─ lol_repo\                      # LOL 数据集原始仓库（485 对训练 png）
├─ lol_test\                      # LOL 官方测试集 eval15（15 对真实低照/正常光参考图）
├─ sice_repo\                     # 含 2002 张 SICE 多曝光训练图的仓库（论文真正用的数据）
├─ demo_pairs\                    # eval15 增强对比图（pair_*.png / overview_*.png / metrics.csv）
├─ Zero-DCE\                      # 官方代码
│  └─ Zero-DCE_code\
│     ├─ data\train_data\         # 485 张低照度 jpg（LOL，仅作 Zero-DCE_Low 消融用）
│     ├─ data\train_high\         # 485 张对应正常光 jpg（仅用于算指标）
│     ├─ data\train_data_sice\    # 2002 张 512×512 多曝光图（论文配方，推荐训练用）
│     ├─ data\test_data\LIME\     # 10 张官方测试图（bmp）
│     ├─ data\test_data\DICM\     # 64 张官方测试图（jpg）
│     ├─ data\result\             # 推理输出（已跑过官方 Epoch99.pth）
│     ├─ snapshots\Epoch99.pth    # 官方预训练权重（未改动）
│     ├─ snapshots_run\           # LOL 数据训练 200 epoch 的权重
│     └─ snapshots_sice\          # SICE 数据训练 50 epoch 的权重（推荐，最接近论文）
└─ scripts\                       # prepare_data.py / dl_chunked.ps1 / eval_lol.py / demo_pairs.py / make_montage.py / make_compare3.py / diag_*.py
```

## 2. 激活环境

PowerShell 里：

```powershell
& C:\Users\12983\Documents\repro\.venv\Scripts\Activate.ps1
```

或在 VSCode 里打开 `C:\Users\12983\Documents\repro\Zero-DCE` 文件夹，
Python 解释器已预先写进 `.vscode\settings.json`。

## 2.1 系统版 Python 3.11.9 也能直接用（不用激活 venv）

机器上另装了一个**正常安装的** Python 3.11.9：

```
C:\Users\12983\AppData\Local\Programs\Python\Python311\python.exe
```

它已经装好了全套依赖（torch 2.5.1+cu124 / torchvision 0.20.1+cu124 / numpy 1.26.4 /
pillow 11.1.0 / opencv-python 4.10.0.84，`pip check` 无冲突），并且已排进 PATH 最前面。
所以**新开一个终端**（cmd / PowerShell / VSCode 集成终端都行），不需要激活任何环境：

```powershell
python --version                     # → Python 3.11.9
cd C:\Users\12983\Documents\repro\Zero-DCE\Zero-DCE_code
python lowlight_test.py              # 直接跑官方推理
python C:\Users\12983\Documents\repro\enhance.py "D:\照片" -o "D:\增强结果"
```

两个环境（旧 `.venv` 与系统 Python）依赖版本完全一致，随便用哪个都行；
`.venv` 保留不动，老命令照旧可用。

## 3. 跑推理（官方预训练权重）

```powershell
cd C:\Users\12983\Documents\repro\Zero-DCE\Zero-DCE_code
python lowlight_test.py
```

输出在 `data\result\DICM\` 与 `data\result\LIME\`。

## 3.5 增强自己的照片（日常用法）

根目录只有三个版本入口，双击或把照片/文件夹拖上去即可（详见 §10）：

| bat | 版本 | 输出目录 |
| --- | --- | --- |
| `1_Zero原版.bat` | Zero 原版（不加任何改进） | `Zero原版结果\` |
| `2_边缘增强版.bat` | 只有边缘增强（Sobel 边缘损失） | `边缘增强结果\` |
| `3_去马赛克最终版.bat` | 去马赛克最终版（两分支场景自适应，见 §8.18 / §8.19） | `去马赛克最终版结果\` |

每张图出两个文件：`xxx_enhanced.png`（成片）、`xxx_compare.png`（左右对比）。

命令行方式：

```powershell
$py = "C:\Users\12983\Documents\repro\.venv\Scripts\python.exe"
# Zero 原版
& $py C:\Users\12983\Documents\repro\enhance.py "D:\照片" -o "D:\结果" -c -m sice
# 边缘增强版
& $py C:\Users\12983\Documents\repro\enhance.py "D:\照片" -o "D:\结果" -c -m edge
# 去马赛克最终版（两分支场景自适应）
& $py C:\Users\12983\Documents\repro\enhance.py "D:\照片" -o "D:\结果" -c --preprocess auto
```

`-m` 可选 `sice`（默认）/ `edge` / `official`（作者权重，更保守）/ `lol`（过曝对照）。
详细说明见 `..\..\deepseek-harness\default-workspace\零-DCE_使用指南.md`。
12MP 手机照约 27 秒/张（自动分块），小图 0.05~0.6 秒。

## 4. 从零训练

**推荐：用论文真正的训练数据（SICE 多曝光，2002 张）**

```powershell
cd C:\Users\12983\Documents\repro\Zero-DCE\Zero-DCE_code
python lowlight_train.py --lowlight_images_path "data/train_data_sice/" `
    --num_workers 0 --num_epochs 100 --snapshots_folder snapshots_sice/
```

RTX 4060 Laptop 上约 55 秒/epoch（250 iters），100 epoch 约 1.5 小时。
本机已跑到 `snapshots_sice/Epoch50.pth`，实测在 LOL 485 对上 SSIM 0.6007 / PSNR 15.06，
与官方权重（0.5878 / 14.23）同一水平（详见 `..\..\deepseek-harness\default-workspace\Zero-DCE_复现报告.md`）。

**对照实验：只用 LOL 485 张低照图（= 论文 Fig.6 的 Zero-DCE_Low）**

```powershell
python lowlight_train.py --num_workers 0 --num_epochs 200 --snapshots_folder snapshots_run/
```

约 9 秒/epoch，全程约 30 分钟。结果会明显过曝（LIME 图亮度 33→161，官方只有 85）。

> ⚠️ `--num_workers` 必须是 **0**。用默认 4 在本机报
> `RuntimeError: Couldn't open shared file mapping: ..., error code: <1455>`
> （页面文件/共享内存不足），而且训练速度会掉到 1/10。

## 4.5 可选：论文 (4.9)~(4.12) 的 Sobel 边缘损失（默认关闭，可随时去掉）

`Myloss.py` 末尾新增了 `SobelMag` / `L_edge` 两个类，`lowlight_train.py` 新增两个参数：

| 参数 | 默认 | 作用 |
| --- | --- | --- |
| `--edge_weight` | `0.0` | 边缘损失权重 λ；**0 = 完全关闭，训练行为与原版 Zero-DCE 一模一样** |
| `--edge_exact` | 关闭 | 用精确幅值 `sqrt(Ix²+Iy²)`（论文 4.10）；默认用近似 `|Ix|+|Iy|`（4.11） |

公式：`L_edge = 1/(3N) Σ_{c∈RGB} Σ_i | M(I_low^c)_i − M(I_enh^c)_i |`（零参考，不需要 GT）。
λ 的标定：在 SICE 256×256 上实测 `L_edge≈0.13~0.16`、原总 loss≈0.70，
所以 **λ=0.22 时边缘项约占 5%**（推荐起点 0.2~0.5，别填几十）。

**开启（λ=0.22，50 轮约 25 分钟）：**

```powershell
cd C:\Users\12983\Documents\repro\Zero-DCE\Zero-DCE_code
python lowlight_train.py --lowlight_images_path "data/train_data_sice/" `
    --num_workers 0 --num_epochs 50 --snapshots_folder snapshots_sice_edge/ --edge_weight 0.22
```

日志会同时打印 base 与 edge 两部分：

```text
Loss at iteration 250 : 1.06155 | base 1.01853 | edge 0.04302
```

**关掉（恢复原版 Zero-DCE）：** 不写 `--edge_weight`（默认 0）或显式 `--edge_weight 0`。
此时 `L_edge` 不会被实例化、不参与计算，速度/显存/数值与原版完全一致。

**两种结果一起看：**

```powershell
cd C:\Users\12983\Documents\repro
python scripts\compare_models.py --tag ep49_edge022
```

输出在 `demo_edge\ep49_edge022\`：每张图并排 4 列（低照输入 | 正常光 GT | 基线 | +边缘损失），
外加 `metrics.csv`（PSNR/SSIM/亮度/平均梯度幅值/L_edge）、`summary.md` 和 `overview_*.png` 总览。

**实测结论（λ=0.22，SICE 2002 张 50 轮，`snapshots_sice\Epoch49` vs `snapshots_sice_edge\Epoch49`）：**
`L_edge` 41/41 张全部下降（平均 −9.4%），梯度方向 cos +1.8%、幅值 corr +2.9%；
代价是亮度 −10.4%、eval15 PSNR −0.81 dB、SSIM +0.0048 —— 是"结构正则项"而非锐化项。

**图表（汇报用，9 张）：**

```powershell
python scripts\make_edge_figures.py     # → demo_edge\figures\fig1...fig9 + summary_for_report.md
```

**任意两张图出"指标 + 曲线图"（通用小工具）：**

```powershell
# 低照输入 vs 正常光 GT / 原图 vs 增强结果 / 基线 vs 加边缘损失 —— 三种用法都行
python scripts\pair_compare.py 低照.png 正常光.png --label-a 低照输入 --label-b 正常光GT -o 对比结果\case1
```

输出 `fig_metrics_card.png`（一页卡片：两图 + 8 项指标 + 柱状 + 边缘保持曲线 + 热力图）、
`fig_gradient_maps.png`（梯度幅值图与差异分布）、`metrics.csv`、`summary.md`。

### 实测结果（λ=0.22，两边都训练 50 轮，SICE 2002 张）

对比用的是 `snapshots_sice/Epoch49.pth`（基线）与 `snapshots_sice_edge/Epoch49.pth`（+边缘损失），
完整数据与图见 `C:\Users\12983\Documents\deepseek-harness\default-workspace\零-DCE_边缘损失实验报告.md`，
图片在 `demo_edge\ep49_edge022\`。

| eval15（15 张，有 GT） | 低照输入 | 基线 | +边缘损失 |
| --- | --- | --- | --- |
| 平均亮度 | 15.15 | 97.40 | 87.30 |
| PSNR (dB) | 7.77 | 17.22 | 16.41 |
| SSIM | 0.1956 | 0.5509 | 0.5557 |
| 平均梯度幅值 M | 0.0595 | 0.3488 | 0.3217 |
| `L_edge`(4.12) | — | 0.2900 | **0.2627** |

- LIME 10 张 / DICM 16 张上 `L_edge` 同样下降 8.6% / 10.4%（0.3388→0.3096、0.2834→0.2539）。
- 剔除亮度影响后（把增强图缩放回输入亮度再算 4.12，并算梯度向量余弦相似度）结论仍成立：梯度场更贴近输入。
- 代价：整体变暗约 10%、eval15 PSNR −0.81 dB、SSIM +0.0048。λ 偏大时该冲突更明显，
  想保留效应又少掉亮度，建议试 `--edge_weight 0.05~0.10`。
- 训练日志里边缘项实测占总损失 4%~6%，与标定一致。

## 5. 相对官方仓库改了哪些文件

| 文件 | 改动 | 原因 |
| --- | --- | --- |
| `dataloader.py:51-52` | `Image.ANTIALIAS` → `getattr(Image,"ANTIALIAS",Image.LANCZOS)` | Pillow 10 起删除了 `ANTIALIAS` |
| `dataloader.py:48` | `Image.open(...)` → `.convert('RGB')` | 防止灰度图导致 `permute(2,0,1)` 报错 |
| `lowlight_test.py:22` | 同上 `.convert('RGB')` | 同上 |
| `lowlight_test.py:40-43` | 用 `os.path.dirname` 建输出目录 | Windows 下 glob 返回的路径混用 `/`、`\`，原写法建不出子目录 |
| `lowlight_train.py:32` | 加 `cudnn.benchmark = True` | 输入尺寸固定，让 cuDNN 选最快卷积算法 |
| `Myloss.py` 末尾 | 新增 `SobelMag` / `L_edge` 两个类 | 论文 (4.9)~(4.12) 的 Sobel 边缘损失 |
| `lowlight_train.py` | 新增 `--edge_weight` / `--edge_exact`、`use_edge` 分支、base+edge 日志 | 默认 0 = 行为与原版一致；改参数即可开关 |
| 新增 `snapshots_run/`、`snapshots_sice/`、`snapshots_sice_edge/` | 训练权重单独放 | 避免覆盖官方 `snapshots/Epoch99.pth` |

## 6. 数据来源

官方仓库的 `data/train_data` 并不在 git 里（README 给的是 Google Drive / 百度网盘，本机不可达）。

**关键：官方那份 train_data 不是 LOL 485 张，而是 SICE Part1 的多曝光子集**（论文 4.1 节：3022 张里取 2422 张，
512×512，刻意同时包含低照与过曝图像）。所以：

- LOL 485 对：`https://github.com/23225114YKW/Low-light-image-enhancement-with-LoL-dataset`
  （`traindata/low`、`traindata/high` 即 LOL 的 485 对）→ `data/train_data`、`data/train_high`
- SICE 多曝光 2002 张（社区镜像，512×512、亮度 0.01~0.97）：
  `https://github.com/Aiemu/Zero-DCE-improved` 的 `src/data/train_data` → `data/train_data_sice`
- `data/test_data/LIME`、`data/test_data/DICM` 与 `snapshots/Epoch99.pth` 由官方仓库自带

用 LOL 训练会得到论文 Fig.6 的过曝版本（Zero-DCE_Low），用 SICE 训练才等价于论文主模型。

## 7. 离线重装（网络再被墙时）

```powershell
& C:\Users\12983\Documents\repro\.venv\Scripts\pip.exe install --no-index --no-deps `
  C:\Users\12983\Documents\repro\wheels\torch-2.5.1+cu124-cp311-cp311-win_amd64.whl `
  C:\Users\12983\Documents\repro\wheels\torchvision-0.20.1+cu124-cp311-cp311-win_amd64.whl
```

普通小依赖走 `-i https://mirror.sjtu.edu.cn/pypi/web/simple`。

## 8. 马赛克预处理（方案 B，E9 推荐版）

Zero-DCE 的曲线在暗区斜率 >1，会把暗光图本来就有的 **8-bit 量化台阶、色度噪声、JPEG 8×8 压缩缝** 一起放大；
**更麻烦的是它自己会造出新伪影**：近黑区没有可靠信号，模型把噪声按通道放大后，不同通道增益不一致 → 出现棕/绿/紫色大斑块。

我们加了一套"终端侧预处理"（不是 ISP，但等价于 ISP 的降噪/色调映射环节），在增强前后夹住噪声放大：

```
输入 → ① 去块(按需) → ② 色度高频残差降噪(自适应) → ③ 暗部轻抬(仅均值<8)
     → ④ Zero-DCE 增强 → ⑤ 亮度引导色度平滑(0.5)
     → ⑥ 近黑区限增益 v2(0.80：平滑亮度 + 羽化) → 输出（可 16-bit）
```

**一句话使用（推荐档）：**

```powershell
cd C:\Users\12983\Documents\repro
python enhance.py "D:\照片\夜景.jpg" --preprocess mosaic -c --bit16
```


### 8.1 第二次改进（2026-11-27 晚）：`auto` 预设 = E10 场景自适应（推荐）

E9 被用户实测指出两个问题：① 748/威尼斯这类**正常夜景**被它先抬亮再送模型，输出发灰发糊；
② 色度大核平滑把**天空/墙面渐变切成色块**（威尼斯天空最明显）。

E10（`--preprocess auto`）的改法——**一切按需、只动该动的**：

| 步骤 | E9（旧） | E10（auto，新） |
| --- | --- | --- |
| 去块 | 固定 0.5 | 先测 8×8 块效应比，>1.03 才开（强度随块效应自适应） |
| 色度降噪 | NLM 全带 + 引导平滑 | **只去高频残差**，低频颜色（天空渐变）原样保留；强度随噪声σ自适应（σ/2，钳 0.35~1.6） |
| 暗部轻抬 | 固定 0.10 | 只有全图均值 <8 才开 |
| 近黑限增益 | 固定 l0=3 l1=12，改亮度+色度 | 只碰 <2.5 的近黑，**只改亮度**、色度按羽化掩码轻微拉中性；只对均值<20 的暗图执行 |
| 近黑色斑 | — | 新增：近黑区（输入<6）再做一次**掩码色度残差降噪** |

实测（同一权重 `snapshots_sice/Epoch50.pth`）：

| 图 | 指标 | E1 基线 | E9 旧 | **auto (E10)** |
| --- | --- | --- | --- | --- |
| 极暗 126 | 色噪 / 亮度细节 std8 / 暗区条带跳变 | 1.35 / 4.01 / 12 | 0.73 / 3.03 / 9 | **1.00 / 4.00 / 4** |
| 正常夜景 748 | 色噪 / 亮度细节 std8 / 亮度 | 6.26 / 14.73 / 81.8 | 1.66 / 8.24 / 93.6 | **3.00 / 14.66 / 78.6** |
| 威尼斯 1 | 色噪 / 亮度细节 std8 / 亮度 | 3.34 / 11.77 / 95.4 | 2.51 / 9.55 / 106.2 | **3.36 / 12.00 / 93.6** |
| 有天空 LIME/2 | 色噪 / 亮度细节 std8 / 亮度 | 3.19 / 18.77 / 118.0 | 2.13 / 13.93 / 123.5 | **2.99 / 18.22 / 116.3** |

一句话：**细节和亮度回到基线水平（std8 基本持平），色噪仍比基线低一半左右，而且天空不再切色块**。
代价是极暗图（126）的"抹平"程度不如 E9 激进——想更狠地压极暗噪声，可以用旧的 `--preprocess dark`。

```powershell
python enhance.py 夜景.jpg --preprocess auto -c --bit16    # 推荐（E10）
```

**旧版三档预设（E9，保留以便复现实验）：**

| 预设 | 去块 | 色度降噪 | 暗部轻抬 | 亮度引导平滑 | 近黑区限增益 | 适用 |
| --- | --- | --- | --- | --- | --- | --- |
| `light` | 0 | 0.4 | 0.06 | 0.3 | 0 | 一般夜景，怕抹细节、怕偏淡 |
| `mosaic`（推荐） | 0.5 | 0.5 | 0.10 | 0.5 | 0.80 | 常规暗光/色噪明显 |
| `dark`（`strong` 同义） | 1.0 | 1.0 | 0.20 | 0.8 | 1.0 | 极端暗图（几乎全黑） |

也可以单项手动开：`--denoise 0.5 --deblock 0.5 --prelift 0.10 --guided 0.5 --limit-dark 0.80`，
以及细调 `--dark-gamma 0.55 --dark-smooth 8`；
**不加任何参数 = 与原来完全一致**（默认全关）。

**E0~E9 对照实验结果（同一模型 `snapshots_sice/Epoch50.pth`，36 张图；暗区掩码统计）：**

| eval15（15 对） | 亮度 | 色度噪声 | 块效应比 | 梯度放大 | 彩色块占比 | 亮度细节 std8 | 条带跳变 | 暗区级数 | PSNR | SSIM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 基线 | 80.5 | 12.177 | 1.004 | 5.47× | 0.022 | 11.91 | **2.5** | 33.0 | 15.86 | 0.5584 |
| E5 旧方案（重降噪+双边） | 96.7 | **1.076** | 0.882 | 1.80× | 0.154 | 5.53 | 11.4 | 17.9 | 16.08 | 0.6573 |
| E6 轻预处理+引导平滑 | 96.5 | 2.328 | 0.917 | 2.28× | 0.145 | 6.71 | 10.9 | 16.3 | 16.12 | 0.6659 |
| E8 限增益 v1（硬灰块） | 88.0 | 1.154 | 0.959 | 2.54× | 0.096 | 7.15 | 9.0 | 22.4 | 16.02 | 0.6978 |
| **E9 限增益 v2（本文推荐）** | 88.6 | 1.598 | 0.934 | 1.94× | 0.128 | 5.93 | **2.8** | 24.1 | 16.02 | 0.6754 |

极端暗图（3 张，几乎全黑）：条带跳变 E1 6.0 / E5 17.7 / E8 8.7 / **E9 2.7**；色噪 E1 5.22 → E9 1.30。

**为什么有 E9：E8 的限增益 v1 会造出"硬灰块"。**
v1 直接拿 8-bit 量化后的亮度去做中性 gamma 映射，输入只有几档灰度 → 输出也只有几档，
实测 126_3_ 里 **41.9% 的像素落在灰度 0、31.6% 落在 24/25 两档**，大面积色阶最大跳变 **24 级**（基线只有 12 级）——
看起来就是"一整块灰板"。E9 的三处改动解决了它：① 先把亮度**大核模糊**成连续梯度再映射；
② 掩码用高斯羽化；③ 输出 8-bit 前加 ±0.6 级抖动抑制条带（**2026-11-28 已移除**，见 §8.8）。改后条带跳变 **2.8 ≈ 基线 2.5**，暗区级数 24.1。

**诚实结论：**
- E9 的收益集中在**极暗图**（去掉彩色大斑、去掉硬灰块、不再"一片糊"）；对 748/LIME 这类正常夜景，和基线的差别不大，**并且会略偏淡**（饱和度：748 基线 0.051 → E9 0.034；LIME/1 0.152 → 0.107）。想保住颜色就用 `--preprocess light`，或减小 `--prelift`。
- 近黑区（亮度<3）本来就没有可恢复的信号，E9 只是把它变成**中性灰**而不是"彩色马赛克"，谈不上恢复细节。
- 全部对照（E0~E9）、专项诊断、参数说明见 `docs/零-DCE_马赛克预处理方案.md`。

**产物：** `scripts/preprocess.py`（算子）、`scripts/mosaic_ablation.py`（E0~E9 实验）、`scripts/make_mosaic_figs.py`（画图）、
`scripts/diag_color_blobs.py`（彩色斑块专项诊断）、`scripts/diag_e5_blocks.py`（E5 多尺度诊断）、
`demo_mosaic/ablation/`、`demo_mosaic/color_blobs/`、`demo_mosaic/e5_check/`、`demo_mosaic/e9_check/final/compare_E9_vs_base.png`、
文档 `docs/零-DCE_马赛克预处理方案.md`。

### 8.2 E10 后处理 v2（2026-11-27 修正：不再"发黑/丢特征"）

上一版 auto 的后处理有两个毛病，实测在 `493.png`（深色花纹布料）上暴露：
`limit_dark_luma` 会把"暗但有纹理"的区域整体替换成中性灰（特征被淹），
`masked_chroma_denoise` 又在大范围暗区糊色度（颜色发灰、出现色块）。
**v2 改法**：不动亮度；只在"低信号平坦区"（局部均值 < 2σ 且局部标准差 < 0.7σ）平滑色度，
平滑后把色度幅度补回增强图原来的水平；只有"几乎全黑"（均值 < 5）的图仍走 E9 中性抬亮路线。

| 图 | 指标 | 基线 | v1 auto | **v2 auto** |
| --- | --- | --- | --- | --- |
| 493（mean 6.6） | 亮度 / 色噪 / 细节std8 / 饱和度 | 48.6 / 5.79 / 10.93 / 158 | 51.9 / 2.38 / 10.13 / 136 | **58.7 / 3.18 / 12.54 / 155** |
| 748（mean 13.2） | 亮度 / 色噪 / 细节std8 | 81.8 / 6.26 / 14.73 | 79.0 / 2.70 / 14.64 | **79.6 / 1.82 / 14.87** |
| 126（mean 3.5） | 亮度 / 色噪 / 细节std8 | 16.3 / 1.35 / 4.01 | 19.0 / 1.23 / 3.95 | **19.7 / 0.73 / 3.24** |
| LIME/1 | 亮度 / 色噪 / 细节std8 | 95.4 / 3.34 / 11.77 | 92.9 / 3.25 / 11.83 | **94.5 / 3.20 / 12.00** |

新增旋钮 `--auto-strength`（默认 1.0）：后处理总强度，0=不处理、0.5=保守、1.5=更强；
觉得"颜色被洗淡/细节被压"就调小，觉得"还脏"就调大。

> 马赛克这条线的完整时间线、每次被证伪的方案与全部数字，见 [`docs/马赛克改进记录.md`](docs/马赛克改进记录.md)

### 8.3 2026-11-27 修订：默认改为"保守档"（减轻大片色块/分界线）

用户反馈"去马赛克版很平滑，但出现明显分界线"。原因是色度被强降噪后大片落到同一个 8-bit 值，
区域交界就成了肉眼可见的线。现在 `--preprocess auto` 的默认强度改为**保守自动**：

- 图像均值 ≥ 5（普通暗景）：`--auto-strength 0.45`，保留纹理、色块更小；
- 图像均值 < 5（近黑图）：仍用 `1.0`，否则极暗区的彩色斑块会回来。

`--auto-strength` 现在同时控制**预处理（去块/亮度降噪/轻抬）与后处理（色度降噪/限增益）**：
`0` = 完全等价原版；`1.0` = 旧的全强度；也可以给 0~2 之间的任意值。

实测（493 / 748，原版基线 → 保守默认）：色噪 3.55→3.16 / 4.34→3.48，细节 std8 10.91→9.25 / 14.62→14.73。
5× 放大对比：`demo_mosaic\seam_check\seam_493_conservative.png`。

### 8.4 v4 原型：A+B（色度噪声判据 + 引导羽化色度去噪）

针对"保守档仍有色块分界线"，做了一版 v4 原型（`--preprocess v4`）：

- **A 判据**：只用"色度高频能量 − 亮度结构可解释部分"决定是否处理（真实彩色边缘不让它动）；
- **B 羽化**：权重 0/1 → 连续值，再用亮度引导滤波（半径 16 px）羽化，让过渡沿真实轮廓走，
  不再沿"色度等值线"切出人造线。

实测（原版基线 / 保守默认 0.45 / v4）：

| 图片 | 色噪 | 细节 std8 | 分界指标 |
| --- | --- | --- | --- |
| 493 玩偶 | 4.07 / 3.58 / **3.05** | 7.16 / 5.42 / **5.43** | 66 / 58 / **46** |
| 748 泳池 | 4.72 / 3.69 / **3.68** | 9.69 / 9.75 / **9.76** | 82 / 70 / **66** |
| 126 极暗 | 0.54 / 0.67 / **0.46** | 2.00 / 1.81 / 1.57 | — |
| LIME/1 | 2.00 / 1.96 / **1.78** | 7.14 / 6.02 / **6.03** | 46 / 40 / **36** |

命令：`python enhance.py 图.jpg --preprocess v4 -c`；参数 `--v4-strength/--v4-tau/--v4-beta/--v4-guide`。
对比图：`demo_mosaic\v4\<图名>_v4对比.png`、`demo_mosaic\v4\493_v4强档_vs_旧全强度.png`。

> **⚠ 2026-11-27 更正（重要）**：上面 §8.4 里"v4 降低分界线"的结论**不成立**。
> 当时用的指标（平坦区色度梯度 p95）会随"平滑"而下降，掩盖了"色块平台变大"这一事实。
> 用"每千像素色度跳变≥3 但亮度跳变<1 的边界数"重测：基线 26.1 → 保守档 48.3 → v4 45.7，
> **任何空间降噪都会把细颗粒噪声变成粗平台，平台边界更显眼**。v4 的 A+B 只让过渡柔和，不能消除平台。
> 另外发现 `luma_denoise` 的强度控制此前是"假的"（NLM 在 h 很小时也会大幅平滑），
> 已改为按比例混合，`--auto-strength` 现在真正线性可控。结论与选型见 `docs/马赛克改进记录.md` §7。

### 8.5 2026-11-27 最终默认：保颗粒、不造轮廓线（s=0.20 + 不碰色度）

结论汇总（为什么这样定）：

- 任何空间降噪都会把"细颗粒噪声"变成"粗平台"，平台边界就是看得到的"分界线"；
- 用户实测感受 + 指标（每千像素"色度跳变≥3 但亮度<1"的边界数）：基线 26 → 强处理 45~50；
- 因此默认改成**结构优先**：普通暗图 `--auto-strength 0.20`、`--chroma-mode none`（完全不碰色度），
  近黑图（均值<5）仍走中性抬亮（否则彩色大斑回来）。

实测（15 张与 493 同档暗图，均值 5~9）：亮度 50.2→48.6、色噪 2.25→2.63（略升=保留颗粒）、
细节 std8 6.32→5.25、边界 9.9→15.4、两者差异 PSNR 33.5 dB。

**较亮图（10 张，均值≥70）几乎无影响**：亮度 142.9→142.5、色噪 1.55→1.54、细节 10.69→10.39、
两者差异 **PSNR 44.4 dB**（≈像素级微小改动）。原因：不碰色度、亮度只 20% 混合、去块只在 8×8 阻塞>1.03 时轻触发。

想更干净（接受平台）用：`--auto-strength 0.45 --chroma-mode smooth`；
想看效果对比：`demo_mosaic\grain_default\sheet_dark.png` / `sheet_bright.png`。

### 8.6 2026-11-27 两张"另类"暗图的诊断（132 / 512）

**132_2_（均值 8.98，90% 像素 <25）看起来和基线差不多、马赛克还在**：
- 这不是方法"不泛用"，而是**输入信息量不足**：该图暗区只用到 **25 个灰度级**，增强把亮度放大 5.8 倍
  （8.98→52.5），每个灰度台阶被拉成约 6 级 → 变成"平台 + 台阶"，即视觉上的马赛克/色块。
- 任何预处理都不能"变出"信息：要么沿平台平滑（就是之前 E5/E9 那种"大色块"，你不喜欢），要么不动（≈基线）。
- 实测（基线 → 默认）：全图 52.52→51.83、色噪 0.64→0.69、细节 2.17→1.82、人造边界 3.6→4.2 —— 几乎不变，符合"不动"策略。
- 想更干净只能上：`--chroma-mode smooth --auto-strength 0.45`（换平台）、`--bit16`、或**采集端多帧平均**（治本）。

**512_0_ 阴影被加重（变暗）**：确认存在，阴影区（输入<25）平均亮度 47.38→46.03（−1.35 级）。
- 不是降噪强度导致的（s=0.10 → −2.98、s=0.05 → −1.63、s=0.20 → −1.35，非单调），
  而是近黑区 DCE 曲线本身不稳（输入微变→α 摆动），再叠加"噪声被去掉后暗部少了一点正向偏置"。
- 修法：新增 `--shadow-lift`（Y 通道暗部抬几级，`-1`=自动，仅输入均值<15 时抬 **4 级**；0=关闭）。
  实测补偿后阴影差：512 **+0.01**、132 **+0.67**、493 **−0.63**（基本找回）。

### 8.7 工作量与量化对比（可直接进论文）

完整材料见 `docs\零-DCE_去马赛克改进_工作量与量化对比.md`，一键复现：

```powershell
python scripts\eval_workload.py     # 41 张 × 3 档 → demo_mosaic\workload\{metrics.csv, summary.md}
```

核心数字（eval15 15 对，有 GT）：base → 干净档 = PSNR 15.86→15.87、**SSIM 0.5584→0.5908（+5.7%）**、
色噪 4.10→3.54（−13.6%）、细节 std8 8.13→6.54、耗时 27→123 ms。
改动规模：预处理相关 **+1748/−124 行（10 个文件）**、19 次提交、5 轮量化迭代（含 3 个被证伪方案）。

### 8.8 抖动（dither）：已移除（2026-11-28）

> **结论：抖动在当前管线里没有可见收益，已从代码中删除**（`--dither`、`--dither-mode` 均不再存在）。
> 保留本节作为消融记录，论文里可写「抖动对 5~12 级台阶无可见改善，故不采用」。

实测（eval15 15 对，曾经实现的 `--dither-mode out --dither 0.9` 对比不抖动）：

| 项目 | 不抖动 | 抖动 ±0.9 |
|---|---|---|
| PSNR vs GT | 15.77 dB | 15.77 dB |
| SSIM vs GT | 0.5522 | 0.5514 |
| Canny 精度 | 0.945 | 0.944 |
| Canny 召回 | 0.872 | 0.872 |
| 边缘像素数 | 179,828 | 179,934 |
| 逐像素差异 | — | 73% 像素变化，其中 82% 只差 1 级、≥3 级仅 0.95% |

原因：抖动只把像素挪动 **±1~2 级**，而暗区台阶宽 **5~12 级**（端到端增益 10~13×），盖不住。
对识别/抓取的影响：**无可测量影响**（Canny 精度/召回、边缘像素数全部在噪声内）。

**需要找回旧代码时**（git 历史仍在）：
```powershell
git log --oneline --all | Select-String dither     # 找 75ad47d / 0c34865
git show 75ad47d:enhance.py > enhance_with_dither.py   # 导出当时版本对照
git checkout 0c34865 -- enhance.py                     # 或整文件回退（会覆盖当前版本，先备份）
```

### 8.10 2026-11-28 A 档：逐图自动判定（**只做色度平滑，不动亮度/纹理**）——2026-11-28 晚更新

历史：最初 A 档是「跳过 / 轻度 / 常规 / 近黑」四档，其中轻度/常规会做**亮度**降噪（NLM 混合），
实测会把摇粒绒、布料等颗粒抹平；用户反馈"太圆滑、丢了颗粒"。
现在改为：**非近黑图一律只做"轻度色度平滑"（`--chroma-mode light`），完全不碰亮度/纹理**；近黑图仍走中性抬亮。

| 判据（输入） | 模式 | 输出 |
|---|---|---|
| 均值 < 5（近黑） | near_black | 引导平滑 + 平滑亮度中性抬亮（压彩色大斑） |
| 色度噪声 < 0.3 | skip | **与原版逐像素一致**（连暗部补偿都不加） |
| 色度噪声 ≥ 0.3 | skip + light | 只对 Cb/Cr 做轻度平滑（强度 = clip(0.35×色噪, 0.15, 0.35)），亮度通道完全不动 |

**实测（17 张暗图，色噪 / 细节 std8 都是原版→最终版）**：101 2.08→1.83 / 8.09→8.09；
12 2.94→2.65 / 13.85→13.77；147×4 3.75→3.39、3.68→3.33、3.27→2.96、3.25→2.93（细节全不变）；
18 3.67→3.20 / 15.19→14.99；493 5.82→**4.93** / 10.96→10.88；665 6.69→**5.11** / 11.11→11.08；
778 7.41→**5.69** / 16.50→16.41；126（近黑）1.36→**0.68** / 4.02→2.86；
132×2、512×4 **逐像素不变（差异 0.00%）**。→ 色噪平均降 10~25%，亮度细节基本不动；没有一张变差。

### 8.11 2026-11-28 全链路审计（发现并修复 5 个 bug）

审计脚本：`scripts/audit_pipeline.py`（可重复运行；含 skip 一致性 / bit16 / jpg / 12MP / 灰度·RGBA·P / 递归 / 坏文件 共 8 组用例）。

| # | 问题 | 影响 | 修复 |
|---|---|---|---|
| 1 | skip 分支仍加暗部补偿，且 `-m sice` 也会被自动加补偿 | "等同原版"其实不相等（49.0→50.3） | skip 时 `_lift=0`；补偿只在启用预处理时自动生效 |
| 2 | auto 分支把 `auto_preprocess` 算了两次 | 每张图多花一遍预处理时间 | 复用第一次的 `info` |
| 3 | `--bit16` + 暗部补偿：先压回 8bit 再抬 | 16-bit 精度被破坏 | 新增 `pp.shadow_lift_float()`，在浮点域抬 |
| 4 | 对比脚本自带管线副本漏传 strength | 对比图比 bat 抹得狠 5 倍（历史误判根源） | 改为直接调用 `enhance.py` 子进程 |
| 5 | 帮助文本/注释仍是旧参数（0.45、抖动） | 误导 | 全部更新；近黑分支忽略 `--chroma-mode` 时会打印提示 |

审计后实测：skip 的 4 张与 `-m sice` **逐像素一致**（md5 相同）；12MP 大图 4.2 s；
jpg / 灰度 / RGBA / 调色板 / 文件夹递归 / 坏文件 全部正常；16-bit 输出确认 dtype=uint16。

### 8.12 2026-11-28 两分支算法流程图 + 17 张真实结果

- 流程图：`docs/算法流程图_两分支.png`（生成脚本 `scripts/fig_flowchart.py`）
  - 公共链路：输入 → 统计量（均值 m / 色度噪声 σc / 块效应 b）→ `auto_decision()`
  - 近黑分支（m<5）：预处理 → DCE-Net → 引导平滑色度 + 近黑限增益 → 暗部补偿(+4 级)
  - 常规分支（m≥5）：原样进 DCE-Net；σc<0.3 直接输出（=原版），0.3≤σc<1.5 只对色度平坦区轻平滑
- 17 张极端暗图重跑（`demo_final_vs_base/FINAL_LIGHT2/`，`_sheet/` 为三联图）：
  色噪平均 2.93→2.41，细节 std8 8.40→8.29（基本不动），条带 5.7→5.0，没有一张变差；
  其中 132×2 / 512×4 走「跳过」与原版逐像素一致。

### 8.13 2026-11-28 色度强度改为分段（σc 越大越强）

`scripts/preprocess.py: chroma_light_strength(σc)`：

| 输入色度噪声 σc | 强度 s | 典型图片 |
| --- | --- | --- |
| < 0.3 | 0（跳过，=原版） | 132、512 |
| 0.3 ~ 0.6 | 0.35·σc（下限 0.15） | 101(0.15)、147(0.15)、12(0.18) |
| 0.6 ~ 1.0 | 0.5·σc | 493(0.37)、665(0.47)、18(0.46) |
| ≥ 1.0 | 0.7·σc（上限 0.7） | 748、778、1、146、179…(0.70) |

- 17 张极端暗图（`demo_final_vs_base/FINAL_LIGHT3/`）：色噪平均 2.93 → **2.25**（旧方案 2.41），
  细节 std8 8.29 不变；其中 493 4.93→**4.62**、665 5.11→**4.35**、778 5.69→**4.14**、18 2.26→**2.13**；
  101/147/12 与旧方案完全相同（低 σc 段强度不变）。
- eval15（15 对，有 GT）：色噪 5.71→**3.52**、人造边界 37.9→**23.8**、PSNR 15.86→**15.97**、
  SSIM 0.558→**0.610**；代价：彩色块面积 0.54%→1.23%、饱和度 −1.7% —— 视觉检查（748/493/665/778）未见明显色块。
- 可视化：`demo_mosaic/seg_visual/seg_strength_compare.png`；改回旧公式只需回退本提交。

### 8.14 2026-11-28 最终版全链路审计（20 项全过）

`scripts/audit_pipeline.py` 覆盖 8 组用例，**20 项全部 PASS**：
1. 常规分支：σc<0.3 的图（132、512）输出与 `-m sice` 逐像素一致；σc≥0.3 的图（493、101）色噪下降、细节不变。
2. 对比工具 `compare_preprocess.py` 与 `enhance.py` 输出**逐像素一致**（`--keep-enhanced` 可留单图核对；历史上出过“两套管线”bug，已修）。
3. 近黑图（126）走 near_black 分支、不报错；16bit 输出 dtype=uint16；jpg 输出保留扩展名。
4. 12MP 大图自动分块（约 5 s，不 OOM）；灰度/RGBA/调色板输入不崩；文件夹递归、混合格式；坏文件跳过不中断整批。

本提交即“最终版”：`enhance.py`（378 行）+ `scripts/preprocess.py` + 三个一键入口与对比工具 + 文档。

### 8.15 分区自适应（实验，已移除）与指标算法文档

> 2026-11-28 决定：**分区混合版（`--preprocess region`、`4_单图分区增强.bat`）已移除**。
> 原因：对"普通暗图"它比最终版更干净，但对**近黑图明显更差**（126 色噪 0.68→1.35）、
> 且细节 std8 掉 13%（8.29→7.18），属于"多一个入口、收益不全面"，答辩时反而不好讲。
> 现在只保留三个入口：`1_Zero原版.bat` / `2_边缘增强版.bat` / `3_去马赛克最终版.bat`。

指标算法说明见 `docs/指标定义与算法.md`（色度噪声、细节 std8、暗区条带、人造边界、彩色块面积、块效应、
Immerkær 噪声估计、PSNR/SSIM、Canny 边缘 P/R 等 12 类的公式与代码位置）。

### 8.16 工作总览（问题 → 机理 → 操作 → 效果）

完整版见 `docs/工作总览_问题与方案.md`：把"我们做了哪些图像操作、针对什么问题、问题怎么产生、怎么解决、拿到什么效果"按论文骨架整理，含：
- 5 类问题的现象/机理/证据（马赛克台阶、彩色噪点、JPEG 块、发灰变暗、全局参数不适配）
- 10 个操作按流水线顺序（分图判定 → 去块 → 亮度降噪 → 暗部轻抬 → DCE → 色度轻平滑 → 近黑限增益 → 暗部补偿 ；训练侧边缘损失）
- eval15 / 17 张极端图 / Canny 边缘三张效果表 + 三条贡献 + 做不到的边界

### 8.17 批量分支对比（153 张，2026-11-28）

命令：`python scripts\batch_branch_compare.py`（跑 `低照图库` 全部 153 张；原版 vs 最终版，逐图记录判定分支）
产物：`demo_branch_compare/metrics.csv`、`summary.md`、`sheet_1..20.png`（三联图）

**总体（153 张）**：色噪 2.33→**1.89（−18.6%）**、条带 4.67→**3.99（−14.7%）**、细节 std8 11.13→10.96（−1.5%）、亮度基本不变；
124/153 张色噪下降，13 张细节下降超 5%，**20 张（σc<0.3）与原版逐像素一致**。

| 分支 | 张数 | 色噪 | 细节 std8 | 说明 |
|---|---|---|---|---|
| 近黑分支 | 9 | 1.24→**0.56（−55%）** | 3.79→1.91 | 唯一改亮度的分支（126/450 等） |
| 跳过亮度（仅色度轻平滑） | 134 | 2.23→**1.77（−21%）** | 11.10→11.09 | 亮度不动，纹理保持 |
| 常规暗图 | 10 | 4.55→4.72（+3.7%） | 18.11→17.35 | LIME/DICM 高噪声图，需单独调参 |

注：`--preprocess region` 只保留「混合」方式（乘法增益版已移除）。

### 8.18 2026-11-28 常规暗图改为"纯后处理"（去掉输入侧预处理）

**问题**：常规暗图分支（均值≥5、色度噪声≥1.5）原来先做输入侧预处理（亮度 NLM 轻降噪 + 按需去块），
再做 DCE、最后按 `--chroma-mode light` 只做色度平滑。色度平滑本来就在后处理，输入侧那点亮度降噪并不降色噪。

**A/B 实测（10 张常规暗图，`--preprocess auto`）**：

| 方案 | 色噪 | 细节 std8 | 块效应 |
|---|---|---|---|
| A 预处理 + 后处理（旧） | 3.544 | 17.45 | 0.991 |
| B 只做后处理色度平滑（新） | **2.655（−25%）** | **18.17（+4%）** | 0.990 |

逐张 10/10 全部 B 更好（如 748：6.27→2.28 的色噪下降此前主要靠旧 5 倍强度 bug，现在靠后处理色度平滑）。

**结论/改动**：`auto_decision` 由三支简化为 **两支**：
- `mean < 5` → 近黑分支（预处理 + 中性抬亮 + 限增益 + 暗部补偿）
- 否则 → **常规分支：完全不做输入侧预处理**，直接进 DCE，之后按输入色度噪声 `σc` 分级做色度轻平滑
  （`σc<0.3` 不动、`0.3~0.6` 用 `max(0.15,0.35σc)`、`0.6~1.0` 用 `0.5σc`、`≥1.0` 用 `min(0.7,0.7σc)`）

理由：亮度降噪会（i）磨纹理（ii）把噪声"搬"到色度（Y=0.299R+0.587G+0.114B，平滑 Y 会连带改 RGB）
（iii）去掉噪声的"掩蔽"作用反而暴露量化台阶；而色噪只能在增强后处理才不引起偏色
（输入侧动色度会让逐通道曲线产生 4 个 Lab 单位的绿移）。

### 8.19 2026-11-28 近黑分支也去掉"输入侧亮度降噪"

**疑问**：既然噪声不是马赛克的来源，近黑分支预处理为什么还要动亮度噪声？

**A/B 实测（9 张近黑图：均值<5，含 126_x、450_x、DICM/27）**：

| 方案 | 亮度 | 色噪 | 细节 std8 | 暗区条带跳变 |
|---|---|---|---|---|
| A 旧：预处理含亮度 NLM | 15.6 | 0.535 | 1.92 | 4.1 |
| B 新：预处理只保 prelift（去掉亮度 NLM） | **16.5** | 0.529 | **2.26（+18%）** | **3.4（−17%）** |

结论：亮度 NLM 在近黑图上**净负作用**——
1. 磨掉细节（细节 std8 1.92→2.26 说明去掉后细节更多）；
2. **反而让台阶更明显**（噪声原本在"掩盖"量化平台，抹掉噪声后台阶暴露）；
3. 对色噪无帮助（色噪在 Cb/Cr，不在 Y）。

近黑分支真正有效的是两件事：`prelift`（给模型一个略亮的输入→少放大）与**后置近黑限增益**
（用平滑亮度的中性映射替换模型输出，台阶不被拉宽）。所以预处理现在只保留
"按需去块 + prelift（均值<4 时 0.08）"，不再做亮度降噪。

### 8.21 2026-11-28 亮度侧方案 A/B（面向机器，结论：暂不加亮度增强）

在"最终版"输出上再叠四种亮度处理（eval15 15 对，机器向指标）：

| 方案 | 边缘精度(增强边落在GT旁) | GT边被覆盖 | GT边缘处梯度强度 | 梯度方向 cos | ORB 可重复率 | 暗区条带 | 亮度 |
|---|---|---|---|---|---|---|---|
| V0 当前（不动亮度） | **0.6158** | 0.9924 | 99.66 | **0.8620** | **0.3196** | 2.73 | 80.5 |
| V1 CLAHE(2.0) | 0.5309 | 0.9998 | 178.94 | 0.8065 | 0.1423 | 2.73 | 104.6 |
| V2 非锐化 USM(0.6) | 0.5854 | 0.9986 | 135.16 | 0.8313 | 0.2513 | 1.27 | 80.5 |
| V3 gamma 0.9 | 0.6110 | 0.9923 | 102.87 | 0.8596 | 0.3113 | 4.87 | 88.4 |
| V4 CLAHE+USM | 0.5106 | 1.0000 | 232.41 | 0.7723 | 0.1115 | 1.00 | 104.7 |

- 亮度增强能把"GT 边缘处梯度强度"拉高 36%~133%，但**边缘精度、梯度方向一致性、ORB 可重复率全部下降**（COS 0.862→0.77~0.83；ORB 0.32→0.11~0.25）→ 会造出更多"不对应真实结构"的边缘，对检测/抓取的几何稳定性是负作用。
- YOLOv8n 检测代理（15 对，以正常光 GT 检测为参照）：V0 vs V2 在 conf 0.05/0.15/0.25 三档上**互有胜负、差异在噪声内**（如 conf0.25 召回 0.423 vs 0.452，conf0.15 0.410 vs 0.393）。
- 结论：**保持"常规图不动亮度"**；若后续要做"机器模式"，优先级应是①曝光归一化（单调、不造边）②高信噪比区域边缘自适应锐化 ③16-bit 输出，而不是全局 CLAHE/USM。
- 数据：`docs/luma_ablation_summary.md`、`docs/luma_yolo_v0_vs_v2.csv`、`demo_mosaic/luma_ablation/metrics.csv`。

### 8.22 指标计算器（2026-11-28）

用途：**输入一张图 → 同时给出「输入图」和「经最终版增强后」的全部指标**，用于答辩/论文里的量化证据。

- 双击入口：`指标计算器.bat`（弹选图框，可多选；也支持把图片/文件夹拖上去）
- 命令行：`python scripts\image_metrics.py 图.png -o 输出 --with-base`（`--with-base` 加原版基线对照；`--gt 正常光.png` 算 PSNR/SSIM/边缘 P·R）
- 自检：`python scripts\image_metrics.py --self-test`（24 项，用已知答案的合成图验证指标；不通过不继续）
- 输出：`metrics.csv`（数值）、`report.md`（指标定义 + 逐图表格 + 真实判定日志）、`figures/*_compare.png`（三联图）

指标实现集中在 `scripts/metrics_lib.py`（纯函数、无常量）；增强直接调 `enhance.py` 子进程，与 `3_去马赛克最终版.bat` 同一份代码。
审计结论见 `docs/代码审计报告.md`（无"一律通过"的伪造逻辑），使用说明见 `docs/指标计算器使用说明.md`。

### 8.23 近黑分支阈值消融（2026-12-03）

把近黑分支的亮度门槛从 5 临时提到 10，让 eval15 的 5 张均值 6~10 的图进入该分支：色度噪声 6.24(原版)/4.14(门槛5)/6.77(门槛10)，伪边缘A 56.8/49.3/226.1，F_b(raw) 0.805/0.804/0.616 → **上调门槛全面变差，门槛 5 保持不动**。

- 实验参数：`enhance.py --near-black-mean`（默认 5.0，仅消融用；正式 bat 不传）
- 文档：`docs/近黑分支阈值实验_5到10.md`；图：`docs/fig_near_black_threshold_5to10.png`
- 复现：`python scripts\exp_near_black_threshold.py` + `python scripts\fig_near_black_threshold.py`

### 8.24 mask mAP 指标说明（2026-12-03）\n\n端到端检验用的 **mask mAP**（COCO 分割协议：mask IoU 匹配 → PR 面积 AP → 类别平均；AP50 宽松、AP50-95 严格）的通俗说明与实测表：docs/mask_mAP_指标说明.md + 示意 docs/fig_mask_map_explain.png。\n\n关键数：30 张 darkset 上 mask mAP50 正常光 0.690 → 暗光 0.530 → Zero-DCE 0.566；真实成对 eval15 上 base 0.4757 → final 0.4827（逐图配对 p=0.75，不显著）；极暗 xdark 上 base 0.1001 → final 0.1398。\n\n### 8.25 第四通道：带边缘损失的去马赛克版（2026-12-03）——**已否决，不启用**

新增入口 4_带边缘损失的去马赛克版.bat（-m edge --preprocess auto，输出到 带边缘损失去马赛克结果\），把"边缘损失训练的权重"和"去马赛克最终版的自适应预处理"组合起来。

- 一键：双击 4_带边缘损失的去马赛克版.bat（支持拖拽/选图）
- 命令行：python enhance.py 图.png -m edge --preprocess auto
- 四版本对比（eval15，有 GT）：PSNR base 15.86 / final 15.97 / edge 16.41 / **edge_final 16.56**；遮罩 mAP50（真实成对 seg）：final **0.4827** > edge 0.4757 = base 0.4757 > edge_final 0.4695
- 结论：edge_final 更亮更干净（PSNR 最高、伪边缘A 最低 45.93、彩色块最低 43.50%），但轮廓保真/分割精度不如最终版 → **2026-12-03 决定：不采用**；`4_带边缘损失的去马赛克版.bat` 已移入 `_archive\旧入口_20261203\`，`scripts\entry.ps1` 回退为 1/2/3 三入口，以下内容仅作实验记录
- 报告：docs\带边缘损失的去马赛克版_实验报告.md；复现：scripts\exp_edge_mosaic.py、scripts\eval_real_paired_seg4.py、scripts\fig_edge_mosaic_compare.py
### 8.26 成对佐证图（2026-12-04）

给论文/答辩用的 2~3 组成对证据：同一张图的 **低照输入 / 原版基线 / 去噪最终版 / 正常光 GT** 四联，每格标亮度、色噪、F_b、PSNR、SSIM。

- 生成：`python scripts\save_evidence_images.py`（读已跑产物，不重新增强）
- 图：`docs\证据图_eval15成对汇总.png`（3 组真实成对）、`docs\证据图_darkset成对汇总.png`（3 组合成暗光）
- 解读与逐图数字：`docs\成对佐证图_怎么看.md`（含"能说/不能说"口径）
- 结论：真实成对图色噪 −21%~−49%、亮度与 F_b 基本不变、SSIM 一致上升；合成暗图降噪 −6%~−14%（普通暗光下近似退化为原版）。

### 8.27 近黑图变脏后的 mask mAP（2026-12-04）

把现有近黑图（`_darkset5\images\xdark`，均值 4.09）在两档上加噪（色噪 0.17 → 0.25/0.26、亮度噪声 0.61 → 0.72/0.77）模拟更真实的近黑输入，跑 yolov8s-seg：

- lv00：输入 0.0570 → 原版 0.1001 → **最终版 0.1398（×1.40）**
- lv04：输入 0.0233 → 原版 0.0128 → **最终版 0.0389（×3.03）**
- lv08：输入 0.0260 → 原版 0.0175 → **最终版 0.0472（×2.70）**

色噪 −58%~−66%、伪边缘 −35%~−59%、彩色块 −79%~−95%；绝对 mAP 仍很低（近黑+噪声基本不可分割），但**同一脏输入上最终版始终优于原版，且越脏相对优势越大**。
数据 `demo_metrics\_darkset8\summary.json`；报告 `docs\近黑图变脏_mask_mAP实验.md`；图 `docs\fig_dirty_xdark_metrics.png`、`fig_dirty_xdark_visual.png`；脚本 `scripts\exp_dirty_xdark.py`。

### 8.28 多帧平均（MFNR）：采集做法与对最终版的影响（2026-12-04）

- 采集：`python scripts\capture_mfnr.py --n 16 --out 采集结果\scene01`（RealSense；锁曝光/白平衡、RGB8/YUYV 不用 MJPG、线性域 float 平均或中值、存 16-bit）。
- 实测（合成 MFNR，30 张 COCO，yolov8s-seg）：普通暗光 mask50 单帧 0.4417→MF16 0.4716（基线）/0.4671（最终版）；**近黑 mask50 单帧 0.0507→MF16 0.0773（基线）/0.0906（最终版，仍高 17%）**。
- 结论：MFNR 大部分替代"色噪抑制"，但**近黑分支的提亮/压彩色块仍不可替代**；单帧场景最终版价值最大。
- 完整说明 `docs\多帧平均_真实采集与效果.md`；实验数据 `demo_metrics\_mfnr\summary.json`、`_mfnr_xdark\summary.json`。

### 8.29 手机固定连拍 → 多帧平均（MFNR）采集与合成（2026-12-03）

- 协议：`docs\手机连拍采集协议.md`（关闭夜景/多帧/HDR/美颜、Pro 模式、RAW 优先、锁 ISO/快门/WB/对焦、8~16 帧、配正常光参考图、5~8 个场景）
- 脚本：`scripts\mfnr_from_phone.py`（jpg/png/bmp/tif/dng；`--align` 相位相关对齐、`--median` 中值、线性域平均；输出 `mf{n}_16bit.png` / `mf{n}_linear16.png` / `single_8bit.png` / `stats.json`，含实测 σ 下降倍数）
- 自测：合成 8 帧 burst（独立噪声 σ=6）→ 实测 σ 倍数 **0.359**，理论 1/√8=**0.354**（误差 1.4%）
- 注意：手机 JPEG 已机内降噪，会低估 √N 收益；无深度，抓取几何只能用 seg mask IoU 代理；伪 GT 的 mAP 不能跨数据集比较

### 8.30 手机暗光成对实验（第 1 组）：单帧 vs 5 帧平均（2026-12-04）

- 数据：手机 12MP DNG 连拍（桌面前方固定机位），8 张暗帧中 5 张有效、3 张百度云未下完损坏；另 1 张正常光参考图
- 脚本：`scripts\phone_case_test.py`（DNG 解码 → 线性域曝光归一化 → 平均 → 单帧/多帧 × 基线/最终版 4 变体）、`scripts\phone_seg_eval.py`（参考图伪 GT → 逐版本 mask mAP）、`scripts\fig_phone_case1.py`
- 结果（对参考图）：**单帧+基线 → 5帧+最终版**：色噪 13.48→4.89（−64%）、PSNR 11.18→11.99、SSIM .087→.242、F_b .151→.172、CNR(C) .388→.608、D_eff(C) .162→.576、**mask mAP50 0.3315→0.4975（+16.6 点）**
- 消融：mAP 提升几乎全部来自多帧平均（基线/最终版都是 0.3315→0.4975）；我们的管线在真实数据上主要降色噪（−37%）与提 SSIM/CNR，**mAP 不变**（与 LOL eval15 真实成对结论一致）
- 该组输入均值 9.3 → 走 normal 分支，**未触发近黑分支**；需更暗场景再验
- 文档：`docs\手机成对实验_第1组_单帧vs5帧平均.md`；图：`docs\fig_phone_case1_compare.png`

### 8.31 亮度与近黑方案（2026-12-04）

- 近黑抬亮 gamma 默认 **0.55 → 0.45**（近黑图亮度约 +32%，PSNR/SSIM 对参考图变好）。
- `--near-black-mode` 默认 **replace**；`cap`（档2：限增益+强压色度）实测**无收益**，仅作对照。
- 新增 `--y-gain`（Y gamma 提亮，高光不削）与 `--target-mean`（把 Y 均值拉到目标），默认关闭。
- 全量 A/B、seg mAP、图与复现命令见 `docs/亮度与近黑方案实验_γ0.45_vs_cap.md`。

### 8.32 近黑分支"减平滑 / 去灰底"实验（2026-12-04）

- 结论一：**不能减少近黑后处理**。`--near-black-mode light/off` 或 `--auto-strength 0.5` 会让色噪 1.04→2.1~6.0、彩色大块 4.8%→41~58%（手机 MF8 实测）。被抑制的不是输入噪声，而是模型 10~13× 放大与中性斜坡；多帧平均只变干净输入，不改模型放大。
- 结论二：**灰底真实存在**（MF8 的 Y p5=13；来源是中性抬亮 255·(x/255)^0.45 在 x=1 时≈20），但强制去灰会显著降低亮度与保真（MF8 SSIM 0.502→0.27~0.36）。默认**保持不动**。
- 新增可选旋钮（默认全关）：`--nb-black-anchor 1.5 --y-gain 1.15`（温和去灰）、`--dehaze 0.6 --dehaze-mode {knee,subtract,rescale}`、`--near-black-mode {light,off}`。
- 实验脚本 `scripts\exp_nb_clean.py`，数据 `demo_metrics
b_clean
b_clean_metrics.{csv,md}`。

### 8.32 近黑分支默认值定稿：抬亮上限 8× + 分支提亮 1.2 + BT.601 luma（2026-12-06）

- **亮度口径统一**：`limit_dark_gain` / `limit_dark_gain_cap` / `_smooth_luma` 由 `mean(R,G,B)` 改为 **BT.601 luma `Y' = 0.299R+0.587G+0.114B`**（与指标/`cv2` 的 Y 一致）。
- **抬亮倍率上限**：中性抬亮改为 `min(255·(x/255)^γ, gain_cap·x)`，`--nb-gain-cap` 默认 **8**（模型暗区增益 10~13×，取 8 保证更保守）；`0`=关闭。
- **分支内提亮**：新增 `--nb-y-gain`（只作用于近黑分支，不污染常规分支），默认 **1.2**；`1.0`=不提亮。
- 实测（强制走近黑分支）：MF8 黑位 p5 **13→4**（灰底消失）、亮度 29.9→29.7；493 PSNR **17.97→18.91**、SSIM **0.4880→0.4993**；代价是残余色噪 +7%（提亮让噪点略明显）。
- **常规分支零影响**：同图默认参数输出与改前逐像素 `max|Δ|=0`。
- 文档：`docs/近黑分支_亮度口径与抬亮上限.md`；对比图 `docs/fig_nb_luma_gaincap.png`；复现 `scripts/exp_nb_unify.py`。
- **定稿（2026-12-13）**：近黑分支参数保留「BT.601 Y′ + 抬亮上限 8× + ×1.2」不变，分支默认关闭；新默认 seg 复测 mask50-95 0.5239（旧 0.5052，常规 0.6570）。

### 8.34 统一近黑支线：消融实验（2026-12-16）

因导师要求"不要分段、尽量统一到一条支线"，对近黑支线的每个步骤做了 15 变体 × 4 数据集（eval15、darkset、xdark、手机 case2×3 输入）+ 分割 mAP 的消融：
- `scripts/exp_unified_ablation.py` + `scripts/exp_unified_seg.py` + `scripts/ablate_report.py` + `scripts/fig_ablation_seg.py`
- 结果产物：`demo_metrics\_unified_ablation\`（`ablation_merged.csv` / `ablation_report.md` / 图；894 MB，gitignored，可按命令重建）
- 文档：`docs/统一近黑支线_消融实验_20261216.md`
- 结论：**色度类（平坦区色度双边 + 引导滤波色度平滑）是纯收益可统一保留**；**删 lumaNLM / prelift / deblock / ygain**；`ldg`（整图替换）与 `cap` 双刃，不直接统一进默认；候选统一方案 = `DCE + 色度双边 + 引导平滑`（不动亮度、无门控），局部近黑保护留作下一步实验。


### 8.35 分区/逐像素门控的近黑限增益实验（2026-12-18）

- 目的：回应"分成几十个区域分别算 A/B，只处理满足条件的小块"。方法：tile6/8/10/12（36~144 块），块内 A=暗像素(Y<12)占比≥0.8、B=暗区平均增益>8×，满足块才用近黑限增益（ldg）结果，块掩码羽化混合；另有逐像素 `pix` 版。
- 核心结论：常规图覆盖率只有 24–28%（eval15）/ 12–20%（darkset）→ 伤害比整图 ldg 减半（细节 −13% vs −25%）；**近黑图覆盖率 88–99%（几乎全图被选中）→ 分区对近黑图≈整图替换**，case2 MF4/MF8 分割仍掉 6–8 点 mask mAP50-95，xdark 分割收益保留（.059→.085）。
- 阈值灵敏度：B 的 gain 阈值才是旋钮（g9→覆盖 77%/85%，g10→62%/45%，g12→6%/3%）；xdark 分割收益随之下降（.099→.075→.065）。
- 文档：`docs\分区门控_近黑限增益实验_20261218.md`；图：`docs\fig_tile_gate_{coverage,metrics_normal,metrics_nearblack,seg}.png`；脚本：`scripts\exp_tile_gate.py`、`exp_tile_gate_seg.py`、`exp_tile_gate_sens_seg.py`、`fig_tile_gate.py`。
- 默认不变：`--gate-mode off`（常规支线），近黑限增益仍冻结。


### 8.36 Y 阈值下移实验（2026-12-18）

- 问题：分区门控下把"暗"的界定从 Y<12 降到 Y<8 / Y<5，能否进一步减少对常规图的影响。方法：tile8（64 块），A=块内 Y<阈值占比≥80%、B=暗区平均增益>8×；ldg 的 l0/l1 随阈值同调（3/12 → 2/8 → 2/5）。
- 覆盖率：eval15 25%→16%（Y8）→9%（Y5）；darkset 17%→13%→11%；xdark 99%→85%→38%；case2 89%→85%→75%。
- 效果：常规图伤害进一步减半（eval15 细节 −7.3%、SSIM +1.1%、色噪 −9.2%，Y8 相对 reg）；近黑收益几乎保留（xdark 彩块 15.5%→7.0%、分割 mask50-95 .0587→.0828，+41%）。Y5 太保守：xdark 分割 .0471（低于 base）。
- 推荐：统一近黑支线参数取 **tile8 + gain>8 + Y<8（l0=2,l1=8）**。
- 文档：`docs\Y阈值下移实验_20261218.md`；实图：`docs\fig_y_thr_showcase.png`（126_3_ + 两轮手机图 单帧/多帧）；脚本：`scripts\exp_tile_y_thr.py`、`exp_tile_y_thr_seg.py`、`fig_y_thr_showcase.py`。


### 8.37 默认切换：统一近黑门控 Y<8（2026-12-18，03:00 版）

- 默认（`--preprocess auto`，即 `3_去马赛克最终版.bat`）= **统一近黑门控**：整图先跑常规输出（DCE-Net 原样 → 平坦区色度去噪+幅度还原，**不动亮度**），再对满足「块内 Y<8 占比 ≥ 80% 且 暗区平均增益 > 8×」的 8×8 块（块掩码高斯羽化）混合"近黑限增益(ldg)"结果：
  ldg = 中性抬亮（gamma 0.45，Y<2 完全替换、2~8 线性羽化、>8 不动）+ 增益上限 8×（BT.601 Y′），strength 0.80，smooth_radius 8。
- 参数：`--tile-gate-grid 8 --tile-dark-thr 8.0 --tile-dark-frac 0.80 --tile-gain-thr 8.0 --tile-l0 2.0 --tile-l1 8.0 --tile-strength 0.80`；`--gate-mode off` 可退回"仅色度去噪"旧默认；`--gate-mode mean/score` 为旧消融逻辑。
- **2026-12-18 03:44 起，近黑区色度改为 `fuse`（fuse2_50）= 详见 §8.38。**
- 一致性验证：在 126_3_、case2 single/MF4/MF8 上与 `demo_metrics/_tile_y_thr/visual/*__y8.png` 逐像素差 0（产品 = 实验）。
- 其它入口不变：`1_Zero原版.bat`（-m sice，纯原版）、`2_边缘增强版.bat`（-m edge，不加任何预处理）。
- 日志亮度改为 BT.601 Y′（与指标口径一致）：`亮度Y 3.5 → 19.1`。
- 已知问题（**已处理**，见 §8.38）：near-black 图饱和下降明显（xdark 92→53、case2 201→117、126 124→68、eval15 106→88），观感偏灰 → 03:44 起近黑区色度默认改为 `fuse2_50`；旧行为用 `--tile-chroma-mode neutral` 复现。


### 8.38 默认档定稿：fuse2_50（近黑区色度 A/B 融合）—— 2026-12-18 03:44

- 背景：统一门控 Y<8 使近黑图明显"偏灰"（xdark 饱和 92→53、case2 201→117、126 124→68）；A/B 保色实验（`docs\A-B保色实验_20261218.md`、`docs\A-B融合与126图实验_20261218.md`）给出两条路：A=保色上限（色度幅度上限，来自干净输入）、B=混合比例（保留模型输出的色度比例）；融合 `fuse` = 两者同时启用（w 为权重，w=0.5 为等权）。
- **定稿（用户选定）**：`fuse`，`cap=2.0`、`k=0.50`、`w=0.5`（即 `fuse2_50`）。
  - 默认参数（`enhance.py`）：`--tile-chroma-mode fuse --tile-chroma-cap 2.0 --tile-chroma-k 0.50 --tile-chroma-w 0.5`；
  - 融合公式（近黑区、逐像素）：`g = clip(lifted/(x·255), 0, 12)`；`amp_A = clip(g, 0, cap)`；`amp_B = k`；`amp = w·amp_A + (1−w)·amp_B`；`C_out = 128 + amp·(C_in_inp − 128)`（输入域，产生自动落在 c0/b0 之间）；
  - `--tile-chroma-mode neutral` 退回 03:00 版的"中性化"（旧默认）；`keep`/`blend`/`fuse` 供消融。
- 在 126_3_ 上与实验脚本 `_ab_fuse/visual/126_3_/fuse2_50.png` 逐像素一致（`max_abs_diff=0`）；`--gate-mode off` 仍是纯色度去噪（无门控）。
- 实验读数（`demo_metrics/_ab_fuse/`、`_ab_chroma/`）：
  - case2（手机近黑）：S 原版 201→reg 219→y8 117→**fuse2_50 133**；色噪 reg 1.33→1.89；彩块 56.0→8.0（fuse2_50 9.0）；分割 mask50-95：base/reg .5136/.5199 → y8 .4577 → **fuse2_50 .4891**（单帧）；mf4 .6374/.6623 → .5985（fuse2_50）vs y8 .5985；mf8 .6570/.6570 → .6234（fuse2_50）vs y8 .5783；
  - xdark：色噪 base 1.81 → y8 0.82 → fuse2_50 ~0.85；彩块 15.5→2.8→~3.0；
  - eval15/darkset：近黑像素占比小，融合档只在块内生效，与 y8 基本同量级。
- 结论口径：融合档在"不灰（S 约 117→133）"与"近黑去马赛克"间折中；标准指标（PSNR/SSIM/LPIPS/NIQE/PI 等）在 A/B/融合之间不敏感，选档以 S/色噪/彩块 + 目视 + seg mAP 为准。
- 文档：`docs\A-B融合与126图实验_20261218.md`、`docs\A-B保色实验_20261218.md`；脚本：`scripts\exp_ab_fuse.py`、`exp_ab_fuse_seg.py`、`exp_default_fuse2_50_eval.py`；图：`docs\fig_ab_fuse_126.png`、`docs\fig_ab_chroma_case2.png`。

### 8.41 当前流程梳理（2026-12-19）

清理后最终版（`3_去马赛克最终版.bat` = `enhance.py --preprocess auto`）的完整流程：
`① 输入 → ② DCE-Net 原版（权重不动）→ ③ 常规输出（只对低信号平坦区 Cb/Cr 双边去噪，Y 不动）→ ④ 统一近黑门控（8×8 块：块内 Y<8 像素≥80% 且 暗区平均增益>8×）→ ⑤ 选中块做近黑限增益 ldg（中性抬亮 γ=0.45、增益封顶 8×、色度 fuse2_50 保色）→ ⑥ 块权重羽化混合 → ⑦ 收尾（阴影补偿已移除，默认关闭）→ 输出`。
详见 `docs\当前流程_20261219.md`；总图 `docs\fig_system_overview_fuse2_50.png`；真实图分阶段图 `docs\fig_pipeline_gate_demo_20261219.png`。

## 9. 2026-11-27 修订：auto v3（修正“偏绿 / 噪点多”，并修好大图 OOM）

**问题**：用户反馈 493 那张玩偶图（eval15/493.png）用 `--preprocess auto` 后整体偏绿、噪点多；
另外用旧的对比 bat 处理手机大图时报 `torch.OutOfMemoryError: ... 12.14 GiB is allocated by PyTorch`。

**偏绿根因**（实测 Lab 色度）：
- 在**输入上做色度降噪**（`denoise_chroma`）会让输出 Lab `a*` 从 **+3.67 → −0.75**（绿移 4.4 个单位）。
  原因：Zero-DCE 的 LE 曲线是**逐通道独立**的，输入亮度/色度一变，R/G/B 三通道增益就不同 → 颜色漂移。
- `_rescale_chroma` 末尾的 `np.clip` 在放大色度时会不对称截断，再叠加一点偏色。

**修法（auto v3）**：
1. 预处理阶段**只对亮度降噪**（`luma_denoise`，NLM 只作用 Y，`h=0.8+0.15k`），不再动输入色度 → 消除偏绿主因；
2. 色度降噪挪到**增强之后**、只作用于“低信号平坦区”（局部均值 < 2σ 且局部 std < 0.7σ），强度 `0.45k`，**不做色度回补**；
3. 只有“几乎全黑”（灰度均值 < 4）才轻抬、< 5 才走 E9 中性抬亮，正常夜景不再被替换成灰；
4. **大图（>6 MP）直接分块推理**（1024 块 + 128 重叠），避免整图 fp32 把中间特征图撑到 GB 级；
   `scripts/compare_preprocess.py` 改为复用 `enhance.py` 的 `get_net/enhance_image`，因此同样有 fp16 → 分块的降级，不会再 OOM。

**新数字（`python scripts/compare_preprocess.py ...`，基线 → auto v3）**：

| 图 | 亮度 | 色度噪声 std | 亮度细节 std8 | 暗区条带跳变 |
| --- | --- | --- | --- | --- |
| eval15/493（玩偶+色卡） | 49.0 → 48.2 | 5.82 → **4.12** | 10.96 → 8.20 | 3 → 7 |
| eval15/748（羽毛球场） | 81.8 → 78.7 | 6.27 → **3.54** | 14.73 → 12.46 | 2 → 3 |
| real/126_3_（近黑，均值 2.9） | 16.4 → 18.8 | 1.36 → **0.69** | 4.02 → 3.12 | 12 → **3** |
| LIME/1（威尼斯夜景） | 95.4 → 94.9 | 3.35 → 3.31 | 11.78 → 10.60 | 3 → 3 |

**怎么调**：
- 还是偏绿/太重 → `--auto-strength 0.5`；噪点多想更强 → `--auto-strength 1.3`（默认 1.0）
- 只想要最原始的输出 → `--preprocess light` 或干脆不加 `--preprocess`
- 极暗图想更狠地压噪 → `--preprocess dark`
- 大图（>6 MP）会自动走分块，速度慢一些属正常（12 MP 约 11 s）

**复跑**：

```powershell
python scripts\compare_preprocess.py 你的图.png -o 对比结果
python enhance.py 你的图.png --preprocess auto -c -o 增强结果
```

## 10. 三个版本入口（2026-11-27 整理后：根目录只剩这 3 个 bat）

| 入口（双击 / 拖拽） | 是什么 | 输出目录（在第一张图旁边） | 每张产物 |
| --- | --- | --- | --- |
| `1_Zero原版.bat` | **Zero 原版**：原始 Zero-DCE，不加任何改进（`-m sice`） | `Zero原版结果\` | `xxx_enhanced.png` + `xxx_compare.png` |
| `2_边缘增强版.bat` | **只有边缘增强**：论文 (4.9)~(4.12) 的 Sobel 边缘损失权重（`-m edge`），不含马赛克预处理 | `边缘增强结果\` | `xxx_enhanced.png` + `xxx_compare.png` |
| `3_去马赛克最终版.bat` | **去马赛克最终版** = `--preprocess auto`（两分支，见 §8.18/§8.19），不含边缘损失 | `去马赛克最终版结果\` | `xxx_enhanced.png` + `xxx_compare.png` |

> **名词对照（同一个东西的几种叫法）**：
> `去噪增强` = `去马赛克增强` = `--preprocess auto` = 现在的 **`去马赛克最终版`**（“auto v3”只是历史版本的叫法，现行算法见 §8.18/§8.19）。
> 「边缘增强版」是另一条线：只加 Sobel 边缘损失、不做去马赛克预处理；两者互不包含。

用法（三选一）：
1. **拖拽**：把照片（或整个文件夹）拖到对应的 `.bat` 图标上松手；
2. **双击**：弹选图窗口，按住 Ctrl 可多选；
3. **命令行**：`"C:\Users\12983\Documents\repro\3_去马赛克最终版.bat" "D:\照片\a.jpg"`

文件夹整理（2026-11-27）：
- 根目录现在**只有这 3 个版本 bat**；
- `工具\`：`保存到Git.bat`、`推送到GitHub.bat`、`推送到GitHub_输入token.bat`、`open_vscode.bat`；
- `_archive\旧入口_20261127\`：旧版各种 bat（原版增强、去噪增强、对比、增强我的照片、旧 E9、回滚插件等），要用还能翻出来；
- 三个入口的统一实现：`scripts\entry.ps1`（旧的 `scripts\three_entries.ps1` 已归档）。

说明：
- 三个入口都不含「边缘损失 + 马赛克预处理」的组合版；需要更强去噪可用命令行 `--preprocess dark`，想调轻用 `--auto-strength 0.5`。
- 大图（>6 MP）自动分块推理，12 MP 约 11 s。
- 想对比两个版本：`python scripts\compare_preprocess.py 原图 改进图`，或 `enhance.py -c` 生成左右对比。

### 8.39 fuse2_50 用法与系统结构（2026-12-18 23:35）

- 新增 `docs\fuse2_50使用方法与系统结构.md`：`3_去马赛克最终版.bat` 实跑方法（双击/拖拽/命令行）、已部署确认（`--preprocess auto` = 统一近黑门控 Y<8 + 近黑区色度 fuse2_50）、7 张实测表、7 阶段系统结构、三个 bat 的区别、消融开关、指标口径提醒。
- 新增图：`docs\fig_system_overview_fuse2_50.png`（系统结构流程图）、`docs\fig_fuse2_50_demo.png`（6 图 × 输入/原版/新默认）。
- 新增脚本：`scripts\fig_fuse2_50_demo.py`、`scripts\fig_system_overview_fuse2_50.py`；实跑产物在 `demo_metrics\test_fuse2_50\`（含 bat 输出 `input\去马赛克最终版结果\`）。

### 8.40 死参数/旧分支清理（2026-12-19）

- 按用户要求删除**第一批**（未生效/废弃 CLI 参数与旧分支）与**第二批**（旧分支函数、死函数、`scripts\preprocess_v4.py`）：`enhance.py` 由 561 行精简为约 400 行；`scripts\preprocess.py` 只保留最终版实际用到的函数。清单与验证见 `docs\清理执行记录_20261219.md`（原清点表 `docs\待清理清单_20261219.md`）。
- **当前可用 CLI**（其余历史章节里出现的旧参数均已删除）：`--preprocess auto|none`、`--chroma-mode light|desat|none`、`--gate-mode unified|off`、`--tile-*`、`--dark-gamma / --dark-smooth / --nb-gain-cap`、`--shadow-lift`（默认 0）、`--y-gain / --target-mean`、`--bit16`。已删：`--auto-strength`、`--near-black-mean/--near-black-mode`、`--nb-y-gain/--nb-strength/--nb-black-anchor`、`--dark-gain-cap`、`--gate-sc/--gate-flat`、`--v4-*`、`--preprocess mosaic|light|dark|strong`、`--denoise/--deblock/--prelift/--prelift-gamma/--post/--guided/--limit-dark`、`--chroma-mode smooth`、`--dehaze/--dehaze-mode`。
- **验证（全部真实运行）**：清理前 9 图 × 10 路径 = 90 个输出存 sha256，重写后 **90/90 完全一致**；`scripts\audit_pipeline.py` 全 PASS；`scripts\verify_install.py` 通过；三个 bat 各 5/5 成功；修了"文件夹重复运行时把上次输出再增强一遍"的 bug（`enhance.py` 与 `scripts\entry.ps1` 跳过 `*_enhanced/*_compare/*结果\`）。演示图 `docs\fig_cleanup_check_20261219.png`。
- 旧实验脚本（`e10_try.py`、`v4_*.py`、`mosaic_ablation.py`、`grain_default_test.py` 等）依赖已删函数，**不再保证可跑**（属历史实验，原代码在 git 历史里）。

