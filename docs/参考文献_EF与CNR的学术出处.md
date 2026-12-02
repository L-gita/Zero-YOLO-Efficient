# EF 与 CNR 的学术出处（以及"必须用论文原名指标"时的替代方案）

> 上一轮我给的 EF / CNR 是我按任务拼的两个量。这里把它们的**学术出身**交代清楚：CNR 有正统文献；EF 的名字是我起的，但它等于文献里的 **boundary F-measure**。若你要求"指标名必须出自论文"，§3 给了现成的原名指标。

---

## 0. 一句话结论

| 指标 | 有文献吗 | 准确的出处 |
|---|---|---|
| **CNR（对比度信噪比）** | ✅ 有，而且很正统 | 检测理论：**Rose 1948**（JOSA）→ **Green & Swets 1966**（SDT）→ **Burgess 1999**（JOSA A，"The Rose model, revisited"）；工程侧：**Kaufman et al. 1989**（Radiology）与 **ISO 15739** |
| **EF（我起的名字）** | ⚠️ 名字没有，**算法有** | 算法本体 = **boundary F-measure**（BSDS 基准）：**Martin, Fowlkes & Malik 2004**（TPAMI）+ **Arbeláez et al. 2011**（TPAMI，BSDS500 官方 ODS/OIS 定义） |
| 伪边缘 | ❌ 没有原名指标 | 机理可引 halo 文献（Su 2018 的 `f_h`、Kwon 2016 的 halo region map） |

**建议**：论文里把 EF 改名为 **`F_b`（boundary F-measure，相对正常光 GT）**，CNR 保留原名；两者都能落到具体论文上，不再是"自定义指标"。

---

## 1. CNR 的出处

### 1.1 思想源头
- **A. Rose**, "The Sensitivity Performance of the Human Eye on an Absolute Scale", *J. Opt. Soc. Am.*, **38(2):196–208, 1948**, DOI **10.1364/JOSA.38.000196**。
  - 核心：人眼/成像系统在低照下的检测能力由**光子涨落的信噪比**限制（"Rose 模型"）；Rose 给出的阈值信噪比约 **5**（这也是"为什么 CNR>3~5 才算看得见"的依据）。
- **D. M. Green, J. A. Swets**, *Signal Detection Theory and Psychophysics*, Wiley, 1966。
  - 把"检测"形式化为 **d′**（判别力），CNR 是其图像域对应物。

### 1.2 现代可操作定义
- **A. E. Burgess**, "The Rose model, revisited", *J. Opt. Soc. Am. A*, **16(3):633–646, Mar 1999**, DOI **10.1364/JOSAA.16.000633**, PMID 10069050。
  - 重新审视 Rose 模型，给出 SNR/CNR 与检测性能的定量关系；**引这篇最省事**（有摘要、有公式）。

### 1.3 工程侧（医学影像 / 图像融合的标准用法）
- **Kaufman L, Kramer DM, Crooks LE, Ortendahl DA**, "Measuring signal-to-noise ratios in MR imaging", *Radiology*, **173(1):265–267, 1989**。
- **ISO 15739:2023** *Photography — Electronic still-picture imaging — Noise measurements*（用 SNR / visual noise 做标准测量）。
- 图像融合评价里 CNR 也是常用指标：**Xydeas & Petrovic**, "Objective image fusion performance measure", *Electronics Letters*, 36(4):308–309, 2000。

### 1.4 公式与用法
```text
CNR = |μ_obj − μ_bg| / sqrt((σ_obj² + σ_bg²)/2)   （或除以背景 σ，看领域习惯）
D_eff = CNR × (1 − clip_ratio)                      （我加的饱和惩罚，论文里要写明）
```
- 判读：`CNR ≈ 3` 是"刚能看出"的量级（Rose 阈值 SNR≈5，工程上 2~3 常作可见阈）；
- 必须说明：**μ/σ 是在什么掩码上算的**（我们用 GT 检测框内/外，或正常光 GT 阈值化区域）。

---

## 2. EF → 正式名字：boundary F-measure（BSDS 基准）

### 2.1 出处
- **D. R. Martin, C. C. Fowlkes, J. Malik**, "Learning to Detect Natural Image Boundaries Using Local Brightness, Color, and Texture Cues", *IEEE Trans. Pattern Analysis and Machine Intelligence*, **26(5):530–549, May 2004**, DOI **10.1109/TPAMI.2004.1273918**。
  - 定义边界检测的 precision/recall、**容差匹配**（预测边界点与参考边界点距离 < 阈值即算匹配）、多标注者一致性。
  - **本地已下载全文**：`docs\参考文献\Martin2004_TPAMI_boundary_detection.pdf`（5.9 MB）。
- **P. Arbeláez, M. Maire, C. Fowlkes, J. Malik**, "Contour Detection and Hierarchical Image Segmentation", *IEEE TPAMI*, **33(5):898–916, May 2011**, DOI **10.1109/TPAMI.2010.161**。
  - BSDS500 官方基准：**ODS/OIS**、**bipartite matching**、**容差 = 0.0075 × 图像对角线**、`F = 2PR/(P+R)`。
  - 基准页：https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/

### 2.2 我们的用法（和 BSDS 完全同构）
```text
Reference  = Canny(正常光 GT)          # BSDS 里是人类标注边界，我们换成 GT 边界
Prediction = Canny(增强图)
匹配：|p_pred − p_ref| < tol（tol=2 px，256×256 上约等于 BSDS 的 0.0075·diag≈1.7 px）
指标：P = 匹配上的 pred / pred 总数；R = 匹配上的 ref / ref 总数；F_b = 2PR/(P+R)
辅助：定位误差 = 匹配点对距离的均值
```
> 论文里必须写明：**参考边界来自正常光 GT、Canny 阈值取固定分位、容差 2 px**——这三条是复现的关键。

---

## 3. 如果要求"指标名就是论文原名"，可直接换用

| 想让审稿人认的维度 | 原名指标 | 出处 | 备注 |
|---|---|---|---|
| 结构/轮廓保真 | **FSIM / FSIMc** | Zhang et al., *IEEE TIP* **20(8):2378–2386, 2011** | 有官方 MATLAB；对相位一致性敏感，和"轮廓"最贴 |
| 结构保真 | **MS-SSIM** | Wang, Simoncelli, Bovik, *Asilomar* 2003 | 最常用、最稳 |
| 信息/可检出性 | **VIF** | Sheikh & Bovik, *IEEE TIP* **15(2):430–444, 2006** | 信息保真，检测理论味最重 |
| 视觉检测概率 | **HDR-VDP-2** | Mantiuk et al., *ACM TOG* **30(4)**, 2011 | 直接输出"检测概率图"，需 GT + 显示模型 |
| 去噪保边 | **EPI（β）** | Sattar et al., *IEEE TIP* **6(6):888–895, 1997** | 医学超声去噪的经典保边指标，公式简单 |
| 色调映射整体质量 | **TMQI** | Yeganeh & Wang, *IEEE TIP* **22(2):657–667, 2013** | 无参考；halo 只间接体现 |

**推荐组合**：主表 `F_b + CNR`（任务相关、能讲清机理）；附表 `FSIM + VIF`（论文原名、审稿人熟）。这样两套叙事都在。

---

## 4. 阅读路线（约 90 分钟）

1. **30 min**：Martin 2004（本地 PDF）**p.1–6** —— 边界 P/R 与容差匹配怎么定义；
2. **20 min**：Arbeláez 2011 **§4（Benchmark）** —— ODS/OIS、bipartite matching 的精确口径（网上可下）；
3. **25 min**：Burgess 1999 **§1–2** —— Rose 模型与 CNR 阈值；
4. **15 min**：FSIM / VIF 摘要 + 公式（各 1 页），决定要不要加进附表。

---

## 5. 落代码要改什么（若采纳）

- `scripts/metrics_lib.py`
  - `boundary_match_f1(u8_pred, u8_ref, tol_px=2)` → `P, R, F_b, loc_err`（现有 `canny_edges/edge_stats` 改成双向匹配 + F1）；
  - `cnr(u8, mask_obj, mask_bg)` → `CNR, clip_ratio, D_eff`；
- `scripts/image_metrics.py`：报告里指标名改为 `F_b`、`CNR`，并在 `report.md` 的"指标定义"表里附 DOI；
- 文档：`docs/指标定义与算法.md` 增加这两节（出处 + 公式 + 容差/掩码口径）。