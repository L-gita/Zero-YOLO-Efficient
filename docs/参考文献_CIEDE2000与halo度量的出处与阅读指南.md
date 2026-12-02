# 参考文献与阅读指南：CIEDE2000（色度噪声）与 halo（伪边缘）

> 目的：先把原文给你，读完再定"具体怎么做"。本文只做三件事：①给全引用与免费原文链接；②摘出该读的页码和关键公式/定义；③说清"文献指标"与"我们的指标"差在哪、能借到什么程度。
> 本地已下载（版权原因**不入库**，只放你机器上）：`C:\Users\12983\Documents\repro\docs\参考文献\`

---

## 0. 先给结论（30 秒版）

1. **CIEDE2000 有权威原文**（CIE 142:2001 标准 + Sharma 2005 实现注释论文，后者免费全文），公式明确、带官方测试数据，可以直接当"感知色差尺子"用。**但它不是"噪声指标"**——它只回答"两种颜色差多少（ΔE00）"，"和谁比、在哪比、怎么汇总成噪声"要我们自己定义。
2. **halo 没有唯一标准，但有三种主流做法**：①边缘过冲/欠冲（halo 机理定义）；②Canny 边缘点上邻域方差的均值 `f_h`（Su 2018，**开放获取、最容易直接照做**）；③halo 区域图 + 区域平均亮度与高斯模糊图的距离（Kwon 2016）。
3. **没有任何论文定义"颜色突变但亮度不变"的伪边缘**——这是我们自己的现象与叫法。可以借 halo 的"边缘邻域统计"思想，但**不能把文献的 halo 指标直接当伪边缘指标**（两者机理不同：halo 是亮度过冲，伪边缘是色度/亮度不一致）。
4. 你的判断是对的：论文里要写"指标定义"时，**要么引用文献的现成指标（halo 路线），要么明确声明是自定义指标并引机理文献 + 做相关性验证**。两条路我在 §3 各给了一套方案。

---

## 1. CIEDE2000

### 1.1 三个出处（按权威度排序）

| # | 出处 | 性质 | 获取 |
|---|---|---|---|
| ① | **CIE 142:2001**, *Improvement to Industrial Colour-Difference Evaluation*, CIE Technical Report, Division 1, 15 页 + 2 表, ISBN 978 3 901906 08 4 | **标准原文（法定定义）** | 付费：https://cie.co.at/publications/improvement-industrial-colour-difference-evaluation （CIE 网店，会员 6.7 折） |
| ② | **G. Sharma, W. Wu, E. N. Dalal**, "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data, and Mathematical Observations", *Color Research & Application*, **30(1):21–30, Feb 2005**, DOI **10.1002/col.20070** | 权威实现注释 + 公式复述 + 测试数据 | **免费 PDF**：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/ciede2000noteCRNA.pdf （本地：`docs\参考文献\Sharma2005_CIEDE2000_ImplementationNotes.pdf`） |
| ③ | 作者的参考实现与测试数据（Sharma 主页，研究使用需引用） | 参考实现 | `ciede2000testdata.txt`（34 组已知 ΔE）、`deltaE2000.m`、`CIEDE2000.xls`：https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/ （本地已下 PDF + 测试数据 + MATLAB） |

> 说明：CIEDE2000 公式由 CIE TC 1-47 制定，方法论出自 Luo, Cui, Rigg (2001)；Sharma 2005 只是"怎么正确实现"的注释论文，但**它复述了全部公式，且测试数据最全**，所以读它最省事。

### 1.2 该读哪几页（Sharma 2005，共 10 页）

- **p.21–22**：引言——为什么 CIE94 不够、CIEDE2000 的地位、"本文只讲计算、不讲心理物理"；
- **p.22–23**：**全部公式**（L′、a′、b′、C′、h′、ΔL′/ΔC′/ΔH′、S_L/S_C/S_H、T、R_T、ΔE00）；
- **p.23–25**：**实现注意点**（这是这篇论文的核心价值：h′ 的 0/360 处理、C′=0 时 ΔH′、atan2 象限、R_T 的 25^7 项、kL/kC/kH）；
- **p.25–27**：补充测试数据（我们实现完必须用它逐行对拍）；
- **p.28–29**：公式的两处不连续性（对像素级小差值影响很小，但论文 limitation 里要提一句）。

### 1.3 公式骨架（读 PDF 时对照）

```text
L' = L*,              a' = (1+G)·a*,        b' = b*
C' = sqrt(a'^2 + b'^2),      h' = atan2(b', a')
G  = 0.5·(1 − sqrt( C̄'^7 / (C̄'^7 + 25^7) ))          ← C̄' 是两颜色的 C' 均值
ΔL' = L'_1 − L'_2,  ΔC' = C'_1 − C'_2,  ΔH' = 2·sqrt(C'_1 C'_2)·sin(Δh'/2)
S_L = 1 + 0.015(L̄'−50)^2 / sqrt(20+(L̄'−50)^2)
S_C = 1 + 0.045·C̄',      S_H = 1 + 0.015·C̄'·T
T   = 1 − 0.17cos(h̄'−30°) + 0.24cos(2h̄') + 0.32cos(3h̄'+6°) − 0.20cos(4h̄'−63°)
R_T = −2·sqrt(C̄'^7/(C̄'^7+25^7))·sin(60°·exp(−((h̄'−275°)/25°)^2))
ΔE00 = sqrt( (ΔL'/(kL·S_L))^2 + (ΔC'/(kC·S_C))^2 + (ΔH'/(kH·S_H))^2
              + R_T·(ΔC'/(kC·S_C))·(ΔH'/(kH·S_H)) )
```
（变量带横线表示两颜色的平均；`kL=kC=kH=1` 为标准条件。）

### 1.4 拿它做"色度噪声"要注意 4 点

1. **它是"两点色差"，不是噪声统计量**。必须自己定义三件事：**和谁比**（局部均值 / 高斯平滑 / 邻域中值）、**在哪比**（平坦区掩码）、**怎么汇总**（ΔE00 的 σ 或 95 分位）。建议形式化写成：`chroma_noise_ΔE = σ_{p∈FlatMask} ΔE00( I(p), Ī_σ(p) )`。
2. **参考条件**：官方是 D65、2° 观察者、1000 lx、CIELAB 白点；sRGB 图需先线性化再转 XYZ→Lab（我们的 `metrics_lib.rgb2lab` 用 D65/sRGB）。
3. **适用域**：ΔE00 ≈ 1 是"刚可察觉"，> 5 进入大色差区不再线性可靠；图像噪声一般 < 5，正好落在适用区。
4. **它不是空间指标**（没有 CSF/空间频率加权，也没有空间池化）——所以"像素级 ΔE 的离散度"仍不完全等于"人眼看到的噪声"。要更严格就上 **S-CIELAB**（Zhang, Farrell & Wandell, *Proc. SPIE/IS&T COMPCON 1997*：CSF 空间滤波后再算色差）。

---

## 2. halo 度量

### 2.1 四个出处

| # | 出处 | 内容 | 获取 |
|---|---|---|---|
| ① | **Hyuk-Ju Kwon, Sung-Hak Lee, Geun-Young Lee, Kyu-Ik Sohng**, "Enhanced high dynamic-range image rendering using a surround map based on edge-adaptive layer blurring", *IET Computer Vision*, **10(7):689–699, Oct 2016**, DOI **10.1049/iet-cvi.2015.0160** | halo 生成流程（Fig.1）、正/负 halo 定义、**halo region map + L_ha（halo 区平均强度）** 的定义与度量 | 付费（Wiley IET）：https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/iet-cvi.2015.0160 ；摘要："Halo artefacts appear around the edges of an image and lead to deterioration in the overall image quality… These excessive local-contrast enhancements are called halo artefacts." |
| ② | **Er-Yin Su, Ting Luo, Qiuping Jiang, Gangyi Jiang**, "Combining Global and Local Feature Analyses for Quality Evaluation of Tone-Mapped HDR Images", *IEEE Access*, **6:47001–47010, 2018**, DOI **10.1109/ACCESS.2018.2866997** | **开放获取**；halo 特征 = Canny 边缘点上 8×8 邻域方差均值 `f_h` | 免费：https://ieeexplore.ieee.org/document/8447544 （本地：`docs\参考文献\Su2018_Access_HaloQuality.pdf`，halo 在 **p.6 §II-B**） |
| ③ | **Min Zhao, Liquan Shen, Mingxing Jiang, Linru Zheng, Ping An**, "A Novel No-Reference Quality Assessment Model of Tone-Mapped HDR Image", *ICIP 2019*, DOI **10.1109/ICIP.2019.8803271** | 局部相位一致性 LPC 评锐度 + **边缘图统计特征测 halo** + opponent color 全局/局部分量；SVR | 付费（IEEE）；摘要：https://ieeexplore.ieee.org/document/8803271 |
| ④ | **Hojatollah Yeganeh, Zhou Wang**, "Objective Quality Assessment of Tone-Mapped Images", *IEEE TIP*, **22(2):657–667, 2013** | TMQI（结构保真 + 统计自然度），**不含显式 halo 项**，作整体对照 | 作者页 PDF 常见：https://www.ece.uwaterloo.ca/~z70wang/publications/TMQI.pdf |

### 2.2 Su 2018 的 halo 指标原文（可直接照做）

> "Apart from the abnormal exposure, another typical distortion in TMIs is the halo effect. In general, halo effect is usually induced by local TMOs and occurs in the boundary between dark and bright regions. To measure the halo effect, a simple measure is provided in this study. Specifically, given a TMI, we first compute its edge map Ie via Canny operator… Given that halo effect blurs the edge and disperses it to the surrounding region, we take the variance value of the surrounding 8×8 region for an edge point to measure the edge dispersion. A higher variance value indicates a larger dispersion degree. Then, the overall halo effect f_h of the TMI is computed as the mean value of variance values across all edge points."

即：`f_h = mean_{p ∈ Canny 边缘} Var(8×8 邻域)`；**无参考、单图可算、实现 20 行**，最适合先借来当对照指标。

### 2.3 Kwon 2016 的 halo 定义（机理向，需订阅）

halo 的经典定义 = **强边缘两侧的过冲（overshoot）/欠冲（undershoot）**，由局部 tone mapping 的大尺度对比增强造成；该文给出 halo 生成流程图、正/负 halo 判定，以及 **halo region map `Hm` 与 halo 区平均强度 `L_ha`**（并用 `L_ha` 与高斯模糊图之间的距离度量 halo 强度）。这是"看亮度过冲"的路线——和我们"看色度缝"的目标不同，但**"边缘邻域统计 + 区域平均"的思路可以借**。

### 2.4 关键区别（务必写进论文，否则会被问）

| 维度 | 文献 halo | 我们的"伪边缘" |
|---|---|---|
| 现象 | 强边缘两侧亮度过冲/欠冲（光晕） | 颜色突变但亮度几乎不变的"缝" |
| 成因 | 局部 tone mapping 对比增强、多尺度分解不当 | 色度通道被平滑/量化后重建、色度分辨率下降 + 增益放大 |
| 检测算子 | 边缘邻域方差均值（Su）、过冲幅度/区域图（Kwon）、边缘图统计（Zhao） | 我们：色度跳变 ≥ dc 且亮度跳变 < dy 的边界计数 |
| 能否直接互换 | **不能**：`f_h` 高也可能只是纹理多；我们的判据也会漏掉纯亮度光晕 | 不能 |

---

## 3. 三套落地方案（你读完后再选）

**方案 A（最省事，约 0.5 天）**
- 色噪换尺子：平坦区 `ΔE00(pixel, 局部均值)` 的 σ 与 95 分位，和现有 `chroma_noise` 并行报告，算 SRCC。
- 伪边缘不动（保留自定义，论文里写"自定义指标 + 引 halo 机理文献"）。
- 风险：伪边缘仍无"文献指标"背书，审稿人可能质疑。

**方案 B（推荐，约 1~2 天）**
- 色噪：同样上 CIEDE2000（方案 A）。
- 伪边缘正式化：在 Canny 边缘像素上算两件事——**跨边缘 ΔE00** 与 **亮度 Weber 对比** `|ΔY|/Ȳ`；定义
  `伪边缘率 = #{p: ΔE00(p)>τ_E 且 |ΔY|/Ȳ(p)<τ_Y} / #edge_pixels`，τ_E/τ_Y 用 153 张图的分布定（比如把 τ_E 定在"刚可察觉"≈2，τ_Y≈0.1）。
- 同时报 Su 2018 的 `f_h` 作对照；论文写清"自定义指标 + 机理引用 + 与 f_h 的相关性"。

**方案 C（完整，约 3~5 天）**
- 色噪再加 **S-CIELAB**（CSF 空间滤波 + ΔE）做"感知色噪"，两个色噪指标一起报；
- 伪边缘做 **15 人 × 20 图 MOS** 验证，报 SRCC/PLCC；
- 论文可写成"工程指标 + 感知指标 + 主观验证"三件套，最有说服力，但工作量最大。

---

## 4. 阅读顺序建议（总计约 2 小时）

1. **30 min**：Sharma 2005 p.21–23（公式），用本地 `ciede2000testdata.txt` 第 1 行手算核对一遍；
2. **45 min**：Su 2018 p.1–2（引言/贡献）+ **p.6 §II-B（halo 特征）**，看它怎么把"边缘邻域"变成 1 个数；
3. **30 min**：Kwon 2016 摘要 + Fig.1（正/负 halo 图示，理解"过冲"长什么样）；
4. （可选）**30 min**：TMQI 2013 §II（结构保真 + 自然度，作为整体对照指标）。

---

## 5. 待你拍板的 3 个问题

1. **色噪**：只用 CIEDE2000 平坦区离散度（A/B），还是连 S-CIELAB 一起做（C）？
2. **伪边缘**：采用"ΔE00 + Weber 亮度对比"的自定义定义（B），还是先按 Kwon 的 halo region map 做一版（更贴文献，但与我们的现象不完全对应）？
3. **写法**：接受"自定义指标 + 机理文献引用 + 相关性验证"（B/C），还是要求指标本身必须出自论文（那就得改名为 halo 类指标、检测对象也换成亮度过冲）？

---

## 附：本地文件清单

| 文件 | 说明 |
|---|---|
| `docs\参考文献\Sharma2005_CIEDE2000_ImplementationNotes.pdf` | CIEDE2000 公式 + 实现注释（10 页，免费原文） |
| `docs\参考文献\Sharma2005_CIEDE2000_testdata.txt` | 34 组已知 ΔE00 测试数据 |
| `docs\参考文献\Sharma2005_deltaE2000.m` | 作者 MATLAB 参考实现（研究使用需引用） |
| `docs\参考文献\Su2018_Access_HaloQuality.pdf` | IEEE Access 2018 全文（开放获取，halo 特征在 p.6） |
| `docs\参考文献\_extracted.txt` | 我用 pypdf 抽的文字（方便全文检索，可删） |

> 版权说明：以上 PDF 只放在你本机（已加 `.gitignore`，不随仓库公开）；引用时按各自 DOI 标注。