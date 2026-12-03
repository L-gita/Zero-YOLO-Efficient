# mask mAP 是什么（指标说明 · 2026-12-03）

> 一句话：**mask mAP = 实例分割的“平均精度”**，先按“预测掩码与标注掩码的像素交并比（IoU）”判断每个目标是否检对，再对每个类别画 PR 曲线求面积（AP），最后对类别、对 IoU 阈值取平均。
> 它**不是我们提出的指标**，是 COCO 官方的分割评测协议（`pycocotools` 标准口径）；我们只是用它做“增强/不增强，识别变好没有”的端到端检验。

![mask mAP 示意](fig_mask_map_explain.png)

---

## 1. 三步定义

### ① IoU 匹配（像素级，不是框级）

对每个真值目标，找一个预测掩码与它匹配：

```
IoU = |GT ∩ Pred| / |GT ∪ Pred|      （像素交并比，0~1）
```

- 一个预测只能匹配一个 GT，一个 GT 只能被一个预测匹配（一对一，按置信度从高到低贪心分配）；
- **框级 IoU** 只看外接矩形，**mask IoU** 看像素，所以更严格：框对上但掩码边缘糊了，mask IoU 会掉。

### ② AP：PR 曲线下面积（阈值无关）

把该类别所有预测按置信度从高到低排序，逐个累加：

```
Precision = TP / (TP + FP)        查准率：检出来的里有多少是对的
Recall    = TP / (TP + FN)        查全率：真值里有多少被检出来
AP        = ∫ Precision d(Recall)  （PR 曲线下面积，0~1）
```

所以 **mAP 对“置信度阈值取多少”不敏感**（阈值扫描被积分掉了），但也因此看不出“低 conf 下召回能不能救”。

### ③ mAP：对类别平均

```
mAP = (1/C) · Σ_c AP_c           C = 参与评测的类别数（COCO 是 80 类）
```

### ④ AP50 与 AP50-95

| 名字 | 含义 | 严格度 |
|---|---|---|
| `mask mAP50` | 只要 IoU ≥ 0.5 就算检对 | 宽松（看“有没有”、不看边界精度） |
| `mask mAP50-95` | IoU = 0.5, 0.55, …, 0.95 各算一遍 AP 再平均 | 严格（边界差一点就掉） |

同一模型上 `mask50-95` 通常只有 `mask50` 的 **60%~70%**（例如我们的 0.690 vs 0.450），这是正常的，不是 bug。

---

## 2. 我们的实测数值（全部来自脚本输出，可复现）

### 2.1 30 张 darkset，COCO 预训练 YOLOv8s-seg 直接推理（不微调）

| 版本 | mask mAP50 | mask mAP50-95 | box mAP50 |
|---|---|---|---|
| 原始正常光 | **0.6900** | 0.4496 | 0.7068 |
| 合成暗光 | **0.5303** | 0.3421 | 0.5630 |
| Zero-DCE（SICE 配方） | 0.5659 | 0.3494 | 0.5907 |
| + Sobel 边缘损失 | 0.5624 | 0.3550 | 0.5890 |

读法：**暗光让 mask mAP50 掉 16 个点（0.690→0.530），Zero-DCE 只补回约 1/5（→0.566）**，与文献“低光增强对下游检测帮助有限”的结论一致。

### 2.2 真实成对 eval15（15 对，29 个实例，伪 GT 标签）

| 版本 | mask mAP50 | mask mAP50-95 | box mAP50 | P | R |
|---|---|---|---|---|---|
| 原版基线 | 0.4757 | 0.2418 | 0.4452 | 0.4231 | 0.4561 |
| 去马赛克最终版 | **0.4827** | **0.2444** | 0.4498 | 0.4279 | 0.5417 |
| 正常光 GT 图（自洽上限） | 0.7154 | 0.4603 | 0.7154 | 0.6982 | 0.7186 |

- **GT 行不是 1.0**：因为标签是“模型在 GT 图上另一次推理输出”的伪 GT，存在 conf/NMS/边界差异，所以 0.7154 是**自洽上限**，不是完美值；
- 最终版 mask50 **+0.7 个点**，逐图严格配对检验 **p=0.75（不显著）** → 只能说“不伤害、略好”，不能说“显著提升识别”。

### 2.3 极暗 xdark（30 张，exp_orig 微调权重）

| 版本 | mask mAP50 | mask mAP50-95 |
|---|---|---|
| 原始正常光 | 0.5883 | 0.3832 |
| 直接压暗（xdark） | 0.0570 | 0.0276 |
| 原版增强 | 0.1001 | 0.0528 |
| 最终版增强 | **0.1398** | **0.0766** |

读法：极暗下最终版相对原版 **+40%**，但绝对值仍只有正常光的 1/4 左右——“方向对，但不足以把极暗拉回能识别的水平”。

---

## 3. 常见误用与坑

1. **跨数据集/跨类别数不可比**：mAP 依赖类别集合（COCO 80 类 vs 只评 15 类）、标注质量、图片数量；只能同数据集内比。
2. **伪 GT 会抬高或压低上限**：我们用“GT 图的模型输出”当标签，所以 GT 行也只有 0.7154；换人工标注数值会变，但相对比较仍成立。
3. **mAP 对 conf 不敏感**：想回答“低阈值下召回能不能救”，要看固定 conf 下的 P/R（我们另做了 `exp_lowconf_recall_*`）。
4. **小目标更敏感**：暗光下小目标漏检是主要误差（我们 darkset 漏检率 61~66%），mAP 会把这块惩罚得比较重。
5. **mask mAP 只看形状，不看类别对不对**：类错在匹配阶段就算 FP（我们的类间误判率只有约 2%，主要矛盾是漏检）。

---

## 4. 它和我们另外两个指标的分工

| 指标 | 粒度 | 需要什么 | 回答什么问题 |
|---|---|---|---|
| **mask mAP** | 实例 + 类别 | 标注（或伪 GT） | 端到端：分割/识别模型还能不能找到、分对、画准目标 |
| **F_b（边界 F 值）** | 像素级边缘 | 正常光 GT 图 | 轮廓位置对不对（抓取位姿相关） |
| **CNR / D_eff** | 目标区域 vs 背景 | 目标掩码（不需要 GT 图） | 目标在噪声里显不显（可检测性） |

---

## 5. 复现命令与原始数值

`at
:: ① 30 张 darkset 的四版本 mask/box mAP（用户自己的 yolov8seg 工程）
C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
  C:\Users\12983\Documents\yolov8seg\tools\eval_variants.py

:: ② 真实成对 eval15：base / final / GT 三套图（伪 GT 标签）
C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
  C:\Users\12983\Documents\repro\scripts\eval_real_paired_seg.py

:: ③ 极暗 xdark：orig / xdark / base_x / final_x
C:\Users\12983\Documents\yolov8seg\.venv\Scripts\python.exe ^
  C:\Users\12983\Documents\repro\scripts\eval_xdark_variants.py
`

原始数值文件（本文所有数字都来自它们）：

| 内容 | 路径 |
|---|---|
| darkset 四版本 mAP | C:\Users\12983\Documents\yolov8seg\results\eval_yolov8s-seg.json |
| 真实成对 base/final/GT | C:\Users\12983\Documents\repro\demo_metrics\_real_paired_seg\real_paired_seg.json |
| 极暗 xdark 四版本 | C:\Users\12983\Documents\repro\demo_metrics\_xdark_eval\xdark_eval.json |
| 指标定义总文档 | C:\Users\12983\Documents\repro\docs\指标定义与算法.md |
