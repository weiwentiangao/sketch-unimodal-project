# Sketch-RNN-PyTorch: 多类别可控草图生成

## 项目概述

本项目实现了一个基于 VAE（Variational Autoencoder）架构的多类别可控草图生成模型，能够以**序列形式**生成手绘草图（而非像素图像）。该模型通过学习潜在空间表示实现对草图生成过程的灵活控制。

### 核心特性

✅ **多类别训练**：同时训练 10 个类别（cat, pig, fish, spider, butterfly, sheep, clock, cake, eye, apple）  
✅ **序列化生成**：输出笔画序列 `(Δx, Δy, pen_state)`，保留绘制过程的时序信息  
✅ **可控生成能力**（满足大作业要求）：
   - **重建（Reconstruction）**：给定草图序列，精确重建其绘制过程
   - **VAE 插值（Interpolation）**：在潜在空间中插值，生成平滑过渡的中间草图
   - **随机采样（Random Sampling）**：从先验分布采样，生成全新草图
✅ **完整评估体系**：
   - 类别级评估：使用重建准确性验证类别一致性
   - 实例级评估：实现 3 个量化指标（欧氏距离、DTW距离、笔画数差异）

---

## 技术架构

### 1. 模型结构

#### Encoder（编码器）
```
输入：草图序列 (seq_len, 5) + 类别嵌入 (64-dim)
架构：双向 LSTM (512 隐藏单元)
输出：潜在向量 z ∈ ℝ^256（通过 μ 和 σ 重参数化）
```

#### Decoder（解码器）
```
输入：潜在向量 z + 类别嵌入
架构：单向 LSTM (1024 隐藏单元)
输出：混合高斯分布参数（40个分量）+ 3状态笔触概率
```

### 2. 损失函数

$$
\mathcal{L}_{\text{total}} = \mathcal{L}_R + \mathcal{L}_{KL}
$$

- **重建损失 (LR)**：
  - 轨迹损失 (LS)：混合高斯分布的负对数似然
  - 笔状态损失 (LP)：交叉熵损失

- **KL 散度损失 (LKL)**：
  - 使用 KL annealing 策略，从 `η_min=0.01` 逐步增加权重
  - 最小 KL 约束：`KL_min=0.1`，避免后验坍塌

---

## 数据集

使用 **Google QuickDraw** 数据集的 10 个类别（满足大作业要求的 5-10 类）：

| 类别       | 样本数  | 类别      | 样本数  |
|-----------|---------|----------|---------|
| cat       | 50,000  | butterfly| 50,000  |
| pig       | 50,000  | sheep    | 50,000  |
| fish      | 50,000  | clock    | 50,000  |
| spider    | 50,000  | cake     | 50,000  |
| eye       | 50,000  | apple    | 50,000  |

**总训练样本**：500,000 条草图序列

### 数据预处理
1. **净化（Purification）**：
   - 过滤长度 > 200 或 < 10 的序列
   - 裁剪坐标值到 `[-1000, 1000]`

2. **归一化（Normalization）**：
   - 计算全局标准差 `σ`
   - 坐标归一化：`(Δx, Δy) = (Δx, Δy) / σ`

3. **序列格式**：
   ```
   [Δx, Δy, pen_down, pen_up, pen_end]
   其中 pen_down=1 表示笔触，pen_up=1 表示抬笔，pen_end=1 表示序列结束
   ```

---

## 可控生成能力

### 1. 重建（Reconstruction）

**能力描述**：给定原始草图序列，模型能够通过编码-解码过程精确重建绘制序列。

**实现流程**：
```
输入序列 → Encoder(seq, class_id) → 潜在向量 z → Decoder(z, class_id) → 重建序列
```

**评估指标**（实例级）：
- **欧氏距离**：衡量空间位置偏差
  ```python
  ED = mean(||original_coords - reconstructed_coords||₂)
  ```
- **DTW 距离**：动态时间规整，处理时序差异
  ```python
  DTW = fastdtw(original, reconstructed)
  ```
- **笔画数差异**：衡量结构保留程度
  ```python
  Stroke_Diff = |count(pen_up_original) - count(pen_up_reconstructed)|
  ```

**使用方法**：
```bash
# 评估重建质量（1000个测试样本）
python evaluate_reconstruction.py
```

---

### 2. VAE 插值（Interpolation）

**能力描述**：在两个不同草图的潜在表示之间进行线性插值，生成平滑过渡的中间草图。

**插值公式**：
```
z_interp(α) = (1 - α) * z₁ + α * z₂,  α ∈ [0, 1]
class_interp = class₁ (if α < 0.5) else class₂
```

**实现流程**：
```
草图1 → Encoder → z₁ ─┐
                      ├─ 线性插值 → z_interp → Decoder → 插值草图
草图2 → Encoder → z₂ ─┘
```

**使用方法**：
```bash
# 生成5组类别间插值 + 每类5个随机样本
python interpolation_generation.py
```

**输出示例**：
- 文件路径：`./interpolation_results/interpolation_cat_to_pig.png`
- 内容：10 步平滑过渡序列（cat → pig）

---

### 3. 随机采样（Random Sampling）

**能力描述**：从标准正态分布 `N(0, I)` 采样潜在向量，通过解码器生成全新草图（VAE 的生成能力）。

**采样公式**：
```
z ~ N(0, I) → Decoder(z, class_id) → 新草图
```

**使用方法**：
```bash
# 每个类别生成100个样本，保存为.npy格式
python generate.py
```

**输出格式**：
```
./generated_npy_data/
├── cat/
│   ├── cat_0000.npy
│   ├── cat_0001.npy
│   └── ...
├── pig/
│   └── ...
├── all_sequences.npz  # 整合的数据集
└── shape_statistics.json  # 统计信息
```

---

## 评估指标

### 类别级评估

**方法**：通过草图重建验证类别一致性

1. **重建准确性**：编码器能否正确提取类别特征
2. **解码器输出验证**：生成草图的视觉特征是否符合类别预期

**实现**：在训练过程中，每 1000 个 epoch 为每个类别生成条件样本并保存。



---

### 实例级评估

**设计的3个量化指标**：

#### 1. 欧氏距离（Euclidean Distance）
- **定义**：原始与重建草图在绝对坐标系中的平均点对距离
- **计算公式**：
  ```python
  ED = (1/min_len) * Σ ||p_original - p_reconstructed||₂
  ```
- **意义**：衡量空间位置的精确度，越小越好

#### 2. DTW 距离（Dynamic Time Warping Distance）
- **定义**：使用动态规划对齐不同长度序列后的距离
- **优势**：能够处理时序偏移和速度差异
- **意义**：比欧氏距离更鲁棒，适用于序列匹配

#### 3. 笔画数差异（Stroke Count Difference）
- **定义**：原始与重建草图的笔画段数之差
- **计算方法**：统计 `pen_up=1` 的次数
- **意义**：衡量结构级别的保留程度

---

## 训练细节

### 超参数配置

```python
class HParams:
    categories = ['cat', 'pig', 'fish', 'spider', 'butterfly', 
                  'sheep', 'clock', 'cake', 'eye', 'apple']
    num_classes = 10
    class_embed_size = 64  # 类别嵌入维度
    
    enc_hidden_size = 512
    dec_hidden_size = 1024
    Nz = 256               # 潜在空间维度
    M = 40                 # 混合高斯分量数
    
    batch_size = 256
    lr = 0.0005
    lr_decay = 0.99995
    grad_clip = 0.8
    temperature = 0.6      # 采样温度
    
    # KL Annealing
    eta_min = 0.01
    R = 0.99998
    KL_min = 0.1
    wKL = 0.4
```

### 训练策略

1. **学习率衰减**：
   ```python
   lr_new = max(lr * 0.99995, min_lr)  # 每步衰减
   ```

2. **KL Annealing**：
   ```python
   η_step = 1 - (1 - η_min) * R^epoch
   LKL = wKL * η_step * max(KL, KL_min)
   ```

3. **梯度裁剪**：
   ```python
   clip_grad_norm_(parameters, max_norm=0.8)
   ```

---

## 训练过程

### 启动训练
```bash
python sketch_rnn.py
```


### 保存文件
- **模型检查点**：`./checkpoints/encoder_epoch_10000.pth`, `decoder_epoch_10000.pth`
- **损失曲线**：`./plots/loss_curves_epoch_10000.png`

---

## 项目结构

```
sketch-rnn-pytorch/
├── sketch_rnn.py                    # 主训练脚本
├── interpolation_generation.py     # VAE插值生成脚本
├── generate.py                      # 随机采样生成脚本
├── evaluate_reconstruction.py      # 重建质量评估脚本
├── LICENSE                          # MIT 许可证
├── README.md                        # 本文档
├── data/                            # QuickDraw 数据集
│   ├── cat.npz
│   ├── pig.npz
│   └── ...
├── checkpoints/                     # 训练检查点
│   ├── encoder_epoch_10000.pth
│   └── decoder_epoch_10000.pth
├── plots/                           # 损失曲线图
│   └── loss_curves_epoch_10000.png
├── outputs/                         # 生成样本
│   └── multiclass/
│       ├── cat/
│       ├── pig/
│       └── ...
├── interpolation_results/           # 插值结果
│   ├── interpolation_cat_to_pig.png
│   └── random_samples_cat.png
├── evaluation_results/              # 评估结果
│   ├── reconstruction_metrics.json
│   └── evaluation_metrics.png
└── generated_npy_data/              # 生成的NPY数据集
    ├── all_sequences.npz
    ├── shape_statistics.json
    └── cat/
        └── cat_0000.npy
```

---

## 使用指南

### 1. 环境配置
```bash
# 创建虚拟环境
conda create -n sketch python=3.8
conda activate sketch

# 安装依赖
pip install torch torchvision numpy matplotlib pillow fastdtw scipy
```

### 2. 训练模型
```bash
python sketch_rnn.py
# 训练10,000个epoch，每1000个epoch保存检查点
```

### 3. 生成插值样本
```bash
python interpolation_generation.py
# 生成:
# - 5组类别间插值序列
# - 每个类别5个随机样本
```

### 4. 评估重建质量
```bash
python evaluate_reconstruction.py
# 评估1000个样本，生成评估报告
```

### 5. 生成NPY数据集
```bash
python generate.py
# 每个类别生成100个样本
```

---

## 实验结果

### 损失曲线


![Loss Curves](./plots/loss_curves_epoch_10000.png)

---


### 重建精度（实例级评估结果）

基于 **1000 个测试样本**的统计：

![Evaluation Metrics](./evaluation_results/evaluation_metrics.png)

---

## 技术亮点

1. **多类别统一建模**：通过类别嵌入实现单一模型处理 10 个类别
2. **KL Annealing**：有效平衡重建质量与潜在空间规整性，避免后验坍塌
3. **混合高斯分布**：使用 40 个分量精确建模笔画位置的不确定性
4. **序列化输出**：保留绘制过程的完整时序信息，而非像素图像
5. **完整评估体系**：设计了 3 个实例级量化指标，满足大作业要求

---


## 参考文献

[1] Ha, D., & Eck, D. (2017). *A Neural Representation of Sketch Drawings*. arXiv preprint arXiv:1704.03477.  
[2] Kingma, D. P., & Welling, M. (2013). *Auto-encoding variational bayes*. arXiv preprint arXiv:1312.6114.

---

## 许可证

MIT License - 详见 [LICENSE](./LICENSE) 文件

---

## 致谢

- 原始 Sketch-RNN 论文：*A Neural Representation of Sketch Drawings*
- QuickDraw 数据集：Google Creative Lab
- 原始 PyTorch 实现：[alexis-jacq/Pytorch-Sketch-RNN](https://github.com/alexis-jacq/Pytorch-Sketch-RNN)





