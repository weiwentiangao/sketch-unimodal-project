# 单模态大作业：自由手绘草图的识别与可控生成（整合版）

本仓库用于完成课程大作业 **Unimodal Task: Recognition and Generation of Freehand Sketches**。

仓库包含两套可独立运行、也可端到端联动的子项目：

- **可控生成（Generation）**：[sketch-rnn-pytorch/](sketch-rnn-pytorch/)  
  基于 Sketch-RNN 风格的 **VAE 序列生成模型**，以笔画序列形式生成草图，支持 **重建 / 潜空间插值 / 随机采样**，并提供实例级量化指标。
- **草图识别（Recognition）**：[SketchMLP-master/](SketchMLP-master/)  
  基于多模态融合（**图像 + 坐标序列**）的分类系统，用于训练/评估草图识别模型，并可对“生成草图”进行类别一致性评估（top-1 / top-5）。

子项目详细说明：
- [sketch-rnn-pytorch/README.md](sketch-rnn-pytorch/README.md)
- [SketchMLP-master/README.md](SketchMLP-master/README.md)

---

## 1. 项目整体思路

- **生成端**学习 QuickDraw 草图的序列分布：输入/输出为 $(\Delta x, \Delta y, pen\_state)$ 的时序序列（不是像素图）。
- **识别端**学习草图类别判别：融合
  - 图像分支：AS-MLP（Axial Shifted MLP）提取图像特征
  - 序列分支：GMLP 提取坐标序列特征
  - 融合：MoE（Mixture of Experts）/自适应加权融合
- **端到端评估**：将生成端输出的 `*.npy` 草图坐标，输入识别端 `recognize.py`，得到 top-1 / top-5 作为类别一致性指标。

---

## 2. 目录结构

```text
.
├── README.md                 # 本文件（整合说明）
├── sketch-rnn-pytorch/       # 多类别可控序列生成（VAE/Sketch-RNN）
└── SketchMLP-master/         # 多模态草图识别（图像+坐标序列）
```

---

## 3. 环境配置

两部分都在 PyTorch 生态下运行。你可以：

- **方案 A（简单）**：用一个 Conda 环境跑全仓库
- **方案 B（更稳）**：分别为两个子项目建环境（依赖版本差异更可控）

### 方案 A：单环境（推荐先用）

```bash
conda create -n sketch python=3.8
conda activate sketch

# 生成端常用依赖
pip install torch torchvision numpy matplotlib pillow fastdtw scipy

# 识别端依赖（如需完全一致，按 requirements 安装）
pip install -r SketchMLP-master/requirements.txt
```

---

## 4. 可控生成（sketch-rnn-pytorch）

### 4.1 模型与能力概览

- **Encoder**：双向 LSTM（输入序列 + 类别嵌入），输出潜变量 $z$（由 $\mu,\sigma$ 重参数化）
- **Decoder**：单向 LSTM，输出混合高斯参数（多分量）+ 三态笔触概率
- **训练目标**：
  $$
  \mathcal{L}_{\text{total}} = \mathcal{L}_R + \mathcal{L}_{KL}
  $$
  含 KL annealing 与最小 KL 约束，减轻后验坍塌

支持三类“可控生成”能力：
- 重建（Reconstruction）
- 潜空间插值（Interpolation）
- 随机采样（Random Sampling）

### 4.2 数据准备

将 QuickDraw 的若干类别 `.npz` 放在：

- [sketch-rnn-pytorch/data/](sketch-rnn-pytorch/data/)

示例实现中常用 10 类：`cat, pig, fish, spider, butterfly, sheep, clock, cake, eye, apple`。

### 4.3 运行方式

在仓库根目录执行以下命令即可（也可 `cd` 到子目录运行）。

- 训练：

```bash
python sketch-rnn-pytorch/sketch_rnn.py
```

- 插值生成：

```bash
python sketch-rnn-pytorch/interpolation_generation.py
```

- 随机采样生成（保存 `.npy` 数据集）：

```bash
python sketch-rnn-pytorch/generate.py
```

- 重建评估（实例级指标）：

```bash
python sketch-rnn-pytorch/evaluate_reconstruction.py
```

### 4.4 实例级评估指标（生成端）

- **欧氏距离（ED）**：绝对坐标系的平均点对距离
- **DTW 距离（DTW）**：处理时序错位与速度差异
- **笔画数差异（Stroke Diff）**：以 `pen_up=1` 次数近似笔画段数差

---

## 5. 草图识别（SketchMLP-master）

### 5.1 系统概览

识别端是一个多模态融合分类系统：

- **图像分支**：AS-MLP（轴向移位）提取图像特征
- **序列分支**：GMLP 捕获坐标点间关系
- **融合**：MoE / 动态特征加权，将两种模态信息融合后分类

### 5.2 数据准备（QuickDraw-414k）

按识别端工程约定放置数据（数据体积较大，通常不提交 GitHub）：

- `SketchMLP-master/Data/QuickDraw414k/`

### 5.3 训练与评估

在根目录运行：

- 训练：

```bash
python SketchMLP-master/Train.py
```

- 评估（测试集性能）：

```bash
python SketchMLP-master/Eval.py
```

### 5.4 评估生成草图（类别级：top-1 / top-5）

识别端评估脚本：

```bash
python SketchMLP-master/recognize.py
```

该脚本会读取：
- `SketchMLP-master/absolute_coords/` 下按类别组织的坐标序列（通常为 `*.npy`，可配套 `*.jpg`/`*.png` 用于可视化）

---

## 6. 端到端联动：用识别模型评估生成结果

### 6.1 目标

- 生成端输出：按类别组织的草图坐标 `*.npy`
- 识别端读取这些 `*.npy` 并输出 top-1 / top-5

### 6.2 路径约定与同步

你当前工程里生成端批量输出位于：
- `sketch-rnn-pytorch/batch_output/absolute_coords/`

识别端默认读取位于：
- `SketchMLP-master/absolute_coords/`

因此只需要把生成端输出复制/同步到识别端目录即可。

Windows（PowerShell，在仓库根目录运行）：

```powershell
robocopy .\sketch-rnn-pytorch\batch_output\absolute_coords .\SketchMLP-master\absolute_coords /E
```

同步完成后运行：

```bash
python SketchMLP-master/recognize.py
```

---

## 7. GitHub 上传建议（哪些可以不传）

整体原则：**代码与文档建议提交；大体积数据/权重/批量输出建议忽略或用 Git LFS。**

### 7.1 强烈建议不提交（或改用 Git LFS）

- 数据集
  - `SketchMLP-master/Data/`
  - `sketch-rnn-pytorch/data/`
- 模型权重与训练产物
  - `SketchMLP-master/ckpts-huge/`
  - `SketchMLP-master/pretrain/`（如包含 `QD414k.pkl` 等）
  - `sketch-rnn-pytorch/checkpoints/`
- 批量生成/可视化产物
  - `sketch-rnn-pytorch/batch_output/`
  - `sketch-rnn-pytorch/outputs/`, `sketch-rnn-pytorch/plots/`
  - `sketch-rnn-pytorch/evaluation_results/`, `sketch-rnn-pytorch/interpolation_results/`, `sketch-rnn-pytorch/generated_npy_data/`

### 7.2 可以提交的“轻量 demo”（推荐）

- 每类少量样例（例如每类 1 个 `*.npy` + 1 张图）
- 用于说明与自测的截图/曲线图（尺寸可控的前提下）

### 7.3 关于 `sketch-rnn-pytorch/.git/`

你的目录树中 `sketch-rnn-pytorch/` 内存在一个嵌套 `.git/`。若要把整合工程作为**一个** GitHub 仓库上传：

- 通常应删除该嵌套 `.git/`（让它成为普通子目录），或
- 将其作为 **git submodule** 引入（更适合保留其独立历史）

否则容易出现提交历史混乱/子仓库不被追踪等问题。

---

## 8. 参考

- Ha, D., & Eck, D. (2017). *A Neural Representation of Sketch Drawings*.
- Kingma, D. P., & Welling, M. (2013). *Auto-Encoding Variational Bayes*.
- QuickDraw 数据集：Google Creative Lab
