# CIFAR-10 图像分类：四组递进对比实验设计以及可视化分析

> 《当代人工智能》作业三 · PyTorch + torchvision · 单卡 NVIDIA V100 · AMP 混合精度

本项目在 CIFAR-10 上完成从浅层基线到深层残差网络，再到ImageNet 迁移学习与轻量化骨干的四组递进对照实验，并提供训练曲线、混淆矩阵、t-SNE 特征可视化与自实现 Grad-CAM 的可解释性分析。仓库只包含代码、逐 epoch 日志（CSV）与图表（PNG），数据集大小约 177.6 MB、模型权重大小约 100 MB，因此选择不上传仓库，以免占用过多空间，为确保可复现会提供下载链接或有关代码。

## 1. 环境与依赖

| 项目 | 说明 |
|---|---|
| 操作系统 | Linux（阿里云 DSW，本项目实测）；Windows 亦可运行（无 GPU 时自动回退 CPU） |
| Python | 3.10 及以上（本项目实测 3.12） |
| 深度学习框架 | PyTorch ≥ 2.0 + torchvision ≥ 0.15（CUDA 版） |
| 硬件 | 单卡 NVIDIA V100（本项目实测）；A10 等 Ampere 显卡同样适用 |
| 其他依赖 | numpy、matplotlib、scikit-learn |

安装依赖：

```bash
pip install -r requirements.txt
```

- 检测到 CUDA 时自动启用 **AMP 混合精度**（`torch.amp.autocast` + `GradScaler`）、`cudnn.benchmark=True`、`pin_memory=True` 与非阻塞张量拷贝；无 GPU 时自动关闭 AMP。
- 预训练权重由 torchvision 在线下载（`ResNet18_Weights.IMAGENET1K_V1`、`MobileNet_V2_Weights.IMAGENET1K_V1`）；离线环境需预先放入 `~/.cache/torch/hub/checkpoints/`。
- `analyze.py` 依赖 scikit-learn（t-SNE、混淆矩阵）。

## 2. 数据与目录结构

数据集为 CIFAR-10（50,000 训练 / 10,000 测试，32×32 彩色，10 类）。代码使用 `download=False`，需将官方解压目录放在项目根目录下：

```
data/
└── cifar-10-batches-py/
```

### 2.1 数据获取与完整性校验

**为什么数据集不随仓库分发。** CIFAR-10 是公开、只读、内容固定的标准基准，解压后约 177.6 MB。把它纳入版本控制不会带来任何代码层面的可复现性收益，反而会显著拖慢仓库的克隆与审阅，因此本项目只锁定获取方式 + 校验值，数据本身由使用者按需下载。

**方式一：一条命令自动下载**

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', train=True, download=True); CIFAR10('./data', train=False, download=True)"
```

torchvision 会自动下载并解压到 `data/cifar-10-batches-py/`，且内置 MD5 校验，文件损坏会直接报错。

**方式二：手动下载**

```bash
# 官方地址：https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
mkdir -p data
tar -xzf cifar-10-python.tar.gz -C data/
```

**完整性校验（校验值与 torchvision 官方一致）**

| 文件 | 期望大小 | MD5 |
|---|---|---|
| `data_batch_1` | 29.60 MB | `c99cafc152244af753f735de768cd75f` |
| `data_batch_2` | 29.60 MB | `d4bba439e000b95fd0a9bffe97cbabec` |
| `data_batch_3` | 29.60 MB | `54ebc095f3ab1f0389bbae665268c751` |
| `data_batch_4` | 29.60 MB | `634d18415352ddfa80567beed471001a` |
| `data_batch_5` | 29.60 MB | `482c414d41f54cd18b22e5b47cb7c3cb` |
| `test_batch` | 29.60 MB | `40351d587109b95175f43aff81a1287e` |

```bash
# Linux / macOS
md5sum data/cifar-10-batches-py/data_batch_1
# Windows PowerShell
Get-FileHash data\cifar-10-batches-py\data_batch_1 -Algorithm MD5
```

仓库结构：

```
cifar10-classification/
├── src/
│   ├── dataset.py             数据加载、80/20 划分、32/224 两套 transform
│   ├── models.py              模型（SimpleCNN / ResNet18-CIFAR / ResNet18 / MobileNetV2）
│   └── train.py               训练循环、AMP、余弦退火、早停、CSV 日志、测试评估
├── experiments/
│   ├── run_advanced.py        跑 A/B/C/D 四组实验 + 统一测试评估 + 自动出图
│   ├── plot_curves.py         训练曲线与测试准确率柱状图
│   └── analyze.py             混淆矩阵 / t-SNE / 自实现 Grad-CAM
├── assets/
│   ├── log_A_simplecnn.csv
│   ├── log_B_resnet18_cifar.csv
│   ├── log_C_resnet18_pretrained.csv
│   ├── log_D_mobilenetv2_pretrained.csv
│   ├── summary.json                       四组汇总指标
│   ├── fig_val_acc_curves.png             四组验证准确率曲线
│   ├── fig_loss_curves.png                四组训练/验证损失曲线（双子图）
│   ├── fig_test_acc_bar.png               四组测试准确率柱状图
│   ├── fig_confusion_matrix.png           最佳模型混淆矩阵（按行归一化）
│   ├── fig_tsne.png                       倒数第二层特征 t-SNE 可视化
│   └── fig_gradcam.png                    Grad-CAM 热力图（4 张正确 + 4 张错误）
├── requirements.txt
├── README.md
├── .gitignore
├── data/                                  CIFAR-10 数据（未上传；按 2.1 下载获取）
└── checkpoints/                           最优权重（未上传；训练后自动生成）
```

## 3. 运行顺序

按获取数据 → 训练 → 自动出图顺序执行，可以选择单独重绘 / 单独分析：

```bash
# 0) 获取数据（首次运行；已存在则跳过，详见 2.1）
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', train=True, download=True); CIFAR10('./data', train=False, download=True)"
ls data/cifar-10-batches-py/

# 1) 一键跑完四组实验：训练 → 统一测试集评估 → summary.json → 自动出图与分析
python experiments/run_advanced.py

# 2) 如只需重画训练曲线（读取 summary.json 与各组 CSV）
python experiments/plot_curves.py

# 3) 如只需重做可解释性分析（默认自动选择 test_acc 最高的模型）
python experiments/analyze.py
python experiments/analyze.py --best C     # 也可指定某一组
```

常用参数：

```bash
python experiments/run_advanced.py --only C D      # 只跑指定组
python experiments/run_advanced.py --epochs 2      # 冒烟：覆盖所有组轮数
python experiments/run_advanced.py --skip-plots    # 只训练不出图
python experiments/run_advanced.py --num-workers 0 # 多进程 DataLoader 报错时使用
```

> 注意：`analyze.py` 需要 `checkpoints/<name>_best.pth`。仓库未上传权重，若助教老师需重跑可解释性分析，请先执行第 1 步重新训练（V100 上四组合计约 20 分钟，如果使用CPU的话需要更长时间）。

## 4. 实验配置

### 4.1 数据划分与预处理

| 项目 | 设置 |
|---|---|
| 原始数据 | 50,000 训练 / 10,000 测试 |
| 训练-验证划分 | 训练集内部按 80% / 20% 划分 → 40,000 训练 / 10,000 验证 |
| 随机种子 | 42（划分与初始化共用） |
| 测试集约束 | 训练与调参全程不接触测试集；四组训练结束后各评估一次，仅用于方法对比 |
| 32×32 输入 | CIFAR-10 均值方差归一化；`RandomCrop(32, padding=4)` + 随机水平翻转 |
| 224×224 输入 | ImageNet 均值方差归一化；`RandomResizedCrop(224, scale=(0.8, 1.0))` + 随机水平翻转 |

### 4.2 四组实验设置

| 组别 | 模型 | 初始化 | 输入 | batch | epochs | 数据增强 | 设计意图 |
|---|---|---|---|---|---|---|---|
| A | SimpleCNN（3 卷积块，Dropout+BN） | 随机 | 32×32 | 256 | 25 | 否 | 基线下限 |
| B | ResNet18-CIFAR（3×3 stem、去 maxpool） | 随机 | 32×32 | 256 | 30 | 是 | 深层残差网络从头训练 |
| C | ResNet18 | ImageNet 预训练 | 224×224 | 128 | 15 | 是 | 迁移学习 |
| D | MobileNetV2 | ImageNet 预训练 | 224×224 | 128 | 15 | 是 | 轻量化迁移学习 |

### 4.3 统一训练

| 项目 | 设置 |
|---|---|
| 损失函数 | CrossEntropyLoss |
| 优化器 | SGD，momentum=0.9，weight_decay=5e-4 |
| 初始学习率 | 0.01（四组统一） |
| 学习率调度 | CosineAnnealingLR，T_max = 各组 epochs |
| 早停 | 验证集 loss 连续 7 个 epoch 不下降即停止（patience=7） |
| 混合精度 | CUDA 下启用 AMP |
| 权重选择 | 以验证集准确率最高的 epoch 保存 |

## 5. 结果与提交

### 5.1 测试集主结果

| 组别 | 模型 | 参数量 | 轮数 | 单轮耗时 | 最佳验证准确率 | 测试准确率 |
|---|---|---|---|---|---|---|
| A | SimpleCNN | 113,962 | 25 | 2.6 s | 79.83% | 79.25% |
| B | ResNet18-CIFAR | 11,173,962 | 30 | 5.5 s | 87.14% | 86.34% |
| C | ResNet18（ImageNet） | 11,181,642 | 15 | 28.8 s | 96.49% | 96.23% |
| D | MobileNetV2（ImageNet） | 2,236,682 | 15 | 37.4 s | 96.50% | 96.26% |

四组合计训练耗时约 20.4 分钟（65.9 + 165.7 + 432.7 + 561.3 秒）。

### 5.2 每类召回率（最佳模型 D 组）

| 类别 | 召回率 | 类别 | 召回率 |
|---|---|---|---|
| airplane | 98% | frog | 99% |
| automobile | 99% | horse | 98% |
| bird | 95% | ship | 98% |
| cat | **90%** | truck | 96% |
| deer | 97% | dog | 94% |

十类均值 96.4%，与总测试准确率 96.26% 的差异源于混淆矩阵两位小数取整。

### 5.3 图表与文件清单

| 文件 | 内容 |
|---|---|
| `assets/fig_val_acc_curves.png` | 四组验证准确率曲线（含 80% 参考线） |
| `assets/fig_loss_curves.png` | 四组训练/验证损失曲线（双子图） |
| `assets/fig_test_acc_bar.png` | 四组测试准确率柱状图 |
| `assets/fig_confusion_matrix.png` | 最佳模型混淆矩阵（按行归一化，对角线为每类召回率） |
| `assets/fig_tsne.png` | 倒数第二层特征 t-SNE（测试集前 2000 张，perplexity=30） |
| `assets/fig_gradcam.png` | Grad-CAM 热力图（4 张正确 + 4 张错误样本） |
| `assets/log_<name>.csv` | 逐 epoch 的 train_loss / val_loss / val_acc / lr / epoch_time_sec |
| `assets/summary.json` | 四组参数量、轮数、最佳验证准确率、测试准确率、耗时等汇总 |

### 5.4 关键观察

- **A→B（架构容量）**：参数量扩大约 98 倍，测试准确率 79.25% → 86.34%（+7.09 pp），错误率相对下降 34.2%，边际收益已明显递减。
- **B→C（迁移学习）**：参数量几乎不变（+0.07%），测试准确率 86.34% → 96.23%（+9.89 pp），错误率相对下降 72.4%。C 组第 1 个 epoch 验证准确率即达 91.78%，而 B 组需要 12 轮才越过 80%。
- **C vs D（轻量化权衡）**：D 组参数量仅为 C 组的 20.0%，测试准确率 96.26% vs 96.23%，差异远小于置信区间，应视为**持平**。但 D 组单轮耗时反而比 C 组高 30%（37.4 s vs 28.8 s），说明深度可分离卷积的收益是存储/显存效率，而非训练速度。

## 6. 复现与核验

助教老师可按以下方式在不重训的情况下核验产出：

1. **对照主表与汇总文件**：`assets/summary.json` 中每组的 `best_val_acc` 应等于对应 CSV 最后一行的最优值，`test_acc` 与 `README` 主表一致。
2. **对照混淆矩阵与总准确率**：`fig_confusion_matrix.png` 对角线十类值取平均约为 96.4%，与 D 组测试准确率 96.26% 在取整误差内吻合。
3. **对照曲线与日志**：`fig_val_acc_curves.png`、`fig_loss_curves.png` 的每个点均可与 `log_*.csv` 逐行对应。
4. **复现训练**：按 2.1 获取数据后执行 `python experiments/run_advanced.py`，预期在 V100 上约 20 分钟完成四组训练，并生成 `checkpoints/*.pth`、`assets/summary.json`、4 个 CSV 与 6 张 PNG。

所有随机源固定 `seed=42`，同一环境重复运行的准确率应基本一致；由于启用了 `cudnn.benchmark` 与 AMP，不同显卡或不同 CUDA 版本之间可能存在极小的数值差异。

## 7. 已知限制与异常

1. **A 组是四组中唯一一个未达 80% 的组**：SimpleCNN 的验证准确率最高 79.83%、测试 79.25%，25 轮内始终未越过 80%，说明浅层网络的表示能力是瓶颈，而非训练不足。
2. **早停从未触发**：四组最佳轮次分别为 25 / 30 / 15 / 14，均未满足 patience=7 的停止条件。则当前配置下早停是冗余保险，真正的限制是训练轮数预算；A/B 曲线末端仍在上升。
3. **微调组已出现过拟合**：C/D 组末轮训练损失约 0.006，验证损失分别为 0.123 与 0.126，相差近 20 倍，说明 15 轮对 224 输入的微调偏多，测试精度处于平台期而非最优点。
4. **参数量不等于实际速度**：D 组参数量为 C 组的 1/5，单轮耗时却高 30%，原因是深度卷积计算密度低、在 GPU 上受访存限制。评估轻量化模型应同时报告 FLOPs、显存与端到端时延。
5. **误差集中于语义邻近类别**：cat→dog 5.0%、dog→cat 4.0%、truck→automobile 3.0%、cat→bird 2.0%、airplane↔ship 各 1.0%；t-SNE 中这三对簇同样相邻且互相渗透；Grad-CAM 进一步显示错误有两种成因：背景虚假相关（如 frog→cat 热力图落在餐盘）与低分辨率下特征不可分（如 dog→cat 定位正确但仍混淆）。
6. **数据增强缺少干净消融**：A 组无增强与 B 组有增强同时改变了模型结构，二者之差不能完全归因于增强策略；本实验未做固定骨干、仅切换增强方式的对照。


