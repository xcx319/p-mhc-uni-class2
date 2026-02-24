# pMHC-uni

pMHC-uni 是一个基于 **ESM C**（Evolutionary Scale Modeling C）蛋白质语言模型的 **肽段-MHC（peptide-MHC）结合预测** 工具。该项目利用预训练的 ESM C 模型（300M / 600M 参数）作为特征提取骨干网络，对 MHC I 类分子呈递的洗脱配体（eluted ligand）进行二分类预测。

---

## 目录

- [项目特点](#项目特点)
- [项目结构](#项目结构)
- [环境要求](#环境要求)
- [安装](#安装)
- [数据准备](#数据准备)
- [使用方法](#使用方法)
  - [训练](#训练)
  - [预测](#预测)
  - [评估](#评估)
- [配置说明](#配置说明)
- [模型架构](#模型架构)
- [核心模块说明](#核心模块说明)
- [测试](#测试)
- [许可证](#许可证)

---

## 项目特点

- **ESM C 骨干网络**：采用 EvolutionaryScale 发布的 ESM C 预训练蛋白质语言模型（支持 `esmc_300m` 和 `esmc_600m`），通过 CLS token 嵌入提取序列特征。
- **肽段 + MHC 联合编码**：将 MHC 伪序列与肽段序列通过 chain break token 拼接，实现联合特征提取。
- **差异化学习率训练**：支持对骨干网络和分类头使用不同的学习率，可选择性冻结骨干网络。
- **集成预测**：提供 `EnsemblePmhcuniModel`，支持加载多个 checkpoint 并取平均预测结果。
- **Per-allele 评估指标**：内置 `GroupAveragePrecision` 指标，支持按 HLA 等位基因分组计算 Average Precision。
- **PyTorch Lightning 框架**：基于 PyTorch Lightning 构建，支持多 GPU 训练、混合精度训练（bf16）、自动 checkpoint 等。

---

## 项目结构

```
p-mhc-uni/
├── pmhcuni/                  # 核心 Python 包
│   ├── __init__.py           # 包入口，导出 PmhcuniModel 和 EnsemblePmhcuniModel
│   ├── model.py              # 模型定义（PmhcuniModel, EnsemblePmhcuniModel）
│   ├── data.py               # 数据集与 DataModule（PmhcuniDataset）
│   ├── metrics.py            # 评估指标（GroupAveragePrecision）
│   └── utils.py              # 工具函数（等位基因序列加载等）
├── config/
│   └── default.yaml          # 默认训练配置文件
├── tests/
│   ├── test_smoke.py         # 冒烟测试：模型构建、前向传播、损失计算、指标
│   └── test_training.py      # 训练流程测试：模拟数据 + 快速训练
├── train.py                  # 训练入口脚本
├── predict.py                # 预测入口脚本
├── evaluate.py               # 评估入口脚本
├── setup.py                  # 包安装配置
├── requirements.txt          # Python 依赖
└── .gitignore                # Git 忽略规则
```

---

## 环境要求

- Python ≥ 3.9
- PyTorch ≥ 2.0
- CUDA（推荐，用于 GPU 加速训练和推理）

---

## 安装

1. **克隆仓库**：

```bash
git clone https://github.com/xcx319/p-mhc-uni.git
cd p-mhc-uni
```

2. **安装依赖**：

```bash
pip install -r requirements.txt
```

3. **以开发模式安装本包**：

```bash
pip install -e .
```

### 主要依赖

| 依赖包 | 用途 |
|--------|------|
| `torch` | 深度学习框架 |
| `pytorch-lightning` | 训练框架 |
| `esm` | ESM C 预训练蛋白质语言模型 |
| `scikit-learn` | 评估指标（AUC、AP 等） |
| `pandas` | 数据处理 |
| `biopython` | 生物信息学工具 |
| `pyyaml` | 配置文件解析 |
| `tqdm` | 进度条显示 |

---

## 数据准备

### 训练数据

训练数据为 CSV 格式，至少包含以下列：

| 列名 | 说明 |
|------|------|
| `sequence` | 肽段氨基酸序列（如 `SIINFEKL`） |
| `mhc` | MHC 等位基因名称（如 `HLA-A*02:01`） |
| `label` | 标签（1 = 阳性结合，0 = 阴性） |

### MA（多等位基因）训练数据

MA（Multi-Allele）EL 数据用于 Stage-2 联合训练，CSV 格式：

| 列名 | 说明 |
|------|------|
| `sequence` | 肽段氨基酸序列 |
| `mhc` | 候选 MHC 等位基因，**逗号分隔**（如 `HLA-A*02:01,HLA-B*07:02`） |
| `label` | 标签（MA 数据始终为 `1`） |

示例：
```csv
sequence,mhc,label
SIINFEKL,"HLA-A0201,HLA-B0702",1
GILGFVFTL,"HLA-A0201,HLA-B0702,HLA-A0101",1
```

CSV 格式，包含两列：

| 列名 | 说明 |
|------|------|
| `allele` | 等位基因名称 |
| `sequence` | MHC 伪序列 |

---

## 使用方法

### 训练

**Stage-1（SA 单等位基因训练）**：

使用 YAML 配置文件启动训练：

```bash
python train.py config/default.yaml --output ./output
```

**Stage-1 启用平衡采样（推荐用于高度不平衡的 SA 数据）**：

SA 数据通常极不平衡（label=0 约占 98%）。在 `config/default.yaml` 中设置以下参数以启用 `BalancedBatchSampler`（两池采样策略），使训练批次中正负样本比约为 1:4：

```yaml
data:
  balance_sampling: true   # 启用平衡采样
  pos_frac_target: 0.2     # 目标正样本比例（neg:pos ≈ 4:1）
  # steps_per_epoch: 5000  # 可选：每 epoch 的 batch 数（不设置则为 ceil(N/batch_size)）

model:
  pos_frac: 0.2            # 与 pos_frac_target 保持一致，使 pos_weight=4.0
```

> **正样本不放回策略**：启用后，正样本在每个 epoch 内按随机排列顺序消费（不放回），正样本用尽后重新洗牌（reshuffle）再开始下一轮。这样可显著降低正样本重复率、提高正样本覆盖率；负样本仍保持有放回抽样以稳定满足 1:4 比例。
>
> **`steps_per_epoch`**：控制每 epoch 产生的 batch 数，从而控制训练速度。未设置时默认为 `ceil(训练集大小 / batch_size)`。启动时日志会打印每 epoch 的 batch 数和样本数，以及前 10 个 batch 的实际正样本比例和重复率。
>
> **注意**：`balance_sampling` 默认为 `false`，不设置时行为与当前一致（随机打乱）。
> Stage-2 的类别不平衡通过 `sa_repeat` 参数缓解（SA:MA 比例调整）。

**Stage-2（SA + MA 联合训练，从 checkpoint 恢复）**：

```bash
# 在 config 中设置 sa_path、ma_path、sa_repeat、k_max，然后：
python train.py config/stage2.yaml --output ./output --resume ./output/checkpoints/last.ckpt
```

Stage-2 配置示例（`config/stage2.yaml`）：

```yaml
data:
  sa_path: /path/to/sa_train.csv
  ma_path: /path/to/ma_train.csv
  allele_sequences: /path/to/allele_sequences.csv
  batch_size: 64
  sa_repeat: 3    # 将每条 SA 样本重复 3 次，平衡 SA:MA 比例
  k_max: 6        # 每个 bag 的最大候选等位基因数
```

**可选参数**：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `config` | YAML 配置文件路径 | （必需） |
| `--output` | 输出目录 | `./output` |
| `--allele_file` | 等位基因伪序列文件路径（覆盖配置文件） | `None` |
| `--debug` | 调试模式（单设备、fast_dev_run） | `False` |
| `--resume` | 从 checkpoint 恢复训练 | `None` |

### 预测

支持两种输入方式：

**方式一：从 CSV 文件预测**

```bash
python predict.py --csv input.csv --allele_sequences alleles.csv --outdir results/
```

**方式二：命令行直接指定**

```bash
python predict.py --peptide "SIINFEKL,GILGFVFTL" --mhc "HLA-A*02:01" --allele_sequences alleles.csv
```

**可选参数**：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--csv` | 输入 CSV 文件（含 `sequence`, `mhc` 列） | `None` |
| `--peptide` | 逗号分隔的肽段序列 | `None` |
| `--mhc` | 逗号分隔的 MHC 等位基因（或单个用于所有肽段） | `None` |
| `--allele_sequences` | 等位基因伪序列 CSV 文件 | （必需） |
| `--checkpoint` | 模型 checkpoint 路径 | `None`（默认使用集成模型） |
| `--batch_size` | 批量大小 | `32` |
| `--device` | 计算设备 | `cuda` |
| `--outdir` | 输出目录 | `./results` |

### 评估

在测试集上评估模型性能：

```bash
python evaluate.py --test_csv dataset/el_test.csv \
                   --train_csv dataset/mhc_class1_normalized.csv \
                   --allele_sequences dataset/mhc_class1_sequences.csv \
                   --checkpoint output/checkpoints/best.ckpt
```

评估流程包括：
1. 加载训练集用于去重（移除测试集中与训练集重叠的样本）
2. MHC 等位基因名称规范化
3. 按肽段长度和已知等位基因过滤
4. 计算整体指标（ROC-AUC、Average Precision、Accuracy、F1-Score）
5. 计算 per-allele 指标

**输出文件**：
- `test_predictions.csv`：逐样本预测结果
- `test_per_allele_metrics.csv`：按等位基因分组的指标
- `test_summary_metrics.json`：汇总指标

---

## 配置说明

`config/default.yaml` 示例：

```yaml
project: pmhcuni

data:
  path: /path/to/mhc_class1_normalized.csv
  allele_sequences: /path/to/mhc_class1_sequences.csv
  batch_size: 64
  num_workers: 2
  min_epitope_len: 8
  max_epitope_len: 15

model:
  esmc_model_name: "esmc_300m"    # 可选: esmc_300m, esmc_600m
  hidden_dim: 256
  lr: 1.0e-3
  lr_backbone: 1.0e-5
  weight_decay: 0
  freeze_backbone: false

trainer:
  max_epochs: 4
  devices: 1
  accelerator: "gpu"
  precision: "bf16-mixed"
  gradient_clip_val: 10.0
```

### 配置项说明

| 分类 | 参数 | 说明 |
|------|------|------|
| **数据 (Stage-1)** | `path` | SA 训练数据 CSV 路径 |
| | `allele_sequences` | 等位基因伪序列文件路径 |
| | `batch_size` | 批量大小 |
| | `min_epitope_len` / `max_epitope_len` | 肽段长度过滤范围 |
| | `balance_sampling` | 是否启用 `BalancedBatchSampler` 两池平衡采样（默认 `false`）|
| | `pos_frac_target` | 目标正样本比例（默认 `0.2`，即负:正 ≈ 4:1）|
| | `steps_per_epoch` | 每 epoch 采样步数；若不设置则等于训练集大小 |
| **数据 (Stage-2)** | `sa_path` | SA CSV 路径（`path` 的替代，启用 Stage-2） |
| | `ma_path` | MA CSV 路径（逗号分隔等位基因列表） |
| | `sa_repeat` | SA 样本重复倍数（SA 上采样，默认 1） |
| | `k_max` | 每个 bag 的最大候选等位基因数（默认 6） |
| **模型** | `esmc_model_name` | ESM C 模型版本（`esmc_300m` 或 `esmc_600m`） |
| | `hidden_dim` | 分类头隐藏层维度 |
| | `lr` / `lr_backbone` | 分类头 / 骨干网络学习率 |
| | `freeze_backbone` | 是否冻结骨干网络 |
| | `pos_frac` | 训练集正样本比例（用于计算 `pos_weight`）；启用平衡采样时建议设为与 `pos_frac_target` 相同的值，如 `0.2` |
| **训练器** | `max_epochs` | 最大训练轮数 |
| | `precision` | 训练精度（如 `bf16-mixed`） |
| | `gradient_clip_val` | 梯度裁剪阈值 |

---

## 模型架构

```
输入: 肽段序列 + MHC 伪序列
         ↓
[CLS] + MHC_tokens + [CHAIN_BREAK] + Peptide_tokens + [EOS] + [PAD]
         ↓
   ESM C Backbone (esmc_300m / esmc_600m)
   （预训练蛋白质语言模型，可冻结或微调）
         ↓
   CLS token 嵌入 (d_model = 960 / 1152)
         ↓
   分类头: Linear(d_model, hidden_dim) → ReLU → Linear(hidden_dim, 1)
         ↓
   logit → sigmoid → 结合概率
```

| ESM C 版本 | 参数量 | d_model | 注意力头数 | Transformer 层数 |
|------------|--------|---------|------------|------------------|
| `esmc_300m` | 300M | 960 | 15 | 30 |
| `esmc_600m` | 600M | 1152 | 18 | 36 |

---

## 核心模块说明

### `pmhcuni/model.py`

- **`PmhcuniModel`**：基于 PyTorch Lightning 的主模型类。包含 ESM C 骨干网络加载、特征提取、分类头、训练/验证步骤、差异化学习率优化器配置。
- **`EnsemblePmhcuniModel`**：集成模型包装器，加载多个 checkpoint 并堆叠 logits 输出用于取平均预测。

### `pmhcuni/data.py`

- **`PmhcuniDataset`**：PyTorch Lightning DataModule，负责加载 CSV 数据、ESM C 分词、将 MHC 伪序列与肽段拼接为模型输入、划分训练集和验证集（95% / 5%）。支持通过 `balance_sampling` 参数启用 `BalancedBatchSampler`（两池采样策略）以缓解 Stage-1 SA 数据的类别不平衡问题，避免超大训练集（> 2^24 样本）时 `WeightedRandomSampler` 触发的 `torch.multinomial` 上限崩溃。
- **`BalancedBatchSampler`**：自定义 `BatchSampler`，预建正例/负例索引池，每批次按目标正负比（默认 1:4）组合样本。正样本采用 **epoch 内不放回** 策略：在一个 epoch 内按随机排列（shuffle）顺序消费正样本，正样本用尽后再重新洗牌开始下一轮，从而减少重复并提高正样本覆盖率；负样本保持有放回抽样以稳定供应。支持通过 `steps_per_epoch`（`num_batches`）控制每 epoch 步数，支持分布式训练（DDP `rank`/`num_ranks`）和 `set_epoch` 以保证跨 epoch 随机性各 rank 不同。

### `pmhcuni/metrics.py`

- **`GroupAveragePrecision`**：按组（如按 HLA 等位基因）计算 Average Precision 的指标类，支持 bf16 混合精度。

### `pmhcuni/utils.py`

- **`load_allele_sequences()`**：从 CSV 文件加载等位基因到伪序列的有序映射。
- **`get_device()`**：自动检测可用计算设备。

---

## 测试

运行冒烟测试（需要能访问 ESM C 预训练模型）：

```bash
pytest tests/test_smoke.py -v
```

运行训练流程测试（使用模拟数据）：

```bash
python tests/test_training.py
```

### 测试内容

| 测试文件 | 测试内容 |
|----------|----------|
| `test_smoke.py` | ESM C 骨干网络加载、模型前向传播、批量推理 + 特征返回、损失计算、反向传播梯度检查、GroupAveragePrecision 指标计算、bf16 兼容性 |
| `test_training.py` | 模拟数据生成、DataModule 构建与加载、fast_dev_run 快速训练、Checkpoint 保存与加载、加载模型推理验证 |

---

## 许可证

本项目仅供学术研究使用。请遵循 ESM C 模型及相关依赖的许可证条款。
