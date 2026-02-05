# 评估已训练模型指南

本文档说明如何使用已训练的模型文件来评估指标。

## 📋 快速开始

### 方法1：直接指定模型路径（推荐）

```bash
python evaluate_model.py \
    --model_path models/cora/M3Dphormer_1.pt \
    --dataset cora \
    --lr 0.001 \
    --wd 0.0001 \
    --h_dim 128 \
    --layers 3 \
    --n_head 2 \
    --dropout 0.5 \
    --attn_dropout 0.3 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 128 \
    --use_res \
    --split random \
    --device 0
```

### 方法2：使用 run_id 自动构建路径

```bash
python evaluate_model.py \
    --model_path models/cora/M3Dphormer_1.pt \
    --run_id 1 \
    --dataset cora \
    --lr 0.001 \
    --wd 0.0001 \
    --h_dim 128 \
    --layers 3 \
    --n_head 2 \
    --dropout 0.5 \
    --attn_dropout 0.3 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 128 \
    --use_res \
    --split random \
    --device 0
```

## 🔍 参数说明

### 必需参数

- `--model_path`: 模型文件路径（必需）
  - 示例: `models/cora/M3Dphormer_1.pt`
  - 可以是绝对路径或相对路径

### 模型配置参数（必须与训练时一致）

这些参数必须与训练模型时使用的参数完全一致：

- `--dataset`: 数据集名称（如 cora, pubmed, citeseer 等）
- `--h_dim`: 隐藏层维度
- `--layers`: 层数
- `--n_head`: 注意力头数
- `--num_clusters`: 聚类数量
- `--local_type`: 局部注意力类型（GAT, GCN, Trans）
- `--norm_type`: 归一化类型（rms, ln, bn）
- `--norm_pos`: 归一化位置（pre, post）
- `--use_res`: 是否使用残差连接
- `--split`: 数据分割方式（random 或 fixed）

### 其他参数

- `--device`: GPU设备ID（默认: 0）
- `--cpu`: 使用CPU（如果设置）
- `--metric`: 评估指标（acc 或 rocauc，默认: acc）

## 📊 输出结果

评估脚本会输出以下信息：

```
============================================================
评估模型: models/cora/M3Dphormer_1.pt
============================================================

[1/5] 加载数据集...
[2/5] 预处理图数据...
[3/5] 创建模型结构...
[4/5] 加载模型权重...
✓ 成功加载模型权重
  - 训练轮次: 150
  - 最佳验证准确率: 0.8234
  - 最佳测试准确率: 0.8156
[5/5] 运行评估...

============================================================
评估结果
============================================================
数据集: cora
模型: models/cora/M3Dphormer_1.pt

训练集指标:
  - 准确率: 98.50%
  - 损失: 0.0234

验证集指标:
  - 准确率: 82.34%
  - 损失: 0.4567

测试集指标:
  - 准确率: 81.56%
  - 损失: 0.4789
============================================================
```

## 🎯 使用示例

### 示例1：评估 Cora 数据集模型

```bash
python evaluate_model.py \
    --model_path models/cora/M3Dphormer_1.pt \
    --dataset cora \
    --lr 0.001 \
    --wd 0.0001 \
    --h_dim 128 \
    --layers 3 \
    --n_head 2 \
    --dropout 0.5 \
    --attn_dropout 0.3 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 128 \
    --use_res \
    --split random \
    --device 0
```

### 示例2：评估 PubMed 数据集模型

```bash
python evaluate_model.py \
    --model_path models/pubmed/M3Dphormer_0.pt \
    --dataset pubmed \
    --lr 5e-3 \
    --wd 5e-3 \
    --h_dim 128 \
    --layers 3 \
    --n_head 1 \
    --dropout 0.3 \
    --attn_dropout 0.5 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 224 \
    --use_res \
    --split random \
    --device 0
```

### 示例3：使用 CPU 评估

```bash
python evaluate_model.py \
    --model_path models/cora/M3Dphormer_1.pt \
    --dataset cora \
    --lr 0.001 \
    --wd 0.0001 \
    --h_dim 128 \
    --layers 3 \
    --n_head 2 \
    --dropout 0.5 \
    --attn_dropout 0.3 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 128 \
    --use_res \
    --split random \
    --cpu
```

## ⚠️ 注意事项

1. **参数一致性**: 评估时使用的模型配置参数必须与训练时完全一致，否则模型无法正确加载。

2. **数据分割**: 如果模型是用 `random` 分割训练的，评估时也要使用相同的分割。脚本默认使用第一个分割。

3. **模型格式**: 脚本支持两种模型格式：
   - 新格式：包含 `model_state_dict`, `epoch`, `best_val_acc` 等信息的checkpoint
   - 旧格式：直接是模型state_dict

4. **设备匹配**: 如果模型是在GPU上训练的，评估时可以使用CPU，脚本会自动处理设备转换。

5. **内存**: 评估时模型和数据都会加载到内存中，确保有足够的显存/内存。

## 🔧 故障排除

### 问题1：模型文件不存在

```
FileNotFoundError: 模型文件不存在: models/cora/M3Dphormer_1.pt
```

**解决方案**: 检查模型路径是否正确，使用绝对路径或确保在项目根目录运行。

### 问题2：模型结构不匹配

```
RuntimeError: Error(s) in loading state_dict
```

**解决方案**: 确保所有模型配置参数（h_dim, layers, n_head等）与训练时完全一致。

### 问题3：数据分割不匹配

如果模型是用特定分割训练的，确保评估时使用相同的分割。

## 📝 快速评估脚本

你也可以创建一个简单的评估脚本：

```bash
#!/bin/bash
# evaluate_cora.sh

python evaluate_model.py \
    --model_path models/cora/M3Dphormer_1.pt \
    --dataset cora \
    --lr 0.001 \
    --wd 0.0001 \
    --h_dim 128 \
    --layers 3 \
    --n_head 2 \
    --dropout 0.5 \
    --attn_dropout 0.3 \
    --norm_type rms \
    --norm_pos pre \
    --local_type GAT \
    --num_clusters 128 \
    --use_res \
    --split random \
    --device 0
```

然后运行：
```bash
bash evaluate_cora.sh
```

