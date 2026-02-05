# M3Dphormer 代码创新功能说明

本文档介绍了对 M3Dphormer 项目添加的创新功能和改进。

## 🚀 新增功能

### 1. 早停机制 (Early Stopping)
防止模型过拟合，自动在验证集性能不再提升时停止训练。

**使用方法：**
```bash
python main.py --use_early_stopping --early_stopping_patience 50 --early_stopping_min_delta 0.001 ...
```

**参数说明：**
- `--use_early_stopping`: 启用早停机制
- `--early_stopping_patience`: 容忍验证集性能不提升的轮数（默认：50）
- `--early_stopping_min_delta`: 最小改进阈值（默认：0.0）

### 2. 自适应学习率调度器
支持多种学习率调度策略，自动调整学习率以优化训练过程。

**使用方法：**
```bash
# 余弦退火调度器（推荐）
python main.py --use_lr_scheduler --lr_scheduler cosine ...

# 平台调度器（当验证集性能不再提升时降低学习率）
python main.py --use_lr_scheduler --lr_scheduler plateau ...

# 阶梯调度器
python main.py --use_lr_scheduler --lr_scheduler step ...

# 指数衰减调度器
python main.py --use_lr_scheduler --lr_scheduler exponential ...
```

**参数说明：**
- `--use_lr_scheduler`: 启用学习率调度器
- `--lr_scheduler`: 调度器类型（cosine/plateau/step/exponential，默认：cosine）

### 3. 混合精度训练 (AMP)
使用自动混合精度训练，可以显著加速训练过程并减少显存占用。

**使用方法：**
```bash
python main.py --use_amp ...
```

**优势：**
- 训练速度提升 1.5-2 倍
- 显存占用减少约 50%
- 精度损失极小

### 4. 梯度裁剪
防止梯度爆炸，提高训练稳定性。

**使用方法：**
```bash
python main.py --grad_clip 1.0 ...
```

**参数说明：**
- `--grad_clip`: 梯度裁剪的最大范数（0表示禁用，默认：0.0）

### 5. TensorBoard 可视化
实时监控训练过程，包括损失、准确率、学习率等指标。

**使用方法：**
```bash
python main.py ...  # 自动启用TensorBoard记录

# 查看TensorBoard
tensorboard --logdir=runs
```

**记录内容：**
- 训练/验证/测试损失和准确率
- 学习率变化曲线
- 梯度范数
- 模型参数分布（可选）

### 6. 训练曲线可视化
自动保存训练过程的可视化图表。

**使用方法：**
```bash
python main.py --save_training_curves ...
```

**输出：**
- 训练和验证损失曲线
- 训练和验证准确率曲线
- 学习率变化曲线
- 测试准确率曲线

图表保存在 `training_curves/` 目录下。

### 7. 模型检查点与恢复
支持保存完整的训练状态，包括模型、优化器、学习率调度器等，支持断点续训。

**自动保存：**
- 最佳模型检查点：`models/{dataset}/{postfix}_{run}.pt`
- 最新检查点：`models/{dataset}/{postfix}_{run}_latest.pt`

**检查点内容：**
- 模型状态字典
- 优化器状态字典
- 学习率调度器状态（如果使用）
- 当前轮次
- 最佳验证/测试准确率
- 训练参数

### 8. 注意力权重可视化
分析和可视化模型的注意力机制，帮助理解模型行为。

**使用方法：**
```bash
python visualize_attention.py --dataset cora --load_checkpoint --create_demo ...
```

**功能：**
- 注意力矩阵可视化
- 注意力权重分布分析
- 特定节点的注意力模式可视化

## 📦 新增文件

1. **training_utils.py**: 训练增强工具模块
   - `EarlyStopping`: 早停机制
   - `LearningRateScheduler`: 学习率调度器封装
   - `MixedPrecisionTrainer`: 混合精度训练封装
   - `TrainingMonitor`: 训练监控器

2. **visualization.py**: 可视化工具模块
   - `TensorBoardLogger`: TensorBoard日志记录器
   - `AttentionVisualizer`: 注意力权重可视化工具
   - `plot_training_curves`: 训练曲线绘制函数

3. **visualize_attention.py**: 注意力可视化脚本

## 🔧 使用示例

### 完整训练示例（使用所有新功能）

```bash
python main.py \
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
    --epochs 200 \
    --runs 5 \
    --display_step 100 \
    --split random \
    --device 0 \
    --use_early_stopping \
    --early_stopping_patience 50 \
    --use_lr_scheduler \
    --lr_scheduler cosine \
    --use_amp \
    --grad_clip 1.0 \
    --save_training_curves \
    --save_model
```

### 仅使用部分功能

```bash
# 仅使用早停和混合精度训练
python main.py --dataset cora ... --use_early_stopping --use_amp

# 仅使用学习率调度器和梯度裁剪
python main.py --dataset cora ... --use_lr_scheduler --grad_clip 1.0
```

## 📊 性能提升

使用这些创新功能后，预期可以获得：

1. **训练效率提升**：
   - 混合精度训练：速度提升 1.5-2 倍
   - 早停机制：避免不必要的训练轮次
   - 学习率调度：更快收敛

2. **模型性能提升**：
   - 早停机制：减少过拟合，提高泛化能力
   - 梯度裁剪：提高训练稳定性
   - 学习率调度：更好的收敛

3. **开发体验提升**：
   - TensorBoard可视化：实时监控训练
   - 训练曲线：快速分析训练过程
   - 注意力可视化：理解模型行为

## 🔍 注意事项

1. **混合精度训练**：需要支持 CUDA 的 GPU，CPU 训练会自动禁用
2. **早停机制**：建议与学习率调度器配合使用
3. **梯度裁剪**：对于某些数据集可能不需要，建议从 1.0 开始尝试
4. **TensorBoard**：需要安装 `tensorboard` 包：`pip install tensorboard`
5. **注意力可视化**：需要修改模型以返回注意力权重，当前版本提供框架

## 🛠️ 依赖安装

```bash
# 如果还没有安装TensorBoard
pip install tensorboard

# 如果还没有安装matplotlib（用于可视化）
pip install matplotlib
```

## 📝 更新日志

- **2024-12-18**: 初始版本，添加所有创新功能
  - 早停机制
  - 学习率调度器
  - 混合精度训练
  - 梯度裁剪
  - TensorBoard可视化
  - 训练曲线保存
  - 模型检查点增强
  - 注意力可视化框架

## 🤝 贡献

欢迎提出改进建议和问题反馈！

