# 原始训练方式说明

本文档说明在添加创新功能之前，M3Dphormer 模型的原始训练方式。

## 📋 原始训练流程

### 基本训练命令

原始的训练方式非常简单，只需要基本的参数：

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
    --device 0
```

### 原始训练特点

1. **固定学习率**：使用固定的学习率，没有学习率调度
2. **无早停机制**：训练完整的 epochs 轮数
3. **标准精度训练**：使用 float32 精度，不使用混合精度
4. **无梯度裁剪**：不进行梯度裁剪
5. **简单日志**：只输出到控制台和日志文件，无 TensorBoard
6. **基础检查点**：只保存最佳模型，不保存训练状态

### 原始训练循环

原始的训练循环逻辑：

```python
for epoch in range(1, args.epochs+1):
    model.train()
    optimizer.zero_grad()
    
    # 前向传播
    out = model(dataset.graph['all_feat'], edge_mask)
    out = F.log_softmax(out, dim=-1)
    
    # 计算损失
    loss1, loss2 = model.cls_loss(out, dataset.label, dataset.label_global, train_idx, criterion)
    
    # 反向传播
    (loss1 + loss2).backward()
    optimizer.step()
    
    # 评估
    result = evaluate(model, dataset, split_idx, eval_func, criterion, args, edge_mask=edge_mask)
    
    # 保存最佳模型
    if result[1] > best_val_ori:
        best_val_ori = result[1]
        best_test_ori = result[2]
        if args.save_model:
            save_model(args, model, optimizer, run)
```

## 🔄 如何使用原始训练方式

### 方法1：不启用任何新功能（推荐）

只需不添加任何新功能的参数即可，代码会自动使用原始训练方式：

```bash
# 这就是原始训练方式
python main.py --dataset cora --lr 0.001 --wd 0.0001 --h_dim 128 \
    --layers 3 --n_head 2 --dropout 0.5 --attn_dropout 0.3 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 128 --use_res --epochs 200 --runs 5 \
    --display_step 100 --split random --device 0
```

**注意**：所有新功能都是**可选**的，默认情况下都是**禁用**的，所以不添加新功能参数就是原始训练方式。

### 方法2：显式禁用所有新功能

如果你想确保使用原始方式，可以显式禁用：

```bash
python main.py --dataset cora ... \
    # 不添加以下任何参数：
    # --use_early_stopping
    # --use_lr_scheduler
    # --use_amp
    # --grad_clip
    # --save_training_curves
```

## 📊 各数据集的原始训练命令

### Cora 数据集
```bash
python main.py --dataset cora --lr 0.001 --wd 0.0001 --h_dim 128 \
    --layers 3 --n_head 2 --dropout 0.5 --attn_dropout 0.3 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 128 --use_res --epochs 200 --runs 5 \
    --display_step 100 --split random --device 0
```

### PubMed 数据集
```bash
python main.py --dataset pubmed --lr 5e-3 --wd 5e-3 --h_dim 128 \
    --layers 3 --n_head 1 --dropout 0.3 --attn_dropout 0.5 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 224 --use_res --epochs 300 --runs 5 \
    --display_step 100 --split random --device 0
```

### CiteSeer 数据集
```bash
python main.py --dataset citeseer --lr 0.001 --wd 0.0001 --h_dim 128 \
    --layers 2 --n_head 4 --dropout 0.7 --attn_dropout 0.3 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 192 --use_res --epochs 200 --runs 5 \
    --display_step 100 --split random --device 0
```

### Amazon-Computer 数据集
```bash
python main.py --dataset amazon-computer --lr 0.001 --wd 5e-5 --h_dim 64 \
    --layers 5 --n_head 4 --dropout 0.3 --attn_dropout 0.3 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 224 --use_res --epochs 500 --runs 5 \
    --display_step 100 --split random --device 0
```

### Amazon-Photo 数据集
```bash
python main.py --dataset amazon-photo --lr 0.001 --wd 1e-5 --h_dim 64 \
    --layers 2 --n_head 1 --dropout 0.3 --attn_dropout 0.5 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 160 --use_res --epochs 300 --runs 5 \
    --display_step 100 --split random --device 0
```

### Squirrel 数据集
```bash
python main.py --dataset squirrel --lr 1e-3 --wd 5e-3 --h_dim 256 \
    --layers 7 --n_head 4 --dropout 0.3 --attn_dropout 0.3 \
    --norm_type rms --norm_pos pre --local_type GCN \
    --num_clusters 96 --use_res --epochs 100 --runs 5 \
    --display_step 100 --split random --device 0
```

### Chameleon 数据集
```bash
python main.py --dataset chameleon --lr 0.001 --wd 0.005 --h_dim 256 \
    --layers 3 --n_head 2 --dropout 0.3 --attn_dropout 0.1 \
    --norm_type rms --norm_pos pre --local_type GAT \
    --num_clusters 32 --use_res --epochs 200 --runs 5 \
    --display_step 100 --split random --device 0
```

### OGBn-ArXiv 数据集
```bash
python main.py --dataset ogbn-arxiv --layers 5 --n_head 1 \
    --num_clusters 2048 --lr 5e-4 --wd 5e-4 --dropout 0.5 \
    --attn_dropout 0.5 --semi --split fixed --epochs 2000 \
    --runs 5 --h_dim 256 --use_res --use_cache \
    --local_type GCN --norm_type bn --norm_pos post --device 0
```

## 🔍 原始训练 vs 增强训练对比

| 特性 | 原始训练 | 增强训练（新功能） |
|------|---------|------------------|
| 学习率 | 固定 | 可调度（cosine/plateau/step/exponential） |
| 早停 | 无 | 支持 |
| 精度 | float32 | 支持混合精度（AMP） |
| 梯度裁剪 | 无 | 支持 |
| 可视化 | 控制台日志 | TensorBoard + 训练曲线 |
| 检查点 | 仅模型 | 完整训练状态 |
| 训练速度 | 标准 | 可提升 1.5-2 倍（AMP） |

## 💡 建议

1. **首次训练**：建议使用原始训练方式，了解基础性能
2. **优化训练**：在原始训练基础上，逐步添加新功能进行优化
3. **对比实验**：可以对比原始训练和增强训练的效果

## 📝 注意事项

- 所有新功能都是**向后兼容**的，默认禁用
- 不添加新功能参数 = 原始训练方式
- 代码会自动检测依赖，缺少可选依赖不会影响原始训练

