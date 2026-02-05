#!/bin/bash
# M3Dphormer 创新功能使用示例

echo "=========================================="
echo "M3Dphormer 创新功能使用示例"
echo "=========================================="

# 示例1: 使用所有新功能训练Cora数据集
echo ""
echo "示例1: 使用所有新功能训练Cora数据集"
echo "----------------------------------------"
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

echo ""
echo "示例2: 仅使用早停和混合精度训练"
echo "----------------------------------------"
# python main.py \
#     --dataset cora \
#     --lr 0.001 \
#     --wd 0.0001 \
#     --h_dim 128 \
#     --layers 3 \
#     --n_head 2 \
#     --dropout 0.5 \
#     --attn_dropout 0.3 \
#     --norm_type rms \
#     --norm_pos pre \
#     --local_type GAT \
#     --num_clusters 128 \
#     --use_res \
#     --epochs 200 \
#     --runs 5 \
#     --display_step 100 \
#     --split random \
#     --device 0 \
#     --use_early_stopping \
#     --use_amp

echo ""
echo "示例3: 使用平台学习率调度器"
echo "----------------------------------------"
# python main.py \
#     --dataset cora \
#     --lr 0.001 \
#     --wd 0.0001 \
#     --h_dim 128 \
#     --layers 3 \
#     --n_head 2 \
#     --dropout 0.5 \
#     --attn_dropout 0.3 \
#     --norm_type rms \
#     --norm_pos pre \
#     --local_type GAT \
#     --num_clusters 128 \
#     --use_res \
#     --epochs 200 \
#     --runs 5 \
#     --display_step 100 \
#     --split random \
#     --device 0 \
#     --use_lr_scheduler \
#     --lr_scheduler plateau

echo ""
echo "查看TensorBoard:"
echo "tensorboard --logdir=runs"
echo ""
echo "训练曲线保存在: training_curves/"
echo "模型检查点保存在: models/"
echo "注意力可视化保存在: attention_vis/"

