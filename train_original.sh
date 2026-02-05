#!/bin/bash
# 原始训练方式脚本（不使用任何新功能）

echo "=========================================="
echo "M3Dphormer 原始训练方式"
echo "（不使用任何创新功能）"
echo "=========================================="

# Cora 数据集 - 原始训练
echo ""
echo "训练 Cora 数据集（原始方式）..."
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

# PubMed 数据集 - 原始训练
# echo ""
# echo "训练 PubMed 数据集（原始方式）..."
# python main.py \
#     --dataset pubmed \
#     --lr 5e-3 \
#     --wd 5e-3 \
#     --h_dim 128 \
#     --layers 3 \
#     --n_head 1 \
#     --dropout 0.3 \
#     --attn_dropout 0.5 \
#     --norm_type rms \
#     --norm_pos pre \
#     --local_type GAT \
#     --num_clusters 224 \
#     --use_res \
#     --epochs 300 \
#     --runs 5 \
#     --display_step 100 \
#     --split random \
#     --device 0

# CiteSeer 数据集 - 原始训练
# echo ""
# echo "训练 CiteSeer 数据集（原始方式）..."
# python main.py \
#     --dataset citeseer \
#     --lr 0.001 \
#     --wd 0.0001 \
#     --h_dim 128 \
#     --layers 2 \
#     --n_head 4 \
#     --dropout 0.7 \
#     --attn_dropout 0.3 \
#     --norm_type rms \
#     --norm_pos pre \
#     --local_type GAT \
#     --num_clusters 192 \
#     --use_res \
#     --epochs 200 \
#     --runs 5 \
#     --display_step 100 \
#     --split random \
#     --device 0

echo ""
echo "=========================================="
echo "原始训练完成！"
echo "=========================================="
echo ""
echo "注意："
echo "- 没有使用早停机制（训练完整 epochs）"
echo "- 没有使用学习率调度器（固定学习率）"
echo "- 没有使用混合精度训练（标准精度）"
echo "- 没有使用梯度裁剪"
echo "- 没有 TensorBoard 可视化"
echo "- 只保存最佳模型检查点"
echo ""
echo "如需使用增强功能，请参考 INNOVATIONS.md"

