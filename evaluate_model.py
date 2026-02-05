"""
评估已训练模型的脚本
用法: python evaluate_model.py --model_path /path/to/model.pt --dataset cora ...
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, remove_self_loops, add_self_loops
import os.path as osp
import os

from logger import *
from data import load_dataset
from utils import eval_acc, eval_rocauc, load_splits, augment_graph, modify_globalMask
from evaluate import evaluate
from parse import parse_model, parser_add_main_args

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


def evaluate_trained_model(model_path, args, device):
    """
    评估已训练的模型
    
    Args:
        model_path: 模型文件路径
        args: 参数对象
        device: 设备
    """
    print(f"=" * 60)
    print(f"评估模型: {model_path}")
    print(f"=" * 60)
    
    # 加载数据集
    print("\n[1/5] 加载数据集...")
    data_dir = osp.join(osp.expanduser('~'), 'datasets/')
    dataset = load_dataset(data_dir, args.dataset)
    
    if len(dataset.label.shape) == 1:
        dataset.label = dataset.label.unsqueeze(-1)
    dataset.label = dataset.label.to(device)
    
    # 加载数据分割
    if args.split in ["random"]:
        split_idx_lst = load_splits(data_dir, name=args.dataset)
        # 使用第一个分割（通常模型是用第一个分割训练的）
        split_idx = split_idx_lst[0]
        modify_globalMask(args, dataset, split_idx, 0)
        dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0)
    else:
        split_idx_lst = [dataset.split]
        split_idx = split_idx_lst[0]
    
    # 预处理图数据
    print("[2/5] 预处理图数据...")
    n = dataset.graph['num_nodes']
    e = dataset.graph['edge_index'].shape[1]
    c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
    d = dataset.graph['node_feat'].shape[1]
    
    dataset.graph['edge_index'] = to_undirected(dataset.graph['edge_index'])
    dataset.graph['edge_index'], _ = remove_self_loops(dataset.graph['edge_index'])
    dataset.graph['edge_index'], _ = add_self_loops(dataset.graph['edge_index'], num_nodes=n)
    
    dataset.graph['edge_index'], dataset.graph['node_feat'] = \
        dataset.graph['edge_index'].to(device), dataset.graph['node_feat'].to(device)
    
    augment_graph(args, dataset)
    if args.split == "fixed":
        dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0)
    
    # 创建模型
    print("[3/5] 创建模型结构...")
    model = parse_model(args, n, c, d, dataset.label_global.shape[0], device)
    
    # 加载模型权重
    print("[4/5] 加载模型权重...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # 检查checkpoint格式
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ 成功加载模型权重")
        
        # 显示checkpoint信息
        if 'epoch' in checkpoint:
            print(f"  - 训练轮次: {checkpoint['epoch']}")
        if 'best_val_acc' in checkpoint:
            print(f"  - 最佳验证准确率: {checkpoint['best_val_acc']:.4f}")
        if 'best_test_acc' in checkpoint:
            print(f"  - 最佳测试准确率: {checkpoint['best_test_acc']:.4f}")
    else:
        # 旧格式，直接是state_dict
        model.load_state_dict(checkpoint)
        print(f"✓ 成功加载模型权重（旧格式）")
    
    model.eval()
    model.to(device)
    
    # 评估
    print("[5/5] 运行评估...")
    
    # 损失函数
    if args.dataset in ('questions'):
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.NLLLoss()
    
    # 评估指标
    if args.metric == 'rocauc':
        eval_func = eval_rocauc
    else:
        eval_func = eval_acc
    
    # 运行评估
    edge_mask = dataset.graph['edge_masks']
    result = evaluate(model, dataset, split_idx, eval_func, criterion, args, edge_mask=edge_mask)
    
    # 输出结果
    print("\n" + "=" * 60)
    print("评估结果")
    print("=" * 60)
    print(f"数据集: {args.dataset}")
    print(f"模型: {model_path}")
    print(f"\n训练集指标:")
    print(f"  - 准确率: {100 * result[0]:.2f}%")
    print(f"  - 损失: {result[3]:.4f}")
    print(f"\n验证集指标:")
    print(f"  - 准确率: {100 * result[1]:.2f}%")
    print(f"  - 损失: {result[4]:.4f}")
    print(f"\n测试集指标:")
    print(f"  - 准确率: {100 * result[2]:.2f}%")
    print(f"  - 损失: {result[5]:.4f}")
    print("=" * 60)
    
    return result


def main():
    parser = argparse.ArgumentParser(description='评估已训练的模型')
    parser_add_main_args(parser)
    
    # 添加模型路径参数
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型文件路径（例如: models/cora/M3Dphormer_1.pt）')
    parser.add_argument('--run_id', type=int, default=None,
                        help='运行ID（如果模型路径中没有指定，用于构建路径）')
    
    args = parser.parse_args()
    
    # 如果提供了run_id但没有完整路径，构建路径
    if args.run_id is not None and not os.path.isabs(args.model_path):
        if not args.model_path.startswith('models/'):
            args.model_path = f'models/{args.dataset}/{args.postfix}_{args.run_id}.pt'
        else:
            # 如果路径是 models/cora/M3Dphormer_1.pt 格式，替换run_id
            parts = args.model_path.split('_')
            if len(parts) > 1:
                base = '_'.join(parts[:-1])
                args.model_path = f'{base}_{args.run_id}.pt'
    
    # 设置设备
    if args.cpu:
        device = torch.device("cpu")
    else:
        torch.cuda.set_device(args.device)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"使用设备: {device}")
    
    # 运行评估
    result = evaluate_trained_model(args.model_path, args, device)
    
    return result


if __name__ == '__main__':
    main()

