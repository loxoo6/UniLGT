"""
注意力权重可视化脚本
用于分析和可视化模型的注意力机制
"""
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from data import load_dataset
from utils import load_splits, augment_graph, modify_globalMask
from parse import parse_model, parser_add_main_args
from networks.M3Dphormer import M3Dphormer
from visualization import AttentionVisualizer
from logger import load_model
import os.path as osp


def extract_attention_weights(model, dataset, edge_mask, layer_idx=0, head_idx=0):
    """
    提取模型的注意力权重
    
    Args:
        model: 模型实例
        dataset: 数据集
        edge_mask: 边掩码
        layer_idx: 要提取的层索引
        head_idx: 要提取的头索引（如果为None，返回所有头）
    Returns:
        attention_weights: 注意力权重
    """
    model.eval()
    attention_weights_list = []
    
    def hook_fn(module, input, output):
        # 这里需要根据实际模型结构来提取注意力权重
        # 由于模型可能不直接返回注意力权重，我们需要修改模型forward方法
        # 或者使用hook来捕获中间结果
        pass
    
    with torch.no_grad():
        # 获取模型的第一层
        if hasattr(model, 'layers') and len(model.layers) > layer_idx:
            layer = model.layers[layer_idx]
            
            # 注册hook来捕获注意力权重
            # 注意：这需要模型支持返回注意力权重
            x = model.lin(dataset.graph['all_feat'])
            x = model.in_dropout(x + model.in_act(x))
            
            # 通过层获取注意力
            # 由于模型结构，我们需要修改forward方法来返回注意力
            # 这里提供一个示例框架
            pass
    
    return attention_weights_list


def visualize_model_attention(args):
    """可视化模型注意力"""
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    
    # 加载数据
    data_dir = osp.join(osp.expanduser('~'), 'datasets/')
    dataset = load_dataset(data_dir, args.dataset)
    
    if len(dataset.label.shape) == 1:
        dataset.label = dataset.label.unsqueeze(-1)
    dataset.label = dataset.label.to(device)
    
    if args.split in ["random"]:
        split_idx_lst = load_splits(data_dir, name=args.dataset)
        split_idx = split_idx_lst[0]
        modify_globalMask(args, dataset, split_idx, 0)
        dataset.graph["all_feat"] = torch.cat([dataset.graph["node_feat"], dataset.graph["global_feat"]], dim=0)
    else:
        split_idx = dataset.split
    
    # 加载模型
    n = dataset.graph['num_nodes']
    c = max(dataset.label.max().item() + 1, dataset.label.shape[1])
    d = dataset.graph['node_feat'].shape[1]
    
    model = parse_model(args, n, c, d, dataset.label_global.shape[0], device)
    
    # 尝试加载检查点
    if args.load_checkpoint:
        model, _, _, _ = load_model(args, model, run=0, load_latest=args.load_latest)
    
    model.eval()
    
    # 初始化可视化器
    vis_dir = f'attention_vis/{args.dataset}'
    visualizer = AttentionVisualizer(save_dir=vis_dir)
    
    # 获取一些示例节点的注意力
    edge_mask = dataset.graph['edge_masks']
    
    # 由于原始模型可能不直接返回注意力权重，我们需要修改模型
    # 这里提供一个示例：创建一个可以返回注意力的包装器
    print("注意：要完整可视化注意力权重，需要修改模型forward方法以返回注意力权重")
    print("或者使用模型hook机制来捕获中间层的注意力")
    
    # 示例：可视化一些随机注意力矩阵（实际使用时需要从模型提取）
    if args.create_demo:
        print("创建示例注意力可视化...")
        num_nodes = min(100, dataset.graph['all_feat'].shape[0])
        demo_attention = torch.softmax(torch.randn(num_nodes, num_nodes), dim=-1)
        
        visualizer.visualize_attention_matrix(
            demo_attention.numpy(),
            save_path=osp.join(vis_dir, 'demo_attention_matrix.png')
        )
        
        visualizer.visualize_attention_distribution(
            demo_attention.numpy(),
            save_path=osp.join(vis_dir, 'demo_attention_distribution.png')
        )
        
        # 可视化几个节点的注意力
        for node_idx in [0, 10, 20]:
            visualizer.visualize_node_attention(
                demo_attention.numpy(),
                node_idx=node_idx,
                top_k=10,
                save_path=osp.join(vis_dir, f'demo_node_{node_idx}_attention.png')
            )
        
        print(f"示例可视化已保存到 {vis_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize Attention Weights')
    parser_add_main_args(parser)
    parser.add_argument('--load_checkpoint', action='store_true',
                        help='load model checkpoint')
    parser.add_argument('--load_latest', action='store_true',
                        help='load latest checkpoint instead of best')
    parser.add_argument('--create_demo', action='store_true',
                        help='create demo visualizations')
    
    args = parser.parse_args()
    visualize_model_attention(args)

