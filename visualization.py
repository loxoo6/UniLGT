"""
可视化工具模块
包含TensorBoard集成和注意力权重可视化
"""
import torch
import numpy as np
import os

# 可选导入 matplotlib
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Visualization features will be limited.")

# 可选导入 TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: tensorboard not available. TensorBoard logging will be disabled.")


class TensorBoardLogger:
    """TensorBoard日志记录器"""
    def __init__(self, log_dir='runs', experiment_name='M3Dphormer'):
        """
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
        """
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.writer = None
        self.current_run = None
        self.enabled = TENSORBOARD_AVAILABLE
    
    def start_run(self, run_id=0, **kwargs):
        """开始新的运行"""
        if not self.enabled:
            return None
        self.current_run = run_id
        run_dir = os.path.join(self.log_dir, f'{self.experiment_name}_run{run_id}')
        self.writer = SummaryWriter(run_dir, **kwargs)
        return self.writer
    
    def log_scalar(self, tag, value, step):
        """记录标量值"""
        if self.enabled and self.writer is not None:
            self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag, tag_scalar_dict, step):
        """记录多个标量"""
        if self.enabled and self.writer is not None:
            self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def log_histogram(self, tag, values, step, bins='auto'):
        """记录直方图"""
        if self.enabled and self.writer is not None:
            self.writer.add_histogram(tag, values, step, bins=bins)
    
    def log_model_graph(self, model, input_data):
        """记录模型计算图"""
        if self.writer is not None:
            try:
                self.writer.add_graph(model, input_data)
            except Exception as e:
                print(f"Warning: Could not log model graph: {e}")
    
    def log_embedding(self, tag, mat, metadata=None, label_img=None, global_step=None):
        """记录嵌入向量"""
        if self.writer is not None:
            self.writer.add_embedding(
                mat, metadata=metadata, label_img=label_img, tag=tag, global_step=global_step
            )
    
    def close(self):
        """关闭writer"""
        if self.writer is not None:
            self.writer.close()
            self.writer = None


class AttentionVisualizer:
    """注意力权重可视化工具"""
    def __init__(self, save_dir='attention_vis'):
        """
        Args:
            save_dir: 保存目录
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def visualize_attention_matrix(self, attention_weights, node_names=None, 
                                   save_path=None, figsize=(12, 10), cmap='viridis'):
        """
        可视化注意力矩阵
        
        Args:
            attention_weights: 注意力权重 [num_heads, num_nodes, num_nodes] 或 [num_nodes, num_nodes]
            node_names: 节点名称列表
            save_path: 保存路径
            figsize: 图像大小
            cmap: 颜色映射
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for visualization. Please install it with: pip install matplotlib")
        
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        # 如果是多头注意力，取平均
        if len(attention_weights.shape) == 3:
            attention_weights = attention_weights.mean(axis=0)
        
        fig, ax = plt.subplots(figsize=figsize)
        im = ax.imshow(attention_weights, cmap=cmap, aspect='auto')
        
        if node_names is not None:
            ax.set_xticks(range(len(node_names)))
            ax.set_yticks(range(len(node_names)))
            ax.set_xticklabels(node_names, rotation=45, ha='right')
            ax.set_yticklabels(node_names)
        
        ax.set_xlabel('Key Nodes')
        ax.set_ylabel('Query Nodes')
        ax.set_title('Attention Weights Matrix')
        
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, 'attention_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def visualize_attention_distribution(self, attention_weights, save_path=None, 
                                       bins=50, figsize=(10, 6)):
        """
        可视化注意力权重分布
        
        Args:
            attention_weights: 注意力权重
            save_path: 保存路径
            bins: 直方图bins数量
            figsize: 图像大小
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for visualization. Please install it with: pip install matplotlib")
        
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        # 展平
        if len(attention_weights.shape) > 1:
            attention_weights = attention_weights.flatten()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # 直方图
        ax1.hist(attention_weights, bins=bins, edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Attention Weight')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Attention Weights Distribution')
        ax1.grid(True, alpha=0.3)
        
        # 箱线图
        ax2.boxplot(attention_weights, vert=True)
        ax2.set_ylabel('Attention Weight')
        ax2.set_title('Attention Weights Box Plot')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, 'attention_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path
    
    def visualize_node_attention(self, attention_weights, node_idx, top_k=10,
                                 node_names=None, save_path=None, figsize=(10, 6)):
        """
        可视化特定节点的注意力分布
        
        Args:
            attention_weights: 注意力权重 [num_nodes, num_nodes]
            node_idx: 目标节点索引
            top_k: 显示top-k个最关注的节点
            node_names: 节点名称列表
            save_path: 保存路径
            figsize: 图像大小
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for visualization. Please install it with: pip install matplotlib")
        
        if isinstance(attention_weights, torch.Tensor):
            attention_weights = attention_weights.detach().cpu().numpy()
        
        # 如果是多头，取平均
        if len(attention_weights.shape) == 3:
            attention_weights = attention_weights.mean(axis=0)
        
        node_attention = attention_weights[node_idx, :]
        top_indices = np.argsort(node_attention)[-top_k:][::-1]
        top_values = node_attention[top_indices]
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if node_names is not None:
            labels = [node_names[i] for i in top_indices]
        else:
            labels = [f'Node {i}' for i in top_indices]
        
        bars = ax.barh(range(len(top_indices)), top_values, alpha=0.7)
        ax.set_yticks(range(len(top_indices)))
        ax.set_yticklabels(labels)
        ax.set_xlabel('Attention Weight')
        ax.set_title(f'Top-{top_k} Attention Weights for Node {node_idx}')
        ax.invert_yaxis()
        
        # 添加数值标签
        for i, (bar, val) in enumerate(zip(bars, top_values)):
            ax.text(val, i, f'{val:.3f}', va='center', ha='left')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.save_dir, f'node_{node_idx}_attention.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        return save_path


def plot_training_curves(history, save_path='training_curves.png', figsize=(15, 10)):
    """
    绘制训练曲线
    
    Args:
        history: 训练历史字典，包含 'train_loss', 'val_loss', 'train_acc', 'val_acc' 等
        save_path: 保存路径
        figsize: 图像大小
    """
    if not MATPLOTLIB_AVAILABLE:
        raise ImportError("matplotlib is required for visualization. Please install it with: pip install matplotlib")
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    epochs = range(1, len(history.get('train_loss', [])) + 1)
    
    # 损失曲线
    axes[0, 0].plot(epochs, history.get('train_loss', []), 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history.get('val_loss', []), 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(epochs, history.get('train_acc', []), 'b-', label='Train Acc', linewidth=2)
    axes[0, 1].plot(epochs, history.get('val_acc', []), 'r-', label='Val Acc', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 学习率曲线
    if 'lr' in history:
        axes[1, 0].plot(epochs, history['lr'], 'g-', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
    
    # 测试准确率曲线
    if 'test_acc' in history:
        axes[1, 1].plot(epochs, history['test_acc'], 'm-', label='Test Acc', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].set_title('Test Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return save_path

