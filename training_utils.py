"""
训练增强工具模块
包含早停、学习率调度、混合精度训练等功能
"""
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
import numpy as np


class EarlyStopping:
    """早停机制，防止过拟合"""
    def __init__(self, patience=10, min_delta=0.0, mode='max', restore_best=True):
        """
        Args:
            patience: 容忍验证集性能不提升的轮数
            min_delta: 最小改进阈值
            mode: 'max' 表示验证指标越大越好，'min' 表示越小越好
            restore_best: 是否在早停时恢复最佳模型
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best = restore_best
        self.counter = 0
        self.best_score = None
        self.best_epoch = 0
        self.best_model_state = None
        self.early_stop = False
        
    def __call__(self, score, model, epoch):
        """
        Args:
            score: 当前验证集分数
            model: 模型实例
            epoch: 当前轮数
        Returns:
            bool: 是否应该早停
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            if self.restore_best:
                self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            if self.mode == 'max':
                improved = score > self.best_score + self.min_delta
            else:
                improved = score < self.best_score - self.min_delta
                
            if improved:
                self.best_score = score
                self.best_epoch = epoch
                self.counter = 0
                if self.restore_best:
                    self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
                    if self.restore_best and self.best_model_state is not None:
                        model.load_state_dict(self.best_model_state)
        
        return self.early_stop
    
    def restore_model(self, model):
        """恢复最佳模型状态"""
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
        return model


class LearningRateScheduler:
    """学习率调度器封装"""
    def __init__(self, optimizer, scheduler_type='cosine', **kwargs):
        """
        Args:
            optimizer: 优化器
            scheduler_type: 调度器类型 ('cosine', 'plateau', 'step', 'exponential')
            **kwargs: 调度器特定参数
        """
        self.optimizer = optimizer
        self.scheduler_type = scheduler_type
        
        if scheduler_type == 'cosine':
            T_max = kwargs.get('T_max', 200)
            eta_min = kwargs.get('eta_min', 1e-6)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=T_max, eta_min=eta_min
            )
        elif scheduler_type == 'plateau':
            mode = kwargs.get('mode', 'max')
            factor = kwargs.get('factor', 0.5)
            patience = kwargs.get('patience', 10)
            min_lr = kwargs.get('min_lr', 1e-6)
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode=mode, factor=factor, patience=patience, min_lr=min_lr, verbose=True
            )
        elif scheduler_type == 'step':
            step_size = kwargs.get('step_size', 50)
            gamma = kwargs.get('gamma', 0.1)
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=gamma
            )
        elif scheduler_type == 'exponential':
            gamma = kwargs.get('gamma', 0.95)
            self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, gamma=gamma
            )
        else:
            self.scheduler = None
    
    def step(self, metric=None):
        """更新学习率"""
        if self.scheduler is None:
            return
        
        if self.scheduler_type == 'plateau':
            if metric is not None:
                self.scheduler.step(metric)
        else:
            self.scheduler.step()
    
    def get_lr(self):
        """获取当前学习率"""
        return [group['lr'] for group in self.optimizer.param_groups][0]


class MixedPrecisionTrainer:
    """混合精度训练封装"""
    def __init__(self, enabled=True, init_scale=2.**16, growth_factor=2.0, backoff_factor=0.5):
        """
        Args:
            enabled: 是否启用混合精度训练
            init_scale: 初始缩放因子
            growth_factor: 缩放因子增长倍数
            backoff_factor: 缩放因子衰减倍数
        """
        self.enabled = enabled and torch.cuda.is_available()
        if self.enabled:
            self.scaler = GradScaler(
                init_scale=init_scale,
                growth_factor=growth_factor,
                backoff_factor=backoff_factor
            )
        else:
            self.scaler = None
    
    def autocast_context(self):
        """返回autocast上下文管理器"""
        if self.enabled:
            return autocast()
        else:
            return torch.enable_grad()  # 返回一个无操作的上下文
    
    def scale_loss(self, loss):
        """缩放损失"""
        if self.enabled:
            return self.scaler.scale(loss)
        return loss
    
    def step(self, optimizer):
        """更新优化器（带梯度缩放）"""
        if self.enabled:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()
    
    def unscale_grads(self, optimizer):
        """取消梯度缩放（用于梯度裁剪前）"""
        if self.enabled:
            self.scaler.unscale_(optimizer)


def clip_gradients(model, max_norm=1.0, use_amp=False, scaler=None):
    """
    梯度裁剪
    
    Args:
        model: 模型
        max_norm: 最大梯度范数
        use_amp: 是否使用混合精度
        scaler: GradScaler实例（如果使用AMP）
    Returns:
        grad_norm: 梯度范数
    """
    if use_amp and scaler is not None:
        scaler.unscale_(model.parameters())
    
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    
    return grad_norm.item()


class TrainingMonitor:
    """训练监控器，用于记录训练过程"""
    def __init__(self):
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'test_loss': [],
            'test_acc': [],
            'lr': []
        }
    
    def update(self, train_loss, train_acc, val_loss, val_acc, test_loss, test_acc, lr):
        """更新记录"""
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_acc)
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_acc)
        self.history['test_loss'].append(test_loss)
        self.history['test_acc'].append(test_acc)
        self.history['lr'].append(lr)
    
    def get_best_epoch(self, metric='val_acc', mode='max'):
        """获取最佳轮次"""
        if metric not in self.history:
            return None
        
        values = self.history[metric]
        if mode == 'max':
            best_idx = np.argmax(values)
        else:
            best_idx = np.argmin(values)
        
        return best_idx, values[best_idx]

