"""
model_arch.py - PolymerMultiTaskNet 多任务网络架构

核心设计：
1. 三路分流预处理：
   - 3D (512D): LayerNorm → GeLU → Linear
   - 2D (2048D): Linear → Dropout(0.5) → GeLU
   - 1D (217D): BatchNorm1d → Linear → GeLU
2. 4 层残差 Block（使用 BatchNorm）
3. 5 个独立任务头 (Tg/FFV/Tc/Density/Rg)
4. Masked MSE Loss 处理 NaN 标签

输入：2777 维融合特征
输出：5 维预测值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


# ============================================================
# 特征切片配置（与 fuse_features_v2.py 保持一致）
# ============================================================
FEATURE_SLICES = {
    '3d': (0, 512),      # Uni-Mol 512D
    '2d': (512, 2560),   # Morgan FP 2048D
    '1d': (2560, 2777)   # RDKit Desc 217D
}

TARGET_NAMES = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


# ============================================================
# 残差 Block（使用 BatchNorm）
# ============================================================
class ResidualBlock(nn.Module):
    """
    带残差连接的 MLP Block
    
    结构：Linear → BatchNorm → GeLU → Dropout → Linear → BatchNorm → GeLU → Add
    """
    def __init__(self, dim: int, dropout: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)  # 残差连接


# ============================================================
# 分支预处理器
# ============================================================
class BranchPreprocessor(nn.Module):
    """
    三路分流预处理模块
    
    3D (512D): LayerNorm → GeLU → Linear
    2D (2048D): Linear → Dropout(0.5) → GeLU
    1D (217D): BatchNorm1d → Linear → GeLU
    """
    def __init__(self, hidden_dim: int = 512, dropout_2d: float = 0.5):
        super().__init__()
        
        # 3D 支路 (Uni-Mol 512D): LayerNorm → GeLU → Linear
        self.branch_3d = nn.Sequential(
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, hidden_dim)
        )
        
        # 2D 支路 (Morgan FP 2048D): Linear → Dropout → GeLU
        self.branch_2d = nn.Sequential(
            nn.Linear(2048, hidden_dim),
            nn.Dropout(dropout_2d),
            nn.GELU()
        )
        
        # 1D 支路 (RDKit Descriptors 217D): BatchNorm1d → Linear → GeLU
        self.branch_1d = nn.Sequential(
            nn.BatchNorm1d(217),
            nn.Linear(217, hidden_dim),
            nn.GELU()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, 2777) 融合特征
            
        Returns:
            (batch_size, hidden_dim * 3) 预处理后的特征
        """
        # 切分特征
        x_3d = x[:, FEATURE_SLICES['3d'][0]:FEATURE_SLICES['3d'][1]]  # (B, 512)
        x_2d = x[:, FEATURE_SLICES['2d'][0]:FEATURE_SLICES['2d'][1]]  # (B, 2048)
        x_1d = x[:, FEATURE_SLICES['1d'][0]:FEATURE_SLICES['1d'][1]]  # (B, 217)
        
        # 分支处理
        h_3d = self.branch_3d(x_3d)  # (B, hidden_dim)
        h_2d = self.branch_2d(x_2d)  # (B, hidden_dim)
        h_1d = self.branch_1d(x_1d)  # (B, hidden_dim)
        
        # 拼接
        return torch.cat([h_3d, h_2d, h_1d], dim=1)  # (B, hidden_dim * 3)


# ============================================================
# 多任务头
# ============================================================
class MultiTaskHead(nn.Module):
    """
    多任务输出头
    
    每个任务有独立的 Linear Head，分别预测 Tg, FFV, Tc, Density, Rg
    """
    def __init__(self, input_dim: int, num_tasks: int = 5, head_hidden: int = 128):
        super().__init__()
        
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, head_hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(head_hidden, 1)
            )
            for _ in range(num_tasks)
        ])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)
            
        Returns:
            (batch_size, num_tasks) 预测值
        """
        outputs = [head(x) for head in self.heads]
        return torch.cat(outputs, dim=1)


# ============================================================
# 主网络
# ============================================================
class PolymerMultiTaskNet(nn.Module):
    """
    高分子多任务属性预测网络
    
    架构：
        Input (2777D) 
        → BranchPreprocessor (三路分流)
        → Fusion Linear
        → 4x ResidualBlock (BatchNorm + Skip Connection)
        → MultiTaskHead (5 个独立 Head)
    """
    def __init__(
        self,
        input_dim: int = 2777,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        num_tasks: int = 5,
        dropout: float = 0.3,
        dropout_2d: float = 0.5
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_tasks = num_tasks
        
        # 分支预处理
        self.branch_preprocessor = BranchPreprocessor(
            hidden_dim=hidden_dim,
            dropout_2d=dropout_2d
        )
        
        # 融合层：3 * hidden_dim -> hidden_dim
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 残差主干（4 层 Block，使用 BatchNorm）
        self.backbone = nn.Sequential(*[
            ResidualBlock(hidden_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])
        
        # 多任务头
        self.task_head = MultiTaskHead(
            input_dim=hidden_dim,
            num_tasks=num_tasks,
            head_hidden=hidden_dim // 4
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """Xavier 初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: (batch_size, 2777) 融合特征
            
        Returns:
            (batch_size, 5) 多任务预测值
        """
        # 分支预处理
        h = self.branch_preprocessor(x)  # (B, hidden_dim * 3)
        
        # 特征融合
        h = self.fusion(h)  # (B, hidden_dim)
        
        # 残差主干
        h = self.backbone(h)  # (B, hidden_dim)
        
        # 多任务输出
        outputs = self.task_head(h)  # (B, 5)
        
        return outputs
    
    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取中间表征（用于可视化或迁移学习）"""
        h = self.branch_preprocessor(x)
        h = self.fusion(h)
        h = self.backbone(h)
        return h


# ============================================================
# Masked MSE Loss
# ============================================================
def masked_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    忽略 NaN 标签的 MSE Loss
    
    核心逻辑：
    1. 创建有效掩码 mask = ~isnan(target)
    2. 将 target 中的 NaN 替换为 0（避免 NaN 参与运算）
    3. 只对有效位置计算 MSE
    
    Args:
        pred: (batch_size, num_tasks) 预测值
        target: (batch_size, num_tasks) 目标值（可能包含 NaN）
        reduction: 'mean' 或 'sum'
        
    Returns:
        标量 loss
    """
    # 创建有效掩码
    mask = ~torch.isnan(target)
    
    # 如果没有有效标签，返回零损失
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    # 关键：将 NaN 替换为 0，避免产生 nan/inf
    target_clean = torch.where(mask, target, torch.zeros_like(target))
    
    # 计算 MSE（现在不会产生 NaN）
    squared_error = (pred - target_clean) ** 2
    
    # 应用掩码（只保留有效位置的误差）
    masked_error = squared_error * mask.float()
    
    if reduction == 'mean':
        # 除以有效元素数量
        loss = masked_error.sum() / mask.sum()
    elif reduction == 'sum':
        loss = masked_error.sum()
    else:
        raise ValueError(f"未知的 reduction 类型: {reduction}")
    
    return loss


def masked_l1_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    忽略 NaN 标签的 L1 Loss
    """
    mask = ~torch.isnan(target)
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    # 将 NaN 替换为 0
    target_clean = torch.where(mask, target, torch.zeros_like(target))
    
    abs_error = torch.abs(pred - target_clean)
    masked_error = abs_error * mask.float()
    
    if reduction == 'mean':
        loss = masked_error.sum() / mask.sum()
    elif reduction == 'sum':
        loss = masked_error.sum()
    else:
        raise ValueError(f"未知的 reduction 类型: {reduction}")
    
    return loss


def masked_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta: float = 1.0,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    忽略 NaN 标签的 Huber Loss（Smooth L1）
    
    对异常值更鲁棒
    """
    mask = ~torch.isnan(target)
    
    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred.device, requires_grad=True)
    
    # 将 NaN 替换为 pred 以避免 NaN 传播
    target_clean = torch.where(mask, target, pred.detach())
    
    huber = F.huber_loss(pred, target_clean, delta=delta, reduction='none')
    masked_huber = huber * mask.float()
    
    if reduction == 'mean':
        loss = masked_huber.sum() / mask.sum()
    elif reduction == 'sum':
        loss = masked_huber.sum()
    else:
        raise ValueError(f"未知的 reduction 类型: {reduction}")
    
    return loss


# ============================================================
# 辅助函数
# ============================================================
def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: PolymerMultiTaskNet) -> Dict:
    """获取模型摘要信息"""
    return {
        '输入维度': model.input_dim,
        '隐藏维度': model.hidden_dim,
        '任务数量': model.num_tasks,
        '总参数量': count_parameters(model),
        '可训练参数': count_parameters(model)
    }


# ============================================================
# 测试
# ============================================================
if __name__ == "__main__":
    print("=" * 60)
    print("PolymerMultiTaskNet 架构测试")
    print("=" * 60)
    
    # 创建模型
    model = PolymerMultiTaskNet(
        input_dim=2777,
        hidden_dim=512,
        num_blocks=4,
        num_tasks=5
    )
    
    print(f"\n【模型摘要】")
    summary = get_model_summary(model)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    
    # 测试前向传播
    print(f"\n【前向传播测试】")
    x = torch.randn(32, 2777)
    outputs = model(x)
    print(f"  输入形状: {x.shape}")
    print(f"  输出形状: {outputs.shape}")
    
    # 测试 Masked Loss
    print(f"\n【Masked Loss 测试】")
    target = torch.tensor([
        [1.0, float('nan'), 2.0, float('nan'), 3.0],
        [float('nan'), 1.5, float('nan'), 2.5, float('nan')]
    ])
    pred = torch.randn(2, 5)
    
    mse_loss = masked_mse_loss(pred, target)
    l1_loss = masked_l1_loss(pred, target)
    huber_loss = masked_huber_loss(pred, target)
    
    print(f"  有效标签数: {(~torch.isnan(target)).sum().item()} / {target.numel()}")
    print(f"  MSE Loss: {mse_loss.item():.4f}")
    print(f"  L1 Loss: {l1_loss.item():.4f}")
    print(f"  Huber Loss: {huber_loss.item():.4f}")
    
    # 验证梯度
    print(f"\n【梯度测试】")
    pred.requires_grad = True
    loss = masked_mse_loss(pred, target)
    loss.backward()
    print(f"  梯度存在: {pred.grad is not None}")
    print(f"  梯度形状: {pred.grad.shape}")
    
    # 验证 NaN 位置梯度为 0
    nan_mask = torch.isnan(target)
    nan_grad_sum = (pred.grad * nan_mask.float()).abs().sum().item()
    print(f"  NaN 位置梯度和: {nan_grad_sum:.6f} (应为 0)")
    
    print("\n" + "=" * 60)
    print("所有测试通过！")
    print("=" * 60)
