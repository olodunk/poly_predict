"""
PolymerMultiTaskNet: 高分子多任务预测模型

用于预测高分子材料的 5 种物理性质: Tg, FFV, Tc, Density, Rg
支持通过 Masked Loss 处理标签中的 NaN 值
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """残差块，包含 Skip Connection"""
    
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.fc1(x)
        out = self.bn1(out)
        out = F.gelu(out)
        out = self.dropout(out)
        out = self.fc2(out)
        out = self.bn2(out)
        out = out + residual  # Skip Connection
        out = F.gelu(out)
        return out


class PolymerMultiTaskNet(nn.Module):
    """
    高分子多任务预测网络
    
    输入: 2777 维融合特征
        - 3D 支路: 前 512 维 (3D 分子描述符)
        - 2D 支路: 中间 2048 维 (2D 分子指纹)
        - 1D 支路: 后 217 维 (1D 物化性质)
    
    输出: 5 维预测值 [Tg, FFV, Tc, Density, Rg]
    """
    
    def __init__(
        self,
        input_dim: int = 2777,
        dim_3d: int = 512,
        dim_2d: int = 2048,
        dim_1d: int = 217,
        hidden_dim: int = 256,
        num_residual_blocks: int = 3,
        dropout_2d: float = 0.5,
        dropout_residual: float = 0.1,
        num_targets: int = 5
    ):
        super().__init__()
        
        # 维度校验
        assert dim_3d + dim_2d + dim_1d == input_dim, \
            f"维度不匹配: {dim_3d} + {dim_2d} + {dim_1d} != {input_dim}"
        
        self.dim_3d = dim_3d
        self.dim_2d = dim_2d
        self.dim_1d = dim_1d
        
        # 3D 支路: LayerNorm → GeLU → Linear
        self.branch_3d = nn.Sequential(
            nn.LayerNorm(dim_3d),
            nn.GELU(),
            nn.Linear(dim_3d, hidden_dim)
        )
        
        # 2D 支路: Linear → Dropout(0.5) → GeLU
        self.branch_2d = nn.Sequential(
            nn.Linear(dim_2d, hidden_dim),
            nn.Dropout(dropout_2d),
            nn.GELU()
        )
        
        # 1D 支路: BatchNorm1d → Linear → GeLU
        self.branch_1d = nn.Sequential(
            nn.BatchNorm1d(dim_1d),
            nn.Linear(dim_1d, hidden_dim),
            nn.GELU()
        )
        
        # 主干网络: 3 层 Residual Blocks
        concat_dim = hidden_dim * 3  # 256 * 3 = 768
        self.fc_concat = nn.Linear(concat_dim, hidden_dim * 2)
        self.bn_concat = nn.BatchNorm1d(hidden_dim * 2)
        
        self.residual_blocks = nn.Sequential(*[
            ResidualBlock(hidden_dim * 2, dropout_residual)
            for _ in range(num_residual_blocks)
        ])
        
        # 输出头: 5 个独立的预测头
        self.head_tg = nn.Linear(hidden_dim * 2, 1)       # Tg: 玻璃化转变温度
        self.head_ffv = nn.Linear(hidden_dim * 2, 1)      # FFV: 自由体积分数
        self.head_tc = nn.Linear(hidden_dim * 2, 1)       # Tc: 热分解温度
        self.head_density = nn.Linear(hidden_dim * 2, 1)  # Density: 密度
        self.head_rg = nn.Linear(hidden_dim * 2, 1)       # Rg: 回转半径
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [batch_size, 2777]
        
        Returns:
            预测值 [batch_size, 5]，顺序为 [Tg, FFV, Tc, Density, Rg]
        """
        # 特征分流 (Slicing)
        x_3d = x[:, :self.dim_3d]                              # [batch, 512]
        x_2d = x[:, self.dim_3d:self.dim_3d + self.dim_2d]     # [batch, 2048]
        x_1d = x[:, self.dim_3d + self.dim_2d:]                # [batch, 217]
        
        # 三路处理
        out_3d = self.branch_3d(x_3d)  # [batch, 256]
        out_2d = self.branch_2d(x_2d)  # [batch, 256]
        out_1d = self.branch_1d(x_1d)  # [batch, 256]
        
        # 拼接
        out = torch.cat([out_3d, out_2d, out_1d], dim=1)  # [batch, 768]
        
        # 主干网络
        out = self.fc_concat(out)
        out = self.bn_concat(out)
        out = F.gelu(out)
        out = self.residual_blocks(out)  # [batch, 512]
        
        # 多任务输出
        tg = self.head_tg(out)
        ffv = self.head_ffv(out)
        tc = self.head_tc(out)
        density = self.head_density(out)
        rg = self.head_rg(out)
        
        return torch.cat([tg, ffv, tc, density, rg], dim=1)  # [batch, 5]


def masked_mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """
    Masked MSE Loss: 仅对非 NaN 标签计算 MSE 损失
    
    用于多任务学习场景，当部分任务的标签缺失 (NaN) 时，
    仅计算有效标签位置的损失，使模型能够利用所有可用数据进行训练。
    
    Args:
        y_pred: 预测值 [batch_size, num_targets]
        y_true: 真实值 [batch_size, num_targets]，可能包含 NaN
    
    Returns:
        平均 MSE 损失 (标量)
    
    Example:
        >>> y_true = torch.tensor([[1.0, float('nan'), 2.0]])
        >>> y_pred = torch.tensor([[1.1, 2.0, 2.1]])
        >>> loss = masked_mse_loss(y_pred, y_true)
        # 仅计算位置 0 和 2 的 MSE: ((1.1-1.0)^2 + (2.1-2.0)^2) / 2
    """
    # 生成掩码: True 表示非 NaN 位置
    mask = ~torch.isnan(y_true)
    
    # 如果所有标签都是 NaN，返回零损失
    if mask.sum() == 0:
        return torch.tensor(0.0, device=y_pred.device, requires_grad=True)
    
    # 将 y_true 中的 NaN 替换为 0 (避免计算时出错)
    y_true_masked = torch.where(mask, y_true, torch.zeros_like(y_true))
    
    # 计算 MSE (仅在 mask 为 True 的位置)
    squared_error = (y_pred - y_true_masked) ** 2
    masked_squared_error = squared_error * mask.float()
    
    # 返回平均损失
    return masked_squared_error.sum() / mask.sum()


# ============== 用于测试的代码 ==============
if __name__ == "__main__":
    # 设置随机种子
    torch.manual_seed(42)
    
    # 创建模型
    model = PolymerMultiTaskNet()
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试前向传播
    batch_size = 32
    x = torch.randn(batch_size, 2777)
    y = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {y.shape}")  # 应为 [32, 5]
    
    # 测试 Masked Loss
    y_true = torch.tensor([
        [100.0, 0.35, float('nan'), 1.2, float('nan')],
        [float('nan'), 0.40, 200.0, float('nan'), 5.0]
    ])
    y_pred = torch.randn(2, 5, requires_grad=True)  # 启用梯度追踪
    
    loss = masked_mse_loss(y_pred, y_true)
    print(f"Masked MSE Loss: {loss.item():.4f}")
    
    # 验证梯度
    loss.backward()
    print("梯度反向传播成功!")
