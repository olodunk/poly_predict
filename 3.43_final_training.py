"""
3.43_final_training.py: 五折全量训练与 OOF 产出

使用最佳超参数进行 5 折完整训练，产出 OOF 预测值用于后续校准
包含 EarlyStopping、权重保存、训练可视化
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Kaggle 路径兼容
sys.path.insert(0, "/kaggle/working")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else ".")

from model_arch import PolymerMultiTaskNet, masked_mse_loss

# ============== 配置 ==============
DATA_PATH = "/kaggle/input/fused-data/fused_train_data_v2.pkl"
CONFIG_PATH = "best_config.json"
OUTPUT_DIR = "/kaggle/working"

# 训练配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FOLDS = 5
MAX_EPOCHS = 200
BATCH_SIZE = 256
PATIENCE = 10  # EarlyStopping patience
RANDOM_SEED = 42

# 目标列名
TARGET_COLS = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


class NaNStandardScaler:
    """
    支持 NaN 值的标准化器
    对每列分别计算均值和标准差（忽略 NaN），然后进行 Z-score 标准化
    """
    
    def __init__(self):
        self.mean_ = None
        self.std_ = None
    
    def fit(self, y: np.ndarray):
        """计算每列的均值和标准差（忽略 NaN）"""
        self.mean_ = np.nanmean(y, axis=0)
        self.std_ = np.nanstd(y, axis=0)
        # 防止除零
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self
    
    def transform(self, y: np.ndarray) -> np.ndarray:
        """标准化数据"""
        return (y - self.mean_) / self.std_
    
    def fit_transform(self, y: np.ndarray) -> np.ndarray:
        """拟合并标准化"""
        self.fit(y)
        return self.transform(y)
    
    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        """反标准化"""
        return y_scaled * self.std_ + self.mean_


class EarlyStopping:
    """EarlyStopping 类，用于监控验证损失并提前停止训练"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_state = None
    
    def __call__(self, val_loss: float, model: nn.Module):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
    
    def load_best(self, model: nn.Module):
        """加载最佳模型权重"""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def load_data(data_path: str):
    """加载数据并转换为 float32"""
    print(f"正在加载数据: {data_path}")
    data = pd.read_pickle(data_path)
    
    if isinstance(data, dict):
        X = np.array(data['features'], dtype=np.float32)
        y = np.array(data['targets'], dtype=np.float32)
    elif isinstance(data, pd.DataFrame):
        feature_cols = [col for col in data.columns if col not in TARGET_COLS and col != 'SMILES' and col != 'id']
        X = data[feature_cols].values.astype(np.float32)
        y = data[TARGET_COLS].values.astype(np.float32)
    else:
        raise ValueError(f"不支持的数据格式: {type(data)}")
    
    print(f"特征形状: {X.shape}, 标签形状: {y.shape}")
    return X, y


def load_config(config_path: str) -> dict:
    """加载最佳超参数配置"""
    with open(config_path, "r") as f:
        config = json.load(f)
    print(f"加载配置: {config}")
    return config


def train_one_epoch(model, dataloader, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    n_batches = 0
    
    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        y_pred = model(X_batch)
        loss = masked_mse_loss(y_pred, y_batch)
        
        if loss.requires_grad:
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        n_batches += 1
    
    return total_loss / max(n_batches, 1)


def evaluate(model, dataloader, device):
    """评估模型并返回预测值"""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_preds = []
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            y_pred = model(X_batch)
            loss = masked_mse_loss(y_pred, y_batch)
            
            total_loss += loss.item()
            n_batches += 1
            all_preds.append(y_pred.cpu().numpy())
    
    return total_loss / max(n_batches, 1), np.vstack(all_preds)


def train_fold(
    fold: int,
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    config: dict,
    scaler: NaNStandardScaler,
    ax_loss=None
):
    """
    训练单折模型
    
    Args:
        scaler: 目标标准化器，用于反标准化预测结果
    
    Returns:
        val_preds: 验证集预测值（已反标准化）
        train_losses: 训练损失历史
        val_losses: 验证损失历史
    """
    print(f"\n{'='*50}")
    print(f"Fold {fold + 1}/{N_FOLDS}")
    print(f"{'='*50}")
    
    # 创建数据加载器
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 创建模型
    model = PolymerMultiTaskNet(
        hidden_dim=config["hidden_dim"],
        num_residual_blocks=config["num_blocks"]
    ).to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    early_stopping = EarlyStopping(patience=PATIENCE)
    
    train_losses = []
    val_losses = []
    
    # 训练循环
    pbar = tqdm(range(MAX_EPOCHS), desc=f"Fold {fold + 1}")
    for epoch in pbar:
        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
        val_loss, _ = evaluate(model, val_loader, DEVICE)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        scheduler.step()
        early_stopping(val_loss, model)
        
        pbar.set_postfix({
            'train': f'{train_loss:.4f}',
            'val': f'{val_loss:.4f}',
            'best': f'{early_stopping.best_loss:.4f}'
        })
        
        # 实时更新图表
        if ax_loss is not None and epoch % 5 == 0:
            ax_loss.clear()
            ax_loss.plot(train_losses, label='Train', color='blue')
            ax_loss.plot(val_losses, label='Val', color='orange')
            ax_loss.set_xlabel('Epoch')
            ax_loss.set_ylabel('Loss')
            ax_loss.set_title(f'Fold {fold + 1} Training Curves')
            ax_loss.legend()
            ax_loss.set_yscale('log')
            plt.pause(0.01)
        
        if early_stopping.early_stop:
            print(f"  EarlyStopping 触发于 Epoch {epoch + 1}")
            break
    
    # 加载最佳权重
    early_stopping.load_best(model)
    
    # 最终验证
    final_val_loss, val_preds_scaled = evaluate(model, val_loader, DEVICE)
    print(f"  最终验证损失(标准化): {final_val_loss:.4f}")
    
    # 反标准化预测值
    val_preds = scaler.inverse_transform(val_preds_scaled)
    
    # 保存权重和 scaler
    weight_path = os.path.join(OUTPUT_DIR, f"fold_{fold}.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'scaler_mean': scaler.mean_,
        'scaler_std': scaler.std_
    }, weight_path)
    print(f"  权重已保存: {weight_path}")
    
    # 清理
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return val_preds, train_losses, val_losses


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """计算 R² 和 Spearman 相关系数（处理 NaN）"""
    metrics = {}
    
    for i, col in enumerate(TARGET_COLS):
        mask = ~np.isnan(y_true[:, i])
        if mask.sum() < 2:
            metrics[col] = {'r2': np.nan, 'spearman': np.nan, 'n_samples': 0}
            continue
        
        y_t = y_true[mask, i]
        y_p = y_pred[mask, i]
        
        r2 = r2_score(y_t, y_p)
        spearman, _ = spearmanr(y_t, y_p)
        
        metrics[col] = {'r2': r2, 'spearman': spearman, 'n_samples': int(mask.sum())}
    
    return metrics


def plot_training_summary(all_train_losses, all_val_losses, save_path):
    """绘制训练曲线汇总图"""
    fig, axes = plt.subplots(1, N_FOLDS, figsize=(4 * N_FOLDS, 4))
    
    for fold, (train_losses, val_losses) in enumerate(zip(all_train_losses, all_val_losses)):
        ax = axes[fold] if N_FOLDS > 1 else axes
        ax.plot(train_losses, label='Train', color='blue')
        ax.plot(val_losses, label='Val', color='orange')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(f'Fold {fold + 1}')
        ax.legend()
        ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练曲线已保存: {save_path}")


def plot_metrics_summary(metrics, save_path):
    """绘制指标汇总图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # R² 柱状图
    r2_values = [metrics[col]['r2'] for col in TARGET_COLS]
    colors = ['green' if v > 0.5 else 'orange' if v > 0 else 'red' for v in r2_values]
    axes[0].bar(TARGET_COLS, r2_values, color=colors)
    axes[0].axhline(y=0.5, color='gray', linestyle='--', label='Good threshold')
    axes[0].set_xlabel('Target')
    axes[0].set_ylabel('R²')
    axes[0].set_title('R² Score by Target')
    axes[0].set_ylim(-0.5, 1.0)
    
    # Spearman 柱状图
    spearman_values = [metrics[col]['spearman'] for col in TARGET_COLS]
    colors = ['green' if abs(v) > 0.5 else 'orange' if abs(v) > 0.3 else 'red' for v in spearman_values]
    axes[1].bar(TARGET_COLS, spearman_values, color=colors)
    axes[1].axhline(y=0.5, color='gray', linestyle='--')
    axes[1].set_xlabel('Target')
    axes[1].set_ylabel('Spearman ρ')
    axes[1].set_title('Spearman Correlation by Target')
    axes[1].set_ylim(-1.0, 1.0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"指标汇总已保存: {save_path}")


def plot_predictions(y_true, y_pred, save_path):
    """绘制预测值 vs 真实值散点图"""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for i, col in enumerate(TARGET_COLS):
        mask = ~np.isnan(y_true[:, i])
        if mask.sum() == 0:
            continue
        
        ax = axes[i]
        ax.scatter(y_true[mask, i], y_pred[mask, i], alpha=0.3, s=5)
        
        # 添加对角线
        lims = [
            min(y_true[mask, i].min(), y_pred[mask, i].min()),
            max(y_true[mask, i].max(), y_pred[mask, i].max())
        ]
        ax.plot(lims, lims, 'r--', alpha=0.8)
        
        ax.set_xlabel(f'True {col}')
        ax.set_ylabel(f'Predicted {col}')
        ax.set_title(f'{col} (n={mask.sum()})')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"预测散点图已保存: {save_path}")


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print(f"设备: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载数据和配置
    X, y = load_data(DATA_PATH)
    config = load_config(CONFIG_PATH)
    
    # 初始化 OOF 数组
    oof_preds = np.zeros_like(y, dtype=np.float32)
    all_train_losses = []
    all_val_losses = []
    
    # 创建实时可视化图表
    plt.ion()
    fig_live, ax_live = plt.subplots(figsize=(8, 5))
    
    # 5 折交叉验证
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        # 对目标进行标准化（仅在训练集上 fit）
        scaler = NaNStandardScaler()
        y_train_scaled = scaler.fit_transform(y_train)
        y_val_scaled = scaler.transform(y_val)
        
        print(f"\n目标标准化统计 (Fold {fold + 1}):")
        for i, col in enumerate(TARGET_COLS):
            print(f"  {col}: mean={scaler.mean_[i]:.4f}, std={scaler.std_[i]:.4f}")
        
        val_preds, train_losses, val_losses = train_fold(
            fold, X_train, y_train_scaled, X_val, y_val_scaled, 
            config, scaler=scaler, ax_loss=ax_live
        )
        
        # 记录 OOF 预测（已反标准化）
        oof_preds[val_idx] = val_preds
        all_train_losses.append(train_losses)
        all_val_losses.append(val_losses)
    
    plt.ioff()
    plt.close(fig_live)
    
    # 保存 OOF 结果
    oof_results = {
        'oof_preds': oof_preds,
        'y_true': y,
        'target_cols': TARGET_COLS
    }
    oof_path = os.path.join(OUTPUT_DIR, "oof_results.pkl")
    with open(oof_path, 'wb') as f:
        pickle.dump(oof_results, f)
    print(f"\nOOF 结果已保存: {oof_path}")
    
    # 计算并打印指标
    print("\n" + "=" * 60)
    print("最终评估指标")
    print("=" * 60)
    
    metrics = calculate_metrics(y, oof_preds)
    
    print(f"\n{'Target':<10} {'R²':>10} {'Spearman':>12} {'Samples':>10}")
    print("-" * 45)
    for col in TARGET_COLS:
        m = metrics[col]
        print(f"{col:<10} {m['r2']:>10.4f} {m['spearman']:>12.4f} {m['n_samples']:>10}")
    
    # 计算整体平均 (仅非 NaN)
    avg_r2 = np.nanmean([metrics[col]['r2'] for col in TARGET_COLS])
    avg_spearman = np.nanmean([metrics[col]['spearman'] for col in TARGET_COLS])
    print("-" * 45)
    print(f"{'Average':<10} {avg_r2:>10.4f} {avg_spearman:>12.4f}")
    
    # 绘制图表
    plot_training_summary(
        all_train_losses, all_val_losses,
        os.path.join(OUTPUT_DIR, "training_curves.png")
    )
    plot_metrics_summary(metrics, os.path.join(OUTPUT_DIR, "metrics_summary.png"))
    plot_predictions(y, oof_preds, os.path.join(OUTPUT_DIR, "predictions_scatter.png"))
    
    print("\n训练完成!")


if __name__ == "__main__":
    main()
