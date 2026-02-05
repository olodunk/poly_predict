"""
3.42_search_optuna.py: Optuna 超参数搜索脚本

使用贝叶斯优化搜索最佳的学习率、隐藏层维度和残差块数量
验证策略: 3-Fold 交叉验证
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import KFold
import optuna
from optuna.trial import Trial

# 确保可以导入 model_arch (Kaggle Notebook 兼容)
# 方法1: 如果 model_arch.py 在 /kaggle/working/ 目录下
sys.path.insert(0, "/kaggle/working")
# 方法2: 如果 model_arch.py 在当前目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else ".")

# 导入模型
from model_arch import PolymerMultiTaskNet, masked_mse_loss

# ============== 配置 ==============
# Kaggle 路径
DATA_PATH = "/kaggle/input/fused-data/fused_train_data_v2.pkl"
OUTPUT_PATH = "best_config.json"

# 训练配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRIALS = 50          # Optuna 搜索次数
N_FOLDS = 3            # 交叉验证折数
EPOCHS_PER_TRIAL = 5   # 每个 trial 的快速训练轮数
BATCH_SIZE = 256
RANDOM_SEED = 42

# 目标列名
TARGET_COLS = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


def load_data(data_path: str):
    """
    加载数据并转换为 float32 以优化内存
    """
    print(f"正在加载数据: {data_path}")
    data = pd.read_pickle(data_path)
    
    # 提取特征和标签
    # 假设 pkl 文件包含 'features' 和 'targets' 或者直接是 DataFrame
    if isinstance(data, dict):
        X = np.array(data['features'], dtype=np.float32)
        y = np.array(data['targets'], dtype=np.float32)
    elif isinstance(data, pd.DataFrame):
        # 假设最后 5 列是目标，其余是特征
        feature_cols = [col for col in data.columns if col not in TARGET_COLS and col != 'SMILES' and col != 'id']
        X = data[feature_cols].values.astype(np.float32)
        y = data[TARGET_COLS].values.astype(np.float32)
    else:
        raise ValueError(f"不支持的数据格式: {type(data)}")
    
    print(f"特征形状: {X.shape}, 标签形状: {y.shape}")
    print(f"内存占用: X={X.nbytes / 1e6:.1f}MB, y={y.nbytes / 1e6:.1f}MB")
    
    return X, y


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
    """评估模型"""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            
            y_pred = model(X_batch)
            loss = masked_mse_loss(y_pred, y_batch)
            
            total_loss += loss.item()
            n_batches += 1
    
    return total_loss / max(n_batches, 1)


def train_and_evaluate(
    X_train, y_train, X_val, y_val,
    lr: float, hidden_dim: int, num_blocks: int,
    epochs: int = EPOCHS_PER_TRIAL
):
    """
    训练模型并返回验证损失
    """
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
        hidden_dim=hidden_dim,
        num_residual_blocks=num_blocks
    ).to(DEVICE)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    
    # 快速训练
    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE)
    
    # 验证
    val_loss = evaluate(model, val_loader, DEVICE)
    
    # 清理模型
    del model, optimizer, train_loader, val_loader
    
    return val_loss


def objective(trial: Trial, X: np.ndarray, y: np.ndarray) -> float:
    """
    Optuna 优化目标函数
    
    Args:
        trial: Optuna trial 对象
        X: 特征数据
        y: 标签数据
    
    Returns:
        平均验证 MSE (越小越好)
    """
    # 采样超参数
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    hidden_dim = trial.suggest_categorical("hidden_dim", [128, 256, 512])
    num_blocks = trial.suggest_int("num_blocks", 2, 5)
    
    print(f"\nTrial {trial.number}: lr={lr:.6f}, hidden_dim={hidden_dim}, num_blocks={num_blocks}")
    
    # 3-Fold 交叉验证
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    fold_losses = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        val_loss = train_and_evaluate(
            X_train, y_train, X_val, y_val,
            lr=lr, hidden_dim=hidden_dim, num_blocks=num_blocks
        )
        
        fold_losses.append(val_loss)
        print(f"  Fold {fold + 1}/{N_FOLDS}: val_loss={val_loss:.4f}")
    
    # 清理 GPU 显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    mean_loss = np.mean(fold_losses)
    print(f"  平均验证损失: {mean_loss:.4f}")
    
    return mean_loss


def main():
    """主函数"""
    # 设置随机种子
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    print(f"设备: {DEVICE}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载数据
    X, y = load_data(DATA_PATH)
    
    # 创建 Optuna Study
    study = optuna.create_study(
        direction="minimize",
        study_name="polymer_multitask_hpo",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED)
    )
    
    # 运行优化
    print(f"\n开始 Optuna 搜索 (共 {N_TRIALS} 次试验)...")
    study.optimize(
        lambda trial: objective(trial, X, y),
        n_trials=N_TRIALS,
        show_progress_bar=True
    )
    
    # 输出结果
    print("\n" + "=" * 50)
    print("搜索完成!")
    print(f"最佳试验编号: {study.best_trial.number}")
    print(f"最佳验证损失: {study.best_value:.4f}")
    print(f"最佳参数: {study.best_params}")
    
    # 保存最佳配置
    best_config = {
        "lr": study.best_params["lr"],
        "hidden_dim": study.best_params["hidden_dim"],
        "num_blocks": study.best_params["num_blocks"],
        "best_val_loss": study.best_value,
        "n_trials": N_TRIALS,
        "n_folds": N_FOLDS
    }
    
    with open(OUTPUT_PATH, "w") as f:
        json.dump(best_config, f, indent=2)
    
    print(f"\n最佳配置已保存至: {OUTPUT_PATH}")
    
    # 显示前 5 个最佳试验
    print("\n前 5 个最佳试验:")
    trials_df = study.trials_dataframe()
    trials_df = trials_df.sort_values("value").head(5)
    print(trials_df[["number", "value", "params_lr", "params_hidden_dim", "params_num_blocks"]])


if __name__ == "__main__":
    main()
