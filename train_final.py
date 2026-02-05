"""
train_final.py - 五折全量训练与 Scaler 持久化

核心设计：
1. 双重标准化：1D 特征 + 目标属性
2. 5-Fold CV 训练，每折保存模型权重
3. 生成 OOF 预测并逆标准化还原物理量纲
4. 评估 R² 和 Spearman 相关系数

输入：
    - fused_train_data_v2.pkl
    - best_config.json

输出：
    - scaler_x.pkl, scaler_y.pkl
    - fold_0.pth ~ fold_4.pth
    - oof_predictions.npy
    - oof_results_raw.pkl
"""

import os
import json
import pickle
import warnings
from datetime import datetime
from typing import Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
from tqdm import tqdm

# 导入模型架构
from model_arch import PolymerMultiTaskNet, masked_mse_loss

warnings.filterwarnings('ignore')


# ============================================================
# 配置常量
# ============================================================
BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
DATA_FILE = os.path.join(BASE_DIR, "fused_train_data_v2.pkl")
CONFIG_FILE = os.path.join(BASE_DIR, "best_config.json")

# 输出文件
OUTPUT_SCALER_X = os.path.join(BASE_DIR, "scaler_x.pkl")
OUTPUT_SCALER_Y = os.path.join(BASE_DIR, "scaler_y.pkl")
OUTPUT_OOF = os.path.join(BASE_DIR, "oof_predictions.npy")
OUTPUT_OOF_RAW = os.path.join(BASE_DIR, "oof_results_raw.pkl")

# 训练配置
BATCH_SIZE = 1024
NUM_EPOCHS = 100
PATIENCE = 10
N_FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_NAMES = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


# ============================================================
# 数据加载与双重标准化
# ============================================================
def load_and_preprocess_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, StandardScaler]:
    """
    加载数据并进行双重标准化
    
    Returns:
        features: 标准化后的特征
        targets_scaled: 标准化后的目标
        targets_original: 原始目标（用于最后评估）
        scaler_x: 1D 特征标准化器
        scaler_y: 目标属性标准化器
    """
    print("[1/3] 加载数据...")
    with open(DATA_FILE, 'rb') as f:
        data = pickle.load(f)
    
    features = data['features'].astype(np.float32)
    targets = data['targets'].astype(np.float32)
    targets_original = targets.copy()
    
    print(f"      特征形状: {features.shape}")
    print(f"      目标形状: {targets.shape}")
    
    # ========== 1D 特征标准化（后 217 维）==========
    print("\n[2/3] 1D 特征标准化...")
    scaler_x = StandardScaler()
    
    # 检查是否已经标准化过
    if 'scalers' in data and '1d_scaler' in data['scalers']:
        print("      (1D 特征已在融合阶段标准化，跳过)")
        scaler_x = data['scalers']['1d_scaler']
    else:
        features[:, 2560:] = scaler_x.fit_transform(features[:, 2560:])
        print("      1D 特征标准化完成")
    
    # ========== 目标属性标准化 ==========
    print("\n[3/3] 目标属性标准化...")
    scaler_y = StandardScaler()
    
    # 处理 NaN：只对非 NaN 值 fit
    targets_for_fit = targets.copy()
    for col in range(targets.shape[1]):
        col_data = targets[:, col]
        valid_mask = ~np.isnan(col_data)
        if valid_mask.sum() > 0:
            col_mean = np.nanmean(col_data)
            targets_for_fit[~valid_mask, col] = col_mean
    
    # Fit scaler
    scaler_y.fit(targets_for_fit)
    
    # Transform（保留 NaN 位置）
    targets_scaled = targets.copy()
    for col in range(targets.shape[1]):
        valid_mask = ~np.isnan(targets[:, col])
        if valid_mask.sum() > 0:
            targets_scaled[valid_mask, col] = (
                (targets[valid_mask, col] - scaler_y.mean_[col]) 
                / scaler_y.scale_[col]
            )
    
    print("      目标属性标准化完成")
    print(f"      均值: {scaler_y.mean_}")
    print(f"      标准差: {scaler_y.scale_}")
    
    return features, targets_scaled, targets_original, scaler_x, scaler_y


# ============================================================
# 训练函数
# ============================================================
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device
) -> float:
    """单个 epoch 训练"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)
        
        optimizer.zero_grad()
        
        with torch.cuda.amp.autocast():
            outputs = model(batch_x)
            loss = masked_mse_loss(outputs, batch_y)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Tuple[float, np.ndarray]:
    """评估验证集，返回损失和预测值"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_preds = []
    
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            with torch.cuda.amp.autocast():
                outputs = model(batch_x)
                loss = masked_mse_loss(outputs, batch_y)
            
            total_loss += loss.item()
            num_batches += 1
            all_preds.append(outputs.cpu().numpy())
    
    return total_loss / num_batches, np.vstack(all_preds)


# ============================================================
# 五折训练
# ============================================================
def train_kfold(
    features: np.ndarray,
    targets: np.ndarray,
    config: Dict
) -> np.ndarray:
    """
    五折交叉验证训练
    
    Returns:
        oof_predictions: (N, 5) OOF 预测（标准化空间）
    """
    n_samples = len(features)
    oof_predictions = np.full((n_samples, 5), np.nan, dtype=np.float32)
    
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(features)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{N_FOLDS}")
        print(f"{'='*60}")
        print(f"  训练集: {len(train_idx)} 样本")
        print(f"  验证集: {len(val_idx)} 样本")
        
        # 准备数据
        X_train = torch.FloatTensor(features[train_idx])
        y_train = torch.FloatTensor(targets[train_idx])
        X_val = torch.FloatTensor(features[val_idx])
        y_val = torch.FloatTensor(targets[val_idx])
        
        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)
        
        train_loader = DataLoader(
            train_dataset, 
            batch_size=BATCH_SIZE, 
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=BATCH_SIZE, 
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        # 创建模型
        model = PolymerMultiTaskNet(
            input_dim=2777,
            hidden_dim=config['hidden_dim'],
            num_blocks=4,
            num_tasks=5,
            dropout=config['dropout']
        ).to(DEVICE)
        
        optimizer = torch.optim.AdamW(
            model.parameters(), 
            lr=config['lr'], 
            weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3
        )
        amp_scaler = torch.cuda.amp.GradScaler()
        
        # 训练循环
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0
        
        for epoch in range(NUM_EPOCHS):
            train_loss = train_one_epoch(model, train_loader, optimizer, amp_scaler, DEVICE)
            val_loss, val_preds = evaluate(model, val_loader, DEVICE)
            
            scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
            
            if patience_counter >= PATIENCE:
                print(f"  Early stopping at epoch {epoch + 1}")
                break
        
        # 加载最佳模型并生成 OOF 预测
        model.load_state_dict(best_model_state)
        _, oof_fold = evaluate(model, val_loader, DEVICE)
        oof_predictions[val_idx] = oof_fold
        
        # 保存模型权重
        model_path = os.path.join(BASE_DIR, f"fold_{fold}.pth")
        torch.save(best_model_state, model_path)
        print(f"  模型已保存: {model_path}")
        print(f"  最佳验证损失: {best_val_loss:.4f}")
    
    return oof_predictions


# ============================================================
# 评估函数
# ============================================================
def evaluate_oof(
    oof_predictions: np.ndarray,
    targets_original: np.ndarray,
    scaler_y: StandardScaler
) -> Dict:
    """
    评估 OOF 预测性能
    
    Args:
        oof_predictions: 标准化空间的 OOF 预测
        targets_original: 原始物理量纲的目标
        scaler_y: 目标标准化器
        
    Returns:
        评估结果字典
    """
    # 逆标准化 OOF 预测
    oof_raw = np.full_like(oof_predictions, np.nan)
    for col in range(oof_predictions.shape[1]):
        valid_mask = ~np.isnan(oof_predictions[:, col])
        if valid_mask.sum() > 0:
            oof_raw[valid_mask, col] = (
                oof_predictions[valid_mask, col] * scaler_y.scale_[col] 
                + scaler_y.mean_[col]
            )
    
    results = {
        'oof_predictions_scaled': oof_predictions,
        'oof_predictions_raw': oof_raw,
        'targets_original': targets_original,
        'r2_scores': {},
        'spearman_scores': {},
        'mse_scores': {}
    }
    
    print("\n" + "=" * 60)
    print("OOF 评估结果（物理量纲）")
    print("=" * 60)
    print(f"{'属性':<10} {'R²':<12} {'Spearman':<12} {'MSE':<12} {'有效样本'}")
    print("-" * 60)
    
    for i, name in enumerate(TARGET_NAMES):
        # 有效样本掩码
        valid_mask = ~np.isnan(targets_original[:, i]) & ~np.isnan(oof_raw[:, i])
        n_valid = valid_mask.sum()
        
        if n_valid > 10:
            y_true = targets_original[valid_mask, i]
            y_pred = oof_raw[valid_mask, i]
            
            r2 = r2_score(y_true, y_pred)
            spearman_corr, _ = spearmanr(y_true, y_pred)
            mse = np.mean((y_true - y_pred) ** 2)
            
            results['r2_scores'][name] = r2
            results['spearman_scores'][name] = spearman_corr
            results['mse_scores'][name] = mse
            
            print(f"{name:<10} {r2:<12.4f} {spearman_corr:<12.4f} {mse:<12.4f} {n_valid}")
        else:
            print(f"{name:<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} {n_valid}")
    
    print("-" * 60)
    
    # 计算平均 R²
    r2_values = [v for v in results['r2_scores'].values() if not np.isnan(v)]
    if r2_values:
        avg_r2 = np.mean(r2_values)
        print(f"{'平均 R²':<10} {avg_r2:<12.4f}")
    
    return results


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("五折全量训练 (5-Fold CV)")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"设备: {DEVICE}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载配置
    print("\n加载最佳配置...")
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)
    print(f"  lr: {config['lr']}")
    print(f"  hidden_dim: {config['hidden_dim']}")
    print(f"  dropout: {config['dropout']}")
    
    # 加载数据
    features, targets_scaled, targets_original, scaler_x, scaler_y = load_and_preprocess_data()
    
    # 保存 Scaler
    print("\n保存 Scaler...")
    with open(OUTPUT_SCALER_X, 'wb') as f:
        pickle.dump(scaler_x, f)
    with open(OUTPUT_SCALER_Y, 'wb') as f:
        pickle.dump(scaler_y, f)
    print(f"  {OUTPUT_SCALER_X}")
    print(f"  {OUTPUT_SCALER_Y}")
    
    # 五折训练
    oof_predictions = train_kfold(features, targets_scaled, config)
    
    # 保存 OOF 预测
    np.save(OUTPUT_OOF, oof_predictions)
    print(f"\nOOF 预测已保存: {OUTPUT_OOF}")
    
    # 评估并保存结果
    results = evaluate_oof(oof_predictions, targets_original, scaler_y)
    
    with open(OUTPUT_OOF_RAW, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n完整结果已保存: {OUTPUT_OOF_RAW}")
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
