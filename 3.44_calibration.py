"""
3.44_calibration.py: 等值回归校准与提交生成

使用 IsotonicRegression 校准 OOF 预测值，修正系统误差
对测试集进行 5 折模型集成推理，生成最终提交文件
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Kaggle 路径兼容
sys.path.insert(0, "/kaggle/working")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else ".")

from model_arch import PolymerMultiTaskNet

# ============== 配置 ==============
DATA_PATH = "/kaggle/input/fused-data/fused_train_data_v2.pkl"
OOF_PATH = "/kaggle/working/oof_results.pkl"
CONFIG_PATH = "best_config.json"
WEIGHTS_DIR = "/kaggle/working"
OUTPUT_DIR = "/kaggle/working"

# 测试集路径
# 如果有已处理的测试集特征 pkl，使用此路径：
TEST_FEATURES_PATH = "/kaggle/input/fused-data/fused_test_data.pkl"
# 原始测试集 CSV（仅含 SMILES）：
TEST_CSV_PATH = "/kaggle/input/neurips-open-polymer-prediction-2025/test.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FOLDS = 5
BATCH_SIZE = 256

# 目标列名
TARGET_COLS = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


def load_oof_results(oof_path: str) -> dict:
    """加载 OOF 结果"""
    print(f"加载 OOF 结果: {oof_path}")
    with open(oof_path, 'rb') as f:
        oof_results = pickle.load(f)
    
    print(f"OOF 预测形状: {oof_results['oof_preds'].shape}")
    print(f"真实标签形状: {oof_results['y_true'].shape}")
    return oof_results


def load_config(config_path: str) -> dict:
    """加载模型配置"""
    with open(config_path, 'r') as f:
        config = json.load(f)
    print(f"模型配置: {config}")
    return config


def train_calibrators(oof_preds: np.ndarray, y_true: np.ndarray) -> dict:
    """
    训练等值回归校准器
    
    Args:
        oof_preds: OOF 预测值 [n_samples, 5]
        y_true: 真实标签 [n_samples, 5]
    
    Returns:
        calibrators: {target_name: IsotonicRegression}
    """
    print("\n" + "=" * 50)
    print("训练等值回归校准器")
    print("=" * 50)
    
    calibrators = {}
    
    for i, col in enumerate(TARGET_COLS):
        # 只使用非 NaN 样本
        mask = ~np.isnan(y_true[:, i])
        n_samples = mask.sum()
        
        if n_samples < 10:
            print(f"  {col}: 样本不足 ({n_samples})，跳过校准")
            calibrators[col] = None
            continue
        
        y_t = y_true[mask, i]
        y_p = oof_preds[mask, i]
        
        # 训练前 R²
        r2_before = r2_score(y_t, y_p)
        
        # 训练等值回归
        ir = IsotonicRegression(out_of_bounds='clip')
        ir.fit(y_p, y_t)
        
        # 校准后 R²
        y_calibrated = ir.predict(y_p)
        r2_after = r2_score(y_t, y_calibrated)
        
        calibrators[col] = ir
        
        print(f"  {col}: R² {r2_before:.4f} → {r2_after:.4f} (n={n_samples})")
    
    return calibrators


def plot_calibration_curves(oof_preds, y_true, calibrators, save_path):
    """绘制校准曲线"""
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    
    for i, col in enumerate(TARGET_COLS):
        mask = ~np.isnan(y_true[:, i])
        if mask.sum() == 0:
            continue
        
        y_t = y_true[mask, i]
        y_p = oof_preds[mask, i]
        
        # 校准前散点图
        ax1 = axes[0, i]
        ax1.scatter(y_t, y_p, alpha=0.3, s=3)
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax1.plot(lims, lims, 'r--', alpha=0.8)
        ax1.set_xlabel(f'True {col}')
        ax1.set_ylabel('Predicted')
        ax1.set_title(f'{col} - Before Calibration')
        
        # 校准后散点图
        ax2 = axes[1, i]
        if calibrators[col] is not None:
            y_cal = calibrators[col].predict(y_p)
            ax2.scatter(y_t, y_cal, alpha=0.3, s=3, color='green')
            ax2.plot(lims, lims, 'r--', alpha=0.8)
            ax2.set_xlabel(f'True {col}')
            ax2.set_ylabel('Calibrated')
            ax2.set_title(f'{col} - After Calibration')
        else:
            ax2.text(0.5, 0.5, 'No Calibration', ha='center', va='center', transform=ax2.transAxes)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"校准曲线已保存: {save_path}")


def load_model(config: dict, weight_path: str):
    """加载单折模型"""
    model = PolymerMultiTaskNet(
        hidden_dim=config["hidden_dim"],
        num_residual_blocks=config["num_blocks"]
    ).to(DEVICE)
    
    checkpoint = torch.load(weight_path, map_location=DEVICE)
    
    # 兼容新旧格式
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        scaler_mean = checkpoint.get('scaler_mean', None)
        scaler_std = checkpoint.get('scaler_std', None)
    else:
        model.load_state_dict(checkpoint)
        scaler_mean = None
        scaler_std = None
    
    model.eval()
    return model, scaler_mean, scaler_std


def predict_with_model(model, X: np.ndarray, scaler_mean=None, scaler_std=None) -> np.ndarray:
    """使用单个模型进行预测"""
    dataset = TensorDataset(torch.tensor(X, dtype=torch.float32))
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    all_preds = []
    
    with torch.no_grad():
        for (X_batch,) in dataloader:
            X_batch = X_batch.to(DEVICE)
            y_pred = model(X_batch)
            all_preds.append(y_pred.cpu().numpy())
    
    preds = np.vstack(all_preds)
    
    # 反标准化
    if scaler_mean is not None and scaler_std is not None:
        preds = preds * scaler_std + scaler_mean
    
    return preds


def ensemble_predict(X: np.ndarray, config: dict, weights_dir: str) -> np.ndarray:
    """5 折模型集成预测"""
    print("\n" + "=" * 50)
    print("5 折模型集成推理")
    print("=" * 50)
    
    all_fold_preds = []
    
    for fold in range(N_FOLDS):
        weight_path = os.path.join(weights_dir, f"fold_{fold}.pth")
        print(f"  加载 Fold {fold + 1}: {weight_path}")
        
        model, scaler_mean, scaler_std = load_model(config, weight_path)
        fold_preds = predict_with_model(model, X, scaler_mean, scaler_std)
        all_fold_preds.append(fold_preds)
        
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # 取平均
    ensemble_preds = np.mean(all_fold_preds, axis=0)
    print(f"  集成预测形状: {ensemble_preds.shape}")
    
    return ensemble_preds


def apply_calibration(preds: np.ndarray, calibrators: dict) -> np.ndarray:
    """应用校准"""
    calibrated = preds.copy()
    
    for i, col in enumerate(TARGET_COLS):
        if calibrators[col] is not None:
            calibrated[:, i] = calibrators[col].predict(preds[:, i])
    
    return calibrated


def load_test_features():
    """
    加载测试集特征
    
    优先加载已处理的 pkl 特征文件
    如果不存在，则提示用户需要先对测试集进行特征提取
    """
    print("\n" + "=" * 50)
    print("加载测试集")
    print("=" * 50)
    
    # 尝试加载已处理的特征 pkl
    if os.path.exists(TEST_FEATURES_PATH):
        print(f"从 {TEST_FEATURES_PATH} 加载测试集特征")
        data = pd.read_pickle(TEST_FEATURES_PATH)
        
        if isinstance(data, dict):
            X_test = np.array(data['features'], dtype=np.float32)
            test_ids = data.get('ids', np.arange(len(X_test)))
        elif isinstance(data, pd.DataFrame):
            feature_cols = [col for col in data.columns if col not in TARGET_COLS + ['SMILES', 'id']]
            X_test = data[feature_cols].values.astype(np.float32)
            test_ids = data['id'].values if 'id' in data.columns else np.arange(len(X_test))
        else:
            raise ValueError(f"不支持的数据格式: {type(data)}")
        
        print(f"测试集形状: {X_test.shape}")
        return X_test, test_ids
    
    # 如果只有原始 CSV
    elif os.path.exists(TEST_CSV_PATH):
        print(f"⚠️ 发现原始测试集: {TEST_CSV_PATH}")
        test_df = pd.read_csv(TEST_CSV_PATH)
        print(f"测试集样本数: {len(test_df)}")
        print(f"测试集列: {list(test_df.columns)}")
        
        print("\n⚠️ 测试集只包含 SMILES，需要先进行特征提取！")
        print("请运行特征融合脚本，将测试集 SMILES 转换为 2777 维特征后再运行此脚本。")
        print(f"预期输出: {TEST_FEATURES_PATH}")
        
        return None, test_df['id'].values if 'id' in test_df.columns else None
    
    else:
        print(f"❌ 找不到测试集文件:")
        print(f"  - {TEST_FEATURES_PATH}")
        print(f"  - {TEST_CSV_PATH}")
        return None, None


def generate_submission(test_ids, predictions: np.ndarray, save_path: str):
    """生成提交文件"""
    print("\n" + "=" * 50)
    print("生成提交文件")
    print("=" * 50)
    
    submission = pd.DataFrame({
        'id': test_ids,
        'Tg': predictions[:, 0],
        'FFV': predictions[:, 1],
        'Tc': predictions[:, 2],
        'Density': predictions[:, 3],
        'Rg': predictions[:, 4]
    })
    
    submission.to_csv(save_path, index=False)
    print(f"提交文件已保存: {save_path}")
    print(f"提交文件形状: {submission.shape}")
    print(f"\n预览:\n{submission.head()}")
    
    return submission


def main():
    """主函数"""
    print(f"设备: {DEVICE}")
    
    # 1. 加载 OOF 结果
    oof_results = load_oof_results(OOF_PATH)
    oof_preds = oof_results['oof_preds']
    y_true = oof_results['y_true']
    
    # 2. 加载模型配置
    config = load_config(CONFIG_PATH)
    
    # 3. 训练校准器
    calibrators = train_calibrators(oof_preds, y_true)
    
    # 保存校准器
    calibrators_path = os.path.join(OUTPUT_DIR, "calibrators.pkl")
    with open(calibrators_path, 'wb') as f:
        pickle.dump(calibrators, f)
    print(f"\n校准器已保存: {calibrators_path}")
    
    # 4. 绘制校准曲线
    plot_calibration_curves(
        oof_preds, y_true, calibrators,
        os.path.join(OUTPUT_DIR, "calibration_curves.png")
    )
    
    # 5. 评估校准效果 (在 OOF 上)
    print("\n" + "=" * 50)
    print("校准前后对比 (OOF)")
    print("=" * 50)
    
    oof_calibrated = apply_calibration(oof_preds, calibrators)
    
    print(f"\n{'Target':<10} {'R² Before':>12} {'R² After':>12} {'Δ':>8}")
    print("-" * 45)
    
    for i, col in enumerate(TARGET_COLS):
        mask = ~np.isnan(y_true[:, i])
        if mask.sum() < 2:
            continue
        
        r2_before = r2_score(y_true[mask, i], oof_preds[mask, i])
        r2_after = r2_score(y_true[mask, i], oof_calibrated[mask, i])
        delta = r2_after - r2_before
        
        print(f"{col:<10} {r2_before:>12.4f} {r2_after:>12.4f} {delta:>+8.4f}")
    
    # 6. 加载测试集并推理
    X_test, test_ids = load_test_features()
    
    if X_test is not None:
        # 集成预测
        test_preds = ensemble_predict(X_test, config, WEIGHTS_DIR)
        
        # 应用校准
        test_preds_calibrated = apply_calibration(test_preds, calibrators)
        
        # 生成提交文件
        submission = generate_submission(
            test_ids, test_preds_calibrated,
            os.path.join(OUTPUT_DIR, "submission.csv")
        )
    else:
        print("\n⚠️ 无法加载测试集，跳过推理步骤")
        print("请设置正确的 TEST_DATA_PATH 后重新运行")
    
    print("\n" + "=" * 50)
    print("校准与提交完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
