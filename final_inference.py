"""
final_inference.py - 集成推理与等值回归校准

核心设计：
1. 用 OOF 结果训练 5 个 IsotonicRegression 校准器
2. 测试集 1D 特征标准化 → 5 模型推理 → 平均
3. scaler_y.inverse_transform 还原物理量纲
4. IsotonicRegression 最终校准
5. 生成 submission.csv + 预测分布直方图

输入：
    - oof_results_raw.pkl
    - fused_test_data.pkl
    - scaler_x.pkl, scaler_y.pkl
    - fold_0.pth ~ fold_4.pth

输出：
    - isotonic_calibrators.pkl
    - submission.csv
    - prediction_histograms.png
"""

import os
import pickle
import warnings
from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from tqdm import tqdm

# 导入模型架构
from model_arch import PolymerMultiTaskNet

warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# 配置常量
# ============================================================
BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
OOF_FILE = os.path.join(BASE_DIR, "oof_results_raw.pkl")
TEST_FILE = os.path.join(BASE_DIR, "fused_test_data.pkl")
SCALER_X_FILE = os.path.join(BASE_DIR, "scaler_x.pkl")
SCALER_Y_FILE = os.path.join(BASE_DIR, "scaler_y.pkl")
CONFIG_FILE = os.path.join(BASE_DIR, "best_config.json")

# 输出文件
OUTPUT_ISOTONIC = os.path.join(BASE_DIR, "isotonic_calibrators.pkl")
OUTPUT_SUBMISSION = os.path.join(BASE_DIR, "submission.csv")
OUTPUT_HISTOGRAM = os.path.join(BASE_DIR, "prediction_histograms.png")

N_FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TARGET_NAMES = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


# ============================================================
# 加载数据
# ============================================================
def load_oof_results() -> Dict:
    """加载 OOF 结果"""
    print("[1/6] 加载 OOF 结果...")
    with open(OOF_FILE, 'rb') as f:
        oof_data = pickle.load(f)
    print(f"      OOF 预测形状: {oof_data['oof_predictions_raw'].shape}")
    return oof_data


def load_test_data() -> Dict:
    """加载测试集"""
    print("\n[2/6] 加载测试集...")
    with open(TEST_FILE, 'rb') as f:
        test_data = pickle.load(f)
    print(f"      测试集形状: {test_data['features'].shape}")
    print(f"      测试集 ID 数: {len(test_data['ids'])}")
    return test_data


def load_scalers():
    """加载标准化器"""
    print("\n[3/6] 加载标准化器...")
    with open(SCALER_X_FILE, 'rb') as f:
        scaler_x = pickle.load(f)
    with open(SCALER_Y_FILE, 'rb') as f:
        scaler_y = pickle.load(f)
    print("      scaler_x, scaler_y 加载完成")
    return scaler_x, scaler_y


def load_config() -> Dict:
    """加载配置"""
    import json
    with open(CONFIG_FILE, 'r') as f:
        return json.load(f)


# ============================================================
# 训练等值回归校准器
# ============================================================
def train_isotonic_calibrators(oof_data: Dict) -> Dict[str, IsotonicRegression]:
    """
    为每个属性训练 IsotonicRegression 校准器
    
    Args:
        oof_data: OOF 结果字典
        
    Returns:
        {属性名: IsotonicRegression} 字典
    """
    print("\n[4/6] 训练 Isotonic 校准器...")
    
    oof_pred = oof_data['oof_predictions_raw']
    oof_true = oof_data['targets_original']
    
    calibrators = {}
    
    for i, name in enumerate(TARGET_NAMES):
        # 有效样本掩码
        valid_mask = ~np.isnan(oof_true[:, i]) & ~np.isnan(oof_pred[:, i])
        n_valid = valid_mask.sum()
        
        if n_valid > 10:
            iso = IsotonicRegression(out_of_bounds='clip')
            iso.fit(oof_pred[valid_mask, i], oof_true[valid_mask, i])
            calibrators[name] = iso
            print(f"      {name}: 训练完成 ({n_valid} 样本)")
        else:
            calibrators[name] = None
            print(f"      {name}: 样本不足，跳过 ({n_valid} 样本)")
    
    return calibrators


# ============================================================
# 测试集推理
# ============================================================
def inference_test_set(
    test_features: np.ndarray,
    scaler_x,
    scaler_y,
    config: Dict
) -> np.ndarray:
    """
    五模型集成推理
    
    Args:
        test_features: 测试集特征
        scaler_x: 1D 特征标准化器
        scaler_y: 目标标准化器
        config: 模型配置
        
    Returns:
        预测值（物理量纲）
    """
    print("\n[5/6] 测试集推理...")
    
    # 1D 特征标准化（检查是否已标准化）
    # 由于 prepare_test_features.py 已经用训练集的 scaler 标准化过，这里跳过
    # 但如果需要重新标准化，可以取消注释下面的代码
    # test_features = test_features.copy()
    # test_features[:, 2560:] = scaler_x.transform(test_features[:, 2560:])
    
    # 转换为 Tensor
    X_test = torch.FloatTensor(test_features).to(DEVICE)
    
    # 五模型集成
    all_preds = []
    
    for fold in range(N_FOLDS):
        model_path = os.path.join(BASE_DIR, f"fold_{fold}.pth")
        
        model = PolymerMultiTaskNet(
            input_dim=2777,
            hidden_dim=config['hidden_dim'],
            num_blocks=4,
            num_tasks=5,
            dropout=config['dropout']
        ).to(DEVICE)
        
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.eval()
        
        with torch.no_grad():
            with torch.cuda.amp.autocast():
                pred = model(X_test)
        
        all_preds.append(pred.cpu().numpy())
        print(f"      Fold {fold}: 推理完成")
    
    # 平均预测（标准化空间）
    pred_mean_scaled = np.mean(all_preds, axis=0)
    print(f"      集成预测形状: {pred_mean_scaled.shape}")
    
    # 逆标准化（还原物理量纲）
    pred_raw = np.zeros_like(pred_mean_scaled)
    for col in range(pred_mean_scaled.shape[1]):
        pred_raw[:, col] = (
            pred_mean_scaled[:, col] * scaler_y.scale_[col] 
            + scaler_y.mean_[col]
        )
    
    print("      逆标准化完成")
    
    return pred_raw


# ============================================================
# 可视化
# ============================================================
def plot_prediction_histograms(predictions: np.ndarray, output_path: str):
    """绘制预测值分布直方图"""
    print("\n绘制预测分布直方图...")
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, name in enumerate(TARGET_NAMES):
        ax = axes[i]
        data = predictions[:, i]
        
        ax.hist(data, bins=30, color='steelblue', edgecolor='white', alpha=0.7)
        ax.axvline(np.mean(data), color='red', linestyle='--', label=f'均值: {np.mean(data):.3f}')
        ax.set_title(f'{name} 预测分布', fontsize=12)
        ax.set_xlabel('预测值')
        ax.set_ylabel('频数')
        ax.legend()
        
        # 添加统计信息
        stats_text = f'Min: {np.min(data):.3f}\nMax: {np.max(data):.3f}\nStd: {np.std(data):.3f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 隐藏多余的子图
    axes[5].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"      已保存: {output_path}")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("集成推理与等值回归校准")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"设备: {DEVICE}")
    
    # 加载数据
    oof_data = load_oof_results()
    test_data = load_test_data()
    scaler_x, scaler_y = load_scalers()
    config = load_config()
    
    # 训练 Isotonic 校准器
    calibrators = train_isotonic_calibrators(oof_data)
    
    # 保存校准器
    with open(OUTPUT_ISOTONIC, 'wb') as f:
        pickle.dump(calibrators, f)
    print(f"\n      校准器已保存: {OUTPUT_ISOTONIC}")
    
    # 测试集推理
    test_features = test_data['features'].astype(np.float32)
    test_ids = test_data['ids']
    
    predictions_raw = inference_test_set(test_features, scaler_x, scaler_y, config)
    
    # Isotonic 校准
    print("\n[6/6] Isotonic 校准...")
    predictions_calibrated = predictions_raw.copy()
    
    for i, name in enumerate(TARGET_NAMES):
        if calibrators[name] is not None:
            predictions_calibrated[:, i] = calibrators[name].predict(predictions_raw[:, i])
            print(f"      {name}: 校准完成")
        else:
            print(f"      {name}: 无校准器，保留原值")
    
    # 生成 submission
    print("\n生成 submission...")
    submission = pd.DataFrame({
        'id': test_ids
    })
    
    for i, name in enumerate(TARGET_NAMES):
        submission[name] = predictions_calibrated[:, i]
    
    submission.to_csv(OUTPUT_SUBMISSION, index=False)
    print(f"      已保存: {OUTPUT_SUBMISSION}")
    print(f"\n预览 submission:")
    print(submission.to_string(index=False))
    
    # 可视化
    plot_prediction_histograms(predictions_calibrated, OUTPUT_HISTOGRAM)
    
    # 打印预测统计
    print("\n" + "=" * 60)
    print("预测统计")
    print("=" * 60)
    print(f"{'属性':<10} {'最小值':<12} {'最大值':<12} {'均值':<12} {'标准差':<12}")
    print("-" * 60)
    for i, name in enumerate(TARGET_NAMES):
        pred = predictions_calibrated[:, i]
        print(f"{name:<10} {np.min(pred):<12.4f} {np.max(pred):<12.4f} {np.mean(pred):<12.4f} {np.std(pred):<12.4f}")
    
    print("\n" + "=" * 60)
    print("推理完成！")
    print("=" * 60)
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
