"""
predict_private.py - 对 private.csv 进行预测

流程：
1. 读取 private.csv 的 SMILES
2. 生成 3D 构象 + Uni-Mol 特征
3. 生成 2D Morgan + 1D RDKit 特征
4. 融合特征并标准化
5. 5 模型集成推理
6. 逆标准化 + Isotonic 校准
7. 输出 private_submission.csv
"""

import os
import pickle
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from sklearn.preprocessing import StandardScaler

# 导入模型架构
from model_arch import PolymerMultiTaskNet

warnings.filterwarnings('ignore')


# ============================================================
# 配置
# ============================================================
BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
PRIVATE_CSV = os.path.join(BASE_DIR, "private.csv")
SCALER_X_FILE = os.path.join(BASE_DIR, "scaler_x.pkl")
SCALER_Y_FILE = os.path.join(BASE_DIR, "scaler_y.pkl")
ISOTONIC_FILE = os.path.join(BASE_DIR, "isotonic_calibrators.pkl")
CONFIG_FILE = os.path.join(BASE_DIR, "best_config.json")
OUTPUT_FILE = os.path.join(BASE_DIR, "private_submission.csv")

N_FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_NAMES = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']


# ============================================================
# 特征提取函数
# ============================================================
def extract_morgan_fp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """提取 Morgan 指纹"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(n_bits, dtype=np.float32)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)
    except:
        return np.zeros(n_bits, dtype=np.float32)


def extract_rdkit_descriptors(smiles: str) -> np.ndarray:
    """提取 RDKit 描述符"""
    desc_names = [desc[0] for desc in Descriptors.descList]
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.full(len(desc_names), np.nan, dtype=np.float32)
        values = []
        for name, func in Descriptors.descList:
            try:
                val = func(mol)
                values.append(float(val) if val is not None else np.nan)
            except:
                values.append(np.nan)
        return np.array(values, dtype=np.float32)
    except:
        return np.full(len(desc_names), np.nan, dtype=np.float32)


def extract_unimol_features(smiles_list: list) -> np.ndarray:
    """提取 Uni-Mol 512D 特征"""
    try:
        from unimol_tools import UniMolRepr
        
        # 初始化 Uni-Mol
        clf = UniMolRepr(data_type='molecule', remove_hs=False)
        
        # 批量提取
        reprs = clf.get_repr(smiles_list, return_atomic_reprs=False)
        features = np.array(reprs['cls_repr'], dtype=np.float32)
        
        return features
    except Exception as e:
        print(f"Uni-Mol 提取失败: {e}")
        print("使用零向量替代...")
        return np.zeros((len(smiles_list), 512), dtype=np.float32)


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("Private 数据集预测")
    print("=" * 60)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"设备: {DEVICE}")
    
    # 读取数据
    print("\n[1/7] 读取 private.csv...")
    df = pd.read_csv(PRIVATE_CSV)
    smiles_list = df['SMILES'].tolist()
    print(f"      样本数: {len(smiles_list)}")
    
    # 预处理：将星号(*)替换为碘原子(I)，避免构象生成失败
    print("      预处理: 将 * 替换为 I...")
    smiles_list = [smi.replace('*', 'I') for smi in smiles_list]
    
    # 提取 3D 特征 (Uni-Mol)
    print("\n[2/7] 提取 Uni-Mol 3D 特征...")
    features_3d = extract_unimol_features(smiles_list)
    print(f"      3D 特征形状: {features_3d.shape}")
    
    # 提取 2D 特征 (Morgan FP)
    print("\n[3/7] 提取 Morgan 2D 特征...")
    features_2d = []
    for smi in tqdm(smiles_list, desc="Morgan FP"):
        features_2d.append(extract_morgan_fp(smi))
    features_2d = np.array(features_2d, dtype=np.float32)
    print(f"      2D 特征形状: {features_2d.shape}")
    
    # 提取 1D 特征 (RDKit Descriptors)
    print("\n[4/7] 提取 RDKit 1D 特征...")
    features_1d = []
    for smi in tqdm(smiles_list, desc="RDKit Desc"):
        features_1d.append(extract_rdkit_descriptors(smi))
    features_1d = np.array(features_1d, dtype=np.float32)
    
    # 处理 NaN 和 Inf
    features_1d = np.nan_to_num(features_1d, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"      1D 特征形状: {features_1d.shape}")
    
    # 融合特征
    print("\n[5/7] 融合特征...")
    features = np.hstack([features_3d, features_2d, features_1d])
    print(f"      融合特征形状: {features.shape}")
    
    # 加载 Scaler 并标准化 1D 部分
    print("\n[6/7] 标准化...")
    with open(SCALER_X_FILE, 'rb') as f:
        scaler_x = pickle.load(f)
    with open(SCALER_Y_FILE, 'rb') as f:
        scaler_y = pickle.load(f)
    
    # 标准化 1D 特征 (后 217 维 -> 实际是 features_1d.shape[1] 维)
    n_1d = features_1d.shape[1]
    features[:, -n_1d:] = scaler_x.transform(features[:, -n_1d:])
    print("      1D 特征标准化完成")
    
    # 加载配置和模型推理
    print("\n[7/7] 模型推理...")
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)
    
    X_test = torch.FloatTensor(features).to(DEVICE)
    all_preds = []
    
    for fold in range(N_FOLDS):
        model_path = os.path.join(BASE_DIR, f"fold_{fold}.pth")
        
        model = PolymerMultiTaskNet(
            input_dim=features.shape[1],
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
        print(f"      Fold {fold}: 完成")
    
    # 平均预测
    pred_mean = np.mean(all_preds, axis=0)
    
    # 逆标准化
    pred_raw = np.zeros_like(pred_mean)
    for col in range(pred_mean.shape[1]):
        pred_raw[:, col] = pred_mean[:, col] * scaler_y.scale_[col] + scaler_y.mean_[col]
    
    # 处理可能的 NaN 值（用列均值填充）
    for col in range(pred_raw.shape[1]):
        nan_mask = np.isnan(pred_raw[:, col])
        if nan_mask.any():
            col_mean = np.nanmean(pred_raw[:, col])
            pred_raw[nan_mask, col] = col_mean
            print(f"      警告: 列 {TARGET_NAMES[col]} 有 {nan_mask.sum()} 个 NaN，已用均值填充")
    
    # Isotonic 校准
    print("\nIsotonic 校准...")
    with open(ISOTONIC_FILE, 'rb') as f:
        calibrators = pickle.load(f)
    
    pred_calibrated = pred_raw.copy()
    for i, name in enumerate(TARGET_NAMES):
        if calibrators[name] is not None:
            pred_calibrated[:, i] = calibrators[name].predict(pred_raw[:, i])
            print(f"      {name}: 校准完成")
    
    # 生成 submission
    print("\n生成 private_submission.csv...")
    submission = df[['SMILES']].copy()
    for i, name in enumerate(TARGET_NAMES):
        submission[name] = pred_calibrated[:, i]
    
    submission.to_csv(OUTPUT_FILE, index=False)
    print(f"      已保存: {OUTPUT_FILE}")
    
    # ========== 与真实值对比评估 ==========
    print("\n" + "=" * 60)
    print("与 Private 真实值对比评估")
    print("=" * 60)
    
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    from scipy.stats import spearmanr
    
    print(f"{'属性':<10} {'R²':<12} {'Spearman':<12} {'MSE':<12} {'MAE':<12} {'有效样本'}")
    print("-" * 70)
    
    eval_results = {}
    for i, name in enumerate(TARGET_NAMES):
        true_vals = df[name].values
        pred_vals = pred_calibrated[:, i]
        
        # 找到有效样本（真实值非 NaN）
        valid_mask = ~np.isnan(true_vals)
        n_valid = valid_mask.sum()
        
        if n_valid > 10:
            y_true = true_vals[valid_mask]
            y_pred = pred_vals[valid_mask]
            
            r2 = r2_score(y_true, y_pred)
            spearman_corr, _ = spearmanr(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            
            eval_results[name] = {
                'r2': r2, 'spearman': spearman_corr, 
                'mse': mse, 'mae': mae, 'n_valid': n_valid
            }
            
            print(f"{name:<10} {r2:<12.4f} {spearman_corr:<12.4f} {mse:<12.4f} {mae:<12.4f} {n_valid}")
        else:
            print(f"{name:<10} {'N/A':<12} {'N/A':<12} {'N/A':<12} {'N/A':<12} {n_valid}")
    
    print("-" * 70)
    
    # 计算平均 R²
    r2_values = [v['r2'] for v in eval_results.values()]
    if r2_values:
        avg_r2 = np.mean(r2_values)
        print(f"{'平均 R²':<10} {avg_r2:<12.4f}")
    
    # 保存评估结果
    eval_output = os.path.join(BASE_DIR, "private_eval_results.pkl")
    with open(eval_output, 'wb') as f:
        pickle.dump(eval_results, f)
    print(f"\n评估结果已保存: {eval_output}")
    
    # ========== Open Polymer 2025 比赛评分 (wMAE) ==========
    print("\n" + "=" * 60)
    print("Open Polymer 2025 比赛评分 (wMAE)")
    print("=" * 60)
    
    # 权重配置：FFV 权重约为其他属性的 10 倍
    # 根据比赛规则：Tg=1, FFV=10, Tc=1, Density=1, Rg=1
    WEIGHTS = {
        'Tg': 1.0,
        'FFV': 10.0,  # FFV 权重是其他的 10 倍
        'Tc': 1.0,
        'Density': 1.0,
        'Rg': 1.0
    }
    
    weighted_mae_sum = 0.0
    total_weight = 0.0
    
    print(f"\n{'属性':<10} {'权重':<8} {'MAE':<12} {'加权MAE':<12} {'样本数'}")
    print("-" * 55)
    
    for name in TARGET_NAMES:
        if name in eval_results:
            mae = eval_results[name]['mae']
            weight = WEIGHTS[name]
            weighted_mae = mae * weight
            n_valid = eval_results[name]['n_valid']
            
            weighted_mae_sum += weighted_mae
            total_weight += weight
            
            print(f"{name:<10} {weight:<8.1f} {mae:<12.6f} {weighted_mae:<12.6f} {n_valid}")
    
    print("-" * 55)
    
    # 计算最终 wMAE 分数
    if total_weight > 0:
        final_wmae = weighted_mae_sum / total_weight
        print(f"\n{'总计权重':<10} {total_weight:<8.1f}")
        print(f"{'加权MAE和':<10} {weighted_mae_sum:<12.6f}")
        print("\n" + "=" * 60)
        print(f"★ 最终 wMAE 分数: {final_wmae:.6f}")
        print("=" * 60)
        print(f"(参考: 第一名 = 0.07536)")
        
        # 保存到评估结果
        eval_results['wmae_score'] = final_wmae
        eval_results['weights'] = WEIGHTS
        with open(eval_output, 'wb') as f:
            pickle.dump(eval_results, f)
    
    # 打印预测统计
    print("\n" + "=" * 60)
    print("预测统计")
    print("=" * 60)
    print(f"{'属性':<10} {'最小值':<12} {'最大值':<12} {'均值':<12} {'标准差':<12}")
    print("-" * 60)
    for i, name in enumerate(TARGET_NAMES):
        pred = pred_calibrated[:, i]
        print(f"{name:<10} {np.min(pred):<12.4f} {np.max(pred):<12.4f} {np.mean(pred):<12.4f} {np.std(pred):<12.4f}")
    
    print("\n" + "=" * 60)
    print("预测完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
