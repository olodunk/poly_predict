"""
fuse_features_v2.py - James Day 风格多模态高分子特征融合脚本

核心设计：
1. 三路并行特征提取：3D Uni-Mol (512d) + 2D Morgan (2048d) + 1D 物化描述符 (~209d)
2. 以 unimol_features_512d.pkl 的 Key 为基准进行严格索引对齐
3. 1D 描述符应用 StandardScaler 预处理
4. 标签保留 NaN，支持 Masked Loss 多任务回归
5. 使用 joblib 并行计算加速 RDKit 特征提取

输入：
    - unimol_features_512d.pkl: {index: ndarray(512,)}
    - augmented_train_data.csv: 包含 SMILES 和 5 个目标属性

输出：
    - fused_train_data_v2.pkl: 包含特征、标签、切片信息和缩放器
"""

import os
import pickle
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# RDKit 导入
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit import RDLogger

# 静默 RDKit 警告
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')


# ============================================================
# 配置常量
# ============================================================
BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
UNIMOL_FILE = os.path.join(BASE_DIR, "unimol_features_512d.pkl")
CSV_FILE = os.path.join(BASE_DIR, "augmented_train_data.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "fused_train_data_v2.pkl")

# 特征维度配置
MORGAN_RADIUS = 2
MORGAN_BITS = 2048

# 目标属性列
TARGET_COLUMNS = ['Tg', 'FFV', 'Tc', 'Density', 'Rg']

# 并行配置
N_JOBS = -1  # 使用所有 CPU 核心


# ============================================================
# 特征提取函数
# ============================================================
def get_all_rdkit_descriptors() -> List[Tuple[str, callable]]:
    """获取 RDKit 所有可用的分子描述符"""
    return [(name, func) for name, func in Descriptors.descList]


def extract_morgan_fingerprint(mol) -> Optional[np.ndarray]:
    """
    提取 Morgan 指纹 (ECFP4 风格)
    使用新的 MorganGenerator API
    
    Args:
        mol: RDKit Mol 对象
        
    Returns:
        numpy array (2048,) 或 None（如果失败）
    """
    if mol is None:
        return None
    try:
        from rdkit.Chem import rdFingerprintGenerator
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
        fp = generator.GetFingerprintAsNumPy(mol)
        return fp.astype(np.float32)
    except Exception:
        return None


def extract_rdkit_descriptors(mol, descriptor_list: List[Tuple]) -> Optional[np.ndarray]:
    """
    提取 RDKit 物化描述符
    
    Args:
        mol: RDKit Mol 对象
        descriptor_list: 描述符名称和函数的列表
        
    Returns:
        numpy array (~209,) 或 None（如果失败）
    """
    if mol is None:
        return None
    
    values = []
    for name, func in descriptor_list:
        try:
            val = func(mol)
            # 处理无穷大和 NaN
            if val is None or np.isnan(val) or np.isinf(val):
                val = 0.0
            values.append(float(val))
        except Exception:
            values.append(0.0)
    
    return np.array(values, dtype=np.float32)


def extract_single_molecule_features(
    smiles: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    单分子特征提取（用于并行计算）
    
    注意：描述符列表在函数内部获取，避免 Boost.Python 对象序列化问题
    
    Args:
        smiles: SMILES 字符串
        
    Returns:
        (morgan_fp, rdkit_desc) 元组，失败时返回 (None, None)
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    
    morgan_fp = extract_morgan_fingerprint(mol)
    
    # 在子进程内部获取描述符列表（避免序列化问题）
    descriptor_list = get_all_rdkit_descriptors()
    rdkit_desc = extract_rdkit_descriptors(mol, descriptor_list)
    
    if morgan_fp is None or rdkit_desc is None:
        return None, None
    
    return morgan_fp, rdkit_desc


# ============================================================
# 数据加载函数
# ============================================================
def load_unimol_features(filepath: str) -> Dict[int, np.ndarray]:
    """
    加载 Uni-Mol 3D 特征
    
    Args:
        filepath: pkl 文件路径
        
    Returns:
        {index: ndarray(512,)} 字典
    """
    print(f"[1/5] Loading Uni-Mol features: {os.path.basename(filepath)}")
    
    with open(filepath, 'rb') as f:
        unimol_data = pickle.load(f)
    
    # 验证数据格式
    sample_key = list(unimol_data.keys())[0]
    sample_value = unimol_data[sample_key]
    
    print(f"      Total entries: {len(unimol_data)}")
    print(f"      Key type: {type(sample_key).__name__}")
    print(f"      Value shape: {sample_value.shape}")
    
    return unimol_data


def load_csv_data(filepath: str) -> pd.DataFrame:
    """
    加载 CSV 数据
    
    Args:
        filepath: CSV 文件路径
        
    Returns:
        DataFrame
    """
    print(f"\n[2/5] Loading CSV data: {os.path.basename(filepath)}")
    
    df = pd.read_csv(filepath)
    print(f"      Total rows: {len(df)}")
    print(f"      Columns: {list(df.columns)}")
    
    return df


# ============================================================
# 核心融合逻辑
# ============================================================
def fuse_features(
    unimol_data: Dict[int, np.ndarray],
    df: pd.DataFrame,
    scale_descriptors: bool = True,
    scale_targets: bool = False,
    n_jobs: int = -1
) -> Dict:
    """
    执行三路特征融合
    
    Args:
        unimol_data: Uni-Mol 特征字典
        df: CSV DataFrame
        scale_descriptors: 是否对 1D 描述符进行标准化
        scale_targets: 是否对目标标签进行标准化
        n_jobs: 并行作业数
        
    Returns:
        包含融合数据的字典
    """
    # 获取 Uni-Mol 的有效索引（作为基准）
    valid_indices = sorted(unimol_data.keys())
    expected_count = len(valid_indices)
    
    print(f"\n[3/5] Aligning data by Uni-Mol indices...")
    print(f"      Uni-Mol reference count: {expected_count}")
    
    # 获取描述符列表
    descriptor_list = get_all_rdkit_descriptors()
    num_descriptors = len(descriptor_list)
    print(f"      RDKit descriptors available: {num_descriptors}")
    
    # 准备存储
    features_3d = []       # Uni-Mol 512d
    features_2d = []       # Morgan 2048d
    features_1d = []       # RDKit ~209d
    targets = []           # 5 个目标属性
    aligned_indices = []   # 成功对齐的索引
    failed_indices = []    # 失败的索引
    
    # 获取 SMILES 列名
    smiles_col = 'SMILES'
    if smiles_col not in df.columns:
        for col in df.columns:
            if col.lower() == 'smiles':
                smiles_col = col
                break
    
    # 并行提取 RDKit 特征
    print(f"\n[4/5] Extracting 2D & 1D features (parallel, n_jobs={n_jobs})...")
    
    # 为每个有效索引准备 SMILES
    smiles_for_extraction = []
    indices_for_extraction = []
    
    for idx in tqdm(valid_indices, desc="Preparing SMILES"):
        if idx < len(df):
            smiles = df.iloc[idx][smiles_col]
            smiles_for_extraction.append(smiles)
            indices_for_extraction.append(idx)
        else:
            failed_indices.append(idx)
    
    # 并行执行特征提取（使用 tqdm 进度回调）
    print(f"      Total molecules to process: {len(smiles_for_extraction)}")
    
    # 使用 tqdm 回调实现真正的进度显示
    from contextlib import contextmanager
    import joblib
    
    @contextmanager
    def tqdm_joblib(tqdm_object):
        """Context manager to patch joblib to report into tqdm progress bar"""
        class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
            def __call__(self, *args, **kwargs):
                tqdm_object.update(n=self.batch_size)
                return super().__call__(*args, **kwargs)
        
        old_batch_callback = joblib.parallel.BatchCompletionCallBack
        joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
        try:
            yield tqdm_object
        finally:
            joblib.parallel.BatchCompletionCallBack = old_batch_callback
            tqdm_object.close()
    
    with tqdm_joblib(tqdm(total=len(smiles_for_extraction), desc="Extracting features")) as pbar:
        results = Parallel(n_jobs=n_jobs, backend='loky')(
            delayed(extract_single_molecule_features)(smiles)
            for smiles in smiles_for_extraction
        )
    
    # 处理结果并对齐
    for idx, (morgan_fp, rdkit_desc) in zip(indices_for_extraction, results):
        if morgan_fp is None or rdkit_desc is None:
            failed_indices.append(idx)
            continue
        
        # 获取 3D 特征
        unimol_vec = unimol_data[idx]
        if not isinstance(unimol_vec, np.ndarray):
            unimol_vec = np.array(unimol_vec, dtype=np.float32)
        
        # 获取目标标签（保留 NaN）
        row_targets = []
        for target_col in TARGET_COLUMNS:
            if target_col in df.columns:
                val = df.iloc[idx][target_col]
                row_targets.append(float(val))  # NaN 会保留
            else:
                row_targets.append(np.nan)
        
        # 存储
        features_3d.append(unimol_vec.astype(np.float32))
        features_2d.append(morgan_fp)
        features_1d.append(rdkit_desc)
        targets.append(row_targets)
        aligned_indices.append(idx)
    
    # 转换为 numpy 数组
    features_3d = np.stack(features_3d, axis=0)  # (N, 512)
    features_2d = np.stack(features_2d, axis=0)  # (N, 2048)
    features_1d = np.stack(features_1d, axis=0)  # (N, ~209)
    targets = np.array(targets, dtype=np.float32)  # (N, 5)
    
    print(f"\n      Aligned samples: {len(aligned_indices)}")
    print(f"      Failed samples: {len(failed_indices)}")
    
    # ========== 断言验证 ==========
    assert len(aligned_indices) > 0, "No valid samples after alignment!"
    print(f"\n[ASSERTION] Final sample count: {len(aligned_indices)}")
    if len(aligned_indices) != expected_count:
        print(f"[WARNING] Expected {expected_count}, got {len(aligned_indices)}")
        print(f"          Difference: {expected_count - len(aligned_indices)} samples lost")
    
    # ========== James Day 预处理 ==========
    print(f"\n[5/5] Applying James Day preprocessing...")
    
    scalers = {}
    
    # 1D 描述符标准化
    if scale_descriptors:
        # 清理 inf 和超大值
        features_1d = np.nan_to_num(features_1d, nan=0.0, posinf=0.0, neginf=0.0)
        # 限制极端值范围（防止 float32 溢出）
        max_val = np.finfo(np.float32).max / 10
        features_1d = np.clip(features_1d, -max_val, max_val)
        
        scaler_1d = StandardScaler()
        features_1d = scaler_1d.fit_transform(features_1d).astype(np.float32)
        scalers['1d_scaler'] = scaler_1d
        print(f"      1D descriptors cleaned and scaled: mean≈0, std≈1")
    
    # 目标标签标准化（可选，处理 NaN）
    if scale_targets:
        scaler_target = StandardScaler()
        # 只对非 NaN 值进行 fit
        targets_for_fit = targets.copy()
        for i in range(targets.shape[1]):
            col_data = targets[:, i]
            valid_mask = ~np.isnan(col_data)
            if valid_mask.sum() > 0:
                col_mean = np.nanmean(col_data)
                col_std = np.nanstd(col_data)
                if col_std > 0:
                    targets_for_fit[valid_mask, i] = (col_data[valid_mask] - col_mean) / col_std
        targets = targets_for_fit
        scalers['target_scaler_info'] = {
            col: {'mean': np.nanmean(targets[:, i]), 'std': np.nanstd(targets[:, i])}
            for i, col in enumerate(TARGET_COLUMNS)
        }
        print(f"      Target labels scaled (NaN preserved)")
    
    # 拼接特征
    features_combined = np.concatenate([features_3d, features_2d, features_1d], axis=1)
    
    # 计算切片信息
    dim_3d = features_3d.shape[1]      # 512
    dim_2d = features_2d.shape[1]      # 2048
    dim_1d = features_1d.shape[1]      # ~209
    
    feature_info = {
        '3d': (0, dim_3d - 1),
        '2d': (dim_3d, dim_3d + dim_2d - 1),
        '1d': (dim_3d + dim_2d, dim_3d + dim_2d + dim_1d - 1)
    }
    
    print(f"\n" + "=" * 60)
    print("FUSION COMPLETE")
    print("=" * 60)
    print(f"  Combined features shape: {features_combined.shape}")
    print(f"  Targets shape: {targets.shape}")
    print(f"  Data type: {features_combined.dtype}")
    print(f"  Feature slices:")
    print(f"    3D (Uni-Mol):     [{feature_info['3d'][0]:4d}, {feature_info['3d'][1]:4d}] = {dim_3d} dims")
    print(f"    2D (Morgan FP):   [{feature_info['2d'][0]:4d}, {feature_info['2d'][1]:4d}] = {dim_2d} dims")
    print(f"    1D (RDKit Desc):  [{feature_info['1d'][0]:4d}, {feature_info['1d'][1]:4d}] = {dim_1d} dims")
    print(f"  Total dimensions: {features_combined.shape[1]}")
    
    # 统计目标属性的有效值
    print(f"\n  Target statistics (non-NaN counts):")
    for i, col in enumerate(TARGET_COLUMNS):
        valid_count = np.sum(~np.isnan(targets[:, i]))
        print(f"    {col}: {valid_count}/{len(targets)} ({100*valid_count/len(targets):.1f}%)")
    
    # 构建输出字典
    output_data = {
        'features': features_combined,
        'targets': targets,
        'target_names': TARGET_COLUMNS,
        'valid_indices': aligned_indices,
        'failed_indices': failed_indices,
        'feature_info': feature_info,
        'scalers': scalers,
        'metadata': {
            'total_samples': len(aligned_indices),
            'failed_samples': len(failed_indices),
            'feature_dims': {
                '3d': dim_3d,
                '2d': dim_2d,
                '1d': dim_1d,
                'total': features_combined.shape[1]
            },
            'descriptor_names': [name for name, _ in descriptor_list],
            'target_columns': TARGET_COLUMNS,
            'creation_time': datetime.now().isoformat(),
            'version': 'v2.0'
        }
    }
    
    return output_data


def save_fused_data(data: Dict, filepath: str):
    """保存融合数据"""
    print(f"\nSaving to: {filepath}")
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    file_size = os.path.getsize(filepath) / (1024 ** 2)
    print(f"[OK] Saved successfully: {file_size:.1f} MB")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("James Day Style Multi-Modal Feature Fusion v2.0")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # 加载数据
    unimol_data = load_unimol_features(UNIMOL_FILE)
    df = load_csv_data(CSV_FILE)
    
    # 执行融合
    fused_data = fuse_features(
        unimol_data=unimol_data,
        df=df,
        scale_descriptors=True,   # 1D 描述符标准化
        scale_targets=False,      # 标签保留原始值（NaN 保留）
        n_jobs=N_JOBS
    )
    
    # 保存结果
    save_fused_data(fused_data, OUTPUT_FILE)
    
    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
