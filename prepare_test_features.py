"""
prepare_test_features.py - 测试集特征处理管道

为 test.csv 生成与训练集一致的三路融合特征 (3D + 2D + 1D)

输入：
    - test.csv: 包含 id 和 SMILES
    - fused_train_data_v2.pkl: 训练集结果（用于获取 1d_scaler）

输出：
    - test_conformations.pkl: 3D 构象
    - test_unimol_features.pkl: Uni-Mol 512D 特征
    - fused_test_data.pkl: 融合特征 (N, 2777)
"""

import os
import pickle
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# RDKit 导入
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdFingerprintGenerator
from rdkit import RDLogger

# 静默 RDKit 警告
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')


# ============================================================
# 配置常量
# ============================================================
BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
TEST_CSV = os.path.join(BASE_DIR, "test.csv")
TRAIN_FUSED_FILE = os.path.join(BASE_DIR, "fused_train_data_v2.pkl")
OUTPUT_CONF = os.path.join(BASE_DIR, "test_conformations.pkl")
OUTPUT_UNIMOL = os.path.join(BASE_DIR, "test_unimol_features.pkl")
OUTPUT_FUSED = os.path.join(BASE_DIR, "fused_test_data.pkl")

# 特征维度配置
MORGAN_RADIUS = 2
MORGAN_BITS = 2048


# ============================================================
# 3D 构象生成
# ============================================================
def generate_3d_conformation(smiles: str, num_confs: int = 1) -> Optional[Dict]:
    """
    为单个 SMILES 生成 3D 构象
    
    Returns:
        {'atoms': List[str], 'coordinates': np.ndarray} 或 None
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # 添加氢原子
        mol = Chem.AddHs(mol)
        
        # 使用 ETKDGv3 嵌入
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.numThreads = 0
        
        result = AllChem.EmbedMolecule(mol, params)
        if result == -1:
            # 尝试使用随机坐标
            AllChem.EmbedMolecule(mol, useRandomCoords=True)
        
        # MMFF 优化
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        except:
            pass
        
        # 提取原子和坐标
        conf = mol.GetConformer()
        atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])
        
        return {
            'atoms': atoms,
            'coordinates': coords
        }
    except Exception as e:
        print(f"[Warning] Failed to generate 3D: {str(e)[:50]}")
        return None


# ============================================================
# Uni-Mol 特征提取
# ============================================================
def extract_unimol_features(conformations: Dict[int, Dict]) -> Dict[int, np.ndarray]:
    """
    使用 Uni-Mol 提取 3D 特征
    """
    print("\n[Uni-Mol] Loading model...")
    
    try:
        from unimol_tools import UniMolRepr
        
        unimol_engine = UniMolRepr(
            data_type='molecule',
            remove_hs=False,
            device='cuda'
        )
        
        features = {}
        
        for idx, conf in tqdm(conformations.items(), desc="Uni-Mol Inference"):
            try:
                dict_batch = {
                    'atoms': [conf['atoms']],
                    'coordinates': [conf['coordinates']]
                }
                outputs = unimol_engine.get_repr(dict_batch, return_atomic_reprs=False)
                features[idx] = np.array(outputs[0], dtype=np.float32)
            except Exception as e:
                print(f"[Warning] Uni-Mol failed for idx {idx}: {str(e)[:50]}")
                features[idx] = np.zeros(512, dtype=np.float32)
        
        return features
    
    except ImportError:
        print("[Warning] unimol_tools not available, using zero vectors")
        return {idx: np.zeros(512, dtype=np.float32) for idx in conformations.keys()}


# ============================================================
# 2D/1D 特征提取
# ============================================================
def get_all_rdkit_descriptors() -> List[Tuple[str, callable]]:
    """获取 RDKit 所有可用的分子描述符"""
    return [(name, func) for name, func in Descriptors.descList]


def extract_morgan_fingerprint(mol) -> Optional[np.ndarray]:
    """提取 Morgan 指纹"""
    if mol is None:
        return None
    try:
        generator = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
        fp = generator.GetFingerprintAsNumPy(mol)
        return fp.astype(np.float32)
    except:
        return None


def extract_rdkit_descriptors(mol) -> Optional[np.ndarray]:
    """提取 RDKit 物化描述符"""
    if mol is None:
        return None
    
    descriptor_list = get_all_rdkit_descriptors()
    values = []
    
    for name, func in descriptor_list:
        try:
            val = func(mol)
            if val is None or np.isnan(val) or np.isinf(val):
                val = 0.0
            values.append(float(val))
        except:
            values.append(0.0)
    
    return np.array(values, dtype=np.float32)


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("Test Set Feature Preparation Pipeline")
    print("=" * 60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # ========== 1. 加载数据 ==========
    print("\n[1/6] Loading test.csv...")
    df = pd.read_csv(TEST_CSV)
    print(f"      Samples: {len(df)}")
    print(f"      Columns: {list(df.columns)}")
    
    # 加载训练集结果（获取 scaler）
    print("\n[2/6] Loading training scaler...")
    with open(TRAIN_FUSED_FILE, 'rb') as f:
        train_data = pickle.load(f)
    
    scaler_1d = train_data['scalers'].get('1d_scaler')
    feature_info = train_data['feature_info']
    print(f"      Feature info: {feature_info}")
    
    # ========== 2. 生成 3D 构象 ==========
    print("\n[3/6] Generating 3D conformations...")
    conformations = {}
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="3D Generation"):
        smiles = row['SMILES']
        conf = generate_3d_conformation(smiles)
        if conf is not None:
            conformations[idx] = conf
        else:
            print(f"      [Failed] idx={idx}")
    
    print(f"      Success: {len(conformations)}/{len(df)}")
    
    # 保存构象
    with open(OUTPUT_CONF, 'wb') as f:
        pickle.dump(conformations, f)
    print(f"      Saved: {OUTPUT_CONF}")
    
    # ========== 3. Uni-Mol 推理 ==========
    print("\n[4/6] Extracting Uni-Mol features...")
    unimol_features = extract_unimol_features(conformations)
    
    with open(OUTPUT_UNIMOL, 'wb') as f:
        pickle.dump(unimol_features, f)
    print(f"      Saved: {OUTPUT_UNIMOL}")
    
    # ========== 4. 2D/1D 特征提取 ==========
    print("\n[5/6] Extracting 2D & 1D features...")
    
    features_3d = []
    features_2d = []
    features_1d = []
    valid_ids = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="2D/1D Features"):
        smiles = row['SMILES']
        mol = Chem.MolFromSmiles(smiles)
        
        # 3D 特征
        if idx in unimol_features:
            f3d = unimol_features[idx]
        else:
            f3d = np.zeros(512, dtype=np.float32)
        
        # 2D 特征
        f2d = extract_morgan_fingerprint(mol)
        if f2d is None:
            f2d = np.zeros(MORGAN_BITS, dtype=np.float32)
        
        # 1D 特征
        f1d = extract_rdkit_descriptors(mol)
        if f1d is None:
            f1d = np.zeros(len(get_all_rdkit_descriptors()), dtype=np.float32)
        
        features_3d.append(f3d)
        features_2d.append(f2d)
        features_1d.append(f1d)
        valid_ids.append(row['id'])
    
    # 转换为数组
    features_3d = np.stack(features_3d, axis=0)
    features_2d = np.stack(features_2d, axis=0)
    features_1d = np.stack(features_1d, axis=0)
    
    print(f"      3D shape: {features_3d.shape}")
    print(f"      2D shape: {features_2d.shape}")
    print(f"      1D shape: {features_1d.shape}")
    
    # ========== 5. 1D 描述符标准化 ==========
    print("\n[6/6] Applying 1D scaler (from training set)...")
    
    # 清理 inf 和超大值
    features_1d = np.nan_to_num(features_1d, nan=0.0, posinf=0.0, neginf=0.0)
    max_val = np.finfo(np.float32).max / 10
    features_1d = np.clip(features_1d, -max_val, max_val)
    
    # 使用训练集的 scaler 进行 transform
    if scaler_1d is not None:
        features_1d = scaler_1d.transform(features_1d).astype(np.float32)
        print("      1D descriptors scaled using training scaler")
    else:
        print("      [Warning] No scaler found, using raw values")
    
    # ========== 6. 拼接特征 ==========
    features_combined = np.concatenate([features_3d, features_2d, features_1d], axis=1)
    
    print("\n" + "=" * 60)
    print("FUSION COMPLETE")
    print("=" * 60)
    print(f"  Combined shape: {features_combined.shape}")
    print(f"  Expected: ({len(df)}, 2777)")
    print(f"  Dtype: {features_combined.dtype}")
    
    # 保存结果
    output_data = {
        'features': features_combined,
        'ids': valid_ids,
        'feature_info': feature_info,
        'metadata': {
            'source': 'test.csv',
            'samples': len(valid_ids),
            'creation_time': datetime.now().isoformat()
        }
    }
    
    with open(OUTPUT_FUSED, 'wb') as f:
        pickle.dump(output_data, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    print(f"\n[OK] Saved: {OUTPUT_FUSED}")
    print(f"     File size: {os.path.getsize(OUTPUT_FUSED) / 1024:.1f} KB")
    
    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
