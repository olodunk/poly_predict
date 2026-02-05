"""
Uni-Mol 3D Feature Extraction Script

关键设计：
1. 推理循环只生成 Uni-Mol 特征 (维度 512)，直接存入独立的 (87967, 512) 数组
2. 严禁在推理循环中触碰 modern_bert_embeddings.npy
3. 推理完成后保存 unimol_feat.npy
4. 拼接阶段单独加载 BERT 特征并用 original_index 对齐切片
"""

import os
import pickle
import glob
import numpy as np
import torch
from tqdm import tqdm
from unimol_tools import UniMolRepr


def find_model_weight(search_dir):
    """自动匹配目录下唯一的 .pt 文件"""
    pt_files = glob.glob(os.path.join(search_dir, "*.pt"))
    if not pt_files:
        pt_files = glob.glob(os.path.join(search_dir, "**", "*.pt"), recursive=True)
    
    if len(pt_files) == 1:
        return pt_files[0]
    elif len(pt_files) > 1:
        for f in pt_files:
            if "checkpoint" in f.lower():
                return f
        return pt_files[0]
    else:
        raise FileNotFoundError(f"在 {search_dir} 中未找到 .pt 权重文件")


def main():
    # ========== 路径配置 ==========
    BASE_DIR = r"c:\Users\Dennis\Desktop\Poly"
    CONF_FILE = os.path.join(BASE_DIR, "conformations.pkl")
    BERT_FILE = os.path.join(BASE_DIR, "modern_bert_embeddings.npy")
    VENV_DIR = os.path.join(BASE_DIR, ".venv")
    UNIMOL_OUTPUT = os.path.join(BASE_DIR, "unimol_feat.npy")
    FINAL_OUTPUT = os.path.join(BASE_DIR, "final_combined_features.npy")
    
    print("=" * 60)
    print("Uni-Mol Feature Extraction (RTX 5080 Extreme Mode)")
    print("=" * 60)

    # ========== 阶段1: 加载 3D 构象 ==========
    if not os.path.exists(CONF_FILE):
        raise FileNotFoundError(f"未找到 3D 构象文件: {CONF_FILE}")
    
    with open(CONF_FILE, 'rb') as f:
        conformations = pickle.load(f)
    print(f"[OK] Loaded 3D conformations: {len(conformations)} entries")

    # 提取所有有效条目及其 original_index
    # pkl 的键格式为 "index_{i}"，i 就是 BERT 矩阵的原始行号
    sorted_keys = sorted(conformations.keys(), key=lambda x: int(x.split('_')[1]))
    
    # 收集有效数据
    valid_entries = []
    original_indices = []  # 对应 BERT 矩阵的行号
    
    for key in sorted_keys:
        entry = conformations[key]
        if entry is not None:
            original_idx = int(key.split('_')[1])
            valid_entries.append({
                'atoms': entry['atoms'],
                'coordinates': entry['coordinates']
            })
            original_indices.append(original_idx)
    
    num_unimol_samples = len(valid_entries)
    original_indices = np.array(original_indices, dtype=np.int64)
    
    print(f"[OK] Valid entries for Uni-Mol: {num_unimol_samples}")
    print(f"[OK] Original index range: {original_indices.min()} - {original_indices.max()}")

    # ========== 阶段2: Uni-Mol 推理 (不触碰 BERT) ==========
    # 使用默认预训练模型（512维输出）
    print("[OK] Using default Uni-Mol pretrained weights")
    
    unimol_engine = UniMolRepr(
        data_type='molecule',
        remove_hs=False,
        device='cuda'
    )

    BATCH_SIZE = 1024
    # 创建独立的 Uni-Mol 特征数组 (87967, 512)
    unimol_features = np.zeros((num_unimol_samples, 512), dtype=np.float32)
    
    print(f"\n开始 Uni-Mol 推理，共 {num_unimol_samples} 条...")
    
    with torch.cuda.amp.autocast():
        for start_idx in tqdm(range(0, num_unimol_samples, BATCH_SIZE), desc="Uni-Mol Inference"):
            end_idx = min(start_idx + BATCH_SIZE, num_unimol_samples)
            batch_data = valid_entries[start_idx:end_idx]
            
            try:
                dict_batch = {
                    'atoms': [mol['atoms'] for mol in batch_data],
                    'coordinates': [mol['coordinates'] for mol in batch_data]
                }
                outputs = unimol_engine.get_repr(dict_batch, return_atomic_reprs=False)
                batch_repr = np.array(outputs)
                
                # 直接按顺序存入，不使用 BERT 索引
                unimol_features[start_idx:end_idx] = batch_repr
                
            except Exception as e:
                print(f"\n[Error] Batch {start_idx}-{end_idx} failed: {e}")

    # 保存 Uni-Mol 特征
    np.save(UNIMOL_OUTPUT, unimol_features)
    print(f"\n[OK] Saved Uni-Mol features: {unimol_features.shape}")
    print(f"     File: {UNIMOL_OUTPUT}")

    # 保存 original_indices 供后续使用
    np.save(os.path.join(BASE_DIR, "unimol_original_indices.npy"), original_indices)
    print(f"[OK] Saved original indices: {original_indices.shape}")

    # ========== 阶段3: 拼接特征 (单独加载 BERT) ==========
    print("\n" + "=" * 60)
    print("Feature Concatenation Phase")
    print("=" * 60)
    
    # 加载 BERT 特征
    bert_all = np.load(BERT_FILE)
    print(f"[OK] Loaded BERT features: {bert_all.shape}")
    
    # 使用 original_indices 切片 BERT 矩阵
    bert_sliced = bert_all[original_indices]
    print(f"[OK] Sliced BERT features: {bert_sliced.shape}")
    
    # 确认行数一致
    assert unimol_features.shape[0] == bert_sliced.shape[0], \
        f"Shape mismatch: Uni-Mol {unimol_features.shape[0]} vs BERT {bert_sliced.shape[0]}"
    
    # 拼接 (512 + 768 = 1280)
    final_matrix = np.concatenate([unimol_features, bert_sliced], axis=1)
    
    # 保存与校验
    if final_matrix.shape == (num_unimol_samples, 1280):
        np.save(FINAL_OUTPUT, final_matrix)
        print(f"\n[SUCCESS]")
        print(f"  Final matrix shape: {final_matrix.shape}")
        print(f"  Saved to: {FINAL_OUTPUT}")
        print(f"  Uni-Mol features: 512-dim")
        print(f"  ModernBERT features: 768-dim")
        print(f"  Combined depth: 1280-dim")
    else:
        print(f"\n[ERROR] Shape mismatch: {final_matrix.shape} (Expected ({num_unimol_samples}, 1280))")


if __name__ == "__main__":
    main()
