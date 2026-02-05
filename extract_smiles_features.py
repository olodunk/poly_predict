"""
ModernBERT SMILES 特征提取脚本
使用 answerdotai/ModernBERT-base 提取 SMILES 字符串的 768 维特征向量

RTX 5080 CUDA 优化版本
"""

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel


def check_cuda():
    """强制检查 CUDA 可用性"""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA 不可用！请检查：\n"
            "1. 是否安装了 NVIDIA 显卡驱动\n"
            "2. 是否安装了 CUDA 版本的 PyTorch\n"
            "运行: pip install torch --index-url https://download.pytorch.org/whl/cu124"
        )
    
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    
    print(f"[OK] CUDA available")
    print(f"[OK] GPU: {gpu_name}")
    print(f"[OK] VRAM: {gpu_memory:.1f} GB")
    
    return device


def load_model(device):
    """加载 ModernBERT-base 模型"""
    model_name = "answerdotai/ModernBERT-base"
    
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # 移动到 GPU 并设置推理模式
    model = model.to(device)
    model.eval()
    
    print(f"[OK] Model loaded, moved to GPU")
    
    return tokenizer, model


def extract_features(smiles_list, tokenizer, model, device, batch_size=128, max_length=512):
    """
    批量提取 SMILES 特征向量
    
    Args:
        smiles_list: SMILES 字符串列表
        tokenizer: 分词器
        model: ModernBERT 模型
        device: 计算设备
        batch_size: 批处理大小
        max_length: 最大序列长度
    
    Returns:
        numpy array: (N, 768) 特征矩阵
    """
    all_embeddings = []
    valid_indices = []  # 记录成功处理的索引
    
    # 计算批次数
    num_batches = (len(smiles_list) + batch_size - 1) // batch_size
    
    print(f"\nStarting feature extraction...")
    print(f"Total samples: {len(smiles_list)}")
    print(f"Batch size: {batch_size}")
    print(f"Total batches: {num_batches}")
    
    with torch.no_grad():
        for i in tqdm(range(0, len(smiles_list), batch_size), desc="Extracting", total=num_batches):
            batch_smiles = smiles_list[i:i + batch_size]
            batch_indices = list(range(i, min(i + batch_size, len(smiles_list))))
            
            try:
                # Tokenization
                inputs = tokenizer(
                    batch_smiles,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt"
                ).to(device)
                
                # 前向传播
                outputs = model(**inputs)
                
                # 提取 [CLS] token 的隐藏状态 (batch_size, hidden_dim)
                cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                
                all_embeddings.append(cls_embeddings)
                valid_indices.extend(batch_indices)
                
            except Exception as e:
                # If batch fails, try processing one by one
                print(f"\nBatch {i//batch_size} failed, trying one by one...")
                for j, smiles in enumerate(batch_smiles):
                    try:
                        inputs = tokenizer(
                            smiles,
                            padding=True,
                            truncation=True,
                            max_length=max_length,
                            return_tensors="pt"
                        ).to(device)
                        
                        outputs = model(**inputs)
                        cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
                        
                        all_embeddings.append(cls_embedding)
                        valid_indices.append(batch_indices[j])
                        
                    except Exception as inner_e:
                        print(f"  Skipping invalid SMILES (index {batch_indices[j]}): {str(inner_e)[:50]}")
                        continue
    
    # 合并所有嵌入
    if all_embeddings:
        embeddings = np.vstack(all_embeddings)
        print(f"\n[OK] Feature extraction completed")
        print(f"  Successfully processed: {len(valid_indices)}/{len(smiles_list)}")
        print(f"  Output shape: {embeddings.shape}")
        return embeddings, valid_indices
    else:
        raise RuntimeError("Failed to extract any features!")


def main():
    # 配置
    INPUT_FILE = "augmented_train_data.csv"
    OUTPUT_FILE = "modern_bert_embeddings.npy"
    BATCH_SIZE = 128
    MAX_LENGTH = 512
    
    print("=" * 60)
    print("ModernBERT SMILES 特征提取器")
    print("=" * 60)
    
    # 1. Check CUDA
    device = check_cuda()
    
    # 2. Load model
    tokenizer, model = load_model(device)
    
    # 3. Read data
    print(f"\nReading data: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    
    # Find SMILES column
    smiles_col = None
    for col in df.columns:
        if col.lower() == 'smiles':
            smiles_col = col
            break
    
    if not smiles_col:
        raise ValueError("SMILES column not found in dataset!")
    
    smiles_list = df[smiles_col].astype(str).tolist()
    print(f"[OK] Loaded {len(smiles_list)} SMILES strings")
    
    # 4. Extract features
    embeddings, valid_indices = extract_features(
        smiles_list,
        tokenizer,
        model,
        device,
        batch_size=BATCH_SIZE,
        max_length=MAX_LENGTH
    )
    
    # 5. Save results
    print(f"\nSaving feature vectors: {OUTPUT_FILE}")
    np.save(OUTPUT_FILE, embeddings)
    
    # Verify saved file
    loaded = np.load(OUTPUT_FILE)
    print(f"[OK] Save completed")
    print(f"  File size: {loaded.nbytes / (1024**2):.1f} MB")
    print(f"  Matrix shape: {loaded.shape}")
    
    print("\n" + "=" * 60)
    print("Task completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
