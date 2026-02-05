import pandas as pd
from rdkit import Chem
from tqdm import tqdm
import os

# 配置路径
DATA_DIR = "train_supplement"
OUTPUT_FILE = "augmented_train_data.csv"
INPUT_FILES = [
    "train.csv",
    os.path.join(DATA_DIR, "dataset1.csv"),
    os.path.join(DATA_DIR, "dataset3.csv"),
    os.path.join(DATA_DIR, "dataset4.csv")
]

def load_and_merge_data():
    """读取并合并数据集，进行标准化处理"""
    dfs = []
    print("正在加载数据集...")
    for file_path in INPUT_FILES:
        if not os.path.exists(file_path):
            print(f"警告：文件 {file_path} 不存在，跳过。")
            continue
        
        df = pd.read_csv(file_path)
        
        # 标准化 dataset1.csv 中的 Tc 字段
        if "dataset1.csv" in file_path:
            if "TC_mean" in df.columns:
                df.rename(columns={"TC_mean": "Tc"}, inplace=True)
                print(f"已重命名 {file_path} 中的 TC_mean 为 Tc")
        
        dfs.append(df)
    
    # 纵向合并，保留所有列和索引（不删除 NaN）
    merged_df = pd.concat(dfs, axis=0, ignore_index=True)
    print(f"数据合并完成。总行数: {len(merged_df)}")
    return merged_df

def get_canonical_smiles(smiles):
    """生成标准规范化 SMILES"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol, canonical=True)
    except Exception as e:
        pass
    return None

def physical_deduplicate(df):
    """基于 Canonical SMILES 进行物理去重"""
    print("正在进行物理去重...")
    tqdm.pandas(desc="生成 Canonical SMILES")
    
    # 假设 SMILES 列名为 'smiles'，如果不是，请根据实际情况修改
    # 检查 common column names
    smiles_col = None
    for col in df.columns:
        if col.lower() == 'smiles':
            smiles_col = col
            break
    
    if not smiles_col:
        raise ValueError("未在数据集中找到 'smiles' 列。")

    # 生成标准 SMILES 用于去重
    df['canonical_smiles'] = df[smiles_col].progress_apply(get_canonical_smiles)
    
    # 删除无效的 SMILES 行（无法解析的分子）
    initial_len = len(df)
    df = df.dropna(subset=['canonical_smiles'])
    dropped_invalid = initial_len - len(df)
    if dropped_invalid > 0:
        print(f"已删除 {dropped_invalid} 个无法识别的 SMILES 字符串。")

    # 基于 canonical_smiles 去重
    deduplicated_df = df.drop_duplicates(subset=['canonical_smiles']).reset_index(drop=True)
    print(f"去重完成。原始行数: {len(df)}, 去重后行数: {len(deduplicated_df)}")
    return deduplicated_df, smiles_col

def augment_data(df, smiles_col, augment_factor=10):
    """10倍数据增强：生成随机等价 SMILES"""
    print(f"正在进行 {augment_factor} 倍数据增强...")
    augmented_rows = []
    
    # 获取原始属性列
    property_cols = [col for col in df.columns if col not in [smiles_col, 'canonical_smiles']]
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="数据增强"):
        mol = Chem.MolFromSmiles(row['canonical_smiles'])
        if not mol:
            continue
            
        for _ in range(augment_factor):
            try:
                # 生成随机 SMILES
                random_smiles = Chem.MolToSmiles(mol, canonical=False, doRandom=True)
                
                # 创建新行，保留原始属性
                new_row = row[property_cols].to_dict()
                new_row[smiles_col] = random_smiles
                augmented_rows.append(new_row)
            except Exception:
                continue
                
    result_df = pd.DataFrame(augmented_rows)
    print(f"数据增强完成。最终行数: {len(result_df)}")
    return result_df

def main():
    try:
        # 1. 整合与标准化
        df = load_and_merge_data()
        
        # 2. 物理去重
        df_dedup, smiles_col = physical_deduplicate(df)
        
        # 3. 数据增强
        final_df = augment_data(df_dedup, smiles_col, augment_factor=10)
        
        # 4. 输出
        final_df.to_csv(OUTPUT_FILE, index=False)
        print(f"成功保存增强后的数据至: {OUTPUT_FILE}")
        
    except Exception as e:
        print(f"执行过程中发生错误: {e}")

if __name__ == "__main__":
    main()
