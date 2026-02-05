"""
3D Conformation Generator for SMILES
Using RDKit with multiprocessing for parallel computation

Features:
- ETKDGv3 embedding + MMFF optimization
- Multiprocessing for CPU parallelization
- Checkpoint saving for resume capability
- Progress tracking with tqdm
"""

import os
import pickle
import multiprocessing as mp
from functools import partial

import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import AllChem


# Configuration
INPUT_FILE = "augmented_train_data.csv"
OUTPUT_FILE = "conformations.pkl"
CHECKPOINT_FILE = "conformations_checkpoint.pkl"
CHECKPOINT_INTERVAL = 1000  # Save every N molecules


def process_single_smiles(args):
    """
    Process a single SMILES string to generate 3D conformation.
    
    Args:
        args: tuple of (index, smiles)
    
    Returns:
        tuple: (index, result_dict) or (index, None) if failed
    """
    idx, smiles = args
    
    try:
        # Parse SMILES
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return (idx, None)
        
        # Add hydrogens
        mol = Chem.AddHs(mol)
        
        # Try embedding with ETKDGv3
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        result = AllChem.EmbedMolecule(mol, params)
        
        # If failed, try with random coordinates
        if result == -1:
            params.useRandomCoords = True
            result = AllChem.EmbedMolecule(mol, params)
        
        # If still failed, skip this molecule
        if result == -1:
            return (idx, None)
        
        # MMFF optimization
        try:
            AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
        except Exception:
            pass  # Continue even if optimization fails
        
        # Extract atom numbers and coordinates
        conf = mol.GetConformer()
        atoms = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        coordinates = []
        for i in range(mol.GetNumAtoms()):
            pos = conf.GetAtomPosition(i)
            coordinates.append([pos.x, pos.y, pos.z])
        
        return (idx, {
            "smiles": smiles,
            "atoms": atoms,
            "coordinates": coordinates
        })
        
    except Exception as e:
        return (idx, None)


def load_checkpoint():
    """Load existing checkpoint if available."""
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'rb') as f:
            data = pickle.load(f)
        print(f"[OK] Loaded checkpoint: {len(data)} molecules processed")
        return data
    return {}


def save_checkpoint(results):
    """Save checkpoint to disk."""
    with open(CHECKPOINT_FILE, 'wb') as f:
        pickle.dump(results, f)


def save_final(results):
    """Save final results and remove checkpoint."""
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump(results, f)
    
    # Remove checkpoint file
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
    
    print(f"[OK] Saved to {OUTPUT_FILE}")


def main():
    print("=" * 60)
    print("3D Conformation Generator")
    print("=" * 60)
    
    # Detect CPU cores
    num_cores = mp.cpu_count()
    print(f"[OK] CPU cores available: {num_cores}")
    
    # Load data
    print(f"\nLoading data: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    
    # Find SMILES column
    smiles_col = None
    for col in df.columns:
        if col.lower() == 'smiles':
            smiles_col = col
            break
    
    if not smiles_col:
        raise ValueError("SMILES column not found!")
    
    smiles_list = df[smiles_col].astype(str).tolist()
    total = len(smiles_list)
    print(f"[OK] Loaded {total} SMILES strings")
    
    # Load checkpoint
    results = load_checkpoint()
    processed_indices = set(results.keys())
    
    # Prepare tasks (skip already processed)
    tasks = [(i, smiles) for i, smiles in enumerate(smiles_list) 
             if f"index_{i}" not in processed_indices]
    
    if len(tasks) == 0:
        print("\n[OK] All molecules already processed!")
    else:
        print(f"\nProcessing {len(tasks)} molecules (skipping {len(processed_indices)} already done)")
        print(f"Using {num_cores} parallel workers")
        
        # Process with multiprocessing
        failed_count = 0
        
        with mp.Pool(processes=num_cores) as pool:
            # Use imap for progress tracking
            with tqdm(total=len(tasks), desc="Generating 3D") as pbar:
                for idx, result in pool.imap_unordered(process_single_smiles, tasks, chunksize=10):
                    if result is not None:
                        results[f"index_{idx}"] = result
                    else:
                        failed_count += 1
                    
                    pbar.update(1)
                    
                    # Save checkpoint periodically
                    if len(results) % CHECKPOINT_INTERVAL == 0:
                        save_checkpoint(results)
        
        print(f"\n[OK] Processing completed")
        print(f"  Successful: {len(results)}")
        print(f"  Failed: {failed_count}")
        print(f"  Success rate: {len(results)/total*100:.1f}%")
    
    # Save final results
    save_final(results)
    
    # Verify
    with open(OUTPUT_FILE, 'rb') as f:
        loaded = pickle.load(f)
    
    file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    print(f"\n[OK] Verification")
    print(f"  File size: {file_size:.1f} MB")
    print(f"  Total entries: {len(loaded)}")
    
    # Show sample
    if loaded:
        sample_key = list(loaded.keys())[0]
        sample = loaded[sample_key]
        print(f"\n  Sample entry ({sample_key}):")
        print(f"    SMILES: {sample['smiles'][:50]}...")
        print(f"    Atoms: {len(sample['atoms'])} atoms")
        print(f"    Coords: {len(sample['coordinates'])} positions")
    
    print("\n" + "=" * 60)
    print("Task completed!")
    print("=" * 60)


if __name__ == "__main__":
    # Required for Windows multiprocessing
    mp.freeze_support()
    main()
