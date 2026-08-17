#!/usr/bin/env python3

import sys
import time
from pathlib import Path
import numpy as np
from collections import Counter

# Ensure project root is in path (same as notebook)
sys.path.append("../")

from dataloading.data import GraphDataset


def main():
    # --- CONFIG ---
    data_path = Path("./")  # TODO: update if needed

    print("Starting data load script...")
    print(f"Data path: {data_path}")

    # --- TIMING START ---
    start_time = time.time()
    print(f"[START] {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}")

    # --- LOAD DATA ---
    dataset = GraphDataset.load(data_path, transform=None)

    # --- TIMING END ---
    end_time = time.time()
    print(f"[END]   {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(end_time))}")
    print(f"Load time: {end_time - start_time:.2f} seconds")

    # --- BASIC INSPECTION (same as notebook) ---
    print("\nDataset loaded:")
    mols = dataset._data
    print(mols)
    print(len(mols))

    mol_id = 0
    mol = mols[mol_id]
    print("\nSingle molecule:")
    print(mol)



if __name__ == "__main__":
    main()
