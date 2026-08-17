import h5py as h5
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from dataloading.data import GraphDataset


def main(args):
    data_path = Path(args.smol_data_path)
    dataset = GraphDataset.load(data_path, transform=None)
    mols = dataset._data

    path = Path(args.simulations_path)

    with h5.File(path / "all_trajectories.h5", "r") as f:
        for mol_id in tqdm(range(len(mols))):

            key = f"mol_{mol_id}"
            if key not in f:
                print(f"WARNING: missing group {key}")
                continue

            data = f[key]

            try:
                pos = data["positions"]
                atomics = data["atomic_numbers"]
                bonds = data["bonds"]
            except KeyError as e:
                print(f"{key}: missing dataset {e}")
                continue

            # -----------------------
            # Basic shape checks
            # -----------------------
            try:
                n_frames, n_atoms, dim = pos.shape
                assert dim == 3
                assert len(atomics) == n_atoms
            except Exception as e:
                print(f"{key}: shape mismatch -> {e}")
                continue

            # -----------------------
            # Check for empty / zero data
            # -----------------------
            sample = pos[:min(10, n_frames)]  # only small slice
            if np.allclose(sample, 0):
                print(f"{key}: WARNING positions appear to be all zeros")

            # -----------------------
            # Optional consistency check
            # -----------------------
            try:
                if not (atomics[:] == mols[mol_id].atomics).all():
                    print(f"{key}: atomic numbers mismatch")

                ref_bonds = mols[mol_id].bonds.bonds[:, :2]
                if not (bonds[:] == ref_bonds).all():
                    print(f"{key}: bond mismatch")
            except Exception as e:
                print(f"{key}: comparison failed -> {e}")

    print("Validation complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smol_data_path", type=str)
    parser.add_argument("--simulations_path", type=str)
    args = parser.parse_args()

    main(args)
