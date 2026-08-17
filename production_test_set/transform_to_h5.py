#!/bin/python
import os
import glob
import MDAnalysis as mda
from rdkit import Chem
import h5py
import numpy as np
import pandas as pd

h5_file = "all_trajectories.h5"

output_dirs = sorted(glob.glob("output/mol_*"))
stride = 25

with h5py.File(h5_file, "w") as f:

    for out_dir in output_dirs:
        try:
            print(f"\nProcessing {out_dir}")

            replica_dirs = sorted(glob.glob(os.path.join(out_dir, "rep_*")))

            topology = None
            trajectories = []
            log_files = []
            rep_lengths = []

            # -----------------------
            # Collect trajectories
            # -----------------------
            for rep_dir in replica_dirs:
                dcd = os.path.join(rep_dir, "trajectory.dcd")
                pdb = os.path.join(rep_dir, "start.pdb")
                log = os.path.join(rep_dir, "log.txt")

                if not (os.path.exists(dcd) and os.path.exists(pdb) and os.path.exists(log)):
                    print(f"  -> Missing files in {rep_dir}, skipping")
                    continue

                if topology is None:
                    topology = pdb  # first valid replica

                trajectories.append(dcd)
                log_files.append(log)

            if not trajectories:
                print("  -> No valid trajectories, skipping")
                continue

            print(f"  -> Found {len(trajectories)} replicas")

            # -----------------------
            # Load trajectory
            # -----------------------
            try:
                u = mda.Universe(topology, trajectories)
            except Exception as e:
                print(f"  -> Failed to load: {e}")
                continue

            # -----------------------
            # Load logs
            # -----------------------
            all_logs = []

            for log_file in log_files:
                try:
                    df = pd.read_csv(log_file, sep=",")
                    df.columns = (
                    df.columns
                    .str.replace('"', '', regex=False)
                    .str.replace('#', '', regex=False)
                    .str.strip()
                    )
                    all_logs.append(df)
                    rep_lengths.append(len(df))
                    #print(f"\nDEBUG: {log_file}")
                    #print("Columns:", list(df.columns))
                except Exception as e:
                    print(f"  -> Failed reading {log_file}: {e}")

            if not all_logs:
                print("  -> No valid logs, skipping molecule")
                continue

            log_data = pd.concat(all_logs, ignore_index=True)

            potential_energy = log_data["Potential Energy (kJ/mole)"].values
#            kinetic_energy = log_data["Kinetic Energy (kJ/mole)"].values
            total_energy = log_data["Total Energy (kJ/mole)"].values
            temperature = log_data["Temperature (K)"].values
            volume = log_data["Box Volume (nm^3)"].values

            # -----------------------
            # Create group
            # -----------------------
            mol_name = os.path.basename(out_dir)
            grp = f.create_group(mol_name)

            # -----------------------
            # Graph (use start.pdb if available)
            # -----------------------
            start_pdb = os.path.join(replica_dirs[0], "start.pdb")

            if os.path.exists(start_pdb):
                mol = Chem.MolFromPDBFile(start_pdb, removeHs=False)
            else:
                mol = Chem.MolFromPDBFile(topology, removeHs=False)

            if mol is None:
                print("  -> RDKit failed, falling back to MDAnalysis")

                atomic_numbers = [atom.number for atom in u.atoms]
                bonds = [(b.i, b.j) for b in u.bonds]

            else:
                atomic_numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
                bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]

            grp.create_dataset("atomic_numbers", data=np.array(atomic_numbers))
            grp.create_dataset("bonds", data=np.array(bonds))

            # -----------------------
            # Trajectory storage
            # -----------------------
            n_atoms = u.atoms.n_atoms
            indices = range(0, len(u.trajectory), stride)
            n_frames = len(indices)
            n_atoms = u.atoms.n_atoms
            
            pos = grp.create_dataset("positions", (n_frames, n_atoms, 3), dtype=np.float32)
            time = grp.create_dataset("time", (n_frames,), dtype=np.float32)
            box = grp.create_dataset("box", (n_frames, 6), dtype=np.float32)
            
            # Downsample logs to match
            log_data = log_data.iloc[::stride].reset_index(drop=True)
            
            for i, idx in enumerate(indices):
                ts = u.trajectory[idx]
            
                pos[i] = u.atoms.positions
                time[i] = ts.time if ts.time is not None else i
                box[i] = ts.dimensions if ts.dimensions is not None else np.zeros(6)

            # Normalize column names
            cols = {c.lower().replace(" ", "").replace('"', ''): c for c in log_data.columns}
            
            def get_col(name_options):
                for opt in name_options:
                    key = opt.lower().replace(" ", "")
                    if key in cols:
                        return log_data[cols[key]].values
                raise KeyError(f"Column not found: {name_options}")
            
            potential_energy = get_col([
                "Potential Energy (kJ/mole)",
                "Potential Energy (kJ/mol)",
                "potentialenergy"
            ])
            
#            kinetic_energy = get_col([
#                "Kinetic Energy (kJ/mole)",
#                "Kinetic Energy (kJ/mol)",
#                "kineticenergy"
#            ])
            
            total_energy = get_col([
                "Total Energy (kJ/mole)",
                "Total Energy (kJ/mol)",
                "totalenergy"
            ])
            
            temperature = get_col([
                "Temperature (K)",
                "temperature"
            ])
            
            volume = get_col([
                "Box Volume (nm^3)",
                "volume"
            ])

            # 🔥 NEW: store replica boundaries
            grp.create_dataset("replica_lengths", data=np.array(rep_lengths))



            # -----------------------
            # Write trajectory
            # -----------------------
            for i, ts in enumerate(u.trajectory[::stride]):
                if i >= n_frames:
                    break

                pos[i] = u.atoms.positions
                time[i] = ts.time if ts.time is not None else i
                box[i] = ts.dimensions if ts.dimensions is not None else np.zeros(6)

                if i % 20 == 0:
                    print(f"    -> Frame {ts.frame}")

            print(f"  -> Stored {mol_name}")

        except Exception as e:
            print(f"  -> CRITICAL FAILURE, skipping molecule: {e}")
            continue
