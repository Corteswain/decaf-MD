import os
import MDAnalysis as mda

mol_start = 0
mol_end = 1000
n_reps = 15

base_dir = "output"

broken = []

print(f"Checking trajectory.pdb files: mol {mol_start} → {mol_end-1}")

for mol_idx in range(mol_start, mol_end):
    for rep_idx in range(n_reps):

        pdb_path = os.path.join(
            base_dir,
            f"mol_{mol_idx}",
            f"rep_{rep_idx}",
            "trajectory.pdb"
        )

        # -----------------------
        # existence check
        # -----------------------
        if not os.path.exists(pdb_path):
            broken.append((mol_idx, rep_idx, "missing file"))
            continue

        try:
            # -----------------------
            # load trajectory PDB
            # -----------------------
            u = mda.Universe(pdb_path)

            n_atoms = u.atoms.n_atoms
            n_frames = len(u.trajectory)

            # -----------------------
            # validity checks
            # -----------------------
            if n_atoms == 0:
                broken.append((mol_idx, rep_idx, "zero atoms"))
                continue

            if n_frames == 0:
                broken.append((mol_idx, rep_idx, "zero frames"))
                continue

            # force read first + last frame (detect corruption)
            _ = u.atoms.positions
            u.trajectory[-1]
            _ = u.atoms.positions

        except Exception as e:
            broken.append((mol_idx, rep_idx, str(e)))

    if mol_idx % 50 == 0:
        print(f"Checked mol {mol_idx}")

# -----------------------
# report
# -----------------------
print("\n======================")
print(f"Broken trajectory.pdb files: {len(broken)}")
print("======================\n")

for b in broken[:50]:
    print(b)

with open("trajectory_pdb_check_failures.txt", "w") as f:
    for b in broken:
        f.write(f"{b}\n")
