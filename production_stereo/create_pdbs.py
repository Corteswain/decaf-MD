import os
import glob
import MDAnalysis as mda
from MDAnalysis.transformations import center_in_box
import time
import argparse

# -----------------------
# Args
# -----------------------
parser = argparse.ArgumentParser()
parser.add_argument("--start", type=int, required=True)
parser.add_argument("--end", type=int, required=True)
parser.add_argument("--exp", type=str, required=True)
args = parser.parse_args()

start = args.start
end = args.end
exp_dir=args.exp

print(f"Processing molecules {start} → {end}")

# -----------------------
# Loop over molecules
# -----------------------
for mol_idx in range(start, end+1):
    mol_dir = f"{exp_dir}/output/mol_{mol_idx}"

    if not os.path.exists(mol_dir):
        continue

    print(f"\n=== Molecule {mol_idx} ===")

    rep_dirs = sorted(glob.glob(os.path.join(mol_dir, "rep_*")))

    for rep_dir in rep_dirs:
        try:
            print(f"Processing {rep_dir}")

            pdb_in = os.path.join(rep_dir, "start.pdb")
            dcd_in = os.path.join(rep_dir, "trajectory.dcd")
            pdb_out = os.path.join(rep_dir, "trajectory.pdb")

            if not (os.path.exists(pdb_in) and os.path.exists(dcd_in)):
                print("  -> Missing files, skipping")
                continue

            # -----------------------
            # Load trajectory
            # -----------------------
            u = mda.Universe(pdb_in, dcd_in)

            # -----------------------
            # Write PDB trajectory
            # -----------------------
            with mda.Writer(pdb_out, n_atoms=u.atoms.n_atoms) as W:
                for i, ts in enumerate(u.trajectory[::25]):

                    # fix missing box
                    if ts.dimensions is None:
                        ts.dimensions = [10, 10, 10, 90, 90, 90]

                    # remove COM
                    com = u.atoms.center_of_mass()
                    u.atoms.positions -= com

                    W.write(u.atoms)

                    if i % 20 == 0:
                        print(f"  -> Frame {ts.frame}")

            print("  -> Done")

        except Exception as e:
            print(f"  -> FAILED: {e}")
