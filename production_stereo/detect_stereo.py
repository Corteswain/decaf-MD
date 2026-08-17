import os
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append("/proj/berzelius-2026-62/users/x_ribec/decaff/")

from rdkit import Chem
from dataloading.data import GraphDataset


# -----------------------
# CONFIG
# -----------------------
DATA_PATH = Path("./")   # adjust if needed
OUTPUT_DIR = Path("stereo_output")
OUTPUT_DIR.mkdir(exist_ok=True)


# -----------------------
# LOAD DATASET
# -----------------------
dataset = GraphDataset.load(DATA_PATH, transform=None)
mols = dataset._data


def analyze_molecule(mol, mol_id, out_dir):
    rdmol = mol.to_rdkit()

    Chem.AssignStereochemistry(rdmol, force=True, cleanIt=True)

    stereo_centers = []
    double_bonds = []

    # -----------------------
    # STEREOCENTERS
    # -----------------------
    for atom in rdmol.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            neighbors = [n.GetIdx() for n in atom.GetNeighbors()]

            stereo_centers.append({
                "idx": atom.GetIdx(),
                "element": atom.GetSymbol(),
                "chiral_tag": str(atom.GetChiralTag()),
                "neighbors": neighbors
            })

    # -----------------------
    # DOUBLE BONDS (E/Z)
    # -----------------------
    for bond in rdmol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            stereo = bond.GetStereo()

            if stereo in (
                Chem.BondStereo.STEREOE,
                Chem.BondStereo.STEREOZ
            ):
                double_bonds.append({
                    "a1": bond.GetBeginAtomIdx(),
                    "a2": bond.GetEndAtomIdx(),
                    "e1": bond.GetBeginAtom().GetSymbol(),
                    "e2": bond.GetEndAtom().GetSymbol(),
                    "stereo": str(stereo)
                })

    # -----------------------
    # WRITE OUTPUT
    # -----------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "stereochemistry.txt"

    with open(out_file, "w") as f:
        f.write(f"Molecule {mol_id}\n\n")

        f.write("=== STEREOCENTERS ===\n")
        if not stereo_centers:
            f.write("None detected\n")
        else:
            for s in stereo_centers:
                f.write(
                    f"{s['element']} atom {s['idx']} "
                    f"tag={s['chiral_tag']} "
                    f"neighbors={s['neighbors']}\n"
                )

        f.write("\n=== DOUBLE BONDS (E/Z) ===\n")
        if not double_bonds:
            f.write("None detected\n")
        else:
            for b in double_bonds:
                f.write(
                    f"{b['e1']}({b['a1']}) - "
                    f"{b['e2']}({b['a2']}) : {b['stereo']}\n"
                )

    # -----------------------
    # WARN IF NOTHING FOUND
    # -----------------------
    if not stereo_centers and not double_bonds:
        print(f"[WARNING] Molecule {mol_id} has no stereochemistry")


# -----------------------
# RUN OVER DATASET
# -----------------------
for mol_id, mol in enumerate(tqdm(mols)):
    out_dir = OUTPUT_DIR / f"mol_{mol_id}"
    analyze_molecule(mol, mol_id, out_dir)

print("Done.")
