import threading
from typing import Optional, Union

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdmolops
from rdkit.Chem import AllChem, rdMolDescriptors, rdFreeSASA
from scipy.spatial.transform import Rotation

from dataloading.repr.vocab import BondVocab
from dataloading.repr.util import check_dim_shape, check_shape_len, check_shapes_equal


TArr = np.ndarray


# *************************************************************************************************
# ************************************ Periodic Table class ***************************************
# *************************************************************************************************


class _PeriodicTable:
    """Wrapper for the RDKit periodic table providing a neater interface"""

    def __init__(self):
        self._table = Chem.GetPeriodicTable()

        # Just to be certain that vocab objects are thread safe
        self._pt_lock = threading.Lock()

    def atomic_from_symbol(self, symbol: str) -> int:
        with self._pt_lock:
            symbol = symbol.upper() if len(symbol) == 1 else symbol
            atomic = self._table.GetAtomicNumber(symbol)

        return atomic

    def symbol_from_atomic(self, atomic_num: int) -> str:
        with self._pt_lock:
            token = self._table.GetElementSymbol(atomic_num)

        return token
    
    def valence(self, atom: Union[str, int]) -> int:
        with self._pt_lock:
            valence = self._table.GetDefaultValence(atom)

        return valence


# *************************************************************************************************
# ************************************* Global Declarations ***************************************
# *************************************************************************************************


PT = _PeriodicTable()


# *************************************************************************************************
# ************************************* External Functions ****************************************
# *************************************************************************************************


def mol_is_valid(mol: Chem.rdchem.Mol, with_hs: bool = True, connected: bool = True) -> bool:
    """Whether the mol can be sanitised and, optionally, whether it's fully connected
    
    Args:
        mol (Chem.Mol): RDKit molecule to check
        with_hs (bool): Whether to check validity including hydrogens (if they are in the input mol), default True
        connected (bool): Whether to also assert that the mol must not have disconnected atoms, default True

    Returns:
        bool: Whether the mol is valid
    """

    if mol is None:
        return False

    mol_copy = Chem.Mol(mol)
    if not with_hs:
        mol_copy = Chem.RemoveAllHs(mol_copy)

    try:
        AllChem.SanitizeMol(mol_copy)
    except:
        return False

    n_frags = len(AllChem.GetMolFrags(mol_copy))
    if connected and n_frags != 1:
        return False

    return True


def calc_energy(mol: Chem.rdchem.Mol, per_atom: bool = False) -> Union[float, list[float]]:
    """Calculate the energy for an RDKit molecule using the MMFF forcefield

    The molecule is copied so the original is not modified. If multiple conformers exist in the molecule the energies
    are calculated independently and returned as a list. The conformer ids must be continuous and start from 0.

    Args:
        mol (Chem.Mol): RDKit molecule
        per_atom (bool): Whether to normalise by number of atoms in mol, default False

    Returns:
        float: Energy of the molecule or None if the energy could not be calculated
    """

    mol_copy = Chem.Mol(mol)
    n_atoms = mol.GetNumAtoms()

    energies = []
    for c_idx in range(mol.GetNumConformers()):
        try:
            mmff_props = AllChem.MMFFGetMoleculeProperties(mol_copy, mmffVariant="MMFF94")
            ff = AllChem.MMFFGetMoleculeForceField(mol_copy, mmff_props, confId=c_idx)
            energy = ff.CalcEnergy()
            energy = energy / n_atoms if per_atom else energy
        except:
            energy = None

        energies.append(energy)

    energy = energies[0] if len(energies) == 1 else energies
    return energy


def calc_radius_of_gyration(mol: Chem.rdchem.Mol, per_atom: bool = False) -> Union[float, list[float]]:
    """Calculate the radius of gyration for an RDKit molecule.

    The molecule is copied so the original is not modified. If multiple conformers exist in the molecule the radiuses
    are calculated independently and returned as a list. The conformer ids must be continuous and start from 0.

    Args:
        mol (Chem.Mol): RDKit molecule

    Returns:
        float: Radius of gyration of the molecule or None if the RoG could not be calculated
    """

    mol_copy = Chem.Mol(mol)
    n_atoms = mol.GetNumAtoms()

    rgs = []
    for c_idx in range(mol.GetNumConformers()):
        try:
            rg = rdMolDescriptors.CalcRadiusOfGyration(mol_copy, confId=c_idx)
            rg = rg / n_atoms if per_atom else rg
        except:
            rg = None

        rgs.append(rg)

    rg = rgs[0] if len(rgs) == 1 else rgs
    return rg


def calc_sasa(mol: Chem.rdchem.Mol, removeHs=False, per_atom: bool = False) -> Union[float, list[float]]:
    """Calculate the SASA (solvent-accessible surface area) for an RDKit molecule.

    The molecule is copied so the original is not modified. If multiple conformers exist in the molecule the values
    are calculated independently and returned as a list. The conformer ids must be continuous and start from 0.

    Args:
        mol (Chem.Mol): RDKit molecule

    Returns:
        float: SASA of the molecule or None if the SASA could not be calculated
    """

    mol_copy = Chem.Mol(mol)
    n_atoms = mol.GetNumAtoms()

    if removeHs:
        mol_copy = Chem.RemoveHs(mol_copy)

    sasas = []
    for c_idx in range(mol.GetNumConformers()):
        try:
            radii = rdFreeSASA.classifyAtoms(mol_copy)
            sasa = rdFreeSASA.CalcSASA(mol_copy, radii=radii, confIdx=c_idx)
            sasa = sasa / n_atoms if per_atom else sasa
        except:
            sasa = None

        sasas.append(sasa)

    sasa = sasas[0] if len(sasas) == 1 else sasas
    return sasa


def calc_inertial_shape_factor(mol: Chem.rdchem.Mol, removeHs=False) -> Union[float, list[float]]:
    """Calculate the inertial shape factor for an RDKit molecule.

    The molecule is copied so the original is not modified. If multiple conformers exist in the molecule the values
    are calculated independently and returned as a list. The conformer ids must be continuous and start from 0.

    Args:
        mol (Chem.Mol): RDKit molecule

    Returns:
        float: Inertial shape factor of the molecule or None if the inertial shape factor could not be calculated
    """

    mol_copy = Chem.Mol(mol)
    if removeHs:
        mol_copy = Chem.RemoveHs(mol_copy)

    inertial_shape_factors = []
    for c_idx in range(mol.GetNumConformers()):
        try:
            isf = rdMolDescriptors.CalcInertialShapeFactor(mol)
        except:
            isf = None

        inertial_shape_factors.append(isf)

    isf = inertial_shape_factors[0] if len(inertial_shape_factors) == 1 else inertial_shape_factors
    return isf


def optimise_mol(mol: Chem.rdchem.Mol, max_iters: int = 5000) -> Chem.rdchem.Mol:
    """Optimise the conformation of an RDKit molecule

    The molecule is copied so the original is not modified.

    If the input molecule contains multiple conformers, this function will attempt to optimise all conformers and
    return a new molecule object with the same number of conformers. If any conformer optimisation fails, none
    is returned for simplicity for now.

    Args:
        mol (Chem.Mol): RDKit molecule
        max_iters (int): Max iterations for the conformer optimisation algorithm

    Returns:
        Chem.Mol: Optimised molecule or None if the molecule could not be optimised within the given number of
                iterations
    """

    mol_copy = Chem.Mol(mol)

    try:
        out = AllChem.MMFFOptimizeMoleculeConfs(mol_copy, maxIters=max_iters)
    except:
        return None

    exitcodes, _ = tuple(zip(*out))
    converged = [code == 0 for code in exitcodes]

    if all(converged):
        return mol_copy

    return None


def conf_distance(mol1: Chem.rdchem.Mol, mol2: Chem.rdchem.Mol, fix_order: bool = True) -> float:
    """Approximately align two molecules and then calculate RMSD between them

    Alignment and distance is calculated only between the default conformers of each molecule.

    Args:
        mol1 (Chem.Mol): First molecule to align
        mol2 (Chem.Mol): Second molecule to align
        fix_order (bool): Whether to fix the atom order of the molecules

    Returns:
        float: RMSD between molecules after approximate alignment
    """

    assert len(mol1.GetAtoms()) == len(mol2.GetAtoms())

    if not fix_order:
        raise NotImplementedError()

    coords1 = np.array(mol1.GetConformer().GetPositions())
    coords2 = np.array(mol2.GetConformer().GetPositions())

    # Firstly, centre both molecules
    coords1 = coords1 - (coords1.sum(axis=0) / coords1.shape[0])
    coords2 = coords2 - (coords2.sum(axis=0) / coords2.shape[0])

    # Find the best rotation alignment between the centred mols
    rotation, _ = Rotation.align_vectors(coords1, coords2)
    aligned_coords2 = rotation.apply(coords2)

    sqrd_dists = (coords1 - aligned_coords2) ** 2
    rmsd = np.sqrt(sqrd_dists.sum(axis=1).mean())
    return rmsd


# TODO could allow more args
def smiles_from_mol(mol: Chem.rdchem.Mol, canonical: bool = True, explicit_hs: bool = False) -> Union[str, None]:
    """Create a SMILES string from a molecule

    Args:
        mol (Chem.Mol): RDKit molecule object
        canonical (bool): Whether to create a canonical SMILES, default True
        explicit_hs (bool): Whether to embed hydrogens in the mol before creating a SMILES, default False. If True 
                this will create a new mol with all hydrogens embedded. Note that the SMILES created by doing this
                is not necessarily the same as creating a SMILES showing implicit hydrogens.

    Returns:
        str: SMILES string which could be None if the SMILES generation failed
    """

    if mol is None:
        return None
    
    if explicit_hs:
        mol = Chem.AddHs(mol)

    try:
        smiles = Chem.MolToSmiles(mol, canonical=canonical)
    except:
        smiles = None

    return smiles


def mol_from_smiles(smiles: str, preserve_hs: bool = True, embed_hs: bool = False) -> Union[Chem.rdchem.Mol, None]:
    """Create a RDKit molecule from a SMILES string

    Args:
        smiles (str): SMILES string
        preserve_hs (bool): Whether to preserve hydrogen atoms that are present in the given SMILES.
        embed_hs (bool): Whether to embed explicit hydrogens into the mol. This could change the number of atoms in
                the molecule, even if hydrogens are provided in the input SMILES.

    Returns:
        Chem.Mol: RDKit molecule object or None if one cannot be created from the SMILES
    """

    if smiles is None:
        return None

    smi_params = Chem.SmilesParserParams()
    if preserve_hs:
        smi_params.removeHs = False

    try:
        mol = Chem.MolFromSmiles(smiles, smi_params)
        mol = Chem.AddHs(mol) if embed_hs else mol
    except:
        mol = None

    return mol


def mol_from_atoms(
    atomics: TArr,
    bonds: TArr,
    coords: Optional[TArr] = None,
    charges: Optional[TArr] = None,
    sanitise: bool = True
):
    """Create RDKit mol from atomic numbers, bonds and, optionally, coords and charges

    If any of the atomics are not valid (do not exist on the periodic table), None will be returned. It's the caller's
    responsibility to ensure the provided bonds are valid. If charges are not provided they are assumed to be 0 for 
    all atoms.

    Args:
        atomics (np.ndarray): Atomic numbers, length must be n_atoms
        bonds (np.ndarray): Bond indices and types, shape [n_bonds, 3]
        coords (np.ndarray, optional): Coordinate tensor, shape [n_atoms, 3] or [n_confs, n_atoms, 3]
        charges (np.ndarray, optional): Charge for each atom, shape [n_atoms]
        sanitise (bool): Whether to apply RDKit sanitization to the molecule, default True

    Returns:
        Chem.rdchem.Mol: RDKit molecule or None if one cannot be created
    """

    check_shape_len(atomics, 1, "atomics")
    check_shape_len(bonds, 2, "bonds")
    check_dim_shape(bonds, 1, 3, "bonds")

    if coords is not None:
        if len(coords.shape) == 2:
            check_dim_shape(coords, 1, 3, "coords")
            check_shapes_equal(atomics, coords, 0)

            # If there is only one conf create a conf dim with only one item
            # This ensures the shape will be same as the multi conf case
            coords = np.expand_dims(coords, (0))

        elif len(coords.shape) == 3:
            check_dim_shape(coords, 2, 3, "coords")
            if coords.shape[1] != atomics.shape[0]:
                raise ValueError("Coords and atomics must have the same number of atoms.")

        else:
            raise ValueError("Coords must have shape either [n_confs, n_atoms, 3] or [n_atoms, 3].")

    if charges is not None:
        check_shape_len(charges, 1, "charges")
        check_shapes_equal(atomics, charges, 0)

    charges = charges.tolist() if charges is not None else [0] * atomics.shape[0]

    mol = Chem.RWMol()

    # Add atom types and charges
    for idx, atomic in enumerate(atomics.tolist()):
        atom = Chem.Atom(atomic)
        atom.SetFormalCharge(charges[idx])
        mol.AddAtom(atom)

    # Add bonds, along with aromatic and stereo info
    for bond in bonds.astype(np.int32).tolist():
        start, end, bond_index = bond

        # Don't add self connections
        if start == end:
            continue

        bond_type = BondVocab.get_token(bond_index)

        # Ignore non-RDKit bonds (eg. NONE or MASK)
        if not isinstance(bond_type, Chem.BondType):
            continue

        b_idx = mol.AddBond(start, end, bond_type)

        # Add extra bond info to newly created bond
        bond = mol.GetBondWithIdx(b_idx - 1)

    try:
        mol = mol.GetMol()
    except:
        return None

    # Add 3D coords for all conformers, if they were provided
    if coords is not None:
        for conf_coords in list(coords):
            conf = Chem.Conformer(conf_coords.shape[0])
            for idx, coord in enumerate(conf_coords.tolist()):
                conf.SetAtomPosition(idx, coord)

            mol.AddConformer(conf, assignId=True)

        # Try to add stereo info from coords, but ignore on failure
        # This will use the default (first) conformer to assign stereo info
        try:
            Chem.AssignStereochemistryFrom3D(mol)
        except:
            pass

    if sanitise:
        try:
            Chem.SanitizeMol(mol)
        except:
            return None

    return mol

