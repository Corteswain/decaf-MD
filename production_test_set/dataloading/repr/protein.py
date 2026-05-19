from __future__ import annotations

import copy
import torch
import pickle
import tempfile
import numpy as np
import prolif as plf
import MDAnalysis as mda
from pathlib import Path
from typing import Optional, Union
from collections.abc import Sequence

import biotite.structure as struc
import biotite.structure.io.pdb as pdb
import biotite.structure.io.pdbx as pdbx
from biotite.structure import AtomArray, BondList

import dataloading.util.rdkit as smolRD
import dataloading.repr.interactions as pli
import dataloading.util.functional as smolF
from dataloading.repr.oldmol import GeometricMol
from dataloading.repr.vocab import Vocabulary
from dataloading.repr.util import PICKLE_PROTOCOL, check_type, check_dict_key


# Type aliases
_T = torch.Tensor


# ************************
# *** Module functions ***
# ************************


def calc_system_metrics(system: PocketComplex) -> dict:
    metrics = {}

    # TODO calculate some holo and ligand metrics
    if system.apo is None:
        return metrics

    backbone_mask = struc.filter_peptide_backbone(system.holo.atoms)
    apo_backbone = system.apo.atoms[backbone_mask]
    holo_backbone = system.holo.atoms[backbone_mask]

    pocket_rmsd = struc.rmsd(system.apo.atoms, system.holo.atoms)
    backbone_rmsd = struc.rmsd(apo_backbone, holo_backbone)

    metrics["pocket_rmsd"] = pocket_rmsd
    metrics["backbone_rmsd"] = backbone_rmsd

    return metrics


# ********************************
# ***** Protein Pocket Class *****
# ********************************


# TODO implement own version of AtomArray and BondArray for small molecules
# Use these for Smol molecule implementations

# TODO make atoms and bonds internal and don't expose them when implementing fleshed-out version


class ProteinPocket:
    def __init__(self, atoms: AtomArray, bonds: BondList, str_id: Optional[str] = None):
        self._check_atom_array(atoms)

        if "charge" not in atoms.get_annotation_categories():
            atoms.add_annotation("charge", np.float32)

        if bonds is not None:
            self._check_bond_types(bonds)

        self.atoms = atoms
        self.bonds = bonds
        self.str_id = str_id

    @property
    def seq_length(self) -> int:
        return len(self.atoms)

    @property
    def atom_symbols(self) -> list[str]:
        return self.atoms.element.tolist()

    @property
    def n_residues(self) -> int:
        res_ids = set(self.atoms.res_id)
        return len(res_ids)

    @property
    def coords(self) -> _T:
        return torch.tensor(self.atoms.coord)

    @property
    def atomics(self) -> _T:
        atoms = ["Se" if el == "SE" else el for el in self.atoms.element.tolist()]
        return torch.tensor([smolRD.PT.atomic_from_symbol(atom) for atom in atoms])

    @property
    def charges(self) -> _T:
        return torch.tensor(self.atoms.charge).long()

    @property
    def res_names(self) -> list[str]:
        return self.atoms.res_name.tolist()

    @property
    def atom_names(self) -> list[str]:
        # fixed_names = [_fix_atom_name(atom) for atom in self.atoms.atom_name.tolist()]
        return self.atoms.atom_name.tolist()

    @property
    def bonds_tensor(self) -> _T:
        """Return bonds tensor, shape [N, 3] with RDKit bond numbering (ie. 4 for all aromatic bonds)"""

        # Check there are no quadruple or coordination bonds
        self._check_bond_types(self.bonds)

        # Convert all aromatic bonds to bond type 4
        bonds = self.bonds.as_array()
        aromatic_mask = np.isin(bonds[:, 2], [5, 6, 7, 9])
        bonds[aromatic_mask, 2] = 4

        return torch.tensor(bonds)

    @property
    def bond_indices(self) -> _T:
        return self.bonds_tensor[:, :2]

    @property
    def bond_types(self) -> _T:
        return self.bonds_tensor[:, 2]

    @property
    def adjacency(self) -> _T:
        bonds = self.bonds_tensor
        bond_indices = bonds[:, :2]
        bond_types = bonds[:, 2]
        return smolF.adj_from_edges(bond_indices, bond_types, self.seq_length, symmetric=True)

    @property
    def com(self):
        return self.coords.sum(dim=0) / self.seq_length

    def __len__(self) -> int:
        return self.seq_length


    # *** Subset functions ***

    def select_atoms(self, mask: np.ndarray, str_id: Optional[str] = None) -> ProteinPocket:
        """Select atoms in the pocket using a binary np mask. True means keep the atom. Returns a copy."""

        # Numpy will throw an error if the size of the mask doesn't match the atoms so don't handle this explicitly
        atom_struc = self.atoms.copy()
        atom_struc.bonds = self.bonds.copy()
        atom_subset = atom_struc[mask]

        bond_subset = atom_subset.bonds
        atom_subset.bonds = None

        str_id = str_id if str_id is not None else self.str_id
        pocket = ProteinPocket(atom_subset, bond_subset, str_id)
        return pocket

    def remove_hs(self, str_id: Optional[str] = None) -> ProteinPocket:
        """Returns a copy of the object with hydrogens removed"""

        atom_struc = self.atoms.copy()
        atom_struc.bonds = self.bonds.copy()
        atoms_no_hs = atom_struc[atom_struc.element != "H"]

        bonds_no_hs = atoms_no_hs.bonds
        atoms_no_hs.bonds = None

        str_id = str_id if str_id is not None else self.str_id
        pocket = ProteinPocket(atoms_no_hs, bonds_no_hs, str_id=str_id)
        return pocket


    # *** Geometric functions ***

    def shift(self, shift: tuple[float, float, float]) -> ProteinPocket:
        shift_arr = np.array(shift)
        shifted = struc.translate(self.atoms, shift_arr)
        return self.copy_with(atoms=shifted)


    # *** Conversion functions ***

    @staticmethod
    def from_pocket_atoms(atoms: AtomArray, infer_res_bonds: bool = False) -> ProteinPocket:
        # Will either infer bonds or bonds will be taken from the atoms (bonds on atoms could be None)
        if infer_res_bonds:
            bonds = struc.connect_via_residue_names(atoms, inter_residue=True)
        else:
            bonds = atoms.bonds

        return ProteinPocket(atoms, bonds)

    @staticmethod
    def from_protein(
        structure: AtomArray,
        chain_id: int,
        res_ids: list[int],
        infer_res_bonds: bool = False
    ) -> ProteinPocket:
        chain = structure[structure.chain_id == chain_id]
        pocket = chain[np.isin(chain.res_id, res_ids)]
        return ProteinPocket.from_pocket_atoms(pocket, infer_res_bonds=infer_res_bonds)

    @staticmethod
    def from_bytes(data: bytes) -> ProteinPocket:
        obj = pickle.loads(data)

        check_dict_key(obj, "atoms")
        check_dict_key(obj, "bonds")
        check_dict_key(obj, "str_id")

        atoms = obj["atoms"]
        bonds = obj["bonds"]
        str_id = obj["str_id"]

        pocket = ProteinPocket(atoms, bonds, str_id=str_id)
        return pocket

    def to_geometric_mol(self) -> GeometricMol:
        """Convert pocket to Smol GeometricMol format"""

        atoms = ["Se" if el == "SE" else el for el in self.atoms.element.tolist()]
        atomics = torch.tensor([smolRD.PT.atomic_from_symbol(atom) for atom in atoms])
        coords = torch.tensor(self.atoms.coord)
        charges = torch.tensor(self.atoms.charge)

        bonds = self.bonds.as_array()
        bond_indices = torch.tensor(bonds[:, :2])
        bond_types = torch.tensor(bonds[:, 2])

        mol = GeometricMol(coords, atomics, bond_indices, bond_types, charges=charges)
        return mol

    def to_bytes(self) -> bytes:
        dict_repr = {
            "atoms": self.atoms,
            "bonds": self.bonds,
            "str_id": self.str_id
        }
        byte_obj = pickle.dumps(dict_repr, protocol=PICKLE_PROTOCOL)
        return byte_obj

    def to_prolif(self) -> plf.Molecule:
        # Create a copy of the holo with chain id always only char
        struc_copy = self.atoms.copy()
        struc_copy.chain_id = ["A"] * len(struc_copy)
        pocket_copy = ProteinPocket(struc_copy, self.bonds)

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Write to pdb but don't include bonds since this doesn't seem to be working for pdb files
            write_path = Path(tmp_dir) / f"pocket.pdb"
            pocket_copy.write_pdb(write_path, include_bonds=False)

            # Create prolif molecule by first reading using MDAnalysis
            holo_mda = mda.Universe(str(write_path.resolve()), guess_bonds=True)
            holo_mol = plf.Molecule.from_mda(holo_mda)

        return holo_mol


    # *** IO functions ***

    def write_cif(self, filepath: Union[str, Path], include_bonds: bool = False) -> None:
        if include_bonds:
            self.atoms.bonds = self.bonds
        else:
            self.atoms.bonds = None

        cif_file = pdbx.CIFFile()
        pdbx.set_structure(cif_file, self.atoms, include_bonds=include_bonds)
        cif_file.write(Path(filepath))

        if include_bonds:
            self.atoms.bonds = None

    def write_pdb(self, filepath: Union[str, Path], include_bonds: bool = False) -> None:
        """Note that all chains must have a one character chain id to be a valid pdb file"""

        if include_bonds:
            self.atoms.bonds = self.bonds
        else:
            self.atoms.bonds = None

        pdb_file = pdb.PDBFile()
        pdb.set_structure(pdb_file, self.atoms)
        pdb_file.write(Path(filepath))

        if include_bonds:
            self.atoms.bonds = None


    # *** Other helper functions ***

    def copy(self) -> ProteinPocket:
        """Creates a deep copy of this object"""

        atom_copy = self.atoms.copy()
        bond_copy = self.bonds.copy()
        str_id_copy = self.str_id[:] if self.str_id is not None else None

        pocket_copy = ProteinPocket(atom_copy, bond_copy, str_id_copy)
        return pocket_copy

    def copy_with(
        self,
        atoms: Optional[AtomArray] = None,
        bonds: Optional[BondList] = None
    ) -> ProteinPocket:

        atom_copy = atoms if atoms is not None else self.atoms.copy()
        bond_copy = bonds if bonds is not None else self.bonds.copy()
        str_id_copy = self.str_id[:] if self.str_id is not None else None

        pocket_copy = ProteinPocket(atom_copy, bond_copy, str_id_copy)
        return pocket_copy

    def _check_atom_array(self, atoms: AtomArray) -> None:
        annotations = atoms.get_annotation_categories()

        # coord doesn't exist in annotations but should always be in atom array
        # so no need to check for coords

        # Check required annotations are provided
        check_dict_key(annotations, "res_name", "atom array")
        check_dict_key(annotations, "element", "atom array")

    def _check_bond_types(self, bonds: BondList):
        bond_arr = bonds.as_array()
        unsupported_bonds = np.isin(bond_arr[:, 2], [4, 8])
        if unsupported_bonds.any():
            raise ValueError(f"Unsupported bond types found in bonds")



# ****************************************
# ***** Protein Pocket Complex Class *****
# ****************************************


class PocketComplex:
    def __init__(
        self,
        protein: ProteinPocket,
        ligand: GeometricMol,
        apo: Optional[ProteinPocket] = None,
        interactions: Optional[pli.BindingInteractions] = None,
        metadata: Optional[dict] = None
    ):
        metadata = {} if metadata is None else metadata

        check_type(protein, ProteinPocket, name="protein")
        check_type(ligand, GeometricMol, "ligand")

        if apo is not None:
            check_type(apo, ProteinPocket, name="apo")

        if interactions is not None:
            check_type(interactions, pli.BindingInteractions, name="interactions")

        if metadata is not None:
            check_type(metadata, dict, name="metadata")

        PocketComplex._check_holo_apo_match(protein, apo)
        PocketComplex._check_interactions(interactions, protein, ligand)

        self.protein = protein
        self.ligand = ligand
        self.apo = apo
        self.interactions = interactions
        self.metadata = metadata

    def __len__(self) -> int:
        return self.seq_length

    @property
    def seq_length(self) -> int:
        return len(self.ligand) + len(self.protein)

    @property
    def system_id(self) -> str:
        return self.metadata.get("system_id")

    @property
    def coords(self) -> _T:
        """Returns concatentation of protein and ligand coords."""
        return torch.cat((self.ligand.coords, self.protein.coords), dim=0)

    @property
    def atomics(self) -> _T:
        """Returns concatentation of protein and ligand atomics."""
        return torch.cat((self.ligand.atomics, self.protein.atomics), dim=0)

    @property
    def charges(self) -> _T:
        """Returns concatentation of protein and ligand charges."""
        return torch.cat((self.ligand.charges, self.protein.charges), dim=0)

    @property
    def res_names(self) -> list[str]:
        """Returns concatentation of protein and ligand residue names ('LIG' for all ligand atoms)."""
        return self.ligand.res_names + self.protein.res_names

    @property
    def bonds(self) -> _T:
        """Returns concatentation of protein and ligand bonds"""

        # Shift the pocket bond indices to match the new atom indices
        pocket_bonds = self.protein.bonds_tensor
        pocket_bonds[:, :2] += len(self.ligand)

        return torch.cat((self.ligand.bonds, pocket_bonds), dim=0)

    @property
    def bond_indices(self) -> _T:
        return self.bonds[:, :2]

    @property
    def bond_types(self) -> _T:
        return self.bonds[:, 2]

    @property
    def adjacency(self) -> _T:
        bond_indices = self.bond_indices
        bond_types = self.bond_types
        return smolF.adj_from_edges(bond_indices, bond_types, self.seq_length, symmetric=True)

    @property
    def ligand_mask(self) -> _T:
        """Returns a 1D mask, 1 for ligand, 0 for pocket."""

        mask = ([1] * len(self.ligand)) + ([0] * len(self.protein))
        return torch.tensor(mask, dtype=torch.int)

    @property
    def com(self):
        return self.coords.sum(dim=0) / self.seq_length

    def to_bytes(self) -> bytes:
        dict_repr = {
            "holo": self.protein.to_bytes(),
            "ligand": self.ligand.to_bytes(),
            "metadata": self.metadata
        }

        if self.apo is not None:
            dict_repr["apo"] = self.apo.to_bytes()

        if self.interactions is not None:
            dict_repr["interactions"] = self.interactions.to_bytes()

        byte_obj = pickle.dumps(dict_repr, protocol=PICKLE_PROTOCOL)
        return byte_obj

    @staticmethod
    def from_bytes(data: bytes) -> PocketComplex:
        obj = pickle.loads(data)

        check_dict_key(obj, "holo")
        check_dict_key(obj, "ligand")
        check_dict_key(obj, "metadata")

        holo = ProteinPocket.from_bytes(obj["holo"])
        ligand = GeometricMol.from_bytes(obj["ligand"])

        apo = None
        if obj.get("apo") is not None:
            apo = ProteinPocket.from_bytes(obj["apo"])

        interactions = None
        if obj.get("interactions") is not None:
            interactions = pli.BindingInteractions.from_bytes(obj["interactions"])

        system = PocketComplex(
            holo,
            ligand,
            apo=apo,
            interactions=interactions,
            metadata=obj["metadata"]
        )
        return system

    # TODO check this works correctly for interactions
    def remove_hs(self, include_ligand: bool = True) -> PocketComplex:
        """Remove hydrogen atoms, by default Hs are only removed from the protein."""

        protein_atom_mask = self.protein.atoms.element != "H"
        protein_subset = self.protein.select_atoms(protein_atom_mask)

        apo_subset = None
        if self.apo is not None:
            apo_subset = self.apo.select_atoms(protein_atom_mask)

        ligand_subset = self.ligand
        ligand_atom_mask = np.ones(len(self.ligand), dtype=bool)

        if include_ligand:
            ligand_atom_mask = (self.ligand.atomics != 1).numpy()
            ligand_subset = self.ligand.remove_hs()

        interactions_subset = None
        if self.interactions is not None:
            subset_arr = self.interactions.array[protein_atom_mask, ligand_atom_mask, :]
            interactions_subset = pli.BindingInteractions(self.interactions.interaction_types, subset_arr)

        subset = PocketComplex(
            protein_subset,
            ligand_subset,
            apo=apo_subset,
            interactions=interactions_subset,
            metadata=self.metadata
        )
        return subset

    # TODO
    def remove_heavy_atom_hbonds(self) -> PocketComplex:
        """Remove any h-bonds where both interacting atoms are heavy"""
        raise NotImplementedError()

    def store_metrics_(self):
        self.metadata["metrics"] = calc_system_metrics(self)

    def copy_with(
        self,
        protein: Optional[ProteinPocket] = None,
        ligand: Optional[GeometricMol] = None,
        apo: Optional[ProteinPocket] = None,
        interactions: Optional[np.ndarray] = None
    ):

        protein_copy = self.protein.copy() if protein is None else protein
        ligand_copy = self.ligand.copy() if ligand is None else ligand

        if apo is None:
            apo_copy = self.apo.copy() if self.apo is not None else None
        else:
            apo_copy = apo

        if interactions is None:
            interactions_copy = np.copy(self.interactions) if self.interactions is not None else None
        else:
            interactions_copy = interactions

        metadata_copy = copy.deepcopy(self.metadata)

        complex_copy = PocketComplex(
            protein_copy,
            ligand_copy,
            apo=apo_copy,
            interactions=interactions_copy,
            metadata=metadata_copy
        )
        return complex_copy

    def zero_com(self) -> PocketComplex:
        system_shift = (- self.com).tolist()
        shifted_ligand = self.ligand.shift(tuple(system_shift))
        shifted_protein = self.protein.shift(tuple(system_shift))
        shifted_apo = self.apo.shift(tuple(system_shift)) if self.apo is not None else None
        shifted = self.copy_with(protein=shifted_protein, ligand=shifted_ligand, apo=shifted_apo)
        return shifted

    @staticmethod
    def _check_holo_apo_match(holo: ProteinPocket, apo: ProteinPocket):
        if apo is None:
            return

        # Check sizes match
        if len(holo) != len(apo):
            raise ValueError(f"Apo and holo must have the same number of atoms, got {len(apo)} and {len(holo)}")

        # Check atom names match
        if not (holo.atoms.atom_name == apo.atoms.atom_name).all():
            raise ValueError("All apo and holo atom names must match.")

        # Check bonds match (biotite checks deep equality and return a single bool)
        if holo.bonds != apo.bonds:
            raise ValueError("All apo and holo bonds must match.")

    @staticmethod
    def _check_interactions(interactions, holo, ligand):
        if interactions is None:
            return

        int_shape = tuple(interactions.array.shape)

        if int_shape[0] != len(holo):
            err = f"Dim 0 of interactions must match the length of the holo pocket, got {int_shape[0]} and {len(holo)}"
            raise ValueError(err)

        if int_shape[1] != len(ligand):
            err = f"Dim 1 of interactions must match the length of the ligand, got {int_shape[0]} and {len(ligand)}"
            raise ValueError(err)


# **************************************
# ***** Protein Pocket Batch Class *****
# **************************************


class ProteinPocketBatch(Sequence):
    def __init__(
        self,
        pockets: list[ProteinPocket],
        element_vocab: Optional[Vocabulary] = None,
        atom_name_vocab: Optional[Vocabulary] = None,
        res_name_vocab: Optional[Vocabulary] = None,
        charge_vocab: Optional[Vocabulary] = None,
    ):
        for pocket in pockets:
            check_type(pocket, ProteinPocket, "pocket")

        self._pockets = pockets

        self._element_vocab = element_vocab
        self._atom_name_vocab = atom_name_vocab
        self._res_name_vocab = res_name_vocab
        self._charge_vocab = charge_vocab


    # *** Properties ***

    @property
    def seq_length(self) -> list[int]:
        return [pocket.seq_length for pocket in self._pockets]

    @property
    def batch_size(self) -> int:
        return len(self._pockets)

    @property
    def coords(self) -> _T:
        coord_tensors = [poc.coords for poc in self._pockets]
        return smolF.pad_tensors(coord_tensors).float()

    @property
    def atom_symbols(self) -> _T:
        if self._element_vocab is None:
            raise ValueError("Element vocabulary must be set before producing batched atom symbol indices.")

        elements = [self._element_vocab.indices_from_tokens(poc.atom_symbols) for poc in self._pockets]
        element_tensors = [torch.tensor(elems) for elems in elements]
        return smolF.pad_tensors(element_tensors).long()

    @property
    def charges(self) -> _T:
        if self._charge_vocab is None:
            raise ValueError("Charge vocabulary must be set before producing batched charge indices.")

        charges = [self._charge_vocab.indices_from_tokens(poc.charges) for poc in self._pockets]
        charge_tensors = [torch.tensor(charge) for charge in charges]
        return smolF.pad_tensors(charge_tensors).long()

    @property
    def atom_names(self) -> _T:
        if self._atom_name_vocab is None:
            raise ValueError("Atom name vocabulary must be set before producing batched atom name indices.")

        atom_names = [self._atom_name_vocab.indices_from_tokens(poc.atom_names) for poc in self._pockets]
        atom_name_tensors = [torch.tensor(names) for names in atom_names]
        return smolF.pad_tensors(atom_name_tensors).long()

    @property
    def res_names(self) -> _T:
        if self._res_name_vocab is None:
            raise ValueError("Residue name vocabulary must be set before producing batched residue name indices.")

        res_names = [self._res_name_vocab.indices_from_tokens(poc.res_names) for poc in self._pockets]
        res_name_tensors = [torch.tensor(names) for names in res_names]
        return smolF.pad_tensors(res_name_tensors).long()

    @property
    def adjacency(self) -> _T:
        n_atoms = max(self.seq_length)

        adjs = []
        for pocket in self._pockets:
            adj = smolF.adj_from_edges(pocket.bond_indices, pocket.bond_types, n_atoms, symmetric=True)
            adjs.append(adj)

        return torch.stack(adjs).long()

    @property
    def mask(self) -> _T:
        """Returns a tensor of shape [n_pockets, n_atoms in largest protein]. 1 for real atoms, 0 for padded atoms."""
        masks = [torch.ones(len(pocket)) for pocket in self._pockets]
        return smolF.pad_tensors(masks).long()


    # *** Sequence methods ***

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, item: int) -> ProteinPocket:
        return self._pockets[item]
    

# **************************************
# ***** Pocket Complex Batch Class *****
# **************************************


class PocketComplexBatch(Sequence):
    def __init__(self, systems: list[PocketComplex]):
        for system in systems:
            check_type(system, PocketComplex, "system")

        self._systems = systems


    # *** Useful properties ***

    @property
    def seq_length(self) -> list[int]:
        return [system.seq_length for system in self._systems]

    @property
    def batch_size(self) -> int:
        return len(self._systems)

    @property
    def coords(self) -> _T:
        coords = [system.coords for system in self._systems]
        return smolF.pad_tensors(coords)

    @property
    def atomics(self) -> _T:
        atomics = [system.atomics for system in self._systems]
        return smolF.pad_tensors(atomics)

    @property
    def charges(self) -> _T:
        charges = [system.charges for system in self._systems]
        return smolF.pad_tensors(charges)

    @property
    def bonds(self) -> _T:
        bonds = [system.bonds for system in self._systems]
        return smolF.pad_tensors(bonds)

    @property
    def bond_indices(self) -> _T:
        return self.bonds[:, :, :2]

    @property
    def bond_types(self) -> _T:
        return self.bonds[:, :, 2]

    @property
    def mask(self) -> _T:
        """Returns a tensor of shape [n_systems, n_atoms in largest system]. 1 for real atoms, 0 for padded atoms."""
        masks = [torch.ones(len(system)) for system in self._systems]
        return smolF.pad_tensors(masks)

    @property
    def ligand_mask(self) -> _T:
        """Returns a padded ligand mask for the batch. 0 for pad atoms, 1 for ligand atoms, 2 for pocket atoms."""
        masks = [system.ligand_mask for system in self._systems]
        return smolF.pad_tensors(masks)


    # *** Sequence methods ***

    def __len__(self) -> int:
        return self.batch_size

    def __getitem__(self, item: int) -> PocketComplex:
        return self._systems[item]


    # *** Helper methods ***
    def remove_hs(self, include_ligand: Optional[bool] = True):
        subset_systems = [system.remove_hs(include_ligand=include_ligand) for system in self._systems]
        return PocketComplexBatch(subset_systems)


    # *** IO methods ***

    def to_bytes(self) -> bytes:
        system_bytes = [system.to_bytes() for system in self._systems]
        return pickle.dumps(system_bytes)

    @staticmethod
    def from_bytes(data: bytes) -> PocketComplexBatch:
        systems = [PocketComplex.from_bytes(system) for system in pickle.loads(data)]
        return PocketComplexBatch(systems)

    # *** Other methods ***

    @staticmethod
    def from_batches(batches: list[PocketComplexBatch]) -> PocketComplexBatch:
        all_systems = [system for batch in batches for system in batch]
        return PocketComplexBatch(all_systems)
