
from __future__ import annotations

import h5py
import numpy as np
from rdkit import Chem
from typing import Optional, Union
from collections.abc import Sequence

import dataloading.util.rdkit as smolRD
from dataloading.repr.lazydata import LazyData
from dataloading.repr.util import check_shape_len, check_shapes_equal, check_type, check_dict_key


TArr = np.ndarray


class AtomSet(Sequence):
    def __init__(self, atomics: Union[TArr, LazyData], charges: Union[TArr, LazyData, None] = None):
        check_type(atomics, [np.ndarray, LazyData], "atomics")
        check_shape_len(atomics, 1, "atomics")

        # Assume all formal charges to 0 if they are not provided
        # This is not true for the other optional features
        charges = np.zeros_like(atomics) if charges is None else charges

        check_type(charges, [np.ndarray, LazyData], "charges")
        check_shape_len(charges, 1, "charges")
        check_shapes_equal(atomics, charges, 0)

        # Store data in 16 bit arrays if the data has been read from disk
        # TODO also support memmapped np arrays here
        atomics = atomics.astype(np.int16) if isinstance(atomics, np.ndarray) else atomics
        charges = charges.astype(np.int16) if isinstance(charges, np.ndarray) else charges

        self._atomics = atomics
        self._charges = charges


    # *** Publicly exposed properties ***

    @property
    def atomics(self) -> TArr:
        """Returns array of shape [n_atoms,]"""

        if isinstance(self._atomics, LazyData):
            return self._atomics.read().astype(np.int16)

        return self._atomics

    @property
    def charges(self) -> TArr:
        """Returns array of shape [n_atoms,]"""

        if isinstance(self._charges, LazyData):
            return self._charges.read().astype(np.int16)

        return self._charges

    @property
    def charged_symbols(self) -> list[str]:
        atoms = [smolRD.PT.symbol_from_atomic(atomic) for atomic in self.atomics.tolist()]
        charged_atoms = [f"{atom}_{str(charge)}" for atom, charge in zip(atoms, self.charges.tolist())]
        return charged_atoms

    @property
    def seq_length(self) -> int:
        return len(self)


    # *** Basic indexing and utility functions ***

    def __len__(self) -> int:
        # Both np arr and H5Data provide length functions, so we don't need to force a read
        return len(self._atomics)

    def __getitem__(self, index: Union[int, TArr]) -> Union[AtomSet, tuple[int, int]]:
        """Get an item from the set of atoms.

        The index can be provided as either an int or a numpy array. If index is an array this provides numpy style
        indexing and returns another AtomSet of indexed atoms. If index is an int this function just provides simple
        indexing and returns a tuple of (atomic, charge)
        """

        if isinstance(index, int):
            atomic = self.atomics[index].item()
            charge = self.charges[index].item()
            return atomic, charge

        if isinstance(index, np.ndarray):
            atomics = self.atomics[index]
            charges = self.charges[index]
            atoms = self.copy_with(atomics=atomics, charges=charges)
            return atoms

        raise TypeError("index must be either an int or an np array.")

    def copy_with(self, atomics: Optional[TArr] = None, charges: Optional[TArr] = None) -> AtomSet:
        atomics = self.atomics.copy() if atomics is None else atomics.copy()
        charges = self.charges.copy() if charges is None else charges.copy()
        atoms = AtomSet(atomics, charges=charges)
        return atoms

    def copy(self) -> AtomSet:
        return self.copy_with()

    def permute_atoms(self, indices: Union[list[int], TArr]) -> AtomSet:
        """Used for permuting atom order.
        
        Can be used for reordering or taking a subset, but not for duplicating.

        Args:
            indices (list[int] or np.ndarray): Ordering of atoms requested for the new set.

        Returns:
            AtomSet: Atom set with atoms reodered according to indices.
        """

        indices = np.array(indices)

        if len(set(indices.tolist())) != len(indices.tolist()):
            raise ValueError(f"Indices list cannot contain duplicates.")

        if indices.min().item() < 0:
            raise ValueError("Indices cannot be negative.")

        if indices.max().item() >= self.seq_length:
            raise ValueError(f"Index {max(indices)} is out of bounds for atom set with {self.seq_length} atoms.")

        atoms = self[indices]
        return atoms

    def pad(self, n_atoms: int, pad_atomic: int = 0, pad_charge: int = 0) -> AtomSet:
        """Pad the atoms to length n_atoms using pad_atomics and pad_charge as pad tokens for atomics and charges"""

        if n_atoms < len(self):
            raise ValueError(f"Cannot pad to fewer atoms than exist in the molecule.")

        if n_atoms == len(self):
            return self.copy()

        n_pad_atoms = n_atoms - len(self)
        pad_atomics = np.array([pad_atomic] * n_pad_atoms)
        pad_charges = np.array([pad_charge] * n_pad_atoms)

        atomics = np.concat((self.atomics, pad_atomics), axis=0)
        charges = np.concat((self.charges, pad_charges), axis=0)

        return self.copy_with(atomics=atomics, charges=charges)


    # *** IO and conversion utility functions ***

    @staticmethod
    def from_rdkit(mol: Chem.rdchem.Mol) -> AtomSet:
        atomics = [atom.GetAtomicNum() for atom in mol.GetAtoms()]
        charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]

        atomics = np.array(atomics)
        charges = np.array(charges)

        atoms = AtomSet(atomics, charges=charges)
        return atoms

    @staticmethod
    def from_dict(dict_repr) -> AtomSet:
        check_dict_key(dict_repr, "atomics")
        check_dict_key(dict_repr, "charges")

        atomics = dict_repr["atomics"]
        charges = dict_repr["charges"]

        return AtomSet(atomics, charges=charges)

    def to_dict(self) -> dict[str, np.ndarray]:
        dict_repr = {
            "atomics": self.atomics,
            "charges": self.charges
        }
        return dict_repr

    @staticmethod
    def atoms_from_arrays(array_map: dict[str, Union[np.ndarray, h5py.Dataset]]) -> list[AtomSet]:
        """Convert merged arrays back into AtomSets"""

        check_dict_key(array_map, "sizes", "atom array map")
        check_dict_key(array_map, "atomics", "atom array map")
        check_dict_key(array_map, "charges", "atom array map")

        # Read sizes of atom sets into memory
        sizes = np.array(array_map["sizes"][()]).tolist()

        # Check all provided arrays have same total number of atoms (except sizes which measures n_mols)
        array_lens = [arr.shape[0] for name, arr in array_map.items() if name != "sizes"]
        if not all([arr_len == array_lens[0] for arr_len in array_lens]):
            raise RuntimeError("All provided atom arrays must be the same length.")

        split_arr_map = {name: AtomSet._split_array(arr, sizes) for name, arr in array_map.items()}

        atomics_arrs = split_arr_map["atomics"]
        charges_arrs = split_arr_map["charges"]

        atom_sets = []
        for atomics, charges in zip(atomics_arrs, charges_arrs):
            atom_set = AtomSet(atomics, charges)
            atom_sets.append(atom_set)

        return atom_sets

    @staticmethod
    def arrays_from_atoms(atom_sets: list[AtomSet]) -> dict[str, np.ndarray]:
        """Merge multiple atom sets into a dictionary of arrays.

        Many atom sets are stored together to allow efficient initialisation.

        Each array will correspond to one 'column' of the data (eg. atomics, charges) but only if these are present
        in all provided atom sets. The indices into the dictionary correspond to internal names given to the features.

        All provided atom sets must have the same set of columns.
        """

        # All atom sets will have atomics and charges (charges are set to 0 if not provided)
        atomics = np.concat([atoms.atomics for atoms in atom_sets]).astype(np.int16)
        charges = np.concat([atoms.charges for atoms in atom_sets]).astype(np.int16)

        sizes = np.array([len(atoms) for atoms in atom_sets])

        # TODO check that all atom sets have set of features when more features are added

        arrays = {
            "atomics": atomics,
            "charges": charges,
            "sizes": sizes
        }
        return arrays

    @staticmethod
    def _split_array(arr: Union[np.ndarray, h5py.Dataset], sizes: list[int]) -> list[Union[LazyData, np.ndarray]]:
        is_hdf5 = isinstance(arr, h5py.Dataset)

        if (not is_hdf5) and (not isinstance(arr, np.ndarray)):
            raise TypeError(f"Each array must be either np.ndarray or h5py.Dataset, got {type(arr)}")

        arr = arr.copy() if not is_hdf5 else arr

        curr_idx = 0
        splits = []

        for n_atoms in sizes:
            if is_hdf5:
                split_arr = LazyData(arr, curr_idx, n_atoms)
            else:
                split_arr = arr[curr_idx : curr_idx + n_atoms]

            splits.append(split_arr)
            curr_idx += n_atoms

        return splits
