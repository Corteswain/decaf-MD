from __future__ import annotations

import pickle
import numpy as np
import prolif as plf
from typing import Union

import dataloading.repr.protein as protein
from dataloading.repr.util import PICKLE_PROTOCOL, check_dict_key


# All possible prolif interactions types where PiStacking includes both edge-to-face and face-to-face
# Users must use a subset of this list when specifying interactions
PROLIF_INTERACTIONS = [
    "Hydrophobic",
    "VdWContact",
    "MetalAcceptor",
    "MetalDonor",
    "Cationic",
    "Anionic",
    "XBAcceptor",
    "XBDonor",
    "CationPi",
    "PiCation",
    "PiStacking",
    "HBAcceptor",
    "HBDonor"
]

GROUP_METAL_MAP = {
    "MetalAcceptor": "metal-interaction",
    "MetalDonor": "metal-interaction"
}

GROUP_IONIC_MAP = {
    "Cationic": "ionic-interaction",
    "Anionic": "ionic-interaction"
}

GROUP_HALOGEN_MAP = {
    "XBAcceptor": "halogen-bond",
    "XBDonor": "halogen-bond"
}

GROUP_PI_MAP = {
    "CationPi": "pi-cation",
    "PiCation": "pi-cation"
}

GROUP_HBOND_MAP = {
    "HBAcceptor": "hydrogen-bond",
    "HBDonor": "hydrogen-bond"
}


# *** Specific Util functions ***

def _check_interaction_types_exist(interaction_types):
    for int_type in interaction_types:
        if int_type not in PROLIF_INTERACTIONS:
            raise ValueError(f"Interaction type {int_type} is not recognised.")
        

# Check that all interactions in check_interactions exist in interaction_profile
def _check_interaction_profile(check_interactions, interaction_profile):
    for int_type in check_interactions:
        if int_type not in interaction_profile:
            raise ValueError(f"Interaction type {int_type} not found in current interaction profile.")


# ****************************
# *** Binding Interactions ***
# ****************************


class BindingInteractions:
    """A class for extracting and representing interactions between a protein pocket and a ligand.
    
    Interactions are extracted using Prolif and stored in bit vectors with one vector for each possible pair of atoms
    between the protein and the ligand.
    """

    def __init__(self, interaction_types: list[str], interaction_arr: np.ndarray):
        if len(interaction_arr.shape) != 3:
            raise ValueError(f"interaction_arr must have 3 dimensions, got shape {interaction_arr.shape}")

        n_ints = len(interaction_types)
        arr_dim = interaction_arr.shape[-1]
        if n_ints != arr_dim:
            raise ValueError(f"Number of interaction types must match final dim of arr, got {n_ints} and {arr_dim}")

        self.interaction_types = interaction_types
        self.interaction_arr = interaction_arr

    @property
    def array(self) -> np.ndarray:
        return self.interaction_arr.copy()


    # *** Conversion functions ***

    @staticmethod
    def from_system(system: protein.PocketComplex, interaction_types: list[str] = None) -> BindingInteractions:
        if interaction_types is not None:
            _check_interaction_types_exist(interaction_types)

        # By default look for all interaction types
        interaction_types = PROLIF_INTERACTIONS if interaction_types is None else interaction_types
        interaction_arr = BindingInteractions.interaction_array(system, interaction_types)
        return BindingInteractions(interaction_types, interaction_arr)

    @staticmethod
    def from_bytes(data: bytes):
        obj = pickle.loads(data)

        check_dict_key(obj, "interaction-types")
        check_dict_key(obj, "interaction-arr")

        int_types = obj["interaction-types"]
        int_arr = obj["interaction-arr"]

        return BindingInteractions(int_types, int_arr)

    def to_bytes(self):
        data_dict = {
            "interaction-types": self.interaction_types,
            "interaction-arr": self.interaction_arr
        }
        return pickle.dumps(data_dict, protocol=PICKLE_PROTOCOL)


    # *** Useful functions ***

    def subset(self, interaction_types: list[str]) -> BindingInteractions:
        _check_interaction_profile(interaction_types, self.interaction_types)
        int_type_mask = np.array([int_type in interaction_types for int_type in self.interaction_types])
        interaction_arr = self.interaction_arr[:, :, int_type_mask]
        subset_interactions = BindingInteractions(interaction_types, interaction_arr)
        return subset_interactions

    def group_metal_interactions(self) -> BindingInteractions:
        return self._group_interactions_from_map(GROUP_METAL_MAP)

    def group_ionic_interactions(self) -> BindingInteractions:
        return self._group_interactions_from_map(GROUP_IONIC_MAP)

    def group_halogen_interactions(self) -> BindingInteractions:
        return self._group_interactions_from_map(GROUP_HALOGEN_MAP)

    def group_pi_cation_interactions(self) -> BindingInteractions:
        return self._group_interactions_from_map(GROUP_PI_MAP)

    def group_hbond_interactions(self) -> BindingInteractions:
        return self._group_interactions_from_map(GROUP_HBOND_MAP)

    def group_interactions(self, include_hbond: bool = True) -> BindingInteractions:
        interaction_obj = self.copy()

        if all([int_type in self.interaction_types for int_type in GROUP_METAL_MAP.keys()]):
            interaction_obj = interaction_obj.group_metal_interactions()

        if all([int_type in self.interaction_types for int_type in GROUP_IONIC_MAP.keys()]):
            interaction_obj = interaction_obj.group_ionic_interactions()

        if all([int_type in self.interaction_types for int_type in GROUP_HALOGEN_MAP.keys()]):
            interaction_obj = interaction_obj.group_halogen_interactions()

        if all([int_type in self.interaction_types for int_type in GROUP_PI_MAP.keys()]):
            interaction_obj = interaction_obj.group_pi_cation_interactions()

        if include_hbond and all([int_type in self.interaction_types for int_type in GROUP_HBOND_MAP.keys()]):
            interaction_obj = interaction_obj.group_hbond_interactions()

        return interaction_obj

    def _group_interactions_from_map(self, group_map):
        _check_interaction_profile(list(group_map.keys()), self.interaction_types)

        # Get the list of new interaction types by either looking up in the group map or using the current type
        grouped_interaction_types = [group_map.get(int_type, int_type) for int_type in self.interaction_types]
        grouped_interaction_types = list(set(grouped_interaction_types))
        interaction_idx_map = {int_type: idx for idx, int_type in enumerate(grouped_interaction_types)}

        arr_shape = (*self.interaction_arr.shape[:-1], len(grouped_interaction_types))
        grouped_arr = np.zeros(arr_shape, dtype=np.int8)

        # Add the old interactions onto the new array in their grouped locations
        for int_idx, int_type in enumerate(self.interaction_types):
            grouped_int_type = group_map.get(int_type, int_type)
            grouped_int_idx = interaction_idx_map[grouped_int_type]
            curr_interactions = self.interaction_arr[:, :, int_idx]
            grouped_arr[:, :, grouped_int_idx] += curr_interactions

        # Ensure that all bits are either zero or one
        grouped_arr = np.minimum(grouped_arr, 1)
        interactions = BindingInteractions(grouped_interaction_types, grouped_arr)
        return interactions

    def copy(self):
        interaction_types = self.interaction_types[:]
        interaction_arr = np.copy(self.interaction_arr)
        return BindingInteractions(interaction_types, interaction_arr)


    # *** Prolif interaction functions ***

    @staticmethod
    def interaction_array(
        system: protein.PocketComplex,
        interaction_types: list[str] = None,
        return_fp: bool = False
    ) -> Union[np.ndarray, tuple[np.ndarray, plf.Fingerprint]]:
        """Build an atom-level interaction array, array shape [n_atoms_ligand, n_atoms_pocket, n_int_types]"""

        if interaction_types is not None:
            _check_interaction_types_exist(interaction_types)

        interaction_types = PROLIF_INTERACTIONS if interaction_types is None else interaction_types
        plf_interaction_map = {int_type: idx for idx, int_type in enumerate(interaction_types)}

        plf_fp = BindingInteractions.interaction_fp(system, interaction_types)
        atom_interactions = BindingInteractions._interactions_from_ifp(plf_fp.ifp[0])

        # Create a bit vector for each protein-ligand atom pair and set the bits for the given interactions
        arr_shape = (len(system.holo), len(system.ligand), len(interaction_types))
        interaction_arr = np.zeros(arr_shape, dtype=np.int8)

        for int_type, p_idx, l_idx in atom_interactions:
            int_idx = plf_interaction_map[int_type]
            interaction_arr[p_idx, l_idx, int_idx] = 1

        if return_fp:
            return interaction_arr, plf_fp

        return interaction_arr

    @staticmethod
    def interaction_fp(system: protein.PocketComplex, interaction_types: list[str] = None) -> plf.Fingerprint:
        """Run the prolif interaction algorithm and retrun the prolif IFP object"""

        if interaction_types is not None:
            _check_interaction_types_exist(interaction_types)

        interaction_types = PROLIF_INTERACTIONS if interaction_types is None else interaction_types
        holo_mol, ligand_mol = BindingInteractions.prepare_prolif_mols(system)
        plf_fp = plf.Fingerprint(interaction_types, count=True)
        plf_fp.run_from_iterable([ligand_mol], holo_mol, residues="all", progress=False)
        return plf_fp

    @staticmethod
    def prepare_prolif_mols(
        system: protein.PocketComplex,
        lig_resname="LIG",
        lig_resnumber=-1
    ) -> tuple[plf.Molecule, plf.Molecule]:
        """Create prolif molecules for pocket and ligand."""

        holo_mol = system.holo.to_prolif()
        ligand_rdkit = system.ligand.to_rdkit()
        ligand_mol = plf.Molecule.from_rdkit(ligand_rdkit, resname=lig_resname, resnumber=lig_resnumber)
        return holo_mol, ligand_mol

    @staticmethod
    def _interactions_from_ifp(ifp):
        """Loops through the interactions obtained from Prolif to provide them in list format.

        Interactions are returned as a list of tuples [(<interaction_type>, <protein_atom_idx>, <ligand_atom_idx>)]

        Note that for interactions which involve mutliple atoms in ligand or protein (eg. Pi interactions), all
        possible pairings of atoms will be listed. So for pi stacking interactions, for example, 36 interactions will
        be provided for two interacting 6-member rings.
        """

        interaction_list = []
        for _, res_interactions in ifp.items():
            for int_type, interactions in res_interactions.items():
                for interaction in interactions:
                    l_atom_idxs = interaction["parent_indices"]["ligand"]
                    p_atom_idxs = interaction["parent_indices"]["protein"]
                    int_tuples = [(int_type, p_idx, l_idx) for p_idx in p_atom_idxs for l_idx in l_atom_idxs]
                    interaction_list.extend(int_tuples)

        return interaction_list
