from __future__ import annotations

import torch
import numpy as np
from typing import Union
from abc import ABC, abstractmethod

from dataloading.repr import GraphBatch


# *** Abstract class for all Smol data types ***

class SmolDataset(ABC, torch.utils.data.Dataset):
    def __init__(self, smol_data, transform=None):
        super().__init__()

        self._data = smol_data
        self.transform = transform

    @property
    def hparams(self):
        return {}

    @property
    def lengths(self):
        return self._data.lengths

    def __len__(self):
        return len(self._data)

    def __getitem__(self, item):
        molecule = self._data[item]
        if self.transform is not None:
            molecule = self.transform(molecule)

        return molecule

    @abstractmethod
    def sample(self, n_items, replacement=False):
        pass

    @abstractmethod
    def close(self):
        pass

    @staticmethod
    @abstractmethod
    def load(data_path, transform=None):
        pass


# *** SmolDataset implementations ***

class GraphDataset(SmolDataset):
    def sample(self, n_items, replacement=False):
        mol_samples = np.random.choice(list(self._data), n_items, replace=replacement)
        hdf5_files = self._data._open_fps
        data = GraphBatch(mol_samples, hdf5_file=hdf5_files)
        return GraphDataset(data, transform=self.transform)

    def subset(self, idxs):
        subset_mols = [self._data[idx] for idx in idxs]
        hdf5_files = self._data._open_fps
        data = GraphBatch(subset_mols, hdf5_file=hdf5_files)
        return GraphDataset(data, transform=self.transform)

    def select(self, select_fn):
        """select_fn should return True to keep the mol, False to remove"""

        selected = [mol for mol in self._data if select_fn(mol)]
        hdf5_files = self._data._open_fps
        data = GraphBatch(selected, hdf5_file=hdf5_files)
        return GraphDataset(data, transform=self.transform)

    def split(self, split: Union[int, list[int]]) -> tuple[GraphDataset, GraphDataset]:
        """split is either a number of mols to split off or a list of mol indices"""

        if isinstance(split, int):
            split = np.random.choice(list(range(len(self._data))), split, replace=False)

        split_idxs_set = set(split)
        non_split_idxs = [idx for idx in range(len(self._data)) if idx not in split_idxs_set]

        split_subset = self.subset(split)
        other_subset = self.subset(non_split_idxs)

        return split_subset, other_subset

    def close(self):
        self._data.close_hdf5()

    @staticmethod
    def load(data_path, transform=None, n_shards=None):
        batch = GraphBatch.load(data_path, n_shards=n_shards)
        return GraphDataset(batch, transform=transform)

