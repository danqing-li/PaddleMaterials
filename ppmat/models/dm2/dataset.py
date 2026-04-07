# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Dataset and data utilities for DM2 amorphous material generation.
"""

import numpy as np
import paddle
from sklearn.preprocessing import LabelEncoder


class GraphData:
    """Simple graph data container replacing torch_geometric.data.Data."""

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def clone(self):
        new_data = GraphData()
        for k, v in self.__dict__.items():
            if isinstance(v, paddle.Tensor):
                setattr(new_data, k, v.clone())
            else:
                setattr(new_data, k, v)
        return new_data

    def to(self, device):
        """Move tensors to device (for Paddle, place)."""
        place = paddle.CUDAPlace(0) if device == "gpu" else paddle.CPUPlace()
        for k, v in self.__dict__.items():
            if isinstance(v, paddle.Tensor):
                setattr(self, k, v._to(place))
        return self


def ase_to_graph(atoms, cutoff):
    """Convert an ASE Atoms object to a GraphData with neighbor list.

    Args:
        atoms: ase.Atoms object with positions, cell, pbc.
        cutoff: Cutoff radius for neighbor list.

    Returns:
        GraphData with x, pos, cell, pbc, numbers, edge_index, edge_attr.
    """
    from ase.neighborlist import primitive_neighbor_list

    x_enc = LabelEncoder().fit_transform(atoms.numbers)
    pos = atoms.positions.astype(np.float32)
    cell = np.array(atoms.cell).astype(np.float32)

    i, j, D = primitive_neighbor_list(
        "ijD",
        cutoff=cutoff,
        pbc=atoms.pbc,
        cell=atoms.cell,
        positions=pos,
        numbers=atoms.numbers,
    )

    data = GraphData(
        x=paddle.to_tensor(x_enc, dtype="int64"),
        pos=paddle.to_tensor(pos, dtype="float32"),
        cell=paddle.to_tensor(cell, dtype="float32"),
        pbc=atoms.pbc,
        numbers=atoms.numbers,
        edge_index=paddle.to_tensor(np.stack([i, j]), dtype="int64"),
        edge_attr=paddle.to_tensor(D.astype(np.float32), dtype="float32"),
    )
    return data


class PeriodicStructureDataset:
    """Dataset of periodic atomic structures for DM2 training.

    Loads LAMMPS .dat files via ASE, builds neighbor graphs, and
    duplicates samples for data augmentation (noise is random each time).

    Args:
        atoms_list: List of ase.Atoms objects.
        large_cutoff: Cutoff for initial graph construction (should be > model cutoff).
        duplicate: Number of times to duplicate each structure.
    """

    def __init__(self, atoms_list, large_cutoff, duplicate=128):
        self.dataset = []
        for atoms in atoms_list:
            data = ase_to_graph(atoms, large_cutoff)
            self.dataset.append(data)
        # Duplicate: each sample will get different noise during training
        self.dataset = [d.clone() for d in self.dataset for _ in range(duplicate)]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def collate_graph_data(batch):
    """Collate a list of GraphData into a batched GraphData.

    Concatenates node/edge features and offsets edge_index per graph.

    Args:
        batch: List of GraphData objects.

    Returns:
        Batched GraphData with batch assignment vector.
    """
    x_list, pos_list, edge_index_list, edge_attr_list = [], [], [], []
    batch_vec = []
    node_offset = 0

    for i, data in enumerate(batch):
        num_nodes = data.pos.shape[0]
        x_list.append(data.x)
        pos_list.append(data.pos)
        edge_index_list.append(data.edge_index + node_offset)
        edge_attr_list.append(data.edge_attr)
        batch_vec.append(paddle.full([num_nodes], i, dtype="int64"))
        node_offset += num_nodes

    batched = GraphData(
        x=paddle.concat(x_list, axis=0),
        pos=paddle.concat(pos_list, axis=0),
        edge_index=paddle.concat(edge_index_list, axis=1),
        edge_attr=paddle.concat(edge_attr_list, axis=0),
        batch=paddle.concat(batch_vec, axis=0),
        pbc=batch[0].pbc,
        numbers=np.concatenate([d.numbers for d in batch]),
    )
    # Copy cell from first graph (assumed same structure)
    if hasattr(batch[0], "cell"):
        batched.cell = batch[0].cell

    return batched
