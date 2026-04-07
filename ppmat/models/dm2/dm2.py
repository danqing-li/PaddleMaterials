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
DM2: Diffusion Models for Disordered Materials.
Main model wrapper integrating InitialEmbedding + NequIP for ppmat.
"""

from functools import partial

import paddle
import paddle.nn as nn

from ppmat.models.dm2.basis import bessel
from ppmat.models.dm2.nequip import NequIP
from ppmat.models.dm2.nequip import NequIP_CoolingRateEmbed


class InitialEmbedding(nn.Layer):
    """Initial embedding for nodes and edges.

    Embeds atom types via learnable embeddings and edge distances
    via Bessel radial basis functions.

    Args:
        num_species: Number of distinct atom types.
        cutoff: Radial cutoff for edge embedding.
        node_embed_dim: Dimension of node embeddings.
        num_edge_basis: Number of Bessel basis functions for edges.
    """

    def __init__(self, num_species, cutoff, node_embed_dim=8, num_edge_basis=16):
        super().__init__()
        self.embed_node_x = nn.Embedding(num_species, node_embed_dim)
        self.embed_node_z = nn.Embedding(num_species, node_embed_dim)
        self.cutoff = cutoff
        self.num_edge_basis = num_edge_basis

    def forward(self, data):
        data.h_node_x = self.embed_node_x(data.x)
        data.h_node_z = self.embed_node_z(data.x)
        edge_lengths = paddle.norm(data.edge_attr, axis=-1)
        data.h_edge = bessel(edge_lengths, start=0.0, end=self.cutoff, num_basis=self.num_edge_basis)
        return data


class DM2(nn.Layer):
    """DM2: Diffusion Models for Disordered Materials.

    A score-based denoising model for generating amorphous/disordered
    material structures. Uses NequIP (E(3)-equivariant GNN) as the
    denoiser network.

    Reference: https://arxiv.org/abs/2503.16601

    Args:
        num_species: Number of distinct atom types in the system.
        cutoff: Radial cutoff distance for graph construction.
        node_embed_dim: Dimension of initial node embeddings.
        num_edge_basis: Number of Bessel basis functions for edge embedding.
        irreps_node_x: Irreps for input node features.
        irreps_node_z: Irreps for auxiliary node features.
        irreps_hidden: Irreps for hidden layer features.
        irreps_edge: Irreps for edge spherical harmonics.
        irreps_out: Irreps for output features.
        num_convs: Number of interaction (message passing) layers.
        radial_neurons: Hidden layer sizes in radial MLP.
        num_neighbors: Typical node degree for normalization.
    """

    def __init__(
        self,
        num_species=2,
        cutoff=5.0,
        node_embed_dim=8,
        num_edge_basis=16,
        irreps_node_x="8x0e",
        irreps_node_z="8x0e",
        irreps_hidden="64x0e + 32x1e",
        irreps_edge="4x0e + 4x1e + 2x2e",
        irreps_out="1x1e",
        num_convs=3,
        radial_neurons=(16, 64),
        num_neighbors=12,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.num_species = num_species

        init_embed = InitialEmbedding(
            num_species=num_species,
            cutoff=cutoff,
            node_embed_dim=node_embed_dim,
            num_edge_basis=num_edge_basis,
        )

        self.model = NequIP(
            init_embed=init_embed,
            irreps_node_x=irreps_node_x,
            irreps_node_z=irreps_node_z,
            irreps_hidden=irreps_hidden,
            irreps_edge=irreps_edge,
            irreps_out=irreps_out,
            num_convs=num_convs,
            radial_neurons=radial_neurons,
            num_neighbors=num_neighbors,
        )

    def forward(self, data):
        """Predict displacement field (denoising score).

        Args:
            data: GraphData with x, pos, edge_index, edge_attr.

        Returns:
            Predicted displacement (num_nodes, 3).
        """
        return self.model(data)

    def loss_fn(self, data):
        """Compute MSE loss between predicted and actual displacement.

        Args:
            data: GraphData with dx attribute (ground truth displacement from noise).

        Returns:
            Scalar MSE loss.
        """
        pred_dx = self.forward(data)
        return paddle.nn.functional.mse_loss(pred_dx, data.dx)


class DM2Conditional(nn.Layer):
    """DM2 with cooling-rate conditioning.

    Uses NequIP_CoolingRateEmbed to condition the denoiser on a
    log10-transformed cooling rate.

    Args:
        Same as DM2.
    """

    def __init__(
        self,
        num_species=2,
        cutoff=5.0,
        node_embed_dim=8,
        num_edge_basis=16,
        irreps_node_x="8x0e",
        irreps_node_z="8x0e",
        irreps_hidden="64x0e + 32x1e",
        irreps_edge="4x0e + 4x1e + 2x2e",
        irreps_out="1x1e",
        num_convs=3,
        radial_neurons=(16, 64),
        num_neighbors=12,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.num_species = num_species

        init_embed = InitialEmbedding(
            num_species=num_species,
            cutoff=cutoff,
            node_embed_dim=node_embed_dim,
            num_edge_basis=num_edge_basis,
        )

        self.model = NequIP_CoolingRateEmbed(
            init_embed=init_embed,
            irreps_node_x=irreps_node_x,
            irreps_node_z=irreps_node_z,
            irreps_hidden=irreps_hidden,
            irreps_edge=irreps_edge,
            irreps_out=irreps_out,
            num_convs=num_convs,
            radial_neurons=radial_neurons,
            num_neighbors=num_neighbors,
        )

    def forward(self, data, cooling_rate):
        """Predict displacement conditioned on cooling rate.

        Args:
            data: GraphData with x, pos, edge_index, edge_attr.
            cooling_rate: Log10 cooling rate, shape (batch_size,) or (1,).

        Returns:
            Predicted displacement (num_nodes, 3).
        """
        return self.model(data, cooling_rate)

    def loss_fn(self, data):
        """Compute MSE loss. data must have .cooling_rate and .dx attributes."""
        pred_dx = self.forward(data, data.cooling_rate)
        return paddle.nn.functional.mse_loss(pred_dx, data.dx)
