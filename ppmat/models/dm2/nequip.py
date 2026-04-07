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
NequIP equivariant GNN model for DM2.
Ported from graphite.nn.models.e3nn_nequip.
Includes: NequIP (unconditional), NequIP_CoolingRateEmbed (conditional).
"""

import math

import paddle
import paddle.nn as nn

from ppmat.models.dm2.interaction import Interaction
from ppmat.models.dm2.irreps import Irrep
from ppmat.models.dm2.irreps import Irreps
from ppmat.models.dm2.irreps import tp_path_exists
from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
from ppmat.models.dm2.tensor_product import FullyConnectedTensorProduct
from ppmat.models.dm2.tensor_product import Gate


class Compose(nn.Layer):
    """Compose two layers sequentially."""

    def __init__(self, first, second):
        super().__init__()
        self.first = first
        self.second = second
        self.irreps_in = self.first.irreps_in
        self.irreps_out = self.second.irreps_out

    def forward(self, *args):
        x = self.first(*args)
        return self.second(x)


class NequIP(nn.Layer):
    """NequIP equivariant GNN model.

    Reference: https://arxiv.org/pdf/2101.03164.pdf

    Args:
        init_embed: Initial embedding layer (must set data.h_node_x, h_node_z, h_edge).
        irreps_node_x: Irreps of input node features.
        irreps_node_z: Irreps of auxiliary node features.
        irreps_hidden: Irreps of hidden node features.
        irreps_edge: Irreps of edge spherical harmonics.
        irreps_out: Irreps of output.
        num_convs: Number of interaction layers.
        radial_neurons: Hidden dims for radial MLP.
        num_neighbors: Typical node degree for normalization.
    """

    def __init__(
        self,
        init_embed,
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
        self.init_embed = init_embed
        self.irreps_node_x = Irreps(irreps_node_x)
        self.irreps_node_z = Irreps(irreps_node_z)
        self.irreps_hidden = Irreps(irreps_hidden)
        self.irreps_out = Irreps(irreps_out)
        self.irreps_edge = Irreps(irreps_edge)
        self.num_convs = num_convs

        act_scalars = {1: paddle.nn.functional.silu, -1: paddle.tanh}
        act_gates = {1: paddle.nn.functional.sigmoid, -1: paddle.tanh}

        irreps = self.irreps_node_x
        self.interactions = nn.LayerList()

        for _ in range(num_convs):
            irreps_scalars = Irreps([
                (m, ir) for m, ir in self.irreps_hidden
                if ir.l == 0 and tp_path_exists(irreps, self.irreps_edge, ir)
            ])
            irreps_gated = Irreps([
                (m, ir) for m, ir in self.irreps_hidden
                if ir.l > 0 and tp_path_exists(irreps, self.irreps_edge, ir)
            ])

            if irreps_gated.dim > 0:
                if tp_path_exists(self.irreps_node_z, self.irreps_edge, "0e"):
                    ir = "0e"
                elif tp_path_exists(self.irreps_node_z, self.irreps_edge, "0o"):
                    ir = "0o"
                else:
                    raise ValueError(
                        f"irreps={irreps} times irreps_edge={self.irreps_edge} "
                        f"cannot produce gates for irreps_gated={irreps_gated}."
                    )
            else:
                ir = None

            irreps_gates = Irreps([(mul, ir) for mul, _ in irreps_gated]).simplify() if ir else Irreps([])

            gate = Gate(
                irreps_scalars,
                [act_scalars[ir_s.p] for _, ir_s in irreps_scalars],
                irreps_gates,
                [act_gates[ir_g.p] for _, ir_g in irreps_gates],
                irreps_gated,
            )

            conv = Interaction(
                irreps_in=irreps,
                irreps_node=self.irreps_node_z,
                irreps_edge=self.irreps_edge,
                irreps_out=gate.irreps_in,
                radial_neurons=list(radial_neurons),
                num_neighbors=num_neighbors,
            )

            irreps = gate.irreps_out
            self.interactions.append(Compose(conv, gate))

        self.out = FullyConnectedTensorProduct(irreps, self.irreps_node_z, self.irreps_out)

    def forward(self, data):
        """
        Args:
            data: object with attributes:
                - x: atom types (num_nodes,)
                - pos: positions (num_nodes, 3)
                - edge_index: (2, num_edges)
                - edge_attr: displacement vectors (num_edges, 3)
                - h_node_x, h_node_z, h_edge: set by init_embed

        Returns:
            Output node features (num_nodes, irreps_out.dim)
        """
        # Initial embedding
        data = self.init_embed(data)
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        h_node_x = data.h_node_x
        h_node_z = data.h_node_z
        h_edge = data.h_edge

        # Compute edge spherical harmonics
        edge_sh = spherical_harmonics(
            self.irreps_edge, edge_attr, normalize=True, normalization="component"
        )

        # Graph convolutions
        for layer in self.interactions:
            h_node_x = layer(h_node_x, h_node_z, edge_index, edge_sh, h_edge)

        # Final output
        return self.out(h_node_x, h_node_z)


class GaussianBasisEmbedding(nn.Layer):
    """Embed a scalar value using a Gaussian basis set followed by a dense layer.

    Args:
        num_basis: Number of Gaussian basis functions.
        embedding_dim: Output embedding dimension.
        min_sigma: Minimum sigma (width) for Gaussians.
        min_value: Minimum input value.
        max_value: Maximum input value.
    """

    def __init__(
        self,
        num_basis=12,
        embedding_dim=32,
        min_sigma=0.1,
        min_value=0,
        max_value=1,
    ):
        super().__init__()
        means = paddle.linspace(min_value, max_value, num_basis)
        self.register_buffer("means", means)
        sigmas = paddle.ones_like(means) * max(min_sigma, 1.0 / max(num_basis - 1, 1))
        self.register_buffer("sigmas", sigmas)

        hidden_dim = max(embedding_dim * 2, num_basis)
        self.layer1 = nn.Linear(num_basis, hidden_dim)
        self.activation = nn.Softplus()
        self.layer2 = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(-1)
        x_expanded = x.expand([-1, self.means.shape[0]])
        basis = paddle.exp(-0.5 * ((x_expanded - self.means) / self.sigmas) ** 2)
        hidden = self.activation(self.layer1(basis))
        return self.layer2(hidden)


def _build_interactions(
    irreps_node_x, irreps_node_z, irreps_hidden, irreps_edge, num_convs,
    radial_neurons, num_neighbors,
):
    """Shared helper to build NequIP interaction layers."""
    act_scalars = {1: paddle.nn.functional.silu, -1: paddle.tanh}
    act_gates = {1: paddle.nn.functional.sigmoid, -1: paddle.tanh}

    irreps = Irreps(irreps_node_x)
    irreps_hidden = Irreps(irreps_hidden)
    irreps_edge = Irreps(irreps_edge)
    irreps_node_z = Irreps(irreps_node_z)

    interactions = nn.LayerList()
    for _ in range(num_convs):
        irreps_scalars = Irreps([
            (m, ir) for m, ir in irreps_hidden
            if ir.l == 0 and tp_path_exists(irreps, irreps_edge, ir)
        ])
        irreps_gated = Irreps([
            (m, ir) for m, ir in irreps_hidden
            if ir.l > 0 and tp_path_exists(irreps, irreps_edge, ir)
        ])
        if irreps_gated.dim > 0:
            if tp_path_exists(irreps_node_z, irreps_edge, "0e"):
                ir_gate = "0e"
            elif tp_path_exists(irreps_node_z, irreps_edge, "0o"):
                ir_gate = "0o"
            else:
                raise ValueError("Cannot produce gates")
        else:
            ir_gate = None
        irreps_gates = (
            Irreps([(mul, ir_gate) for mul, _ in irreps_gated]).simplify()
            if ir_gate else Irreps([])
        )
        gate = Gate(
            irreps_scalars, [act_scalars[s.p] for _, s in irreps_scalars],
            irreps_gates, [act_gates[g.p] for _, g in irreps_gates],
            irreps_gated,
        )
        conv = Interaction(
            irreps_in=irreps, irreps_node=irreps_node_z,
            irreps_edge=irreps_edge, irreps_out=gate.irreps_in,
            radial_neurons=list(radial_neurons), num_neighbors=num_neighbors,
        )
        irreps = gate.irreps_out
        interactions.append(Compose(conv, gate))
    return interactions, irreps


class NequIP_CoolingRateEmbed(nn.Layer):
    """NequIP with cooling-rate conditioning via GaussianBasisEmbedding.

    The cooling rate (log10 scale) is embedded and added to node features
    at every interaction layer.

    Args:
        init_embed: Initial embedding layer.
        irreps_node_x, irreps_node_z, irreps_hidden, irreps_edge, irreps_out:
            Irreps specifications (same as NequIP).
        num_convs: Number of interaction layers.
        radial_neurons: Radial MLP hidden sizes.
        num_neighbors: Typical node degree.
    """

    def __init__(
        self,
        init_embed,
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
        self.init_embed = init_embed
        self.irreps_node_x = Irreps(irreps_node_x)
        self.irreps_node_z = Irreps(irreps_node_z)
        self.irreps_hidden = Irreps(irreps_hidden)
        self.irreps_out = Irreps(irreps_out)
        self.irreps_edge = Irreps(irreps_edge)

        self.interactions, final_irreps = _build_interactions(
            irreps_node_x, irreps_node_z, irreps_hidden, irreps_edge,
            num_convs, radial_neurons, num_neighbors,
        )

        self.out = FullyConnectedTensorProduct(
            final_irreps, self.irreps_node_z, self.irreps_out
        )

        # Cooling rate embedding
        size_embed = int(str(final_irreps).split("x")[0])
        self.y_embed = GaussianBasisEmbedding(
            embedding_dim=size_embed,
            num_basis=9,
            min_value=-4,
            max_value=4,
            min_sigma=0.6,
        )
        y_embed_dim = self.y_embed.layer2._out_features
        self.y_projection = nn.Sequential(
            nn.Linear(y_embed_dim, y_embed_dim),
            nn.Silu(),
            nn.Linear(y_embed_dim, final_irreps.dim),
        )

    def forward(self, data, y):
        """Forward pass with cooling rate conditioning.

        Args:
            data: Graph data object.
            y: Cooling rate (log10 scale), shape (batch_size,) or (1,).

        Returns:
            Output node features (num_nodes, irreps_out.dim).
        """
        data = self.init_embed(data)
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        h_node_x = data.h_node_x
        h_node_z = data.h_node_z
        h_edge = data.h_edge

        batch = getattr(data, "batch", None)
        if batch is None:
            batch = paddle.zeros([h_node_x.shape[0]], dtype="int64")

        # Embed cooling rate
        h_node_y = self.y_embed(y)  # (batch_size, embed_dim)
        h_node_y = paddle.index_select(h_node_y, batch, axis=0)  # (num_nodes, embed_dim)
        h_node_y = self.y_projection(h_node_y)  # (num_nodes, final_irreps.dim)

        # Edge spherical harmonics
        edge_sh = spherical_harmonics(
            self.irreps_edge, edge_attr, normalize=True, normalization="component"
        )

        for layer in self.interactions:
            h_node_x = layer(h_node_x, h_node_z, edge_index, edge_sh, h_edge)
            h_node_x = h_node_x + h_node_y

        return self.out(h_node_x, h_node_z)
