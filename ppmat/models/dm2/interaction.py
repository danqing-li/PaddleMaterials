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
NequIP equivariant interaction convolution layer.
Ported from graphite.nn.conv.e3nn_nequip.Interaction.
"""

import numpy as np
import paddle
import paddle.nn as nn

from ppmat.models.dm2.irreps import Irrep
from ppmat.models.dm2.irreps import Irreps
from ppmat.models.dm2.tensor_product import FullyConnectedNet
from ppmat.models.dm2.tensor_product import FullyConnectedTensorProduct
from ppmat.models.dm2.tensor_product import TensorProduct


def _scatter_add(src, index, dim_size, dim=0):
    """Scatter-add operation: out[index[i]] += src[i].

    Args:
        src: source tensor (N, D)
        index: index tensor (N,) with values in [0, dim_size)
        dim_size: size of output dim 0
        dim: dimension to scatter along (must be 0)
    """
    out = paddle.zeros([dim_size, src.shape[1]], dtype=src.dtype)
    index_expanded = index.unsqueeze(-1).expand_as(src)
    out = paddle.put_along_axis(out, index_expanded, src, axis=0, reduce="add")
    return out


class Interaction(nn.Layer):
    """Equivariant Interaction layer from NequIP.

    References:
        - https://arxiv.org/pdf/2101.03164.pdf

    Args:
        irreps_in: Irreps of input node features.
        irreps_node: Irreps of node attributes (constant throughout model).
        irreps_edge: Irreps of edge spherical harmonics.
        irreps_out: Irreps of output node features.
        radial_neurons: list of ints for radial MLP hidden dims.
        num_neighbors: typical node degree (for normalization).
    """

    def __init__(
        self,
        irreps_in,
        irreps_node,
        irreps_edge,
        irreps_out,
        radial_neurons=(16, 64),
        num_neighbors=1,
    ):
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_node = Irreps(irreps_node)
        self.irreps_edge = Irreps(irreps_edge)
        self.irreps_out = Irreps(irreps_out)
        self.num_neighbors = num_neighbors

        # Build tensor product instructions for the convolution
        irreps_mid = []
        instructions = []
        for i, (mul, ir_in) in enumerate(self.irreps_in):
            for j, (_, ir_edge) in enumerate(self.irreps_edge):
                for ir_out_cand in ir_in * ir_edge:
                    if ir_out_cand in self.irreps_out:
                        k = len(irreps_mid)
                        irreps_mid.append((mul, ir_out_cand))
                        instructions.append((i, j, k, "uvu", True))

        irreps_mid = Irreps(irreps_mid)
        irreps_mid, perm, _ = irreps_mid.sort()

        instructions = [
            (i1, i2, perm[i_out], mode, train)
            for i1, i2, i_out, mode, train in instructions
        ]

        # Self-connection: FullyConnectedTensorProduct(in, node_attr, out)
        self.sc = FullyConnectedTensorProduct(self.irreps_in, self.irreps_node, self.irreps_out)

        # Linear pre-processing
        self.lin1 = FullyConnectedTensorProduct(self.irreps_in, self.irreps_node, self.irreps_in)

        # Convolution tensor product (with external weights from radial MLP)
        self.conv = TensorProduct(
            self.irreps_in,
            self.irreps_edge,
            irreps_mid,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )

        # Linear post-processing
        self.lin2 = FullyConnectedTensorProduct(irreps_mid, self.irreps_node, self.irreps_out)

        # Radial MLP: edge_len_emb -> conv weights
        self.mlp = FullyConnectedNet(
            list(radial_neurons) + [self.conv.weight_numel],
            act=paddle.nn.functional.silu,
        )

        # SkipInit mechanism (alpha initialized to zero)
        self.alpha = FullyConnectedTensorProduct(irreps_mid, self.irreps_node, "0e")
        # Initialize alpha weights to zero
        with paddle.no_grad():
            self.alpha.weight.set_value(paddle.zeros_like(self.alpha.weight))

    def forward(self, x, node_attr, edge_index, edge_attr, edge_len_emb):
        """
        Args:
            x: node features (num_nodes, irreps_in.dim)
            node_attr: node attributes (num_nodes, irreps_node.dim)
            edge_index: (2, num_edges) — [senders, receivers]
            edge_attr: edge spherical harmonics (num_edges, irreps_edge.dim)
            edge_len_emb: edge length embeddings (num_edges, radial_dim)

        Returns:
            Updated node features (num_nodes, irreps_out.dim)
        """
        i, j = edge_index[0], edge_index[1]
        num_nodes = x.shape[0]

        # Self-connection
        node_self_connection = self.sc(x, node_attr)

        # Pre-linear
        node_features = self.lin1(x, node_attr)

        # Convolution: gather sender features, apply TP with edge SH
        edge_features = self.conv(
            paddle.index_select(node_features, i, axis=0),
            edge_attr,
            weight=self.mlp(edge_len_emb),
        )

        # Scatter (aggregate at receiver nodes)
        node_features = _scatter_add(edge_features, j, dim_size=num_nodes)
        node_features = node_features / (self.num_neighbors ** 0.5)

        # Post-linear
        node_conv_out = self.lin2(node_features, node_attr)

        # SkipInit: learnable interpolation
        alpha = self.alpha(node_features, node_attr)
        m = self.sc.output_mask
        alpha = (1.0 - m) + alpha * m

        return node_self_connection + alpha * node_conv_out
