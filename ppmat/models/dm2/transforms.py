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
Graph transforms for DM2: noise perturbation and edge cutoff.
Ported from graphite.transforms.
"""

import paddle


class RattleParticles:
    """Apply random Gaussian noise to particle positions.

    The standard deviation is drawn uniformly from [sigma_min, sigma_max].

    Args:
        sigma_max: Maximum noise standard deviation.
        sigma_min: Minimum noise standard deviation.
    """

    def __init__(self, sigma_max, sigma_min=0.001):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, data):
        # Random noise magnitude
        if hasattr(data, "batch") and data.batch is not None:
            num_graphs = int(data.batch.max().item()) + 1
            sigma = paddle.uniform(
                shape=[num_graphs, 1],
                min=self.sigma_min,
                max=self.sigma_max,
            )
            sigma = sigma[data.batch]  # (num_nodes, 1)
        else:
            sigma = paddle.uniform(
                shape=[1, 1],
                min=self.sigma_min,
                max=self.sigma_max,
            )

        # Apply perturbation
        eps = paddle.randn(shape=data.pos.shape)
        data.dx = sigma * eps
        data.pos = data.pos + data.dx

        # Update edge vectors
        if hasattr(data, "edge_attr") and data.edge_attr is not None:
            i, j = data.edge_index[0], data.edge_index[1]
            dx_j = paddle.index_select(data.dx, j, axis=0)
            dx_i = paddle.index_select(data.dx, i, axis=0)
            data.edge_attr = data.edge_attr + dx_j - dx_i

        # Save auxiliary info
        data.sigma = sigma
        data.eps = eps
        return data


class DownselectEdges:
    """Downselect edges shorter than a cutoff distance.

    Args:
        cutoff: Maximum edge length to keep.
    """

    def __init__(self, cutoff):
        self.cutoff = cutoff

    def __call__(self, data):
        edge_index = data.edge_index
        edge_attr = data.edge_attr

        # Compute edge lengths from first 3 columns (displacement vectors)
        edge_vec = edge_attr[:, :3]
        edge_len = paddle.norm(edge_vec, axis=1)
        mask = edge_len <= self.cutoff

        # Apply mask
        mask_indices = paddle.nonzero(mask).squeeze(axis=-1)
        data.edge_index = paddle.index_select(edge_index, mask_indices, axis=1)
        data.edge_attr = paddle.index_select(edge_attr, mask_indices, axis=0)
        return data
