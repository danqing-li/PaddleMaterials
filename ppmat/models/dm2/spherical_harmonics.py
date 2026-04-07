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
Real spherical harmonics for l <= 2 using Cartesian coordinates.
Matches e3nn.o3.spherical_harmonics with normalization='component'.
"""

import paddle


def spherical_harmonics(irreps_edge, edge_attr, normalize=True, normalization="component"):
    """Compute spherical harmonics for edge displacement vectors.

    Args:
        irreps_edge: Irreps describing which l values to compute.
        edge_attr: Tensor of shape (N, 3) — displacement vectors [x, y, z].
        normalize: If True, normalize input vectors to unit length.
        normalization: Must be 'component' (e3nn convention).

    Returns:
        Tensor of shape (N, dim) where dim = sum(2*l+1 for each irrep).
    """
    from ppmat.models.dm2.irreps import Irreps

    irreps = Irreps(irreps_edge) if not hasattr(irreps_edge, "data") else irreps_edge

    if normalize:
        norm = paddle.norm(edge_attr, axis=-1, keepdim=True).clip(min=1e-8)
        vec = edge_attr / norm
    else:
        vec = edge_attr

    x = vec[:, 0:1]
    y = vec[:, 1:2]
    z = vec[:, 2:3]

    outputs = []
    for mul, ir in irreps:
        sh = _sh_l(ir.l, x, y, z)  # (N, 2l+1)
        # Repeat for multiplicity
        sh = sh.unsqueeze(1).expand([-1, mul, -1]).reshape([-1, mul * ir.dim])
        outputs.append(sh)

    return paddle.concat(outputs, axis=-1)


def _sh_l(l, x, y, z):
    """Compute real spherical harmonics for a single l value.

    Uses e3nn 'component' normalization convention for unit vectors.
    m ordering: -l, -l+1, ..., 0, ..., l-1, l
    """
    if l == 0:
        return paddle.ones_like(x)  # (N, 1)
    elif l == 1:
        # m=-1: y, m=0: z, m=1: x
        return paddle.concat([y, z, x], axis=-1)  # (N, 3)
    elif l == 2:
        sqrt3 = 1.7320508075688772
        # m=-2: sqrt(3)*x*y
        # m=-1: sqrt(3)*y*z
        # m=0:  0.5*(3*z^2 - 1)  (for unit vector: x^2+y^2+z^2=1)
        # m=1:  sqrt(3)*x*z
        # m=2:  0.5*sqrt(3)*(x^2 - y^2)
        return paddle.concat([
            sqrt3 * x * y,
            sqrt3 * y * z,
            0.5 * (3.0 * z * z - 1.0),
            sqrt3 * x * z,
            0.5 * sqrt3 * (x * x - y * y),
        ], axis=-1)  # (N, 5)
    else:
        raise NotImplementedError(f"Spherical harmonics for l={l} not implemented (max l=2).")
