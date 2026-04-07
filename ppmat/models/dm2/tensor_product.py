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
Equivariant tensor product operations for SO(3).
Replaces e3nn.o3.TensorProduct and e3nn.o3.FullyConnectedTensorProduct.
"""

import numpy as np
import paddle
import paddle.nn as nn

from ppmat.models.dm2.irreps import Irrep
from ppmat.models.dm2.irreps import Irreps
from ppmat.models.dm2.irreps import clebsch_gordan


class TensorProduct(nn.Layer):
    """General tensor product with custom instructions.

    Replaces e3nn.o3.TensorProduct.

    Each instruction is (i_in1, i_in2, i_out, mode, trainable):
        - i_in1, i_in2: indices into irreps_in1, irreps_in2
        - i_out: index into irreps_out
        - mode: 'uvu' means weight indexed by (mul_in1, mul_out)
        - trainable: whether the path weight is trainable

    Args:
        irreps_in1, irreps_in2, irreps_out: Irreps specifications.
        instructions: list of (i1, i2, i_out, mode, trainable) tuples.
        internal_weights: if True, create weight parameters internally.
        shared_weights: if True, same weights for all samples in batch.
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        instructions,
        internal_weights=True,
        shared_weights=True,
    ):
        super().__init__()
        self.irreps_in1 = Irreps(irreps_in1)
        self.irreps_in2 = Irreps(irreps_in2)
        self.irreps_out = Irreps(irreps_out)
        self.instructions = instructions
        self.internal_weights = internal_weights

        self._slices_in1 = self.irreps_in1.slices()
        self._slices_in2 = self.irreps_in2.slices()
        self._slices_out = self.irreps_out.slices()

        # Precompute CG coefficients for each instruction
        self._cg_tensors = []
        self._weight_shapes = []
        total_weight_numel = 0

        for i_in1, i_in2, i_out, mode, trainable in instructions:
            mul1, ir1 = self.irreps_in1[i_in1]
            mul2, ir2 = self.irreps_in2[i_in2]
            mul_out, ir_out = self.irreps_out[i_out]

            cg = clebsch_gordan(ir1.l, ir2.l, ir_out.l)
            cg_tensor = paddle.to_tensor(cg, dtype="float32")
            self._cg_tensors.append(cg_tensor)

            if mode == "uvu":
                w_shape = (mul1, mul_out)
            elif mode == "uvw":
                w_shape = (mul1, mul2, mul_out)
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            self._weight_shapes.append(w_shape)
            total_weight_numel += int(np.prod(w_shape))

        self._weight_numel = total_weight_numel

        if internal_weights and total_weight_numel > 0:
            self.weight = self.create_parameter(
                shape=[total_weight_numel],
                default_initializer=nn.initializer.Normal(std=1.0),
            )
        else:
            self.weight = None

    @property
    def weight_numel(self):
        return self._weight_numel

    def forward(self, x1, x2, weight=None):
        """
        Args:
            x1: (N, irreps_in1.dim)
            x2: (N, irreps_in2.dim)
            weight: optional external weights (N, weight_numel) or (weight_numel,)
        """
        if weight is None:
            weight = self.weight

        batch_size = x1.shape[0]
        out = paddle.zeros([batch_size, self.irreps_out.dim], dtype=x1.dtype)

        w_offset = 0
        for idx, (i_in1, i_in2, i_out, mode, trainable) in enumerate(self.instructions):
            mul1, ir1 = self.irreps_in1[i_in1]
            mul2, ir2 = self.irreps_in2[i_in2]
            mul_out, ir_out = self.irreps_out[i_out]

            s1_start, s1_end = self._slices_in1[i_in1]
            s2_start, s2_end = self._slices_in2[i_in2]
            so_start, so_end = self._slices_out[i_out]

            # Extract input slices: (N, mul*dim) -> (N, mul, dim)
            inp1 = x1[:, s1_start:s1_end].reshape([batch_size, mul1, ir1.dim])
            inp2 = x2[:, s2_start:s2_end].reshape([batch_size, mul2, ir2.dim])

            cg = self._cg_tensors[idx]  # (d1, d2, d3)
            w_shape = self._weight_shapes[idx]
            w_size = int(np.prod(w_shape))

            if weight.ndim == 1:
                w = weight[w_offset:w_offset + w_size].reshape(w_shape)
            else:
                w = weight[:, w_offset:w_offset + w_size].reshape(
                    [batch_size] + list(w_shape)
                )
            w_offset += w_size

            if mode == "uvu":
                # inp1: (N, mul1, d1), inp2: (N, mul2, d2), cg: (d1, d2, d3)
                # Contract: sum over d1,d2 with CG to get (N, mul1, mul2, d3)
                # Then weight: (mul1, mul_out) or (N, mul1, mul_out)
                # tp: N, mul1, d1 x d1,d2,d3 -> need einsum

                # Step 1: tensor product with CG: (N, mul1, mul2, d3)
                # inp1: N,u,i  inp2: N,v,j  cg: i,j,k -> N,u,v,k
                tp = paddle.einsum("nui,nvj,ijk->nuvk", inp1, inp2, cg)

                # Step 2: contract with weight
                if w.ndim == 2:
                    # w: (u, w_out), tp: (N, u, v, k) -> sum over u, result: (N, w_out, v, k)
                    # In 'uvu' mode: v is not contracted, output mul = mul_out
                    # Actually 'uvu' means: for each (u_in, v, u_out) we use w[u_in, u_out]
                    # So output is sum_u w[u, u_out] * tp[n, u, v, k]
                    # But mul2 == 1 typically for edge irreps... let me check
                    # In NequIP: inp1=node features, inp2=edge sh, mode='uvu'
                    # mul2 (edge) can be > 1, mul_out should match
                    # 'uvu': weight shape is (mul1, mul_out), index pattern is u,v,u
                    # output[n, u_out, k] = sum_u sum_v w[u, u_out] * tp[n, u, v, k]
                    result = paddle.einsum("nuvk,uw->nwvk", tp, w)
                    # Flatten: (N, mul_out, mul2, d3) but mul2 dim gets absorbed
                    result = result.reshape([batch_size, -1])
                else:
                    # Batched weight: w: (N, u, w_out)
                    result = paddle.einsum("nuvk,nuw->nwvk", tp, w)
                    result = result.reshape([batch_size, -1])

                # Add to output at the right slice
                out_size = so_end - so_start
                out[:, so_start:so_end] = out[:, so_start:so_end] + result[:, :out_size]

            elif mode == "uvw":
                # inp1: (N, mul1, d1), inp2: (N, mul2, d2), cg: (d1, d2, d3)
                # tp: (N, mul1, mul2, d3)
                tp = paddle.einsum("nui,nvj,ijk->nuvk", inp1, inp2, cg)

                if w.ndim == 3:
                    # w: (mul1, mul2, mul_out)
                    result = paddle.einsum("nuvk,uvw->nwk", tp, w)
                else:
                    # w: (N, mul1, mul2, mul_out)
                    result = paddle.einsum("nuvk,nuvw->nwk", tp, w)

                result = result.reshape([batch_size, -1])
                out_size = so_end - so_start
                out[:, so_start:so_end] = out[:, so_start:so_end] + result[:, :out_size]

        return out


class FullyConnectedTensorProduct(nn.Layer):
    """Fully connected tensor product (all valid paths with 'uvw' mode).

    Replaces e3nn.o3.FullyConnectedTensorProduct.

    Args:
        irreps_in1, irreps_in2, irreps_out: Irreps specifications.
    """

    def __init__(self, irreps_in1, irreps_in2, irreps_out):
        super().__init__()
        self.irreps_in1 = Irreps(irreps_in1)
        self.irreps_in2 = Irreps(irreps_in2)
        self.irreps_out = Irreps(irreps_out)

        self._slices_in1 = self.irreps_in1.slices()
        self._slices_in2 = self.irreps_in2.slices()
        self._slices_out = self.irreps_out.slices()

        # Build all valid paths
        self._paths = []
        weight_numel = 0
        for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
            for i1, (mul1, ir1) in enumerate(self.irreps_in1):
                for i2, (mul2, ir2) in enumerate(self.irreps_in2):
                    if ir_out in ir1 * ir2:
                        cg = clebsch_gordan(ir1.l, ir2.l, ir_out.l)
                        cg_tensor = paddle.to_tensor(cg, dtype="float32")
                        w_size = mul1 * mul2 * mul_out
                        self._paths.append({
                            "i1": i1, "i2": i2, "i_out": i_out,
                            "mul1": mul1, "mul2": mul2, "mul_out": mul_out,
                            "ir1": ir1, "ir2": ir2, "ir_out": ir_out,
                            "cg": cg_tensor,
                            "w_offset": weight_numel,
                            "w_size": w_size,
                        })
                        weight_numel += w_size

        # Compute output mask (which output channels are reachable)
        output_mask = np.zeros(self.irreps_out.dim, dtype=np.float32)
        for path in self._paths:
            s, e = self._slices_out[path["i_out"]]
            output_mask[s:e] = 1.0
        self.register_buffer("output_mask", paddle.to_tensor(output_mask))

        if weight_numel > 0:
            self.weight = self.create_parameter(
                shape=[weight_numel],
                default_initializer=nn.initializer.Normal(
                    std=weight_numel ** -0.5
                ),
            )
        else:
            self.weight = None

    def forward(self, x1, x2):
        """
        Args:
            x1: (N, irreps_in1.dim)
            x2: (N, irreps_in2.dim)
        Returns:
            (N, irreps_out.dim)
        """
        batch_size = x1.shape[0]
        out = paddle.zeros([batch_size, self.irreps_out.dim], dtype=x1.dtype)

        for path in self._paths:
            s1s, s1e = self._slices_in1[path["i1"]]
            s2s, s2e = self._slices_in2[path["i2"]]
            sos, soe = self._slices_out[path["i_out"]]

            mul1, mul2, mul_out = path["mul1"], path["mul2"], path["mul_out"]
            d1, d2, d3 = path["ir1"].dim, path["ir2"].dim, path["ir_out"].dim

            inp1 = x1[:, s1s:s1e].reshape([batch_size, mul1, d1])
            inp2 = x2[:, s2s:s2e].reshape([batch_size, mul2, d2])

            w = self.weight[path["w_offset"]:path["w_offset"] + path["w_size"]]
            w = w.reshape([mul1, mul2, mul_out])

            # Tensor product: (N,u,i) x (N,v,j) x (i,j,k) -> (N,u,v,k)
            tp = paddle.einsum("nui,nvj,ijk->nuvk", inp1, inp2, path["cg"])
            # Contract with weight: (N,u,v,k) x (u,v,w) -> (N,w,k)
            result = paddle.einsum("nuvk,uvw->nwk", tp, w)
            result = result.reshape([batch_size, mul_out * d3])

            out[:, sos:soe] = out[:, sos:soe] + result

        return out


class FullyConnectedNet(nn.Layer):
    """Simple MLP. Replaces e3nn.nn.FullyConnectedNet.

    Args:
        dims: list of int, e.g. [16, 64, 128] means input=16, hidden=64, output=128.
        act: activation function.
    """

    def __init__(self, dims, act=None):
        super().__init__()
        if act is None:
            act = paddle.nn.functional.silu
        self.act = act
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
        self.layers = nn.LayerList(layers)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.act(x)
        return x


class Gate(nn.Layer):
    """Gated nonlinearity for equivariant networks.

    Replaces e3nn.nn.Gate.

    Splits input into scalar channels, gate channels, and gated (higher-l) channels.
    Scalars get a pointwise activation, gate channels get a gate activation,
    and higher-l channels are multiplied by the gate values.

    Args:
        irreps_scalars: Irreps for scalar channels (l=0).
        act_scalars: list of activation functions for scalars.
        irreps_gates: Irreps for gate scalars (l=0, same count as gated).
        act_gates: list of activation functions for gates.
        irreps_gated: Irreps for gated channels (l>0).
    """

    def __init__(self, irreps_scalars, act_scalars, irreps_gates, act_gates, irreps_gated):
        super().__init__()
        self.irreps_scalars = Irreps(irreps_scalars)
        self.irreps_gates = Irreps(irreps_gates)
        self.irreps_gated = Irreps(irreps_gated)

        self.act_scalars = act_scalars
        self.act_gates = act_gates

        # Input irreps = scalars + gates + gated
        in_data = list(self.irreps_scalars.data) + list(self.irreps_gates.data) + list(self.irreps_gated.data)
        self._irreps_in = Irreps(in_data)

        # Output irreps = scalars + gated (gates are consumed)
        out_data = list(self.irreps_scalars.data) + list(self.irreps_gated.data)
        self._irreps_out = Irreps(out_data)

    @property
    def irreps_in(self):
        return self._irreps_in

    @property
    def irreps_out(self):
        return self._irreps_out

    def forward(self, x):
        """
        Args:
            x: (N, irreps_in.dim)
        Returns:
            (N, irreps_out.dim)
        """
        # Split into scalar, gate, gated sections
        dim_s = self.irreps_scalars.dim
        dim_g = self.irreps_gates.dim
        dim_gd = self.irreps_gated.dim

        scalars = x[:, :dim_s]
        gates = x[:, dim_s:dim_s + dim_g]
        gated = x[:, dim_s + dim_g:dim_s + dim_g + dim_gd]

        # Apply activations to scalars
        s_offset = 0
        scalar_parts = []
        for i, (mul, ir) in enumerate(self.irreps_scalars):
            s = scalars[:, s_offset:s_offset + mul]
            scalar_parts.append(self.act_scalars[i](s))
            s_offset += mul
        activated_scalars = paddle.concat(scalar_parts, axis=-1) if scalar_parts else scalars[:, :0]

        # Apply gate activations
        g_offset = 0
        gate_values = []
        for i, (mul, ir) in enumerate(self.irreps_gates):
            g = gates[:, g_offset:g_offset + mul]
            gate_values.append(self.act_gates[i](g))
            g_offset += mul
        gate_vals = paddle.concat(gate_values, axis=-1) if gate_values else gates[:, :0]

        # Apply gates to gated channels
        # gate_vals: (N, num_gates), gated: (N, dim_gated)
        # Each gate scalar controls one irrep block in gated
        gd_offset = 0
        gated_parts = []
        g_idx = 0
        for mul, ir in self.irreps_gated:
            gd_block = gated[:, gd_offset:gd_offset + mul * ir.dim]
            gd_block = gd_block.reshape([-1, mul, ir.dim])
            # Gate: expand gate value to match dim
            gv = gate_vals[:, g_idx:g_idx + mul].unsqueeze(-1)  # (N, mul, 1)
            gated_parts.append((gd_block * gv).reshape([-1, mul * ir.dim]))
            gd_offset += mul * ir.dim
            g_idx += mul

        gated_out = paddle.concat(gated_parts, axis=-1) if gated_parts else gated[:, :0]

        return paddle.concat([activated_scalars, gated_out], axis=-1)
