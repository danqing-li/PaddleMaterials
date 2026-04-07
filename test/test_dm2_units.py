#!/usr/bin/env python3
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
Unit tests for DM2 core modules.
Run with: python -m pytest test/test_dm2_units.py -v
Or simply: python test/test_dm2_units.py
"""

import sys
import unittest

import numpy as np
import paddle


class TestIrreps(unittest.TestCase):
    """Test Irrep and Irreps classes."""

    def test_irrep_creation(self):
        from ppmat.models.dm2.irreps import Irrep

        ir = Irrep(1, 1)
        self.assertEqual(ir.l, 1)
        self.assertEqual(ir.p, 1)
        self.assertEqual(ir.dim, 3)
        self.assertEqual(str(ir), "1e")

    def test_irrep_from_string(self):
        from ppmat.models.dm2.irreps import Irrep

        ir = Irrep.from_string("2o")
        self.assertEqual(ir.l, 2)
        self.assertEqual(ir.p, -1)
        self.assertEqual(ir.dim, 5)

    def test_irrep_mul(self):
        from ppmat.models.dm2.irreps import Irrep

        ir1 = Irrep(1, 1)  # 1e
        ir2 = Irrep(1, 1)  # 1e
        products = ir1 * ir2
        l_values = sorted([ir.l for ir in products])
        self.assertEqual(l_values, [0, 1, 2])

    def test_irreps_parsing(self):
        from ppmat.models.dm2.irreps import Irreps

        irreps = Irreps("64x0e + 32x1e")
        self.assertEqual(len(irreps), 2)
        self.assertEqual(irreps.dim, 64 + 32 * 3)
        self.assertEqual(irreps[0][0], 64)
        self.assertEqual(irreps[1][0], 32)

    def test_irreps_single(self):
        from ppmat.models.dm2.irreps import Irreps

        irreps = Irreps("1x1e")
        self.assertEqual(len(irreps), 1)
        self.assertEqual(irreps.dim, 3)

    def test_irreps_simplify(self):
        from ppmat.models.dm2.irreps import Irreps

        irreps = Irreps("8x0e + 8x0e")
        simplified = irreps.simplify()
        self.assertEqual(len(simplified), 1)
        self.assertEqual(simplified[0][0], 16)

    def test_irreps_slices(self):
        from ppmat.models.dm2.irreps import Irreps

        irreps = Irreps("4x0e + 2x1e")
        slices = irreps.slices()
        self.assertEqual(slices[0], slice(0, 4))
        self.assertEqual(slices[1], slice(4, 10))

    def test_tp_path_exists(self):
        from ppmat.models.dm2.irreps import tp_path_exists

        self.assertTrue(tp_path_exists("8x0e", "1x0e + 1x1e", "0e"))
        self.assertTrue(tp_path_exists("8x0e", "1x0e + 1x1e", "1e"))
        self.assertFalse(tp_path_exists("1x0e", "1x0e", "1e"))


class TestWigner(unittest.TestCase):
    """Test Wigner 3j symbols and Clebsch-Gordan coefficients."""

    def test_wigner_3j_shape(self):
        from ppmat.models.dm2.irreps import wigner_3j

        w = wigner_3j(1, 1, 0)
        self.assertEqual(w.shape, [3, 3, 1])

    def test_clebsch_gordan_shape(self):
        from ppmat.models.dm2.irreps import clebsch_gordan

        cg = clebsch_gordan(1, 1, 2)
        self.assertEqual(cg.shape, [3, 3, 5])

    def test_wigner_3j_symmetry(self):
        from ppmat.models.dm2.irreps import wigner_3j

        # w3j(0,0,0) should be a scalar 1/sqrt(1)
        w = wigner_3j(0, 0, 0)
        self.assertEqual(w.shape, [1, 1, 1])
        self.assertAlmostEqual(abs(w.numpy().item()), 1.0, places=5)


class TestSphericalHarmonics(unittest.TestCase):
    """Test spherical harmonics computation."""

    def test_l0(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.randn([10, 3])
        y = spherical_harmonics(Irreps("1x0e"), x, normalize=True)
        self.assertEqual(y.shape, [10, 1])

    def test_l1(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.randn([10, 3])
        y = spherical_harmonics(Irreps("1x1e"), x, normalize=True)
        self.assertEqual(y.shape, [10, 3])

    def test_l2(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.randn([10, 3])
        y = spherical_harmonics(Irreps("1x2e"), x, normalize=True)
        self.assertEqual(y.shape, [10, 5])

    def test_combined(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.randn([5, 3])
        irreps = Irreps("1x0e + 1x1e + 1x2e")
        y = spherical_harmonics(irreps, x, normalize=True)
        self.assertEqual(y.shape, [5, 9])

    def test_multi_channel(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.randn([5, 3])
        irreps = Irreps("4x0e + 4x1e + 2x2e")
        y = spherical_harmonics(irreps, x, normalize=True)
        self.assertEqual(y.shape, [5, 4 + 12 + 10])

    def test_normalize(self):
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics
        from ppmat.models.dm2.irreps import Irreps

        x = paddle.to_tensor([[3.0, 4.0, 0.0]])
        y_norm = spherical_harmonics(Irreps("1x1e"), x, normalize=True)
        y_no_norm = spherical_harmonics(Irreps("1x1e"), x, normalize=False)
        # With normalization, output should be same as for unit vector
        x_unit = x / paddle.norm(x, axis=-1, keepdim=True)
        y_unit = spherical_harmonics(Irreps("1x1e"), x_unit, normalize=False)
        np.testing.assert_allclose(y_norm.numpy(), y_unit.numpy(), atol=1e-6)


class TestBasis(unittest.TestCase):
    """Test radial basis functions."""

    def test_bessel_shape(self):
        from ppmat.models.dm2.basis import bessel

        x = paddle.rand([100])
        y = bessel(x, start=0.0, end=5.0, num_basis=16)
        self.assertEqual(y.shape, [100, 16])

    def test_bessel_values(self):
        from ppmat.models.dm2.basis import bessel

        x = paddle.to_tensor([0.0])
        y = bessel(x, start=0.0, end=5.0, num_basis=4)
        # At x=0, sin(n*pi*0/5) = 0 for all n
        np.testing.assert_allclose(y.numpy(), 0.0, atol=1e-6)

    def test_gaussian_shape(self):
        from ppmat.models.dm2.basis import gaussian

        x = paddle.rand([50])
        y = gaussian(x, start=0.0, end=5.0, num_basis=8)
        self.assertEqual(y.shape, [50, 8])


class TestTensorProduct(unittest.TestCase):
    """Test TensorProduct and related layers."""

    def test_fctp_shape(self):
        from ppmat.models.dm2.tensor_product import FullyConnectedTensorProduct
        from ppmat.models.dm2.irreps import Irreps

        irreps_in1 = Irreps("8x0e")
        irreps_in2 = Irreps("8x0e")
        irreps_out = Irreps("8x0e")
        fc = FullyConnectedTensorProduct(irreps_in1, irreps_in2, irreps_out)
        x1 = paddle.randn([5, 8])
        x2 = paddle.randn([5, 8])
        y = fc(x1, x2)
        self.assertEqual(y.shape, [5, 8])

    def test_fctp_with_higher_l(self):
        from ppmat.models.dm2.tensor_product import FullyConnectedTensorProduct
        from ppmat.models.dm2.irreps import Irreps

        irreps_in1 = Irreps("4x0e + 2x1e")
        irreps_in2 = Irreps("4x0e")
        irreps_out = Irreps("4x0e + 2x1e")
        fc = FullyConnectedTensorProduct(irreps_in1, irreps_in2, irreps_out)
        x1 = paddle.randn([3, irreps_in1.dim])
        x2 = paddle.randn([3, irreps_in2.dim])
        y = fc(x1, x2)
        self.assertEqual(y.shape, [3, irreps_out.dim])

    def test_gate(self):
        from ppmat.models.dm2.tensor_product import Gate
        from ppmat.models.dm2.irreps import Irreps

        irreps_scalars = Irreps("4x0e")
        irreps_gates = Irreps("2x0e")
        irreps_gated = Irreps("2x1e")
        gate = Gate(
            irreps_scalars,
            [paddle.nn.functional.silu] * 4,
            irreps_gates,
            [paddle.nn.functional.sigmoid] * 2,
            irreps_gated,
        )
        x = paddle.randn([3, gate.irreps_in.dim])
        y = gate(x)
        self.assertEqual(y.shape, [3, gate.irreps_out.dim])

    def test_fcnet(self):
        from ppmat.models.dm2.tensor_product import FullyConnectedNet

        net = FullyConnectedNet([16, 64, 32])
        x = paddle.randn([10, 16])
        y = net(x)
        self.assertEqual(y.shape, [10, 32])


class TestTransforms(unittest.TestCase):
    """Test graph transforms."""

    def test_rattle_particles(self):
        from ppmat.models.dm2.transforms import RattleParticles
        from ppmat.models.dm2.dataset import GraphData

        data = GraphData(
            pos=paddle.randn([10, 3]),
            edge_index=paddle.to_tensor([[0, 1, 2], [1, 2, 0]], dtype="int64"),
            edge_attr=paddle.randn([3, 3]),
            batch=None,
        )
        rattle = RattleParticles(sigma_max=0.5)
        data_out = rattle(data)
        self.assertTrue(hasattr(data_out, "dx"))
        self.assertTrue(hasattr(data_out, "sigma"))
        self.assertTrue(hasattr(data_out, "eps"))
        self.assertEqual(data_out.dx.shape, [10, 3])

    def test_downselect_edges(self):
        from ppmat.models.dm2.transforms import DownselectEdges
        from ppmat.models.dm2.dataset import GraphData

        edge_attr = paddle.to_tensor(
            [[1.0, 0.0, 0.0], [10.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype="float32"
        )
        data = GraphData(
            edge_index=paddle.to_tensor([[0, 1, 2], [1, 2, 0]], dtype="int64"),
            edge_attr=edge_attr,
        )
        ds = DownselectEdges(cutoff=5.0)
        data_out = ds(data)
        # edge of length 10 should be removed
        self.assertEqual(data_out.edge_index.shape[1], 2)
        self.assertEqual(data_out.edge_attr.shape[0], 2)


class TestInteraction(unittest.TestCase):
    """Test Interaction conv layer."""

    def test_interaction_forward(self):
        from ppmat.models.dm2.interaction import Interaction
        from ppmat.models.dm2.irreps import Irreps
        from ppmat.models.dm2.spherical_harmonics import spherical_harmonics

        irreps_in = Irreps("8x0e")
        irreps_node = Irreps("8x0e")
        irreps_edge = Irreps("1x0e + 1x1e")
        irreps_out = Irreps("8x0e + 4x1e")

        conv = Interaction(
            irreps_in=irreps_in,
            irreps_node=irreps_node,
            irreps_edge=irreps_edge,
            irreps_out=irreps_out,
            radial_neurons=[16, 64],
            num_neighbors=4,
        )

        num_nodes = 6
        num_edges = 12
        h_node_x = paddle.randn([num_nodes, irreps_in.dim])
        h_node_z = paddle.randn([num_nodes, irreps_node.dim])
        edge_index = paddle.randint(0, num_nodes, [2, num_edges]).astype("int64")
        edge_vec = paddle.randn([num_edges, 3])
        edge_sh = spherical_harmonics(irreps_edge, edge_vec, normalize=True)
        h_edge = paddle.rand([num_edges, 16])

        out = conv(h_node_x, h_node_z, edge_index, edge_sh, h_edge)
        self.assertEqual(out.shape, [num_nodes, irreps_out.dim])


class TestDataset(unittest.TestCase):
    """Test dataset utilities."""

    def test_graph_data(self):
        from ppmat.models.dm2.dataset import GraphData

        data = GraphData(
            x=paddle.to_tensor([0, 1, 0], dtype="int64"),
            pos=paddle.randn([3, 3]),
        )
        self.assertTrue(hasattr(data, "x"))
        self.assertTrue(hasattr(data, "pos"))

    def test_graph_data_clone(self):
        from ppmat.models.dm2.dataset import GraphData

        data = GraphData(
            x=paddle.to_tensor([0, 1], dtype="int64"),
            pos=paddle.randn([2, 3]),
        )
        cloned = data.clone()
        cloned.pos[0, 0] = 999.0
        self.assertNotEqual(data.pos[0, 0].item(), 999.0)

    def test_collate(self):
        from ppmat.models.dm2.dataset import GraphData, collate_graph_data

        d1 = GraphData(
            x=paddle.to_tensor([0, 1], dtype="int64"),
            pos=paddle.randn([2, 3]),
            edge_index=paddle.to_tensor([[0], [1]], dtype="int64"),
            edge_attr=paddle.randn([1, 3]),
            numbers=np.array([8, 14]),
            pbc=[True, True, True],
        )
        d2 = GraphData(
            x=paddle.to_tensor([1, 0, 1], dtype="int64"),
            pos=paddle.randn([3, 3]),
            edge_index=paddle.to_tensor([[0, 1], [1, 2]], dtype="int64"),
            edge_attr=paddle.randn([2, 3]),
            numbers=np.array([14, 8, 14]),
            pbc=[True, True, True],
        )
        batched = collate_graph_data([d1, d2])
        self.assertEqual(batched.x.shape[0], 5)
        self.assertEqual(batched.pos.shape[0], 5)
        self.assertEqual(batched.edge_index.shape[1], 3)
        self.assertEqual(batched.batch.shape[0], 5)
        # Check edge_index offset: d2's edges should be offset by 2
        self.assertEqual(batched.edge_index[0, 1].item(), 2)
        self.assertEqual(batched.edge_index[1, 1].item(), 3)


if __name__ == "__main__":
    unittest.main()
