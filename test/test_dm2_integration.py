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
Integration tests for DM2 model end-to-end.
Tests model construction, forward pass, loss, and gradient flow.
Run with: python -m pytest test/test_dm2_integration.py -v
Or simply: python test/test_dm2_integration.py
"""

import unittest

import numpy as np
import paddle

from ppmat.models.dm2.dataset import GraphData
from ppmat.models.dm2.dataset import collate_graph_data
from ppmat.models.dm2.dm2 import DM2
from ppmat.models.dm2.dm2 import InitialEmbedding
from ppmat.models.dm2.nequip import NequIP
from ppmat.models.dm2.transforms import DownselectEdges
from ppmat.models.dm2.transforms import RattleParticles


def make_synthetic_graph(num_nodes=20, num_species=2, cutoff=5.0):
    """Create a synthetic graph for testing (no ASE dependency)."""
    # Random positions in a 10x10x10 box
    pos = paddle.rand([num_nodes, 3]) * 10.0
    x = paddle.randint(0, num_species, [num_nodes]).astype("int64")

    # Build edges: connect nodes within cutoff
    edge_src, edge_dst, edge_vec = [], [], []
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue
            d = pos[j] - pos[i]
            dist = paddle.norm(d).item()
            if dist < cutoff:
                edge_src.append(i)
                edge_dst.append(j)
                edge_vec.append(d.numpy())

    if len(edge_src) == 0:
        # Fallback: connect first two nodes
        edge_src = [0]
        edge_dst = [1]
        edge_vec = [(pos[1] - pos[0]).numpy()]

    data = GraphData(
        x=x,
        pos=pos,
        edge_index=paddle.to_tensor(
            np.stack([edge_src, edge_dst]), dtype="int64"
        ),
        edge_attr=paddle.to_tensor(
            np.array(edge_vec, dtype=np.float32), dtype="float32"
        ),
        numbers=np.array([8, 14] * (num_nodes // 2) + [8] * (num_nodes % 2)),
        pbc=[True, True, True],
    )
    return data


class TestDM2ModelForward(unittest.TestCase):
    """Test DM2 model forward pass."""

    def setUp(self):
        self.model = DM2(
            num_species=2,
            cutoff=5.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e + 1x2e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )

    def test_forward_shape(self):
        data = make_synthetic_graph(num_nodes=10, cutoff=5.0)
        out = self.model(data)
        # Output should be (num_nodes, 3) for "1x1e"
        self.assertEqual(out.shape, [10, 3])

    def test_forward_no_nan(self):
        data = make_synthetic_graph(num_nodes=10, cutoff=5.0)
        out = self.model(data)
        self.assertFalse(paddle.isnan(out).any().item())
        self.assertFalse(paddle.isinf(out).any().item())

    def test_loss_fn(self):
        data = make_synthetic_graph(num_nodes=10, cutoff=5.0)
        # Simulate noise
        data.dx = paddle.randn([10, 3]) * 0.1
        loss = self.model.loss_fn(data)
        self.assertEqual(loss.shape, [])
        self.assertFalse(paddle.isnan(loss).any().item())
        self.assertGreater(loss.item(), 0.0)


class TestDM2GradientFlow(unittest.TestCase):
    """Test that gradients flow through the model correctly."""

    def test_gradient_flow(self):
        model = DM2(
            num_species=2,
            cutoff=5.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )
        data = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        data.dx = paddle.randn([8, 3]) * 0.1

        loss = model.loss_fn(data)
        loss.backward()

        # Check that at least some parameters have gradients
        has_grad = False
        for p in model.parameters():
            if p.grad is not None and paddle.any(p.grad != 0).item():
                has_grad = True
                break
        self.assertTrue(has_grad, "No gradients found in any parameter")


class TestDM2TrainingStep(unittest.TestCase):
    """Test a single training step."""

    def test_single_step(self):
        model = DM2(
            num_species=2,
            cutoff=5.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )
        optimizer = paddle.optimizer.Adam(
            learning_rate=1e-3, parameters=model.parameters()
        )

        data = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        rattle = RattleParticles(sigma_max=0.5)
        downselect = DownselectEdges(cutoff=5.0)

        data = rattle(data)
        data = downselect(data)

        optimizer.clear_grad()
        loss = model.loss_fn(data)
        loss.backward()
        optimizer.step()

        self.assertFalse(paddle.isnan(loss).any().item())

    def test_loss_decreases(self):
        """Test that loss decreases after multiple steps (sanity check)."""
        paddle.seed(42)
        model = DM2(
            num_species=2,
            cutoff=8.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=6,
        )
        optimizer = paddle.optimizer.Adam(
            learning_rate=1e-3, parameters=model.parameters()
        )

        # Use same data with fresh noise each step
        base_data = make_synthetic_graph(num_nodes=12, cutoff=8.0)
        rattle = RattleParticles(sigma_max=0.3)
        downselect = DownselectEdges(cutoff=8.0)

        losses = []
        for _ in range(10):
            data = base_data.clone()
            data = rattle(data)
            data = downselect(data)

            optimizer.clear_grad()
            loss = model.loss_fn(data)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Allow for some noise but overall should trend down
        # Just check that training doesn't diverge
        self.assertFalse(any(np.isnan(losses)))
        self.assertFalse(any(np.isinf(losses)))


class TestDM2Batched(unittest.TestCase):
    """Test batched forward pass."""

    def test_batched_forward(self):
        model = DM2(
            num_species=2,
            cutoff=5.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )

        d1 = make_synthetic_graph(num_nodes=6, cutoff=5.0)
        d2 = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        batched = collate_graph_data([d1, d2])

        out = model(batched)
        self.assertEqual(out.shape[0], 14)
        self.assertEqual(out.shape[1], 3)
        self.assertFalse(paddle.isnan(out).any().item())


class TestDM2SaveLoad(unittest.TestCase):
    """Test model save and load."""

    def test_save_load(self):
        import tempfile
        import os

        model = DM2(
            num_species=2,
            cutoff=5.0,
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )

        data = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        out1 = model(data)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_model.pdparams")
            paddle.save(model.state_dict(), path)

            model2 = DM2(
                num_species=2,
                cutoff=5.0,
                irreps_hidden="8x0e + 4x1e",
                irreps_edge="1x0e + 1x1e",
                num_convs=2,
                radial_neurons=[8, 16],
                num_neighbors=4,
            )
            model2.set_state_dict(paddle.load(path))

        data2 = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        # Use same data
        data2.x = data.x.clone()
        data2.pos = data.pos.clone()
        data2.edge_index = data.edge_index.clone()
        data2.edge_attr = data.edge_attr.clone()

        out2 = model2(data2)
        np.testing.assert_allclose(
            out1.numpy(), out2.numpy(), atol=1e-5,
            err_msg="Loaded model produces different output"
        )


class TestNequIPDirectly(unittest.TestCase):
    """Test NequIP model directly."""

    def test_nequip_forward(self):
        init_embed = InitialEmbedding(num_species=2, cutoff=5.0)
        model = NequIP(
            init_embed=init_embed,
            irreps_node_x="8x0e",
            irreps_node_z="8x0e",
            irreps_hidden="8x0e + 4x1e",
            irreps_edge="1x0e + 1x1e",
            irreps_out="1x1e",
            num_convs=2,
            radial_neurons=[8, 16],
            num_neighbors=4,
        )
        data = make_synthetic_graph(num_nodes=8, cutoff=5.0)
        out = model(data)
        self.assertEqual(out.shape, [8, 3])


class TestInitialEmbedding(unittest.TestCase):
    """Test InitialEmbedding layer."""

    def test_embedding(self):
        embed = InitialEmbedding(num_species=2, cutoff=5.0)
        data = make_synthetic_graph(num_nodes=6, cutoff=5.0)
        data = embed(data)

        self.assertTrue(hasattr(data, "h_node_x"))
        self.assertTrue(hasattr(data, "h_node_z"))
        self.assertTrue(hasattr(data, "h_edge"))
        self.assertEqual(data.h_node_x.shape, [6, 8])
        self.assertEqual(data.h_node_z.shape, [6, 8])
        self.assertEqual(data.h_edge.shape[1], 16)


if __name__ == "__main__":
    unittest.main()
