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
Generation script for DM2 conditional denoiser (cooling-rate conditioned).

Usage:
    python amorphous_generation/generate_dm2_conditional.py \
        --input_file inital_data/random_sio2_300.dat \
        --model_path output/dm2_sio2_cond/best_model.pdparams \
        --output_file gen_data/denoised_sio2_cond.extxyz \
        --cooling_rate 0.1 \
        --steps_phase1 2900 --steps_phase2 100
"""

import argparse
import time

import ase
import ase.io
import numpy as np
import paddle
from sklearn.preprocessing import LabelEncoder

from ppmat.models.dm2.dataset import GraphData
from ppmat.models.dm2.dm2 import DM2Conditional
from ppmat.models.dm2.transforms import RattleParticles


def ase_graph_from_data(data, cutoff):
    """Rebuild neighbor list from current positions."""
    from ase.neighborlist import primitive_neighbor_list

    pos_np = data.pos.numpy()
    cell_np = data.cell.numpy() if isinstance(data.cell, paddle.Tensor) else np.array(data.cell)

    i, j, D = primitive_neighbor_list(
        "ijD",
        cutoff=cutoff,
        pbc=data.pbc,
        cell=cell_np,
        positions=pos_np,
        numbers=data.numbers,
    )
    data.edge_index = paddle.to_tensor(np.stack([i, j]), dtype="int64")
    data.edge_attr = paddle.to_tensor(D.astype(np.float32), dtype="float32")
    return data


@paddle.no_grad()
def denoise_with_noise(data, model, cooling_rate, cutoff, steps=2900, max_sigma=1.0):
    """Phase 1: Denoise with decreasing noise injection."""
    sigmas = np.linspace(max_sigma, 0.001, steps)
    pos_traj = []
    sigma_min = 0.001

    for step_i, sigma in enumerate(sigmas, 1):
        data = ase_graph_from_data(data, cutoff)

        # Apply noise
        noise_scale = paddle.uniform(
            shape=data.pos.shape, min=sigma_min, max=sigma
        )
        noise = paddle.randn(shape=data.pos.shape) * noise_scale
        data.dx = noise

        disp = model(data, cooling_rate) + data.dx
        data.pos = data.pos - disp
        pos_traj.append(data.pos.numpy().copy())

        if step_i % 100 == 0:
            print(f"  Phase 1: {step_i}/{steps} (sigma={sigma:.4f})")

    return data, pos_traj


@paddle.no_grad()
def denoise_clean(data, model, cooling_rate, cutoff, steps=100):
    """Phase 2: Denoise without noise injection."""
    pos_traj = []

    for step_i in range(1, steps + 1):
        data = ase_graph_from_data(data, cutoff)
        disp = model(data, cooling_rate)
        data.pos = data.pos - disp
        pos_traj.append(data.pos.numpy().copy())

        if step_i % 10 == 0:
            print(f"  Phase 2: {step_i}/{steps}")

    return data, pos_traj


def main():
    parser = argparse.ArgumentParser(description="Generate structures with conditional DM2")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--cooling_rate", type=float, default=0.1, help="Target cooling rate (K/ps). Ideal range: 10^-2 to 10^3")
    parser.add_argument("--num_species", type=int, default=2)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--steps_phase1", type=int, default=2900)
    parser.add_argument("--steps_phase2", type=int, default=100)
    parser.add_argument("--max_sigma", type=float, default=1.0)
    parser.add_argument("--scale", type=float, default=1.0)
    # Architecture (must match training)
    parser.add_argument("--irreps_hidden", type=str, default="64x0e + 32x1e")
    parser.add_argument("--irreps_edge", type=str, default="4x0e + 4x1e + 2x2e")
    parser.add_argument("--num_convs", type=int, default=3)
    parser.add_argument("--num_neighbors", type=int, default=12)

    args = parser.parse_args()

    # Build model and load weights
    print("Loading model...")
    model = DM2Conditional(
        num_species=args.num_species,
        cutoff=args.cutoff,
        irreps_hidden=args.irreps_hidden,
        irreps_edge=args.irreps_edge,
        num_convs=args.num_convs,
        num_neighbors=args.num_neighbors,
    )
    state = paddle.load(args.model_path)
    model.set_state_dict(state)
    model.eval()
    print(f"  Model loaded from {args.model_path}")

    # Log-transform cooling rate
    log_cr = paddle.to_tensor([np.log10(args.cooling_rate)], dtype="float32")
    print(f"  Target cooling rate: {args.cooling_rate} K/ps (log10={log_cr.item():.2f})")

    # Load input structure
    print(f"Loading input: {args.input_file}")
    noisy_atoms = ase.io.read(args.input_file, format="lammps-data")
    print(f"  {len(noisy_atoms)} atoms, species={set(noisy_atoms.numbers)}")

    # Build initial graph
    x_enc = LabelEncoder().fit_transform(noisy_atoms.numbers)
    data = GraphData(
        x=paddle.to_tensor(x_enc, dtype="int64"),
        pos=paddle.to_tensor(noisy_atoms.positions.astype(np.float32)) * args.scale,
        cell=paddle.to_tensor(np.array(noisy_atoms.cell).astype(np.float32)) * args.scale,
        pbc=noisy_atoms.pbc,
        numbers=noisy_atoms.numbers,
        batch=paddle.zeros([len(x_enc)], dtype="int64"),
    )

    # Denoise
    t0 = time.time()
    print(f"Phase 1: {args.steps_phase1} noisy denoising steps...")
    data, traj1 = denoise_with_noise(
        data, model, log_cr, args.cutoff, args.steps_phase1, args.max_sigma
    )

    print(f"Phase 2: {args.steps_phase2} clean denoising steps...")
    data, traj2 = denoise_clean(data, model, log_cr, args.cutoff, args.steps_phase2)
    total_time = time.time() - t0
    print(f"Generation completed in {total_time:.1f}s")

    # Save trajectory
    all_traj = traj1 + traj2
    denoising_traj = []
    for pos in all_traj:
        a = ase.Atoms(
            symbols=noisy_atoms.get_chemical_symbols(),
            positions=pos / args.scale,
            cell=noisy_atoms.cell,
            pbc=True,
        )
        a.wrap()
        denoising_traj.append(a)

    ase.io.write(args.output_file, denoising_traj)
    print(f"Saved {len(denoising_traj)} frames to {args.output_file}")


if __name__ == "__main__":
    main()
