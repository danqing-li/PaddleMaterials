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
Training script for DM2 conditional denoiser (cooling-rate conditioned).

Usage:
    python amorphous_generation/train_dm2_conditional.py \
        --data_dir simu_data/ \
        --output_dir ./output/dm2_sio2_cond
"""

import argparse
import os
import time

import ase.io
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import paddle

from ppmat.models.dm2.dataset import PeriodicStructureDataset
from ppmat.models.dm2.dataset import collate_graph_data
from ppmat.models.dm2.dm2 import DM2Conditional
from ppmat.models.dm2.transforms import DownselectEdges
from ppmat.models.dm2.transforms import RattleParticles


def loss_fn(model, data):
    pred_dx = model(data, data.cooling_rate)
    return paddle.nn.functional.mse_loss(pred_dx, data.dx)


def train_epoch(dataset, model, optimizer, rattle, downselect, batch_size):
    model.train()
    total_loss = 0.0
    num_batches = 0

    indices = np.random.permutation(len(dataset))
    for start in range(0, len(dataset), batch_size):
        batch_idx = indices[start : start + batch_size]
        batch = [dataset[i] for i in batch_idx]
        data = collate_graph_data(batch)

        data = rattle(data)
        data = downselect(data)

        optimizer.clear_grad()
        loss = loss_fn(model, data)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@paddle.no_grad()
def eval_epoch(dataset, model, rattle, downselect, batch_size):
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for start in range(0, len(dataset), batch_size):
        batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        data = collate_graph_data(batch)

        data = rattle(data)
        data = downselect(data)

        loss = loss_fn(model, data)
        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser(description="Train DM2 conditional denoiser")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory with LAMMPS .dat files")
    parser.add_argument("--output_dir", type=str, default="./output/dm2_cond")
    parser.add_argument("--num_species", type=int, default=2)
    parser.add_argument("--cutoff", type=float, default=5.0)
    parser.add_argument("--large_cutoff", type=float, default=10.0)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_updates", type=int, default=30000)
    parser.add_argument("--duplicate", type=int, default=128)
    parser.add_argument("--train_ratio", type=float, default=0.9)
    parser.add_argument("--sigma_max", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=42)
    # NequIP architecture
    parser.add_argument("--irreps_hidden", type=str, default="64x0e + 32x1e")
    parser.add_argument("--irreps_edge", type=str, default="4x0e + 4x1e + 2x2e")
    parser.add_argument("--num_convs", type=int, default=3)
    parser.add_argument("--num_neighbors", type=int, default=12)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    paddle.seed(args.seed)
    np.random.seed(args.seed)

    # Load data — 4 cooling rates × 6 samples each
    print("Loading data...")
    cooling_rate_map = {
        "100k": 100.0,
        "10k": 10.0,
        "1k": 1.0,
        "0_1k": 0.1,
    }
    atoms_list = []
    cooling_rates = []
    for rate_key, rate_val in cooling_rate_map.items():
        for sample_id in range(6):
            fname = os.path.join(
                args.data_dir,
                f"sio2_3000_glass_{rate_key}_sample{sample_id}.dat",
            )
            if not os.path.exists(fname):
                print(f"  Warning: {fname} not found, skipping")
                continue
            atoms = ase.io.read(fname, format="lammps-data")
            atoms_list.append(atoms)
            cooling_rates.append(rate_val)
            print(f"  Loaded {fname}: rate={rate_val} K/ps")

    if len(atoms_list) == 0:
        raise RuntimeError(f"No data files found in {args.data_dir}")

    # Build dataset with cooling rate info
    print(f"Building dataset (duplicate={args.duplicate})...")
    base_dataset = []
    for i, atoms in enumerate(atoms_list):
        from ppmat.models.dm2.dataset import ase_to_graph

        data = ase_to_graph(atoms, args.large_cutoff)
        data.cooling_rate = paddle.to_tensor(
            [np.log10(cooling_rates[i])], dtype="float32"
        )
        base_dataset.append(data)

    # Duplicate
    full_dataset = [d.clone() for d in base_dataset for _ in range(args.duplicate)]
    n_total = len(full_dataset)
    n_train = int(args.train_ratio * n_total)
    n_valid = n_total - n_train

    indices = np.random.permutation(n_total)
    train_dataset = [full_dataset[i] for i in indices[:n_train]]
    valid_dataset = [full_dataset[i] for i in indices[n_train:]]
    print(f"  Train: {n_train}, Valid: {n_valid}")

    # Need custom collate that also handles cooling_rate
    def collate_with_cooling_rate(batch):
        data = collate_graph_data(batch)
        # Collect per-graph cooling rates
        cr_list = []
        for d in batch:
            cr_list.append(d.cooling_rate)
        data.cooling_rate = paddle.concat(cr_list, axis=0)
        return data

    # Build model
    print("Building DM2Conditional model...")
    model = DM2Conditional(
        num_species=args.num_species,
        cutoff=args.cutoff,
        irreps_hidden=args.irreps_hidden,
        irreps_edge=args.irreps_edge,
        num_convs=args.num_convs,
        num_neighbors=args.num_neighbors,
    )
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,}")

    # Setup
    rattle = RattleParticles(sigma_max=args.sigma_max)
    downselect = DownselectEdges(cutoff=args.cutoff)
    optimizer = paddle.optimizer.AdamW(
        learning_rate=args.lr, parameters=model.parameters()
    )

    num_epochs = int(args.num_updates / (n_total / args.batch_size))
    print(f"  {num_epochs} epochs for ~{args.num_updates} updates")

    # Patch collate into training loops
    def train_epoch_cond(dataset, model, optimizer, rattle, downselect, batch_size):
        model.train()
        total_loss = 0.0
        num_batches = 0
        indices = np.random.permutation(len(dataset))
        for start in range(0, len(dataset), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [dataset[i] for i in batch_idx]
            data = collate_with_cooling_rate(batch)
            data = rattle(data)
            data = downselect(data)
            optimizer.clear_grad()
            loss = loss_fn(model, data)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1
        return total_loss / max(num_batches, 1)

    @paddle.no_grad()
    def eval_epoch_cond(dataset, model, rattle, downselect, batch_size):
        model.eval()
        total_loss = 0.0
        num_batches = 0
        for start in range(0, len(dataset), batch_size):
            batch = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            data = collate_with_cooling_rate(batch)
            data = rattle(data)
            data = downselect(data)
            loss = loss_fn(model, data)
            total_loss += loss.item()
            num_batches += 1
        return total_loss / max(num_batches, 1)

    # Training loop
    L_train, L_valid = [], []
    best_valid = float("inf")
    total_start = time.time()

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss = train_epoch_cond(
            train_dataset, model, optimizer, rattle, downselect, args.batch_size
        )
        valid_loss = eval_epoch_cond(
            valid_dataset, model, rattle, downselect, args.batch_size
        )
        dt = time.time() - t0

        L_train.append(train_loss)
        L_valid.append(valid_loss)

        if valid_loss < best_valid:
            best_valid = valid_loss
            paddle.save(
                model.state_dict(),
                os.path.join(args.output_dir, "best_model.pdparams"),
            )

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch [{epoch}/{num_epochs}] "
                f"Train: {train_loss:.6f}, Valid: {valid_loss:.6f}, "
                f"Time: {dt:.1f}s"
            )

    total_time = time.time() - total_start
    print(f"\nTraining completed in {total_time / 3600:.2f} hours")

    # Save final model
    paddle.save(
        model.state_dict(),
        os.path.join(args.output_dir, "final_model.pdparams"),
    )

    # Plot loss
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3))
    ax1.plot(L_train, label="train")
    ax1.plot(L_valid, label="valid")
    ax1.set_ylabel("Loss")
    ax1.set_xlabel("Epochs")
    ax1.legend()

    ax2.semilogy(L_train, label="train")
    ax2.semilogy(L_valid, label="valid")
    ax2.set_xlabel("Epochs")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "loss.png"), dpi=300, bbox_inches="tight")
    print(f"Loss plot saved to {args.output_dir}/loss.png")


if __name__ == "__main__":
    main()
