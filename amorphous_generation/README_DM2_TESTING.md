# DM2: Diffusion Models for Disordered Materials — Testing Guide

This document covers how to test the DM2 model in both the **reference DM2 repository** (PyTorch) and the **PaddleMaterials port** (PaddlePaddle), including setup on **AI Studio**.

---

## 1. Testing on the Reference DM2 Repository (PyTorch)

The reference repo has **no formal test suite** — only 4 demo scripts. Here's how to run them:

### Prerequisites
```bash
pip install torch torch_geometric e3nn ase scikit-learn matplotlib tqdm
cd DM2
pip install -e .
```

### A. Unconditional Training (~20h on A6000)
```bash
cd demo/demo_training
python denoiser_train_unconditional.py
```
- Loads 3 SiO₂ samples at 1K/ps cooling rate from `simu_data/`
- Trains NequIP denoiser with MSE loss, produces loss plot + `model.pt`

### B. Conditional Training (~40h on A6000)
```bash
cd demo/demo_training
python denoise_train_conditional.py
```
- Loads 24 SiO₂ samples at 4 cooling rates (0.1, 1, 10, 100 K/ps)
- Trains NequIP_CoolingRateEmbed model

### C. Unconditional Generation (~2min on A6000)
```bash
cd demo/demo_generating
python denoise_generate_unconditional.py
```
- Loads pretrained `model/gen-a-sio2-uncond-v1.pt`
- Two-phase denoising: 2900 steps with noise + 100 steps clean
- Output: `.extxyz` trajectory

### D. Conditional Generation
```bash
cd demo/demo_generating
python denoise_generate_conditional.py
```
- Loads pretrained `model/gen-a-sio2-cond-v1.pt`
- Configurable `target_cooling_rate` (ideal range: 10⁻² to 10³ K/ps)

---

## 2. Testing the PaddleMaterials DM2 Port

### 2.1 Unit Tests (CPU, no data needed)

```bash
cd PaddleMaterials
python -m pytest test/test_dm2_units.py -v
python -m pytest test/test_dm2_integration.py -v
```

Or without pytest:
```bash
python test/test_dm2_units.py
python test/test_dm2_integration.py
```

**What these test:**
- `test_dm2_units.py`: Irreps parsing/math, spherical harmonics output shapes, Wigner 3j symmetries, Bessel/Gaussian basis, TensorProduct/Gate layers, transforms (RattleParticles, DownselectEdges), dataset collation
- `test_dm2_integration.py`: Full model forward pass, gradient flow, single training step, loss decrease sanity check, batched inference, save/load determinism, NequIP + InitialEmbedding directly

### 2.2 Unconditional Training (GPU)
```bash
python amorphous_generation/train_dm2.py \
    --data_files simu_data/sio2_3000_glass_1k_sample0.dat \
                 simu_data/sio2_3000_glass_1k_sample1.dat \
                 simu_data/sio2_3000_glass_1k_sample2.dat \
    --output_dir ./output/dm2_sio2 \
    --num_species 2 \
    --cutoff 5.0 \
    --batch_size 16 \
    --lr 2e-4 \
    --num_updates 30000 \
    --sigma_max 0.75
```

### 2.3 Conditional Training (GPU)
```bash
python amorphous_generation/train_dm2_conditional.py \
    --data_dir simu_data/ \
    --output_dir ./output/dm2_sio2_cond \
    --num_species 2 \
    --cutoff 5.0 \
    --batch_size 16 \
    --lr 2e-4 \
    --num_updates 30000 \
    --sigma_max 0.75
```
Expects files named `sio2_3000_glass_{rate}_sample{0-5}.dat` for rates `100k`, `10k`, `1k`, `0_1k`.

### 2.4 Unconditional Generation
```bash
python amorphous_generation/generate_dm2.py \
    --input_file inital_data/random_sio2_size_300_demo.dat \
    --model_path output/dm2_sio2/best_model.pdparams \
    --output_file gen_data/denoised_sio2.extxyz \
    --steps_phase1 2900 \
    --steps_phase2 100
```

### 2.5 Conditional Generation
```bash
python amorphous_generation/generate_dm2_conditional.py \
    --input_file inital_data/random_sio2_size_300_demo.dat \
    --model_path output/dm2_sio2_cond/best_model.pdparams \
    --output_file gen_data/denoised_sio2_cond.extxyz \
    --cooling_rate 0.1 \
    --steps_phase1 2900 \
    --steps_phase2 100
```

---

## 3. AI Studio Setup

### 3.1 Create a Project
1. Go to [AI Studio](https://aistudio.baidu.com/)
2. Create a new **Notebook** project
3. Select a **GPU** environment (V100 32G or A100 recommended)

### 3.2 Install Dependencies
```bash
# PaddlePaddle should be pre-installed on AI Studio
# Verify:
python -c "import paddle; print(paddle.__version__); print(paddle.device.get_device())"

# Install additional dependencies:
pip install ase scikit-learn matplotlib
```

### 3.3 Upload Code and Data

**Option A: Git clone**
```bash
git clone https://github.com/danqing-li/PaddleMaterials.git
cd PaddleMaterials
git checkout task/hackathon10-rfc-015-dm2
```

**Option B: Upload files directly**
Upload the PaddleMaterials repo and DM2 training data via AI Studio's file manager.

### 3.4 Upload Training Data
Copy the simulation data from the reference DM2 repo:
```bash
# Copy from DM2 repo
cp -r /path/to/DM2/demo/demo_training/simu_data ./simu_data
cp -r /path/to/DM2/demo/demo_generating/inital_data ./inital_data
```

### 3.5 Run Tests (verify installation)
```bash
cd PaddleMaterials

# Quick CPU tests — should all pass
python test/test_dm2_units.py
python test/test_dm2_integration.py
```

### 3.6 Run Training
```bash
# Quick smoke test (few updates):
python amorphous_generation/train_dm2.py \
    --data_files simu_data/sio2_3000_glass_1k_sample0.dat \
    --output_dir ./output/dm2_smoke \
    --num_updates 100 \
    --duplicate 16 \
    --batch_size 4

# Full unconditional training (~20h on V100):
python amorphous_generation/train_dm2.py \
    --data_files simu_data/sio2_3000_glass_1k_sample0.dat \
                 simu_data/sio2_3000_glass_1k_sample1.dat \
                 simu_data/sio2_3000_glass_1k_sample2.dat \
    --output_dir ./output/dm2_sio2 \
    --num_updates 30000

# Full conditional training (~40h on V100):
python amorphous_generation/train_dm2_conditional.py \
    --data_dir simu_data/ \
    --output_dir ./output/dm2_sio2_cond \
    --num_updates 30000
```

### 3.7 Run Generation
```bash
# After training completes:
python amorphous_generation/generate_dm2.py \
    --input_file inital_data/random_sio2_size_300_demo.dat \
    --model_path output/dm2_sio2/best_model.pdparams \
    --output_file gen_data/denoised_sio2.extxyz

# With fewer steps for quick test:
python amorphous_generation/generate_dm2.py \
    --input_file inital_data/random_sio2_size_300_demo.dat \
    --model_path output/dm2_sio2/best_model.pdparams \
    --output_file gen_data/denoised_sio2_quick.extxyz \
    --steps_phase1 100 --steps_phase2 10
```

---

## 4. File Structure Summary

```
PaddleMaterials/
├── ppmat/models/dm2/
│   ├── __init__.py           # Package exports
│   ├── irreps.py             # Irrep/Irreps classes, Wigner 3j, CG coefficients
│   ├── spherical_harmonics.py # Real spherical harmonics (l≤2)
│   ├── tensor_product.py     # TensorProduct, FullyConnectedTP, Gate, FCNet
│   ├── basis.py              # Bessel/Gaussian radial basis
│   ├── interaction.py        # NequIP Interaction conv layer
│   ├── nequip.py             # NequIP, NequIP_CoolingRateEmbed, GaussianBasisEmbedding
│   ├── transforms.py         # RattleParticles, DownselectEdges
│   ├── dataset.py            # GraphData, PeriodicStructureDataset, collate
│   └── dm2.py                # DM2, DM2Conditional (ppmat wrappers)
├── amorphous_generation/
│   ├── train_dm2.py                # Unconditional training
│   ├── train_dm2_conditional.py    # Conditional training
│   ├── generate_dm2.py             # Unconditional generation
│   └── generate_dm2_conditional.py # Conditional generation
├── test/
│   ├── test_dm2_units.py       # Unit tests for all modules
│   └── test_dm2_integration.py # Integration + gradient + save/load tests
```

## 5. Correspondence with Reference DM2 Repo

| Reference DM2 Script | PaddleMaterials Equivalent |
|---|---|
| `demo/demo_training/denoiser_train_unconditional.py` | `amorphous_generation/train_dm2.py` |
| `demo/demo_training/denoise_train_conditional.py` | `amorphous_generation/train_dm2_conditional.py` |
| `demo/demo_generating/denoise_generate_unconditional.py` | `amorphous_generation/generate_dm2.py` |
| `demo/demo_generating/denoise_generate_conditional.py` | `amorphous_generation/generate_dm2_conditional.py` |
| *(none — no tests in reference)* | `test/test_dm2_units.py` |
| *(none — no tests in reference)* | `test/test_dm2_integration.py` |
