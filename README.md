# KFilterNet: Robust Multi-Sensor Data Fusion Through Physics-Informed Neural Kalman Filtering

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9%2B-orange.svg)](https://pytorch.org/)
[![Status](https://img.shields.io/badge/Status-Research%20Code-informational.svg)]()

KFilterNet Multi-Sensor Fusion is a PyTorch research repository for trajectory tracking with neural-network-aided Kalman filtering under multi-sensor observations. The project combines classical filtering structure with learnable modules, synthetic data generation, baseline comparisons, ablation studies, and robustness evaluation against unseen noise and motion patterns.

## Overview

Traditional Kalman filtering works well when the motion model, observation model, and noise statistics are known and stable. This repository targets a harder setting:

- multiple sensors with intermittent availability
- complex motion patterns instead of a single simple trajectory family
- mixed noise sources, including Gaussian, impulse, and correlated noise
- model mismatch between training assumptions and evaluation scenarios

The repository provides a multi-sensor KFilterNet implementation that keeps the Kalman-filter structure while learning parts of the update process from data.

## Key Ideas

### 1. Multi-Head Sensor Encoding

Each sensor stream is processed with shared multi-head encoders so the model can keep per-sensor temporal information while still scaling to a variable number of active sensors.

### 2. Information-Weighted Fusion

The main multi-sensor model predicts observation uncertainty and uses it to fuse sensor features. More reliable sensors receive larger weights during fusion.

### 3. Modular Kalman Components

The architecture supports configurable Kalman-style modules:

- state transition matrix `F`
- observation matrix `H`
- Kalman gain `K`
- process noise covariance `Q`
- observation noise covariance `R`
- initial state / covariance estimation

Depending on the configuration, these modules can be fixed, partially learnable, or learnable.

### 4. End-to-End Evaluation Suite

The repository does not stop at training. It also includes:

- baseline comparisons against `KF`, `AKF`, `IMM`, `UKF`, and `KalmanNetNN`
- dataset/configuration ablation studies
- robustness tests for unseen noise types and unseen motion patterns

## Repository Features

- Two main model variants:
  - `KFilterNet_multifusion`
  - `KFilterNet_multifusion_stepInput`
- Synthetic multi-sensor dataset generation with configurable noise and motion settings
- Pretrained checkpoints for the main model and KalmanNet baseline
- Training, evaluation, plotting, and report generation scripts
- Publication-oriented comparison and robustness outputs

## 📁 Project Structure

```text
.
|-- main.py
|-- comparison_study.py
|-- ablation_study.py
|-- robustness_study.py
|-- models/
|   |-- KFilterNet_multifusion.py
|   |-- KFilterNet_multifusion_stepInput.py
|   |-- baseline/
|   |   |-- baseline_KF.py
|   |   |-- baseline_AKF.py
|   |   |-- baseline_IMM.py
|   |   |-- baseline_UKF.py
|   |   `-- kalman_net_tsp.py
|   |-- components/
|   |   `-- kalman_components.py
|   `-- pretrained/
|       |-- KFilterNet_multifusion.pth
|       `-- Kalmannet.pth
|-- training/
|   |-- config.py
|   |-- data_loader.py
|   `-- trainer.py
`-- utils/
    |-- constants.py
    |-- data_generator.py
    |-- logger.py
    `-- visualization.py
```

## 📊 State and Observation Definition

- State vector: `[x, y, z, vx, vy, vz, ax, ay, az]`
- Observation vector: `[x, y, z]`
- Default maximum number of sensors: `4`
- Default supported active sensor range: `1` to `4`

## Synthetic Data

Datasets are generated on demand and stored under `data/raw/<dataset_name>/`.

Built-in dataset presets:

- `multi_complex_noise`
  - 7 motion modes
  - Gaussian + impulse + correlated noise
  - multi-sensor observations
- `multi_fixed_noise`
  - 7 motion modes
  - fixed Gaussian noise only
  - multi-sensor observations
- `multi_ca_only`
  - constant-acceleration-only trajectories
  - complex noise
  - multi-sensor observations

Default motion modes used by the data configuration:

- `constant_velocity`
- `constant_acceleration`
- `coordinated_turn`
- `maneuvering`
- `weaving`
- `vertical_maneuver`
- `loop`

## Environment

- Python `3.10+` recommended
- PyTorch `1.9+`
- CPU works; CUDA is optional

Install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 🚀 Quick Start

### Train the Main Model

```bash
python main.py --device auto --dataset_name multi_complex_noise
```

### Evaluate a Pretrained Model

```bash
python main.py --eval_only --model_path models/pretrained/KFilterNet_multifusion.pth
```

### Train the Step-Input Variant

```bash
python main.py --model_type KFilterNet_multifusion_stepInput --device auto
```

## Experiment Scripts

### 1. Comparison Study

Compare the learned method against classical and neural-filter baselines:

```bash
python comparison_study.py --model_path models/pretrained/KFilterNet_multifusion.pth
```

This script evaluates:

- `KF`
- `AKF`
- `IMM`
- `UKF`
- `KalmanNetNN`
- `KFilterNet`

### 2. Ablation Study

Run dataset and module-configuration ablations:

```bash
python ablation_study.py
```

This study sweeps combinations of:

- dataset presets
- learnable vs fixed module choices for `F`, `H`, `K`, `Q`, and `R`

### 3. Robustness Study

Test generalization to unseen disturbances:

```bash
python robustness_study.py
```

The robustness suite includes:

- unseen noise types:
  - Gamma
  - Laplace
  - Mixture Gaussian
- unseen motion patterns:
  - Spiral
  - Jerk motion
  - Impulsive turn

## Main Outputs

Training and evaluation artifacts are written to `outputs/`, including:

- checkpoints
- configuration snapshots
- JSON result summaries
- plots
- experiment reports

Generated datasets are written to `data/raw/`. These paths are already ignored by `.gitignore` to keep the repository clean for GitHub publishing.

## Pretrained Checkpoints

Included checkpoints:

- `models/pretrained/KFilterNet_multifusion.pth`
- `models/pretrained/Kalmannet.pth`

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@article{kfilternet2026,
  title={KFilterNet: Robust Multi-Sensor Data Fusion Through Physics-Informed Neural Kalman Filtering},
  author={Leyan Li, Minbo Yang, Zhenxing Zhang and Rennong Yang},
  year={2026}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Contact

- Project Maintainer: Leyan Li (li_leyan@163.com)

## Current Scope

This repository is focused on research code for:

- single-target trajectory estimation under multi-sensor observations
- synthetic-data-driven training and analysis
- comparison and robustness evaluation of Kalman-style tracking methods

It is not yet packaged as a reusable library or production inference service.
