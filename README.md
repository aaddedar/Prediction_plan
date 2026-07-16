# Neural PredPlan - Multi-Modal Vehicle Trajectory Prediction

![Python](https://img.shields.io/badge/python-3.12-blue.svg)
![Poetry](https://img.shields.io/badge/dependency-poetry-purple)

A deep learning system for predicting the future motion of two interacting vehicles from their past trajectories. Built as part of an Autonomous Driving curriculum, it outputs **3 alternative future trajectories** per vehicle pair ranked by confidence.

---

## Problem Statement

Given **20 timesteps** of historical (x, y) positions for two vehicles (80 values total: x1, y1, x2, y2), predict the next **40 timesteps** of motion for both vehicles simultaneously.

The model outputs 3 candidate futures (modes), sorted by predicted confidence - mode 0 is always the highest-confidence prediction.

---

## Architecture Overview

### Models

| Model | Description |
|---|---|
| `ConstantPosition` | Repeats the last observed position for all future steps |
| `ConstantVelocity` | Extrapolates constant velocity from the last two positions |
| `MLPBaseline` | Shared MLP encoder with separate regression and classification heads |
| `FinalModel` | Physics-informed 3-stage interaction model (main model) |

### FinalModel - 3-Stage Architecture

1. **Stage 1 - Per-Vehicle Encoding**: Separate encoders for each car's relative history + physics features (cosine/sine of heading, speed)
2. **Stage 2 - Interaction Layer**: Combines both car embeddings (128-dim joint representation) to model vehicle interactions
3. **Stage 3 - Multi-Modal Output**: 3 trajectory heads (one per mode) + a confidence classification head

**Key design decisions:**
- **Physics-informed**: Extracts heading direction and speed from velocity vectors; the model learns which physics features to trust
- **Offset prediction**: Model predicts position offsets relative to the last observed position
- **Winner-Takes-All (WTA) training**: Only the best-matching mode receives regression gradients
- **Confidence sorting**: At inference time, modes are sorted by predicted probability (mode 0 = best)
- **Post-inference smoothing**: 9-window moving average (3 passes) applied after inference to reduce trajectory jitter

---

## Project Structure

```
predplan/
├── src/
│   ├── models/
│   │   ├── baseline.py           # ConstantPosition, ConstantVelocity, MLPBaseline
│   │   └── my_model_final.py     # FinalModel: physics-informed 3-stage architecture
│   └── utils/
│       ├── data_loading.py       # TrajectoryDataset (PyTorch Dataset)
│       └── evaluation.py         # PredictionSaver - saves predictions to JSON
│
├── scripts/
│   ├── train_mlp.py              # Train MLPBaseline (5000 epochs)
│   ├── train_final.py            # Train FinalModel (5 runs, best saved)
│   ├── predict_const_pos.py      # Inference: ConstantPosition
│   ├── predict_const_velocity.py # Inference: ConstantVelocity
│   ├── predict_mlp.py            # Inference: MLPBaseline
│   ├── predict_final.py          # Inference: FinalModel (with smoothing)
│   ├── evaluate.py               # Compute ADE@0 and minADE3 metrics
│   ├── vis_data.py               # Visualize ground-truth trajectories
│   └── vis_predictions.py        # Visualize predicted vs ground-truth trajectories
│
├── tests/
│   ├── test_model.py             # FinalModel unit tests
│   └── test_final_model.py       # Additional FinalModel tests
│
├── data/
│   ├── pos_train_X.npy           # Training inputs:  (N, 20, 4)
│   ├── pos_train_y.npy           # Training targets: (N, 40, 4)
│   ├── pos_test_X.npy            # Test inputs:      (M, 20, 4)
│   └── pos_test_y.npy            # Test targets:     (M, 40, 4)
│
├── model_checkpoints/
│   ├── mlp_baseline.pth          # Trained MLPBaseline weights
│   └── my_model_final.pth        # Best FinalModel weights (from 5 runs)
│
└── predictions/
    ├── const_pos_predictions.json
    ├── const_velocity_predictions.json
    ├── mlp_predictions.json
    └── my_model_final_predictions.json
```

---

## Setup

### Prerequisites

- Python 3.12 (managed via [pyenv](https://github.com/pyenv/pyenv))
- [Poetry](https://python-poetry.org/) >= 2.0.0

### 1. Install Python 3.12 via pyenv

```bash
pyenv install 3.12.0
pyenv local 3.12.0
```

### 2. Install dependencies

Enable local virtual environment, then install:

```bash
poetry config virtualenvs.in-project true
poetry install
```

### 3. Activate the virtual environment

**Windows (Git Bash):**
```bash
source .venv/Scripts/activate
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

To exit: `deactivate`

**Troubleshooting - wrong Python version:**
```bash
poetry env use "C:\Users\YourUser\.pyenv\pyenv-win\versions\3.12.0\python.exe"
```

---

## Usage

### Train

```bash
# Train MLPBaseline (single run, 5000 epochs)
poetry run python scripts/train_mlp.py

# Train FinalModel (5 independent runs, best by minADE3 is saved)
poetry run python scripts/train_final.py
```

### Predict

```bash
# FinalModel (outputs predictions/my_model_final_predictions.json)
poetry run python scripts/predict_final.py

# Baselines
poetry run python scripts/predict_const_pos.py
poetry run python scripts/predict_const_velocity.py
poetry run python scripts/predict_mlp.py
```

### Evaluate

```bash
poetry run python scripts/evaluate.py --preds predictions/my_model_final_predictions.json
```

Reports two metrics:
- **ADE@0** - Average Displacement Error of mode 0 (highest-confidence), averaged across both cars
- **minADE3** - Minimum ADE across all 3 modes (oracle metric)

### Visualize

```bash
# Ground-truth trajectories
poetry run python scripts/vis_data.py --out_dir visu/ground_truth --limit 50

# Predicted trajectories overlaid on ground truth
poetry run python scripts/vis_predictions.py \
    --preds predictions/my_model_final_predictions.json \
    --out_dir visu/final_model \
    --limit 50
```

Color scheme - **Car 1**: dark blue past → cyan/dodgerblue/deepskyblue modes · **Car 2**: dark red past → orange/darkorange/gold modes

---

## Training Details

### FinalModel (`train_final.py`)

| Hyperparameter | Value |
|---|---|
| Runs | 5 (best saved) |
| Epochs per run | 4500 |
| Batch size | 100 |
| Learning rate | 5e-4 |
| Optimizer | Adam |
| LR schedule | Cosine annealing |

**Loss function - 4 components:**
1. Regression (MSE) on the best mode (Winner-Takes-All)
2. Mode-0 auxiliary loss (keeps the top mode strong)
3. Classification cross-entropy (weight 2×)
4. Smoothness regularization - penalizes acceleration (weight 0.1)

Car 1 is weighted 2× vs Car 2 during loss computation to prevent Car 2's higher predictability from dominating mode selection.

### MLPBaseline (`train_mlp.py`)

| Hyperparameter | Value |
|---|---|
| Epochs | 5000 |
| Batch size | 32 |
| Learning rate | 1e-3 |
| Optimizer | Adam |

---

## Data Format

**Input** `pos_*_X.npy`: shape `(N, 20, 4)` - 20 past timesteps, columns `[x1, y1, x2, y2]`

**Target** `pos_*_y.npy`: shape `(N, 40, 4)` - 40 future timesteps, columns `[x1, y1, x2, y2]`

**Prediction JSON** format:
```json
{
  "0": [[[x1, y1, ...], [x2, y2, ...]], ...],
  "1": [...],
  "2": [...]
}
```

Each key is a sample index. Each value is a list of 3 modes; each mode contains 40 timesteps for both vehicles. Mode 0 is the highest-confidence prediction.

---

## Tests

```bash
poetry run pytest tests/
```

Tests cover FinalModel output shapes, mode confidence sorting, smoothness regularization, and physics feature extraction.

---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.12.x |
| PyTorch | >=2.11.0 |
| NumPy / SciPy | latest |
| Pandas | >=3.0.2 |
| Matplotlib | >=3.10.8 |
| tqdm | >=4.67.3 |
| pytest | >=9.0.3 |
| ruff | >=0.15.9 |
| isort | >=8.0.1 |

GPU (CUDA) is used automatically if available; falls back to CPU otherwise.

---

## Code Quality

Pre-commit hooks enforce code style on every commit:

```bash
poetry run pre-commit install
```

Hooks run: `isort` (import ordering) · `ruff` (linting + formatting) · `poetry check` (dependency validation)

To add a new package:
```bash
poetry add <package-name>
```
