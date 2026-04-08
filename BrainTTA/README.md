# 🧠 BrainTTA: Cross-Domain EEG Driver Fatigue Detection via Test-Time Adaptation

> **MIT Summer Research Camp 2025**  
> Cross-region brain EEG classification using adaptive test-time learning (left hemisphere → right hemisphere domain transfer)

---

## 📌 Overview

This project implements **BrainTTA**, a test-time adaptation (TTA) framework for EEG-based driver fatigue detection. The core challenge is transferring a model trained on **left-hemisphere EEG signals** (18 channels) to accurately classify **right-hemisphere EEG signals** — a cross-region domain adaptation problem that presents more substantial distributional shift than typical cross-subject adaptation.

The model architecture is based on a modified **SalientSleepNet** with dual EEG/EOG streams, adapted for brain lateralization. The TTA strategy preserves pretrained BatchNorm statistics and gradually adapts them via a low-momentum update, avoiding the instability caused by clearing running statistics with small batch sizes.

### Key Features

- ✅ Modified SalientSleepNet (BrainTTA) with channel reduction layers
- ✅ Sliding window preprocessing for temporal EEG segmentation  
- ✅ K-fold cross-validation training pipeline
- ✅ Adaptive memory bank for feature-label storage and retrieval
- ✅ Cross-domain evaluation: left→right and right→left brain transfer
- ✅ BatchNorm-aware test-time adaptation (momentum-based, stable on small batches)

---

## 📁 Project Structure

```
BrainTTA/
├── main.py                        # Entry point: end-to-end research pipeline
├── train.py                       # Training module with PyTorch Lightning
├── cross_domain_evaluation.py     # Cross-domain evaluation (L→R, R→L)
├── preprocess_brain.py            # EEG preprocessing and sliding window
├── requirements.txt               # Python dependencies
│
├── models/                        # Saved model checkpoints (not tracked by git)
├── saved_models/                  # Best fold checkpoints
│   ├── left_brain_model_fold5.pth
│   └── right_brain_model_fold5.pth
├── training/                      # Training logs and TensorBoard outputs
│
├── src/
│   ├── models/
│   │   └── brain_tta.py           # BrainTTA model definition
│   └── utils/
│       ├── data.py                # EEG data loading, normalization, windowing
│       └── memory.py              # Adaptive memory management module
```

---

## 🧩 Module Descriptions

### `main.py` — Research Pipeline

The top-level orchestrator. Parses command-line arguments, sets up logging, and runs the full pipeline in sequence:

1. **Data preparation** — loads `.npz` EEG files and builds datasets  
2. **Model training** — runs k-fold training via `train.py`  
3. **Cross-domain evaluation** — evaluates trained models on the opposite hemisphere

```bash
python main.py --data_path ./data/eeg_data.npz --epochs 50 --num_folds 5
```

---

### `src/models/brain_tta.py` — BrainTTA Model

Defines the neural network architecture based on SalientSleepNet, adapted for single-stream EEG with brain hemisphere channel splitting.

Key components:

| Class | Description |
|-------|-------------|
| `ConvBN` | Conv2D + BatchNorm2D + ReLU block |
| `InnerUUnit` | U-Net style encoder-decoder with skip connections |
| `MSE` | Multi-Scale Encoder with 4 dilation rates |
| `SingleStream` | Full EEG processing stream (MSE → InnerUUnit) |
| `BrainTTA` | Complete model with channel reduction and classification head |

---

### `train.py` — Training Module

Implements k-fold cross-validation training using **PyTorch Lightning**.

- `ModelWrapper` — Lightning module wrapping BrainTTA with Adam optimizer
- Tracks accuracy and F1 score (binary) per epoch via `torchmetrics`
- Saves best model checkpoint per fold (based on validation F1)
- Supports early stopping and TensorBoard logging
- Class-weighted cross-entropy loss (`[1.0, 1.5]`) to handle fatigue class imbalance

---

### `cross_domain_evaluation.py` — Cross-Domain Evaluator

Evaluates the domain transfer capability between hemispheres:

- Loads pretrained left and right brain models
- Splits EEG data into left/right channel groups
- Runs **left→right** and **right→left** cross-domain inference
- Reports accuracy, precision, recall, F1, and confusion matrix for each direction

---

### `preprocess_brain.py` — Preprocessing Module

Handles raw EEG signal preparation:

- `SleepData` — PyTorch Dataset with sliding window segmentation
- Supports **z-score** and **min-max** normalization
- Window-centered label assignment (label at window midpoint)
- Configurable `window_size` and `stride`

---

### `src/utils/data.py` — Data Utilities

General-purpose EEG data transformation and dataset classes:

| Class/Function | Description |
|----------------|-------------|
| `DataTransformer.normalize()` | Z-score or min-max normalization |
| `DataTransformer.resample()` | Temporal resampling to fixed length |
| `DataTransformer.bandpass_filter()` | Butterworth bandpass filter (0.5–30 Hz) |
| `SleepData` | Torch Dataset with full preprocessing pipeline |
| `EEGDataProcessor` | Loads `.npz` files and applies sliding window |
| `EEGDataset` | Minimal torch Dataset wrapper |

---

### `src/utils/memory.py` — Adaptive Memory Module

Implements a fixed-size memory bank for test-time adaptation feature storage:

- `Memory.push()` — adds new feature vectors; replaces least-diverse entries when full
- `Memory.get_neighbours()` — retrieves k-nearest neighbors for a query feature
- Replacement strategy: keeps entries most distant from incoming features (diversity-preserving)
- Default capacity: 560 feature vectors

---

## ⚙️ Setup

### Requirements

```bash
pip install -r requirements.txt
```

```
torch==1.9.0
torchvision==0.10.0
pytorch-lightning==1.4.0
numpy==1.21.0
scipy==1.7.0
scikit-learn==0.24.2
matplotlib==3.4.2
seaborn==0.11.1
pandas==1.3.0
torchmetrics==0.5.0
```

> **Note:** CUDA is supported automatically if available. The codebase falls back to CPU if no GPU is detected.

---

## 🚀 Usage

### 1. Train on Left Brain Data

```bash
python main.py \
  --data_path ./data/left_brain.npz \
  --epochs 50 \
  --batch_size 32 \
  --window_size 35 \
  --learning_rate 1e-4 \
  --num_folds 5 \
  --output_dir ./outputs
```

### 2. Cross-Domain Evaluation

```bash
python cross_domain_evaluation.py \
  --left_model ./saved_models/left_brain_model_fold5.pth \
  --right_model ./saved_models/right_brain_model_fold5.pth \
  --data_path ./data/eeg_data.npz
```

### 3. Preprocess Only

```python
from preprocess_brain import SleepData

dataset = SleepData(eeg_array, labels, window_size=35, stride=1)
dataset.normalization(method='z-score')
```

---

## 🔬 Research Background

### Problem: Cross-Region Brain Domain Shift

Standard EEG domain adaptation literature focuses primarily on **cross-subject** transfer. This project addresses a less-studied problem: **cross-hemisphere** transfer, where the source domain is the left brain (18 channels) and the target domain is the right brain (18 channels).

Our experiments show the left→right domain shift is more substantial than typical cross-subject shifts, requiring more conservative adaptation strategies.

### Key Finding: BatchNorm Handling

Clearing BatchNorm running statistics before test-time adaptation causes **catastrophic performance collapse** at small batch sizes. The stable approach:

- ✅ Preserve pretrained running mean/variance  
- ✅ Use low momentum (`0.01`) for gradual target domain statistics accumulation  
- ✅ Avoid resetting BN statistics between batches

### Architecture: Modified SalientSleepNet

Original SalientSleepNet was designed for sleep staging with dual EEG/EOG streams. Key modifications for brain fatigue detection:

- Single-stream mode (EEG only, no EOG)
- Channel reduction layer (36 → 18 channels for hemisphere split)
- Binary classification head (alert vs. fatigued)
- BatchNorm momentum tuning for cross-region TTA stability

---

## 📊 Results Summary

| Evaluation | Accuracy | Notes |
|------------|----------|-------|
| Left brain (in-domain) | ~63% | Baseline |
| Left→Right (no adaptation) | ~60% | Domain gap |
| Left→Right (BrainTTA) | In progress | TTA with momentum BN |

---

## 📄 File Naming Convention

Source files are named with the `_TangS` suffix indicating authorship (Tang, S.). When organizing into the repository, the suffix and numeric prefixes can be removed:

| Original File | Target Path |
|---------------|-------------|
| `EEG_Main_Pipeline_TangS.docx` | `main.py` |
| `EEG_Model_BrainTTA_TangS.docx` | `src/models/brain_tta.py` |
| `EEG_Training_Module_TangS.docx` | `train.py` |
| `EEG_Cross_Domain_Evaluation_TangS.docx` | `cross_domain_evaluation.py` |
| `EEG_Preprocessing_Module_TangS.docx` | `preprocess_brain.py` |
| `EEG_Data_Utils_Module_TangS.docx` | `src/utils/data.py` |
| `EEG_Adaptive_Memory_Module_TangS.docx` | `src/utils/memory.py` |

---

## 🗂️ `.gitignore` Recommendations

```gitignore
# Data files (large, not tracked)
*.npz
data/

# Model checkpoints (upload separately or use Git LFS)
*.pth
models/
saved_models/

# Training artifacts
training/
lightning_logs/
__pycache__/
*.pyc
.ipynb_checkpoints/

# Environment
.env
venv/
```

> **Model weights:** `left_brain_model_fold5.pth` and `right_brain_model_fold5.pth` are provided separately. If tracking via Git, consider using [Git LFS](https://git-lfs.github.com/).

---

## 🏫 Acknowledgements

This work was conducted as part of the **MIT Summer Research Camp 2025**. Architecture adapted from [SalientSleepNet](https://github.com/ziyujia/SalientSleepNet). TTA methodology inspired by ATTA (Adaptive Test-Time Adaptation).

---

## 📬 Contact

For questions about the research or code, please open an issue on this repository.
