# Chest X-Ray Pneumonia Classification with Transfer Learning and PF-BWM-VIKOR

This repository trains and compares four ImageNet-pretrained CNNs for binary chest X-ray classification:

- VGG16
- ResNet50
- DenseNet121
- MobileNetV2

The models are evaluated using Accuracy, Sensitivity, Specificity, Precision, F1-score, AUC, and average inference time. The resulting decision matrix is ranked using a Pythagorean Fuzzy Best-Worst Method (PF-BWM) weighting stage and a VIKOR compromise-ranking stage.

> **Research note:** The implementation below is a computational workflow, not a clinical diagnostic system. Results must not be used for patient diagnosis. The supplied PF-BWM preference values are illustrative and should be justified and validated by domain experts before publication.

## 1. Project structure

```text
chest_xray_transfer_learning_pf_bwm_vikor/
├── data/
│   └── README.md
├── outputs/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── models.py
│   ├── evaluation.py
│   ├── fuzzy_bwm.py
│   ├── vikor.py
│   └── main.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 2. Dataset

This project expects the Kaggle **Chest X-Ray Images (Pneumonia)** directory structure:

```text
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

Download the dataset from Kaggle and set the three paths in `src/main.py`, or set environment variables:

```bash
export TRAIN_DIR="/path/to/chest_xray/train"
export VAL_DIR="/path/to/chest_xray/val"
export TEST_DIR="/path/to/chest_xray/test"
```

On Windows PowerShell:

```powershell
$env:TRAIN_DIR="C:\path\to\chest_xray\train"
$env:VAL_DIR="C:\path\to\chest_xray\val"
$env:TEST_DIR="C:\path\to\chest_xray\test"
```

## 3. Installation

Python 3.9–3.11 is recommended. Install dependencies:

```bash
pip install -r requirements.txt
```

TensorFlow installation may differ depending on your operating system, Python version, and GPU configuration. Follow the official TensorFlow installation instructions if the pinned-compatible package cannot be installed in your environment.

## 4. Run

From the repository root:

```bash
python -m src.main
```

The script trains each model, evaluates it on the test split, computes PF-BWM weights, performs VIKOR ranking, and saves CSV outputs under `outputs/`.

Optional settings can be changed in `src/main.py`, including image size, batch size, epochs, learning rate, and random seed.

## 5. Outputs

The following files are generated:

- `outputs/decision_matrix.csv` — model performance criteria.
- `outputs/normalized_decision_matrix.csv` — normalized criteria (all criteria are converted to benefit form).
- `outputs/pf_bwm_weights.csv` — optimized criterion weights.
- `outputs/vikor_ranking.csv` — final ranking (lowest Q is ranked first).
- `outputs/training_history_<MODEL>.csv` — training history for each model.

## 6. Methodology and implementation details

### Data loading and preprocessing

Images are read in grayscale, resized to a common square size, converted to three channels, and scaled to the range expected by each model's Keras preprocessing function. Invalid or unreadable files are skipped and reported. Labels are:

- `NORMAL = 0`
- `PNEUMONIA = 1`

### Transfer learning

The ImageNet feature extractor is initially frozen. A global average pooling layer, a 128-unit ReLU dense layer, dropout, and a sigmoid output layer are added. Training uses binary cross-entropy and Adam.

The code uses each architecture's corresponding `preprocess_input` function. This is important because VGG16, ResNet50, DenseNet121, and MobileNetV2 do not all use the same input normalization.

### Evaluation

Sensitivity is the recall of the positive class (`PNEUMONIA`). Specificity is calculated from the confusion matrix. Inference time is measured after warm-up using repeated single-image predictions. The reported time is a per-image latency estimate and can vary with hardware, batch size, and runtime conditions.

### PF-BWM and VIKOR

The preference vectors in `src/fuzzy_bwm.py` are inherited from the supplied example. Their crisp scores are calculated as:

`score = membership**2 - non_membership**2`

The optimizer estimates non-negative weights that sum to one. VIKOR then calculates S, R, and Q, with lower Q indicating a better compromise ranking.

**Important methodological limitation:** The current numerical optimization is a crisp approximation based on the score-transformed fuzzy comparisons. It is not a full interval-valued or otherwise uncertainty-preserving PF-BWM formulation. Describe it accurately in any paper, and consider sensitivity analysis over expert preferences and VIKOR parameter `v`.

## 7. Reproducibility and fair comparison

- The test set is used only for final evaluation and ranking.
- Validation data is used for early stopping.
- All models use the same train/validation/test partitions.
- Inference timing is hardware-dependent; report the hardware and repeat timing measurements for a formal study.
- The default training pipeline uses frozen ImageNet backbones. Fine-tuning is not enabled.

## 8. Citation and dataset acknowledgement

Please cite the original dataset source and the relevant papers for the CNN architectures and multi-criteria decision-making methods when using this repository in academic work. Follow the dataset provider's license and usage conditions.

## 9. Disclaimer

This code is intended for research and educational experimentation only. It is not validated for clinical use and must not be used to make medical decisions.
