# BCDNet Research README

## Acknowledgment
This document is an additional README and does not replace the original [README.md](README.md).

We acknowledge and credit the original repository authors for creating the first README and for their foundational BCDNet implementation and documentation.

## Purpose Of This README
This README summarizes how this repository is organized for two related research works:

1. "Enhancing Breast Cancer Diagnosis Using Lightweight Deep Learning Models"
2. "Efficient and Deployable Deep Learning Model for Breast Cancer Detection via Hybrid Knowledge Distillation" (unpublished at the time of writing)

## Setup
Install required libraries and packages with pip:

```bash
pip install -r requirements.txt
```

## How To Run Scripts
Use these commands from the repository root.

### Paper 1 Commands

```bash
python train.py
python train_k-fold.py
python test.py
python test_k-fold.py
```

### Paper 2 Commands

```bash
python train.py
python train_features_based_KD.py
python test.py
```

## Paper 1 Workflow
### Paper Title
Enhancing Breast Cancer Diagnosis Using Lightweight Deep Learning Models

### DOI
https://doi.org/10.1109/ICAIC67076.2026.11395837

### Main Scripts
- `train.py`
- `train_k-fold.py`
- `test.py`
- `test_k-fold.py`

### Datasets Used
- BreakHis dataset
- IDC dataset
- Breast Tumor MRI dataset

Dataset download links are provided in:
- `data/List of Datasets.odt`

### Results Documents
Paper 1 experimental results are documented in three Word documents located in the `results/` folder:

1. **BREAST CANCER EXPERIMENT USING STANDALONE MODELS.docx**
   - Results using BreakHis and IDC datasets
   - Standalone model performance: EfficientNet-b0, BCDNet, MobileNetV3_small, ShuffleNet
   - Training times and accuracy metrics for each model

2. **BREAST CANCER EXPERIMENT WITH NEW MRI DATASET.docx**
   - Results from experiments with the Breast Tumor MRI dataset
   - Standalone model evaluation on MRI data
   - Performance metrics including validation accuracy, F1-score, precision, recall, and specificity

3. **Experiment with K-fold using all datasets included.docx**
   - K-fold cross-validation results across all three datasets (IDC, BreakHis, and MRI)
   - Detailed performance metrics for each model and dataset combination
   - Training times and performance statistics for all folds

## Paper 2 Workflow
### Paper Title
Efficient and Deployable Deep Learning Model for Breast Cancer Detection via Hybrid Knowledge Distillation

Status: Unpublished.

### Main Scripts
- `train.py`
- `train_features_based_KD.py`
- `test.py`

### Script Roles In Paper 2 Context
- `train.py`: trains teacher models and can also be used in training workflow related to the distilled student setup.
- `test.py`: evaluates teacher models and the distilled student.
- `train_features_based_KD.py`: performs hybrid knowledge distillation combining feature-based and logit-based distillation from teacher models to the student model.

### Knowledge Distillation Setup
- Teacher models:
  - MobileNetv3-small
  - EfficientNet-b0
- Student model:
  - `Custom_studentNN`

### Results Documents
Paper 2 Hybrid (feature-based + logit based) knowledge distillation results are documented in three PDF files located in the `results/` folder:

1. **BREAST CANCER EXPERIMENT WITH FEATURES BASED KNOWLEDGE DISTILLATION ON MAMMOGRAM DATASET.pdf**
   - Hybrid (feature-based + logit based) knowledge distillation results on the mammogram dataset.

2. **BREAST CANCER EXPERIMENT WITH FEATURES_BASED KNOWLEDGE DISTILLATION WITH HISTOPATHOLOGY DATASET (IDC dataset).pdf**
   - Hybrid (feature-based + logit based) knowledge distillation results on the histopathology (IDC) dataset.

3. **BREAST CANCER EXPERIMENT WITH FEATURES BASED KNOWLEDGE DISTILLATION ON MRI DATASET.pdf**
   - Hybrid (feature-based + logit based) knowledge distillation results on the MRI dataset.

## Quick Notes
- The same script names may appear in both paper workflows, but usage intent differs by experiment.
- Check script-level configuration before running training or evaluation.
- Checkpoint naming matters: several training scripts save model weights to the checkpoints folder. When you run experiments on different datasets, rename checkpoint files to include the dataset name (for example, efficientnet_idc.pth, efficientnet_breakhis.pth, efficientnet_mri.pth) so files are not overwritten and can be loaded correctly later.
- Update save and load paths consistently in scripts that write or read checkpoints, especially train.py, train_k-fold.py, train_features_based_KD.py, test.py, and test_k-fold.py.
- Keep the original [README.md](README.md) as the primary upstream documentation for baseline setup and usage.
