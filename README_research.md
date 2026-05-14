# BCDNet Research README

## Acknowledgment
This document is an additional README and does not replace the original [README.md](README.md).

We acknowledge and credit the original repository authors for creating the first README and for their foundational BCDNet implementation and documentation.

## Purpose Of This README
This README summarizes how this repository is organized for two related research works:

1. "Enhancing Breast Cancer Diagnosis Using Lightweight Deep Learning Models"
2. "Efficient and Deployable Deep Learning Model for Breast Cancer Detection via Features-based Knowledge Distillation" (unpublished at the time of writing)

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

## Paper 2 Workflow
### Paper Title
Efficient and Deployable Deep Learning Model for Breast Cancer Detection via Features-based Knowledge Distillation

Status: Unpublished.

### Main Scripts
- `train.py`
- `train_features_based_KD.py`
- `test.py`

### Script Roles In Paper 2 Context
- `train.py`: trains teacher models and can also be used in training workflow related to the distilled student setup.
- `test.py`: evaluates teacher models and the distilled student.
- `train_features_based_KD.py`: performs features-based knowledge distillation from teacher models to the student model.

### Knowledge Distillation Setup
- Teacher models:
  - MobileNetv3-small
  - EfficientNet-b0
- Student model:
  - `Custom_studentNN`

## Quick Notes
- The same script names may appear in both paper workflows, but usage intent differs by experiment.
- Check script-level configuration before running training or evaluation.
- Keep the original [README.md](README.md) as the primary upstream documentation for baseline setup and usage.
