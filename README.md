# RaHF

This repository contains an anonymous code release for peer review.

## Overview

The code implements the RaHF model and training/evaluation pipeline for surgical visual question answering. Dataset files, pretrained checkpoints, extracted HDF5 features, and experiment outputs are not included in this repository.

## Repository Structure

- `train.py`: training entry point.
- `test.py`: evaluation entry point.
- `models/`: model definitions, including the RaHF architecture.
- `dataset/`: dataset loaders and data augmentation.
- `configs/`: example configuration files.
- `utils/`: feature extraction and utility scripts.
- `Visualization/`: example visualization assets.

## Reproducibility

The default random seed is set to `2025` in both `train.py` and `test.py`. The helper in `du_utils.py` applies the seed to PyTorch, NumPy, and Python's built-in random module.

## Data Preparation

Update the paths in `configs/dataset/EndoVis.yaml` so they point to your local dataset layout:

```yaml
train_QA: "data/EndoVis/EndoVis18/QA/train/"
val_QA: "data/EndoVis/EndoVis18/QA/val/"
test_QA: "data/EndoVis/EndoVis17/QA/"
train_hdf: "data/EndoVis/EndoVis18/images/train0324.h5"
val_hdf: "data/EndoVis/EndoVis18/images/val0324.h5"
test_hdf: "data/EndoVis/EndoVis17/End17_0324.h5"
```

## Environment

An example Conda environment file is provided as `environment.yml`. Depending on your CUDA and PyTorch setup, you may need to install the matching versions of `torch` and `torchvision` separately.

Common Python packages used by the code include:

```text
torch
torchvision
transformers
numpy
pandas
scikit-learn
tqdm
PyYAML
wandb
h5py
Pillow
```

## Training

```bash
python train.py --config ./configs/task/ssgvqa.yaml --dataset EndoVis --seed 2025
```

## Evaluation

```bash
python test.py --config ./configs/task/ssgvqa.yaml --dataset EndoVis --seed 2025 --checkpoint PATH_TO_CHECKPOINT
```

## Notes for Review

The RECL contrastive loss is implemented in `models/du_ssgvqa.py` as `compute_contrastive_loss`. For each valid anchor region, negatives are constructed from other valid bounding boxes in the same image/sample rather than from bounding boxes belonging to different samples in the mini-batch.
