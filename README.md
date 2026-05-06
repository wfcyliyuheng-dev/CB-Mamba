# CB-Mamba: Wavelet-Enhanced State Space Network for Fine-Grained Student Classroom Behavior Detection

[![Paper](https://img.shields.io/badge/Paper-IEEE%20Access-blue)](https://doi.org/10.1109/ACCESS.2025.XXXXXXX)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)](https://pytorch.org/)

Official implementation of **CB-Mamba**, a novel multi-scale detection framework for fine-grained student classroom behavior detection that integrates wavelet-based lossless multi-scale decomposition with state space models.

## Overview

![Architecture](assets/architecture.png)

CB-Mamba introduces several key innovations:

- **Wavelet-Based Multi-Scale Decomposition**: Uses 2D DWT/IWT (Haar wavelets) for lossless frequency decomposition, replacing strided convolutions to preserve fine-grained behavioral details.
- **Gated Convolutional State Space (GCSS) Block**: Combines selective state space models (SSMs) with gated convolutions for efficient global-local feature modeling with O(n) complexity.
- **Micro-Feature Integration (MFI) Block**: Multi-branch architecture capturing features at different granularities for fine-grained behavior distinction.
- **Padding Convolution (PConv)**: Asymmetric padding with directional convolution kernels to capture body posture orientation patterns.
- **Category-Aware Weighted Loss (CAWL)**: Dynamic loss rebalancing based on class frequency and per-class detection difficulty.

## Results

### SCB-Dataset

| Method | P (%) | R (%) | F1 (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Params (M) | FLOPs (G) |
|--------|-------|-------|--------|--------------|-------------------|------------|-----------|
| YOLOv8s | 80.5 | 76.8 | 78.6 | 79.1 | 47.3 | 11.2 | 28.6 |
| YOLOv13 | 83.5 | 80.2 | 81.8 | 82.3 | 50.7 | 10.7 | 25.8 |
| RT-DETR-L | 83.1 | 79.6 | 81.3 | 81.8 | 50.2 | 32.0 | 103.5 |
| **CB-Mamba (Ours)** | **87.2** | **83.5** | **85.3** | **85.6** | **53.4** | 12.4 | 30.2 |

### STBD-08

| Method | P (%) | R (%) | F1 (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Params (M) | FLOPs (G) |
|--------|-------|-------|--------|--------------|-------------------|------------|-----------|
| YOLOv8s | 68.4 | 64.0 | 66.1 | 66.8 | 39.1 | 11.2 | 28.6 |
| YOLOv13 | 71.4 | 67.0 | 69.1 | 69.8 | 41.7 | 10.7 | 25.8 |
| RT-DETR-L | 71.0 | 66.7 | 68.8 | 69.4 | 41.3 | 32.0 | 103.5 |
| **CB-Mamba (Ours)** | **75.0** | **70.6** | **72.7** | **73.2** | **44.8** | 12.4 | 30.2 |

## Installation

```bash
# Clone the repository
git clone https://github.com/wfcyliyuheng-dev/CB-Mamba.git
cd CB-Mamba

# Create conda environment
conda create -n cbmamba python=3.10 -y
conda activate cbmamba

# Install dependencies
pip install -r requirements.txt
```

## Dataset Preparation

Download the datasets from [SCB-Dataset & STBD-08](https://github.com/Whiffe/SCB-dataset) and organize them as follows:

```
datasets/
├── SCB-Dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
└── STBD-08/
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

## Training

```bash
# Train on SCB-Dataset
python train.py --config configs/cbmamba_scb.yaml --device 0,1

# Train on STBD-08
python train.py --config configs/cbmamba_stbd.yaml --device 0,1

# Single GPU training
python train.py --config configs/cbmamba_scb.yaml --device 0
```

## Evaluation

```bash
# Evaluate on SCB-Dataset
python val.py --config configs/cbmamba_scb.yaml --weights runs/train/cbmamba_scb/best.pt

# Evaluate on STBD-08
python val.py --config configs/cbmamba_stbd.yaml --weights runs/train/cbmamba_stbd/best.pt
```

## Inference

```bash
python detect.py --weights runs/train/cbmamba_scb/best.pt --source path/to/images --img-size 640
```

## Model Architecture

```
CB-Mamba
├── Encoder (3 stages)
│   ├── Stage 1: DWT → Conv(C=48) → GCSS×2 + MFI
│   ├── Stage 2: DWT → Conv(C=96) → GCSS×2 + MFI
│   └── Stage 3: DWT → Conv(C=192) → GCSS×2 + MFI
├── Bottleneck
│   └── LFSS Block (C=384)
├── Decoder (3 stages)
│   ├── Stage 1: IWT + SKFF → GCSS×2
│   ├── Stage 2: IWT + SKFF → GCSS×2
│   └── Stage 3: IWT + SKFF → GCSS×2
└── Detection Head
    └── Multi-scale detection (P3, P4, P5)
```

## Citation

If you find this work useful, please cite:

```bibtex
@article{teng2025cbmamba,
  title={CB-Mamba: Wavelet-Enhanced State Space Network for Fine-Grained Student Classroom Behavior Detection},
  author={Teng, Feifei and Li, Yuheng},
  journal={IEEE Access},
  year={2025},
  doi={10.1109/ACCESS.2025.XXXXXXX}
}
```

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Mamba](https://github.com/state-spaces/mamba) for the state space model implementation
- [VMamba](https://github.com/MzeroMiko/VMamba) for the 2D selective scan
- [Ultralytics](https://github.com/ultralytics/ultralytics) for the YOLOv8 baseline
- [SCB-Dataset](https://github.com/Whiffe/SCB-dataset) for the benchmark datasets
