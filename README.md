# TOPECL: Continual Learning with CLIP Text-Prototype and an Orthogonal Pre-Expanded Classification Head

This repository contains the implementation for the paper "Continual Learning with CLIP Text-Prototype and an Orthogonal Pre-Expanded Classification Head" (ICASSP 2026). The code reproduces the experiments described in the manuscript and builds on a CLIP backbone with a dual text-prototype classification head and an orthogonal pre-expanded classification head design.

![TOPECL Framework](./framework.pdf)

**Quick Links**
- **Code:** `methods/multi_steps/topecl.py`
- **Configs:** `options/multi_steps/topecl/` (dataset-specific YAML files)
- **Main entrypoint:** `main.py`

## Requirements
- Python 3.9+ (tested with Python 3.9.19)
- PyTorch 2.2.0 with CUDA 12.1
- (Optional) Other necessary Python packages (See `requirement.txt`).

> Note: `requirement.txt` reflects the environment used in our experiments (but not all packages are necessary); you may need to install additional system libraries or adjust package versions depending on your setup.

## Installation
1. (Optional) Create and activate a conda environment:
```bash
conda create -n topecl python=3.9 -y
conda activate topecl
```
2. (Optional) Install Python dependencies:
```bash
pip install -r requirement.txt
```

## Quick Start — Train on CIFAR-100 (example)
1. Inspect or modify `options/multi_steps/topecl/cifar100.yaml` to set hyperparameters and dataset paths.
2. Start training:
```bash
python main.py --config options/multi_steps/topecl/cifar100.yaml
```
3. Logs and checkpoints are saved to the configured `logdir` (see the `config` module for details).

## Acknowledgements
This repository is heavily based on [CL_Pytorch](https://github.com/GiantJun/CL_Pytorch). Many thanks to the original authors.
