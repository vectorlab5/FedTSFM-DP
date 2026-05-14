# Federated Adaptation of Time-Series Foundation Models

This repository provides a framework for privacy-preserving, parameter-efficient adaptation of time-series foundation models (TSFMs) in federated learning environments.

## Overview

The framework enables collaborative training of large-scale time-series models while maintaining local data sovereignty. It features:
- **Parameter-Efficient Fine-Tuning:** Uses Low-Rank Adaptation (LoRA) to adapt frozen foundation model backbones.
- **Covariate Integration:** A cross-attention mechanism for incorporating exogenous features (e.g., weather, calendar).
- **Sensitivity-Aware Differential Privacy:** An optimal noise allocation strategy that accounts for the temporal heterogeneity of load profiles.
- **Privacy Auditing:** Empirical validation of privacy guarantees via gradient inversion analysis.

## Getting Started

### Prerequisites
- Python 3.9+
- PyTorch 2.0+
- `transformers` (for TSFM backbones)
- `opacus` (for DP-SGD utilities)

### Installation
```bash
pip install -r requirements.txt
```

### Data Preparation
The framework supports UK-DALE, BDG2, and ELD datasets. Download and place raw data in the `data/` directory.

## Usage

### Training
To run the main federated training loop:
```bash
python scripts/train.py --config configs/main_experiment.yaml
```

### Privacy Audit
To run the empirical audit against a trained checkpoint:
```bash
python scripts/audit.py --checkpoint path/to/model.pt
```

### Reproduce Results
Run the full suite of experiments:
```bash
bash scripts/run_all.sh
```

## License
MIT License.
