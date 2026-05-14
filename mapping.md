## Paper → Code Mapping: FedTSFM-DP

| Paper Section | Equation / Logic | Code Location | Status |
|---------------|------------------|---------------|--------|
| §3.1 Problem Formulation | Forecasting Obj | `code/src/training/losses.py` | [ ] |
| §3.2 Backbone TSFM | Frozen Weights | `code/src/models/backbone.py` | [ ] |
| §3.3 LoRA Adapters | Low-Rank Matrices | `code/src/models/components/lora.py` | [ ] |
| §3.4 Covariate Head | Cross-Attention | `code/src/models/components/covariate_head.py` | [ ] |
| §3.5 DP-SGD | Sensitivity-Aware | `code/src/training/dp_sgd.py` | [ ] |
| §3.6 Optimal Noise | Prop. 1 (Eq. 2) | `code/src/training/noise_allocator.py` | [ ] |
| §3.7 Privacy Audit | Gradient Inversion| `code/src/evaluation/audit.py` | [ ] |
| §4.1 Datasets | UK-DALE, BDG2, ELD | `code/src/data/datasets.py` | [ ] |
| §4.2 Metrics | MAE, Load-PSNR | `code/src/evaluation/metrics.py` | [ ] |
| §5.1 Main Results | Table 1 | `code/scripts/run_experiments.sh` | [ ] |
