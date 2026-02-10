# Hierarchical PINN for Bond Degradation in MOFs Under Electron Irradiation

Physics-Informed Neural Network (PINN) for predicting bond-level structural degradation in Metal-Organic Frameworks (MOFs) under electron irradiation, using low-loss EELS data with hierarchical constraints.

## Overview

This project implements a **hierarchical PINN** that learns dose-dependent integrity trajectories for four bond types (π-π*, C-C, C-O, M-O) in MOFs, constrained by physics-based degradation hierarchies and trained via multi-phase optimization.

### Key Features

- **Modified MLP Architecture**: U-V skip connections for improved gradient flow
- **Fourier Features**: Overcomes spectral bias for sharp degradation transitions
- **Hierarchical Constraints**: C-O bonds degrade faster than C-C (physics-informed priors)
- **Causal Training**: Early-dose physics enforced first via exponential ε-weighting
- **Adaptive Loss Weighting**: Dynamic rebalancing via inverse loss-ratio method
- **Uncertainty Quantification**: Ensemble of 5 models for epistemic error estimates
- **Two-Phase Optimization**: 10K Adam (warmup=500) + 2K L-BFGS refinement

## Project Structure

```
├── hierarchical_pinn_elf.ipynb          # Main analysis notebook
├── run_pinn_lowloss.py                  # PINN training script
├── combined_ELF_data.csv                # Raw experimental EELS data
├── pinn_inputs/
│   └── lowloss_observables.csv          # Extracted observables for training
└── pinn_run/                            # Results directory
    ├── model_ensemble_*.pt              # 5 trained ensemble models
    ├── pinn_params.json                 # Training hyperparameters
    ├── ensemble_params.json             # Learned kinetic parameters
    ├── ensemble_C_dense.csv             # Predicted bond integrity vs dose
    ├── fit_observables_vs_dose.csv      # Model vs experiment comparison
    ├── summary_table.csv                # Quantitative results
    └── fig_*.png                        # Result visualizations
```

## Configuration

The trained model uses:

- **Channels**: π-π*, C-C, C-O, M-O bonds
- **Hierarchy**: C-O → C-C (causal ordering in degradation)
- **Architecture**: Modified MLP + Fourier features
- **Training**: 10,000 Adam (warmup=500) + 2,000 L-BFGS
- **Causal Training**: ON
- **Adaptive Weights**: ON
- **Collocation Points**: 200 (dense dose sampling for physics loss)
- **Ensemble Members**: 5 (uncertainty quantification)

## Physics-Informed Hierarchical Constraints

The hierarchical penalties implemented in this PINN are not arbitrary. They are directly informed by a previously developed hierarchical degradation model, where bond-specific damage pathways and relative stabilities were quantified based on low-loss EELS analysis.

These constraints are introduced as **physics-informed priors** rather than learned parameters, stabilizing the inference of dose-dependent bond integrity trajectories.

## Usage

1. **Run training**: `python run_pinn_lowloss.py`
2. **View results**: Open `hierarchical_pinn_elf.ipynb` for full analysis and visualizations

## Citation

G. T. dos Santos, R. dos Reis, and V. Dravid, *Hierarchical Bond Degradation of MOFs Under Electron Irradiation*, manuscript under review.
