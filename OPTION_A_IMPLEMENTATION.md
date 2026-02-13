# Implementation: Per-Channel π-π* Weighting

## Problem
The π-π* channel produces a **flat-line fit** despite excellent signal quality (SNR=14.20), with the highest parameter uncertainty (13.7% vs 0.2% for C-C/C-O). This is due to:
- **Very slow degradation**: π-π* decays ~7x slower than C-C/C-O
- **Causal training deprioritization**: Early-dose signals are hard to detect for slow-changing bonds
- **Model regularization**: Reverts to outputting the mean value

## Solution: Option A (Implemented)

### Changes Made

#### 1. **Configuration (Cell 4)**
```python
# Channel-specific data loss weights
CHANNEL_DATA_WEIGHTS = {
    "pi_pi_star": 3.0,  # ← Boost π-π* by 3x
    "C_C":        1.0,
    "C_O":        1.0, 
    "M_O":        1.0,
}

# Disable causal training for π-π* only
CAUSAL_CHANNELS = ["C_O", "C_C"]  # Fast-degrading bonds only
```

**Rationale:**
- 3x weight amplifies π-π* data loss penalty, forcing model to fit the signal
- Causal training turned off for π-π* allows early-dose optimization
- C-O/C-C keep causal constraints (needed for hierarchy enforcement)

#### 2. **Loss Function (Cell 14)**
Modified `compute_loss()` signature:
```python
def compute_loss(..., causal_eps=None, channel_data_weights=None, causal_channels=None):
```

Per-channel weighting in data loss:
```python
if channel_data_weights is not None:
    ch_weights = torch.tensor(
        [channel_data_weights.get(CHANNELS[j], 1.0) for j in range(len(CHANNELS))],
        device=phi_d.device, dtype=phi_d.dtype
    ).unsqueeze(0)
    L_data = torch.mean(ch_weights * torch.log(torch.cosh(residual_data)))
else:
    L_data = torch.mean(torch.log(torch.cosh(residual_data)))
```

#### 3. **Training Loop (Cell 16)**
Updated `train_pinn()` to pass new parameters:
```python
L_total, _, (...) = compute_loss(
    model, phi_d, Y_d, phi_c, lambdas, HIERARCHY, ch2idx,
    causal_eps=causal_eps,
    channel_data_weights=CHANNEL_DATA_WEIGHTS,      # ← NEW
    causal_channels=CAUSAL_CHANNELS                 # ← NEW
)
```

## Expected Improvements

| Metric | Before | Expected After | Reason |
|--------|--------|-----------------|--------|
| π-π* fit std | 0.000011 | ~0.01 | 3x data weight forces model to learn signal |
| π-π* k uncertainty | 13.7% | <5% | More stable ensemble predictions |
| π-π* vs data correlation | R²≈-0.01 | R²>0.5 | Model follows actual π-π* degradation |
| Per-frame trend | Flat ~0.089 | Shows 17% decay | Captures F0→F8 intensity drop |

## How to Retrain

### Option 1: Full Retraining (Recommended)
```bash
# Clear old results
rm -rf pinn_run/*

# Run training script (if exists)
python run_pinn_lowloss.py

# Or retrain from notebook:
# 1. Clear ensemble_results, ensemble_models variables
# 2. Re-execute cells for training
```

### Option 2: Quick Test
Test the new loss function without full retraining:
```python
# In notebook, after configuration:
model_test = HierarchicalPINN(...)
loss_new, logs, _ = compute_loss(
    model_test, phi_d, Y_d, phi_c, lambdas, 
    HIERARCHY, ch2idx, 
    causal_eps=10.0,
    channel_data_weights=CHANNEL_DATA_WEIGHTS  # ← Test this
)
```

## Monitoring Convergence

During retraining, watch for:

1. **Data loss breakdown per channel** (add logging):
```python
L_data_pi_pi = torch.mean(ch_weights[:, 0:1] * torch.log(...))
L_data_cc = torch.mean(ch_weights[:, 1:2] * torch.log(...))
# π-π* should decrease faster than others initially
```

2. **π-π* parameter stability**:
   - k_π should converge to 0.10-0.15 (slower than before)
   - p_π should stay ~2.7
   - Ensemble std should drop from 13.7% to <5%

3. **Ensemble member agreement**:
   - All 5 models should predict similar π-π* curves
   - Less variance = better learned signal

## Troubleshooting

### If π-π* still doesn't improve:

**Option 2B:** Increase weighting further
```python
CHANNEL_DATA_WEIGHTS["pi_pi_star"] = 5.0  # Try 5x instead of 3x
```

**Option 3 (Post-hoc fine-tuning):**
After retraining, fine-tune only π-π*:
```python
# Freeze C-O, C-C parameters
# Train π-π*, M-O with LAMBDA_DATA=10.0 for 100 epochs
```

### If C-O or C-C fits degrade:

This means 3x weighting is too aggressive for π-π*. Reduce:
```python
CHANNEL_DATA_WEIGHTS["pi_pi_star"] = 2.0  # Try 2x
```

## Technical Details

### Why This Works

1. **Unbalanced signal problem**: Original loss treats all channels equally
   - π-π* changes slowly → small residuals
   - C-O changes quickly → large residuals
   - Optimization ignores small signals (π-π*)

2. **Per-channel weighting solution**:
   - 3x weight makes π-π* residuals equivalent to C-C/C-O
   - Model now motivated to fit π-π* accurately
   - No hierarchy violation (weighting is symmetric)

3. **Causal training adjustment**:
   - Causal eps enforces early-dose precision
   - For fast bonds (C-O, C-C): ✓ good (forces convergence)
   - For slow bonds (π-π*): ✗ bad (nearly impossible to satisfy)
   - Selective causality: only apply to fast bonds

## References

- **Problem diagnosis**: See `pinn_run/diagnostic_parameter_uncertainty.png`
- **Signal quality**: π-π* SNR = 14.20 (excellent, clean data)
- **Commit**: `c1cf9e2` in `main` branch

## Next Steps

1. ✅ Configuration added (CHANNEL_DATA_WEIGHTS, CAUSAL_CHANNELS)
2. ✅ Loss function updated (per-channel weighting)
3. ✅ Training loop integrated
4. ⏳ **Retrain ensemble** (you do this next)
5. ⏳ Validate improved π-π* fit (check diagnostics)
6. ⏳ Compare with Option B/C if needed
