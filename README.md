# hierarchical-pinn-elf
PINN for low-loss EELS with bond-level constraints


## Hierarchical constraints

The hierarchical penalties implemented in this PINN are not arbitrary.
They are directly informed by a previously developed hierarchical
degradation model, where bond-specific damage pathways and relative
stabilities were quantified based on low-loss EELS analysis.

These constraints are therefore introduced as physics-informed priors,
rather than learned parameters, in order to stabilize the inference of
dose-dependent neff trajectories.

The underlying hierarchical degradation framework is described in:

G. T. dos Santos;R. dos Reis; and V. Dravid, *Hierarchical Bond Degradation of MOFs Under Electron Irradiation*, manuscript under review.
