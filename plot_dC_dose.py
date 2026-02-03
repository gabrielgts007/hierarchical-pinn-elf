import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "pinn_run/C_integrity_vs_dose.csv"
OUTDIR = "pinn_run"
os.makedirs(OUTDIR, exist_ok=True)

df = pd.read_csv(IN_CSV)

if "dose" not in df.columns:
    raise ValueError("Expected a 'dose' column in C_integrity_vs_dose.csv")

# find C_ columns
c_cols = [c for c in df.columns if c.startswith("C_")]
if len(c_cols) == 0:
    raise ValueError("No C_ columns found (expected columns like C_pi_pi_star, etc.)")

df = df.sort_values("dose").reset_index(drop=True)
dose = df["dose"].to_numpy(dtype=float)

# compute finite-difference derivative dC/ddose
# We'll compute at midpoints between doses
dose_mid = 0.5 * (dose[1:] + dose[:-1])
d_dose = (dose[1:] - dose[:-1])

dC = {}
for col in c_cols:
    C = df[col].to_numpy(dtype=float)
    dC_dd = (C[1:] - C[:-1]) / d_dose
    dC[col] = dC_dd

# We want "sensitivity" as a positive quantity: -dC/ddose
sens = np.vstack([(-dC[col]) for col in c_cols])  # shape (K, N-1)

# ------------- Heatmap -------------
plt.figure(figsize=(8, 3.2))
plt.imshow(sens, aspect="auto", interpolation="nearest")
plt.yticks(range(len(c_cols)), c_cols)
plt.xticks(range(len(dose_mid)), [str(int(x)) for x in dose_mid], rotation=45, ha="right")
plt.xlabel("Cumulative dose (midpoints)")
plt.title("PINN degradation sensitivity: $-dC/d\\Phi$")
plt.colorbar(label=r"$-dC/d\Phi$")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "heatmap_minus_dC_dPhi.png"), dpi=300)
plt.close()

# ------------- Line plots -------------
plt.figure(figsize=(7, 4))
for i, col in enumerate(c_cols):
    plt.plot(dose_mid, -dC[col], marker="o", label=col)
plt.xlabel("Cumulative dose (midpoints)")
plt.ylabel(r"$-dC/d\Phi$")
plt.title("Dose-dependent degradation rate (finite difference)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "curves_minus_dC_dPhi.png"), dpi=300)
plt.close()

print("Saved:")
print(os.path.join(OUTDIR, "heatmap_minus_dC_dPhi.png"))
print(os.path.join(OUTDIR, "curves_minus_dC_dPhi.png"))
