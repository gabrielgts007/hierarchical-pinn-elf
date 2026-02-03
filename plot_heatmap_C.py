import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IN_CSV = "pinn_run/C_integrity_vs_dose.csv"
OUT = "pinn_run/heatmap_C_vs_dose_paper.png"
os.makedirs("pinn_run", exist_ok=True)

df = pd.read_csv(IN_CSV).sort_values("dose").reset_index(drop=True)

dose = df["dose"].to_numpy()
c_cols = [c for c in df.columns if c.startswith("C_")]

# order + pretty labels
order = ["C_pi_pi_star", "C_C_C", "C_C_O", "C_M_O"]
order = [c for c in order if c in c_cols] + [c for c in c_cols if c not in order]

pretty = {
    "C_pi_pi_star": r"$\pi$–$\pi^*$",
    "C_C_C": "C–C",
    "C_C_O": "C–O",
    "C_M_O": "M–O",
}
yticklabels = [pretty.get(c, c.replace("C_", "")) for c in order]

C = df[order].to_numpy().T  # shape (K, N)

plt.figure(figsize=(9.5, 3.6), dpi=300)

im = plt.imshow(
    C,
    aspect="auto",
    interpolation="nearest",   # keeps it honest per-frame
    vmin=0, vmax=1
)

plt.yticks(range(len(order)), yticklabels)
plt.xticks(range(len(dose)), [f"{int(x)}" for x in dose], rotation=0)
plt.xlabel(r"Cumulative dose (e$^-$/Å$^2$)")
plt.title("PINN-inferred hierarchical integrity")

cbar = plt.colorbar(im)
cbar.set_label("Integrity, C")
cbar.set_ticks([0,0.2,0.4,0.6,0.8,1.0])

plt.tight_layout()
plt.savefig(OUT, bbox_inches="tight")
plt.close()

print("Saved:", OUT)
