import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# INPUT / OUTPUT
# =========================
IN_CSV = "combined_ELF_data.csv"   # <-- seu arquivo longo
OUTDIR = "pinn_inputs"
os.makedirs(OUTDIR, exist_ok=True)

# =========================
# BOND WINDOWS (eV)
# =========================
BOND_RANGES = {
    "pi_pi_star": (1, 3),    # π-conjugated systems
    "C_C": (4, 7),           # C-C bonds
    "C_O": (10, 15),         # C-O coordination bonds
    "M_O": (20, 25)          # Metal-oxygen bonds
}

# =========================
# DOSE INFO (per frame)
# Use cumulative_dose as the main PINN axis (recommended)
# =========================
DOSE_INFO = {
    "F0": {"dose_per_frame": 152,  "cumulative_dose": 152,  "dose_rate": 152},
    "F1": {"dose_per_frame": 304,  "cumulative_dose": 304,  "dose_rate": 152},
    "F2": {"dose_per_frame": 456,  "cumulative_dose": 456,  "dose_rate": 152},
    "F3": {"dose_per_frame": 608,  "cumulative_dose": 608,  "dose_rate": 152},
    "F4": {"dose_per_frame": 760,  "cumulative_dose": 760,  "dose_rate": 152},
    "F5": {"dose_per_frame": 912,  "cumulative_dose": 912,  "dose_rate": 152},
    "F6": {"dose_per_frame": 1064, "cumulative_dose": 1064, "dose_rate": 152},
    "F7": {"dose_per_frame": 1216, "cumulative_dose": 1216, "dose_rate": 152},
    "F8": {"dose_per_frame": 1368, "cumulative_dose": 1368, "dose_rate": 152},
}

# =========================
# Helpers
# =========================
def extract_frame_tag(file_name: str) -> str:
    """
    Extracts frame tag like 'F8' from strings like:
    'ELF_F8.txt', '...F8...', 'F8', etc.
    """
    m = re.search(r"\bF(\d+)\b", str(file_name))
    if m:
        return f"F{int(m.group(1))}"
    m = re.search(r"F(\d+)", str(file_name))
    if m:
        return f"F{int(m.group(1))}"
    return "UNKNOWN"

def integrate_window(E, ELF, Emin, Emax):
    m = (E >= Emin) & (E <= Emax)
    if m.sum() < 2:
        return np.nan
    return float(np.trapz(ELF[m], E[m]))

# =========================
# Load combined ELF table
# =========================
df = pd.read_csv(IN_CSV)

required_cols = ["Energy Loss (eV)", "Intensity", "File Name"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns in {IN_CSV}: {missing}")

df["frame"] = df["File Name"].astype(str).apply(extract_frame_tag)

# Keep only frames we have dose info for
valid_frames = set(DOSE_INFO.keys())
df = df[df["frame"].isin(valid_frames)].copy()

if df.empty:
    raise RuntimeError("After filtering by DOSE_INFO frames, no data remains. "
                       "Check File Name format and extract_frame_tag().")

# =========================
# Compute Neff(window) per frame
# =========================
rows = []
for frame, g in df.groupby("frame"):
    g = g.sort_values("Energy Loss (eV)")
    E = g["Energy Loss (eV)"].to_numpy(dtype=float)
    ELF = g["Intensity"].to_numpy(dtype=float)

    row = {"frame": frame}

    # attach dose metadata
    row["dose_per_frame"] = DOSE_INFO[frame]["dose_per_frame"]
    row["cumulative_dose"] = DOSE_INFO[frame]["cumulative_dose"]
    row["dose_rate"] = DOSE_INFO[frame]["dose_rate"]

    # compute windowed Neff values
    for bond, (Emin, Emax) in BOND_RANGES.items():
        row[f"neff_{bond}"] = integrate_window(E, ELF, Emin, Emax)

    rows.append(row)

out = pd.DataFrame(rows)

# Sort by cumulative dose
out = out.sort_values("cumulative_dose").reset_index(drop=True)

# Rename main PINN axis to 'dose' (so it plugs into the PINN script directly)
out["dose"] = out["cumulative_dose"].astype(float)

# Save PINN-ready table
out_csv = os.path.join(OUTDIR, "lowloss_observables.csv")
out.to_csv(out_csv, index=False)

# =========================
# QC plot: Neff windows vs dose
# =========================
plt.figure(figsize=(7,4))
for bond in BOND_RANGES.keys():
    plt.plot(out["dose"], out[f"neff_{bond}"], marker="o", label=bond)
plt.xlabel("Cumulative dose")
plt.ylabel(r"$N_{\mathrm{eff}}$ (window integral of ELF)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "neff_windows_vs_dose.png"), dpi=300)
plt.close()

print("DONE.")
print(f"Saved PINN input table: {out_csv}")
print(f"Saved QC plot: {os.path.join(OUTDIR,'neff_windows_vs_dose.png')}")
print("\nColumns in lowloss_observables.csv:")
print(list(out.columns))
