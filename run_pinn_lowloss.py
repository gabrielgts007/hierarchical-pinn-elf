import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
CSV_PATH = "pinn_inputs/lowloss_observables.csv"
# ajuste se estiver em pinn_inputs/
OUTDIR = "pinn_run"
os.makedirs(OUTDIR, exist_ok=True)

# Observables to use (must exist in CSV)
OBS_COLS = ["neff_pi_pi_star", "neff_C_C", "neff_C_O", "neff_M_O"]

# Channels (latent integrity) aligned 1-to-1 with observables
CHANNELS = ["pi_pi_star", "C_C", "C_O", "M_O"]

# Hierarchy constraints: enforce k_left > k_right  (left degrades faster)
# Edit as you prefer; if you are unsure, keep only C_O > C_C (more defensible).
# =========================
# HIERARCHICAL PRIOR (from hierarchical degradation model)
# =========================
# IMPORTANT:
# The "hierarchy" used here is a physics-informed PRIOR (regularization),
# not the full hierarchical global-integrity model (F/F0) from our paper.
# We impose these constraints because F/F0 is not experimentally observed
# in the current dataset, so alpha/beta cannot be uniquely identified.
#
# The ordering/constraints below are derived from the hierarchical degradation
# model and bond-resolved trends reported in our manuscript:
# G. T. dos Santos, R. dos Reis, V. Dravid, "Hierarchical Bond Degradation in MOFs Under Electron irradiation", manuscript under review.

HIERARCHY = [
    ("C_O", "C_C"),
    # ("M_O", "C_C"),   # uncomment if you want
]

SEED = 7
EPOCHS = 8000
LR = 2e-3
PRINT_EVERY = 500

# Loss weights
LAMBDA_DATA = 1.0
LAMBDA_PHYS = 0.8
LAMBDA_CONS = 0.6
LAMBDA_HIER = 0.2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32

# =========================
# REPRO
# =========================
torch.manual_seed(SEED)
np.random.seed(SEED)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(CSV_PATH)

missing = [c for c in ["dose"] + OBS_COLS if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns in {CSV_PATH}: {missing}")

df = df.sort_values("dose").reset_index(drop=True)

dose = df["dose"].values.astype(np.float64)  # real cumulative dose
Y = df[OBS_COLS].values.astype(np.float64)

# Normalize dose to [0,1] for stable training
dmin, dmax = dose.min(), dose.max()
phi = (dose - dmin) / (dmax - dmin + 1e-12)

# Normalize observables (z-score)
Y_mean = Y.mean(axis=0)
Y_std = Y.std(axis=0) + 1e-12
Yz = (Y - Y_mean) / Y_std

# Torch tensors
phi_t = torch.tensor(phi.reshape(-1, 1), device=DEVICE, dtype=DTYPE, requires_grad=True)
Y_t = torch.tensor(Yz, device=DEVICE, dtype=DTYPE)

N = phi_t.shape[0]
M = Y_t.shape[1]
K = len(CHANNELS)
ch2i = {c: i for i, c in enumerate(CHANNELS)}

# =========================
# MODEL
# =========================
class PINN(nn.Module):
    def __init__(self, in_dim=1, hidden=64, depth=5, K=4, M=4):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        layers += [nn.Linear(hidden, K)]
        self.net = nn.Sequential(*layers)

        # kinetics params: k_i > 0, p_i >= 1
        self.k_raw = nn.Parameter(torch.zeros(K))
        self.p_raw = nn.Parameter(torch.zeros(K))

        # link params per observable: yhat_j = a_j*C_j + b_j (offset helps a lot)
        self.a_raw = nn.Parameter(torch.zeros(M))
        self.b = nn.Parameter(torch.zeros(M))

    def forward(self, phi01):
        C_raw = self.net(phi01)
        C = torch.sigmoid(C_raw)  # bounded (0,1)

        k = torch.nn.functional.softplus(self.k_raw) + 1e-12
        p = 1.0 + torch.nn.functional.softplus(self.p_raw)

        a = torch.nn.functional.softplus(self.a_raw) + 1e-12  # ensure positive scaling
        b = self.b

        # 1-to-1 mapping: observable j uses channel j
        Yhat = a.reshape(1, -1) * C + b.reshape(1, -1)
        return C, Yhat, k, p, a, b

model = PINN(K=K, M=M).to(DEVICE)

# =========================
# LOSS
# =========================
def relu(x): return torch.nn.functional.relu(x)

def compute_loss():
    C, Yhat, k, p, a, b = model(phi_t)

    # data loss
    L_data = torch.mean((Yhat - Y_t) ** 2)

    # physics loss: dC/dphi + k*C^p = 0
    dC_dphi = []
    for i in range(K):
        grad_i = torch.autograd.grad(C[:, i].sum(), phi_t, create_graph=True, retain_graph=True)[0].reshape(-1)
        dC_dphi.append(grad_i)
    dC_dphi = torch.stack(dC_dphi, dim=1)

    resid = dC_dphi + k.reshape(1, -1) * (C ** p.reshape(1, -1))
    L_phys = torch.mean(resid ** 2)

    # constraints
    # initial condition: C(0)=1 (first point)
    L_ic = torch.mean((C[0, :] - 1.0) ** 2)
    # monotonic: dC/dphi <= 0
    L_mono = torch.mean(relu(dC_dphi) ** 2)
    L_cons = L_ic + L_mono

    # hierarchy penalty
    L_hier = torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
    for left, right in HIERARCHY:
        if left in ch2i and right in ch2i:
            L_hier = L_hier + torch.mean(relu(k[ch2i[right]] - k[ch2i[left]]) ** 2)

    L = (LAMBDA_DATA * L_data +
         LAMBDA_PHYS * L_phys +
         LAMBDA_CONS * L_cons +
         LAMBDA_HIER * L_hier)

    logs = {
        "L_total": float(L.detach().cpu()),
        "L_data": float(L_data.detach().cpu()),
        "L_phys": float(L_phys.detach().cpu()),
        "L_cons": float(L_cons.detach().cpu()),
        "L_hier": float(L_hier.detach().cpu()),
    }
    return L, logs, (C, Yhat, k, p, a, b)

# =========================
# TRAIN
# =========================
opt = torch.optim.Adam(model.parameters(), lr=LR)
hist = []

for ep in range(1, EPOCHS + 1):
    opt.zero_grad(set_to_none=True)
    L, logs, pack = compute_loss()
    L.backward()
    opt.step()
    hist.append(logs)

    if ep % PRINT_EVERY == 0 or ep == 1:
        _, _, (C, Yhat, k, p, a, b) = L, logs, pack
        print(f"[{ep:5d}/{EPOCHS}] "
              f"L={logs['L_total']:.3e} data={logs['L_data']:.3e} phys={logs['L_phys']:.3e} "
              f"cons={logs['L_cons']:.3e} hier={logs['L_hier']:.3e} | "
              f"k={np.round(k.detach().cpu().numpy(),4)} p={np.round(p.detach().cpu().numpy(),3)}")

# =========================
# EXPORT
# =========================
model.eval()
with torch.no_grad():
    C, Yhat, k, p, a, b = model(phi_t)

C_np = C.detach().cpu().numpy()
Yhat_np = Yhat.detach().cpu().numpy()

# unscale observables back to original units
Yhat_unscaled = Yhat_np * Y_std + Y_mean

# Save params
params = {
    "dose_min": float(dmin),
    "dose_max": float(dmax),
    "channels": CHANNELS,
    "observables": OBS_COLS,
    "k": k.detach().cpu().numpy().tolist(),
    "p": p.detach().cpu().numpy().tolist(),
    "a": a.detach().cpu().numpy().tolist(),
    "b_zspace": b.detach().cpu().numpy().tolist(),
    "hierarchy": HIERARCHY,
    "Y_mean": Y_mean.tolist(),
    "Y_std": Y_std.tolist()
}
with open(os.path.join(OUTDIR, "pinn_params.json"), "w") as f:
    json.dump(params, f, indent=2)

# Save C curves
outC = pd.DataFrame({"dose": dose, "phi01": phi})
for i, ch in enumerate(CHANNELS):
    outC[f"C_{ch}"] = C_np[:, i]
outC.to_csv(os.path.join(OUTDIR, "C_integrity_vs_dose.csv"), index=False)

# Save fits
outY = pd.DataFrame({"dose": dose, "phi01": phi})
for j, col in enumerate(OBS_COLS):
    outY[f"{col}_exp"] = Y[:, j]
    outY[f"{col}_fit"] = Yhat_unscaled[:, j]
outY.to_csv(os.path.join(OUTDIR, "fit_observables_vs_dose.csv"), index=False)

# =========================
# PLOTS
# =========================
# Loss
h = pd.DataFrame(hist)
plt.figure()
plt.plot(h["L_total"], label="total")
plt.plot(h["L_data"], label="data")
plt.plot(h["L_phys"], label="phys")
plt.plot(h["L_cons"], label="cons")
plt.plot(h["L_hier"], label="hier")
plt.yscale("log")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "loss.png"), dpi=300)
plt.close()

# C curves
plt.figure()
for i, ch in enumerate(CHANNELS):
    plt.plot(dose, C_np[:, i], marker="o", label=f"C_{ch}")
plt.xlabel("Cumulative dose")
plt.ylabel("Integrity C")
plt.ylim(-0.02, 1.02)
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "curves_C_vs_dose.png"), dpi=300)
plt.close()

# Fits per observable
for j, col in enumerate(OBS_COLS):
    plt.figure()
    plt.scatter(dose, Y[:, j], s=20, label=f"{col} exp")
    plt.plot(dose, Yhat_unscaled[:, j], linewidth=2, label=f"{col} fit")
    plt.xlabel("Cumulative dose")
    plt.ylabel(col)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTDIR, f"fit_{col}.png"), dpi=300)
    plt.close()

# Heatmap C vs dose (paper figure)
plt.figure(figsize=(7,3))
plt.imshow(C_np.T, aspect="auto", interpolation="nearest")
plt.yticks(range(K), [f"C_{c}" for c in CHANNELS])
plt.xticks(range(N), [str(int(d)) for d in dose], rotation=45, ha="right")
plt.xlabel("Cumulative dose")
plt.title("PINN-inferred hierarchical integrity (C vs dose)")
plt.colorbar(label="Integrity C")
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, "heatmap_C_vs_dose.png"), dpi=300)
plt.close()

print("\nDONE. Outputs in:", OUTDIR)

