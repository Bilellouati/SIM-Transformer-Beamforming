"""
Option 1 (end-to-end from raw pilot) applied to the DEDICATED (fixed-K)
models, parametrized by K, L, and bit depth -- the same idea validated
on the K-agnostic model (Transformer4_PilotEstimation/train_end_to_end_
from_pilot.py), now applied to the improved dedicated K=1 / K=4 models
from this chapter (train_dedicated.py).

The model is fed ONLY the raw noisy pilot observation during training
(no MMSE correction, ever) at a randomly sampled SNR each batch, and the
achieved rate is scored against the TRUE channel. Warm-started from the
corresponding perfect-CSI dedicated checkpoint (train_dedicated.py) for
faster convergence.
"""
import sys
import os
import argparse
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import torch
torch.set_num_threads(1)
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import loadmat, savemat

from functions import (
    distance_dnn, distance_layers, transmission_matrix,
    distance_BS_Layer, transmission_vector, correlation_matrix, pathloss,
)
from pilot_channel_estimation import generate_noisy_pilot_observation

parser = argparse.ArgumentParser()
parser.add_argument("--K", type=int, required=True, choices=[1, 4])
parser.add_argument("--L", type=int, default=5)
parser.add_argument("--bits", type=int, required=True, choices=[1, 2, 3, 4])
parser.add_argument("--epochs", type=int, default=1500)
parser.add_argument("--patience", type=int, default=300)
args = parser.parse_args()

SEED = 0
K, L, NbitQ = args.K, args.L, args.bits
DATASET_FILE = os.path.join(os.path.dirname(__file__), f"channels_K{K}_N49_dedicated.mat")
WARM_START = os.path.join(os.path.dirname(__file__), f"transformer_dedicated_K{K}_L{L}_bit{NbitQ}_weights.pt")
VAL_FRACTION = 0.1
BATCH_SIZE = 256
D_MODEL, NUM_LAYERS, DROPOUT, WEIGHT_DECAY = 256, 4, 0.1, 1e-4
LR = 1e-4
SOFTMIN_ALPHA = 0.15
TRAIN_SNR_RANGE_DB = (-10, 30)
VAL_SNR_GRID_DB = [-10, 0, 10, 20]
EPOCHS, PATIENCE = args.epochs, args.patience
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K_FACTOR = 1
TAG = f"K{K}_L{L}_bit{NbitQ}_option1"
print(f"=== Option 1 (raw pilot) dedicated K={K}, L={L}, {NbitQ}-bit, device={DEVICE} ===")

torch.manual_seed(SEED); np.random.seed(SEED)
rng = np.random.default_rng(SEED)

d = loadmat(DATASET_FILE)
H_all = d["H"].astype(np.complex64)
Betak = d["Betak"].astype(np.float64).flatten()
M_total = H_all.shape[0]
N = H_all.shape[2]
Nx, Ny = 7, 7

idx = np.random.permutation(M_total)
n_val = int(M_total * VAL_FRACTION)
val_idx, train_idx = idx[:n_val], idx[n_val:]

H_flat = H_all.reshape(M_total, -1)
H_ri = np.concatenate([H_flat.real, H_flat.imag], axis=1)
H_mean = H_ri[train_idx].mean(axis=0, keepdims=True)
H_std = H_ri[train_idx].std(axis=0, keepdims=True) + 1e-8

PT = 10; PTl = 0.001 * (10 ** (PT / 10)); M_ant = K
BSantGain = 5; BSantGainL = 10 ** (BSantGain / 10); budget = M_ant * BSantGainL * PTl
c = 3e8; f = 28e9; lamda = c / f; dx = lamda / 2; dy = lamda / 2
Tsim = 5 * lamda; d_layer = Tsim / L
sigma2k = -104; wp = 0.001 * (10 ** (sigma2k / 10))

Dnn = distance_dnn(N, Nx, lamda)
Rnn = correlation_matrix(N, Dnn, lamda)
Dl = distance_layers(L, N, d_layer, Dnn)
cosXl = np.zeros((L, N, N), dtype=float)
for l in range(L):
    for n in range(N):
        for npr in range(N):
            cosXl[l, n, npr] = d_layer / Dl[l, n, npr]
Wl = transmission_matrix(L, N, Dl, dx, dy, cosXl, lamda)
D1 = distance_BS_Layer(N, M_ant, Nx, Ny, lamda, d_layer)
W1 = transmission_vector(N, M_ant, d_layer, dx, dy, D1, lamda)
Wl_t = torch.tensor(Wl, dtype=torch.complex64, device=DEVICE)
W1_t = torch.tensor(W1, dtype=torch.complex64, device=DEVICE)

Delta_theta = (2 * np.pi) / (2 ** NbitQ)
B_codebook = np.array([i * Delta_theta for i in range(2 ** NbitQ)], dtype=np.float32)
B_codebook_t = torch.tensor(B_codebook, device=DEVICE)


class _STEQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta):
        diffs = torch.abs(theta.unsqueeze(-1) - B_codebook_t.view(1, 1, -1))
        idx_ = torch.argmin(diffs, dim=-1)
        return B_codebook_t[idx_]

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


def quantize_ste(theta):
    return _STEQuant.apply(theta)


def softmin_objective(rates):
    return -SOFTMIN_ALPHA * torch.logsumexp(-rates / SOFTMIN_ALPHA, dim=-1)


def sumrate_from_theta_power(theta, H_batch, P):
    Bn = theta.shape[0]
    phi = torch.complex(torch.cos(theta), torch.sin(theta))
    G = torch.diag_embed(phi[:, 0, :])
    for l in range(1, L):
        Dl_ = torch.diag_embed(phi[:, l, :])
        Wl_l = Wl_t[l].unsqueeze(0).expand(Bn, -1, -1)
        G = torch.bmm(torch.bmm(Dl_, Wl_l), G)
    Ht = torch.conj(H_batch)
    W1_exp = W1_t.unsqueeze(0).expand(Bn, -1, -1)
    GW = torch.bmm(G, W1_exp)
    HGW = torch.bmm(Ht, GW)
    power = P.unsqueeze(1) * torch.abs(HGW) ** 2
    signal = torch.diagonal(power, dim1=-2, dim2=-1)
    total = power.sum(dim=-1)
    interf = total - signal + wp
    rates = torch.log2(1 + signal / interf).real
    return rates.sum(dim=-1), rates


class SIMTransformerDedicated(nn.Module):
    def __init__(self, K_users, N, L, d_model=128, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.N, self.L, self.K_users = N, L, K_users
        self.input_proj = nn.Linear(2 * K_users * N, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.phase_head = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, 2 * L * N),
        )
        self.power_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model, K_users),
        )

    def forward(self, x):
        tok = self.input_proj(x).unsqueeze(1)
        tok = self.transformer(tok)
        feat = tok.squeeze(1)
        out = self.phase_head(feat)
        LN = self.L * self.N
        cos_raw, sin_raw = out[:, :LN], out[:, LN:]
        norm = torch.sqrt(cos_raw ** 2 + sin_raw ** 2 + 1e-8)
        power_frac = torch.softmax(self.power_head(feat), dim=-1)
        return cos_raw / norm, sin_raw / norm, power_frac


def raw_pilot_channel_np(H_true_K, snr_db, rng):
    """Raw pilot observation only -- no MMSE correction. H_true_K: (M,K,N) complex."""
    H_hat = np.zeros_like(H_true_K)
    for k in range(K):
        H_ls_k, _ = generate_noisy_pilot_observation(H_true_K[:, k, :], snr_db, Betak[k], Np=1, rng=rng)
        H_hat[:, k, :] = H_ls_k
    return H_hat


def make_X(H_batch):
    M = H_batch.shape[0]
    H_flat_ = H_batch.reshape(M, -1)
    H_ri_ = np.concatenate([H_flat_.real, H_flat_.imag], axis=1)
    H_norm = (H_ri_ - H_mean) / H_std
    return torch.tensor(H_norm, dtype=torch.float32, device=DEVICE)


model = SIMTransformerDedicated(K, N, L, d_model=D_MODEL, num_layers=NUM_LAYERS, dropout=DROPOUT).to(DEVICE)
if os.path.exists(WARM_START):
    model.load_state_dict(torch.load(WARM_START, map_location=DEVICE))
    print(f"Warm-started from {WARM_START}")
else:
    print(f"No warm-start found at {WARM_START}, training from scratch")
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=min(EPOCHS, 600))

n_batches_per_epoch = len(train_idx) // BATCH_SIZE
best_val, best_state, patience_cnt = float("-inf"), None, 0
train_losses, val_scores = [], []

for epoch in range(EPOCHS):
    model.train()
    epoch_loss, nb = 0.0, 0
    perm = np.random.permutation(train_idx)
    for b in range(n_batches_per_epoch):
        batch_idx = perm[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        H_true_batch = H_all[batch_idx]
        snr_db = rng.uniform(*TRAIN_SNR_RANGE_DB)
        H_hat = raw_pilot_channel_np(H_true_batch, snr_db, rng)

        X = make_X(H_hat)
        Hc_true = torch.tensor(H_true_batch, dtype=torch.complex64, device=DEVICE)

        optimizer.zero_grad()
        cos_pred, sin_pred, power_frac = model(X)
        theta_pred = torch.atan2(sin_pred, cos_pred) % (2 * np.pi)
        theta_q = quantize_ste(theta_pred.reshape(-1, L * N)).reshape(theta_pred.shape[0], L, N)
        P = power_frac * budget
        _, rates = sumrate_from_theta_power(theta_q, Hc_true, P)
        loss = -softmin_objective(rates).mean()
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        nb += 1
    scheduler.step()
    epoch_loss /= nb

    model.eval()
    with torch.no_grad():
        worst_per_snr = []
        for snr_db in VAL_SNR_GRID_DB:
            H_true_val = H_all[val_idx]
            H_hat = raw_pilot_channel_np(H_true_val, snr_db, rng)
            X_val = make_X(H_hat)
            Hc_val = torch.tensor(H_true_val, dtype=torch.complex64, device=DEVICE)
            cos_pred, sin_pred, power_frac = model(X_val)
            theta_pred = torch.atan2(sin_pred, cos_pred) % (2 * np.pi)
            theta_q = quantize_ste(theta_pred.reshape(-1, L * N)).reshape(theta_pred.shape[0], L, N)
            P_val = power_frac * budget
            _, rates_val = sumrate_from_theta_power(theta_q, Hc_val, P_val)
            worst_per_snr.append(softmin_objective(rates_val).mean().item())
        vscore = float(np.mean(worst_per_snr))
    vloss = -vscore
    train_losses.append(epoch_loss)
    val_scores.append(vscore)

    if vscore > best_val:
        best_val = vscore
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_cnt = 0
    else:
        patience_cnt += 1

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:4d}/{EPOCHS}  train_softmin={-epoch_loss:.4f}  "
              f"val_score={vscore:.4f}  best={best_val:.4f}  patience={patience_cnt}/{PATIENCE}",
              flush=True)

    if patience_cnt >= PATIENCE:
        print(f"Early stopping at epoch {epoch+1}")
        break

model.load_state_dict(best_state)
print(f"\nBest robustness score ({TAG}): {best_val:.4f} bit/s/Hz")

# ----------------------------- Final eval across SNR grid, raw pilot -----------------------------
model.eval()
EVAL_SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20, 25, 30]
sumrate_by_snr = []
with torch.no_grad():
    for snr_db in EVAL_SNR_GRID_DB:
        H_true_val = H_all[val_idx]
        H_hat = raw_pilot_channel_np(H_true_val, snr_db, rng)
        X_val = make_X(H_hat)
        Hc_val = torch.tensor(H_true_val, dtype=torch.complex64, device=DEVICE)
        cos_pred, sin_pred, power_frac = model(X_val)
        phases = torch.atan2(sin_pred, cos_pred) % (2 * np.pi)
        phases_np = phases.cpu().numpy().reshape(-1, L, N)
        diffs = np.abs(phases_np[:, :, :, None] - B_codebook[None, None, None, :])
        theta_q = B_codebook[np.argmin(diffs, axis=3)].astype(np.float32)
        P_val = (power_frac * budget).cpu().numpy()
        sumrate, rates = sumrate_from_theta_power(
            torch.tensor(theta_q, device=DEVICE), Hc_val, torch.tensor(P_val, device=DEVICE))
        sumrate_by_snr.append(sumrate.cpu().numpy().mean())
        print(f"  SNR={snr_db:4d}dB  sum rate = {sumrate_by_snr[-1]:.4f} bit/s/Hz", flush=True)

plt.figure(figsize=(7, 4))
plt.plot([-l for l in train_losses], label="Train soft-min (raw pilot, random SNR)")
plt.plot(val_scores, label="Val score (SNR grid, raw pilot)")
plt.xlabel("Epoch"); plt.ylabel("Soft-min rate [bit/s/Hz]")
plt.title(f"Option 1 dedicated: {TAG}")
plt.legend(); plt.grid(True, linestyle="--"); plt.tight_layout()
plt.savefig(f"training_curve_{TAG}.png", dpi=150)

torch.save(best_state, f"transformer_dedicated_{TAG}_weights.pt")
savemat(f"transformer_dedicated_{TAG}_results.mat", {
    "snr_grid_db": EVAL_SNR_GRID_DB, "sumrate_by_snr": sumrate_by_snr,
    "K": K, "L": L, "NbitQ": NbitQ,
})
print(f"Saved: transformer_dedicated_{TAG}_weights.pt, transformer_dedicated_{TAG}_results.mat, "
      f"training_curve_{TAG}.png")
