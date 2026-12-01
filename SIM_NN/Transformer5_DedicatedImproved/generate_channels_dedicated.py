"""
Larger channel dataset generator for the improved dedicated K=1 / K=4
models. 30,000 samples (vs. the original 8,000), matching the scale used
for the K-agnostic model.

Channel realizations do not depend on L (the number of SIM layers) or on
NbitQ (quantization) -- generate_rice_channels() only needs N (meta-atoms
per layer) and Betak (path loss, itself a function of fixed geometry, not
L). So ONE dataset per K covers every L value tested later; the SIM-layer
sweep (Transformer5 stage 2) reuses these same files.
"""
import sys
import os
import argparse
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
from scipy.io import savemat
from datetime import datetime

from functions import distance_dnn, correlation_matrix, pathloss, generate_rice_channels

parser = argparse.ArgumentParser()
parser.add_argument("--K", type=int, required=True, choices=[1, 4])
parser.add_argument("--M", type=int, default=30000)
args = parser.parse_args()

SEED = 42
K = args.K
N = 49
Nx, Ny = 7, 7
K_FACTOR = 1
M_SAMPLES = args.M

c = 3e8
f = 28e9
lamda = c / f
H_BS = 10
Tsim = 5 * lamda          # total SIM depth is fixed regardless of L -- L only subdivides this
d_UE = 10
d0 = 1
nbar = 3.5
C0 = 10 ** (-40 / 10)

OUT_FILE = f"channels_K{K}_N{N}_dedicated.mat"

np.random.seed(SEED)
Dnn = distance_dnn(N, Nx, lamda)
Rnn = correlation_matrix(N, Dnn, lamda)
Betak = pathloss(K, H_BS, Tsim, d_UE, C0, d0, nbar)

H_all = np.zeros((M_SAMPLES, K, N), dtype=np.complex64)
t0 = datetime.now()
for i in range(M_SAMPLES):
    H_i, _ = generate_rice_channels(K, N, 1, Betak, Rnn, K_FACTOR)
    H_all[i] = H_i[:, :, 0]
    if (i + 1) % max(1, M_SAMPLES // 10) == 0:
        print(f"[{i+1}/{M_SAMPLES}] generated", flush=True)
elapsed = (datetime.now() - t0).total_seconds()
print(f"Done. Generated {M_SAMPLES} samples (K={K}) in {elapsed:.1f}s")

metadata = {
    "K": K, "N": N, "Nx": Nx, "Ny": Ny, "K_factor": K_FACTOR, "M_samples": M_SAMPLES,
    "seed": SEED, "generated_on": datetime.now().isoformat(), "frequency_Hz": f,
    "d_UE_m": d_UE, "H_BS_m": H_BS,
    "description": f"Enlarged K={K} dataset (30k) for the improved dedicated-model retraining.",
}
savemat(OUT_FILE, {"H": H_all, "Betak": Betak, "metadata": metadata})
print(f"Saved to {OUT_FILE}")
