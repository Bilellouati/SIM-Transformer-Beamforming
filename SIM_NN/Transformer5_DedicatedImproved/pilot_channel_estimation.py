"""
Uplink pilot-based channel estimation: LS and MMSE.

Model: each user k sends a known pilot symbol x_pilot=1+0j, repeated Np times
(orthogonal across users -- no cross-user interference in the estimate, same
convention discussed for this chapter). The SIM's N receiving elements each
observe their own noisy copy:

    y_k[n] = h_k[n] * x_pilot + noise[n],   n = 1..N

Averaging Np repetitions gives the LS estimate:

    h_LS_k = h_k + noise_avg,   noise_avg ~ CN(0, sigma_n^2 / Np * I_N)

LS uses only the pilot observation. MMSE additionally uses the known
first- and second-order statistics of the Rician channel model used to
GENERATE these channels (generate_rice_channels in functions.py):

    h_k = sqrt(Betak[k]) * (sqrt(K_factor/(1+K_factor))            # LoS (mean)
                             + sqrt(1/(1+K_factor)) * g_k) @ Rnn    # NLoS (correlated)

so h_k is itself (approximately) complex Gaussian with:
    mean_k   = sqrt(Betak[k] * K_factor / (1+K_factor)) * ones(N) @ Rnn
    Cov_k    = (Betak[k] / (1+K_factor)) * Rnn @ Rnn.conj().T   (Rnn is real & symmetric)

Linear MMSE estimator for a Gaussian vector observed through h_LS = h + n,
n ~ CN(0, Sigma_n):
    h_MMSE = mean_k + Cov_k @ (Cov_k + Sigma_n)^-1 @ (h_LS - mean_k)
"""
import numpy as np

# NOTE on the SNR convention used throughout this chapter: the path loss
# Betak used elsewhere in this project is extremely small (~1e-8 to 1e-10,
# see pathloss() in functions.py), so defining "pilot SNR" relative to a
# unit-power pilot symbol (the textbook convention) makes the noise either
# astronomically dominant or astronomically negligible at any normal dB
# value -- not a useful sweep. Instead, "pilot SNR" here is defined as the
# RECEIVED SNR relative to that specific user's own average channel power
# Betak[k]: noise_var = Betak[k] / 10^(SNR_dB/10). This is the quantity
# that actually determines estimation quality (how the noise compares to
# the signal you're trying to measure), and it makes weaker (farther)
# users harder to estimate at a given nominal SNR -- a realistic effect.


def snr_db_to_noise_var(snr_db, Betak_k):
    """Received pilot SNR relative to this user's own channel power Betak_k."""
    return Betak_k / (10 ** (snr_db / 10.0))


def pilot_mean_cov(Betak_K, Rnn, K_factor):
    """Per-user channel mean (N,) and covariance (N,N) under the Rician generation model.
    Betak_K: (K,) path loss for the K active users. Rnn: (N,N) real, symmetric correlation matrix."""
    K = len(Betak_K)
    N = Rnn.shape[0]
    ones_row = np.ones((1, N))
    mean = np.zeros((K, N), dtype=np.complex128)
    cov = np.zeros((K, N, N), dtype=np.complex128)
    RtR = Rnn @ Rnn.conj().T
    for k in range(K):
        mean[k] = np.sqrt(Betak_K[k] * K_factor / (1 + K_factor)) * (ones_row @ Rnn)[0]
        cov[k] = (Betak_K[k] / (1 + K_factor)) * RtR
    return mean, cov


def generate_noisy_pilot_observation(H_true_k, snr_db, Betak_k, Np, rng):
    """H_true_k: (M, N) complex, one user's channel across M samples.
    Returns the LS estimate (same shape) and the (scalar) averaged noise
    variance, using Np pilot repetitions for user k whose own channel
    power is Betak_k."""
    noise_var_per_symbol = snr_db_to_noise_var(snr_db, Betak_k)
    noise_var_avg = noise_var_per_symbol / Np
    std = np.sqrt(noise_var_avg / 2.0)
    noise = (rng.standard_normal(H_true_k.shape) + 1j * rng.standard_normal(H_true_k.shape)) * std
    return H_true_k + noise, noise_var_avg


def estimate_mmse(H_ls, noise_var_avg, mean_k, cov_k):
    """H_ls: (M, N) complex LS estimates for one user. mean_k: (N,). cov_k: (N,N).
    Returns the MMSE-refined estimate, same shape as H_ls."""
    N = cov_k.shape[0]
    Sigma_n = noise_var_avg * np.eye(N, dtype=np.complex128)
    W = cov_k @ np.linalg.inv(cov_k + Sigma_n)          # (N,N) MMSE gain matrix
    centered = H_ls - mean_k[None, :]
    return mean_k[None, :] + centered @ W.conj().T


if __name__ == "__main__":
    # Quick self-check: MMSE should reduce the estimation error vs LS, more so at low SNR.
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
    from functions import distance_dnn, correlation_matrix, pathloss, generate_rice_channels

    N, K, K_factor = 49, 4, 1
    c = 3e8; f = 28e9; lamda = c / f
    Dnn = distance_dnn(N, 7, lamda)
    Rnn = correlation_matrix(N, Dnn, lamda)
    Betak = pathloss(K, 10, 5 * lamda, 10, 10 ** (-40 / 10), 1, 3.5).flatten()

    rng = np.random.default_rng(0)
    M = 2000
    H_true, _ = generate_rice_channels(K, N, M, Betak.reshape(-1, 1), Rnn, K_factor)
    H_true = H_true.transpose(2, 0, 1)  # (M, K, N)

    mean, cov = pilot_mean_cov(Betak, Rnn, K_factor)

    for snr_db in [-10, 0, 10, 20]:
        H_ls = np.zeros_like(H_true)
        H_mmse = np.zeros_like(H_true)
        for k in range(K):
            H_ls[:, k, :], nvar = generate_noisy_pilot_observation(
                H_true[:, k, :], snr_db, Betak[k], Np=1, rng=rng)
            H_mmse[:, k, :] = estimate_mmse(H_ls[:, k, :], nvar, mean[k], cov[k])
        err_ls = np.mean(np.abs(H_ls - H_true) ** 2) / np.mean(Betak)
        err_mmse = np.mean(np.abs(H_mmse - H_true) ** 2) / np.mean(Betak)
        print(f"SNR={snr_db:4d} dB  normalized MSE_LS={err_ls:.4f}  MSE_MMSE={err_mmse:.4f}  "
              f"gain={10*np.log10(err_ls/err_mmse):.2f} dB")
