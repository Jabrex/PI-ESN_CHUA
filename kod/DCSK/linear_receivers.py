"""Linear denoising DCSK receivers: the controls the learned arms must beat.

The learned receivers in this study denoise both DCSK half-streams and then
correlate. That architecture is not new -- it is the design pattern of
NR-DCSK (Kaddoum & Soujeri 2016), which realizes the denoiser as a moving
average. Two linear controls therefore have to be on every BER plot before
any claim about "learning" can be made:

  moving average  no training data at all, one integer parameter. On a
                  chaotic carrier sampled well above its bandwidth this is a
                  strong competitor, and if it matches the reservoir then
                  what the experiment measures is the oversampling of the
                  carrier, not learning.
  Wiener          the minimum-MSE linear FIR estimator of the clean carrier
                  from the noisy stream, fitted on the SAME pilot the ESN
                  trains on. It is the optimal linear receiver at matched
                  training data, so "the reservoir helps" means "the
                  reservoir beats this", nothing less.

Both filter BOTH half-streams and then use the same correlator as every
other receiver (`dcsk.demodulate_denoised`), so they keep the classical
receiver's invariance to the channel's sign and gain. Filtering only the
reference and correlating against the raw data half would invert every bit
whenever the channel's effective DC gain is negative -- the defect fixed in
tests/test_dcsk_sign_invariance.py.

Both return the harness's four-tuple (bits, time, x_hat_ref, ref_raw) with
x_hat_ref shaped (T, 3) so `esn.state_estimation_metrics` scores them like
any other receiver. Only the x column is real: a scalar denoiser makes no
claim about the unobserved y and z, which are returned as NaN rather than as
zeros, so a reader cannot mistake silence for an estimate.
"""
from __future__ import annotations

import time

import numpy as np

from . import dcsk


def moving_average(x: np.ndarray, p: int) -> np.ndarray:
    """Centred moving average of length `p`, same length as the input.

    Edges are handled by shrinking the window (a cumulative-sum form divided
    by the true count) rather than by zero padding, which would bias the
    first and last p/2 samples toward zero and put a spurious dip at every
    half-stream boundary.
    """
    x = np.asarray(x, dtype=float)
    p = int(p)
    if p < 1:
        raise ValueError(f"window p must be >= 1, got {p}")
    if p == 1:
        return x.copy()
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    half = p // 2
    lo = np.clip(np.arange(n) - half, 0, n)
    hi = np.clip(np.arange(n) + (p - half), 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def apply_fir(x: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Centred FIR filtering, same length as the input (odd tap counts)."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(taps, dtype=float)
    return np.convolve(x, w, mode="same")


def wiener_taps(clean: np.ndarray, noisy: np.ndarray, n_taps: int = 9,
                ridge: float = 1e-8) -> np.ndarray:
    """Minimum-MSE FIR taps estimating `clean` from `noisy`.

    Solves the normal equations R w = r on the empirical autocorrelation of
    the noisy stream and its cross-correlation with the clean one, with a
    tiny ridge so a rank-deficient R (a perfectly smooth or constant pilot)
    cannot raise. `n_taps` is forced odd so the filter is centred and adds no
    delay, which keeps the two half-streams aligned for the correlator.
    """
    clean = np.asarray(clean, dtype=float)
    noisy = np.asarray(noisy, dtype=float)
    if clean.shape != noisy.shape:
        raise ValueError(f"clean and noisy must have equal length, got {clean.shape} and {noisy.shape}")
    n_taps = int(n_taps)
    if n_taps < 1:
        raise ValueError(f"n_taps must be >= 1, got {n_taps}")
    if n_taps % 2 == 0:
        n_taps += 1
    half = n_taps // 2
    padded = np.concatenate([np.zeros(half), noisy, np.zeros(half)])
    # rows are the (reversed) filter input windows, so X @ w == apply_fir
    X = np.lib.stride_tricks.sliding_window_view(padded, n_taps)[:, ::-1]
    R = X.T @ X
    r = X.T @ clean
    R = R + ridge * np.trace(R) / max(n_taps, 1) * np.eye(n_taps)
    return np.linalg.solve(R, r)


def fit_wiener_from_pilot(pilot_rx: np.ndarray, clean_carrier: np.ndarray, beta: int,
                          n_taps: int = 9) -> np.ndarray:
    """Fit `wiener_taps` on the reference half-stream of a received pilot
    transmission, against the clean carrier the transmitter used -- exactly
    the supervision the ESN readout gets, so the two are matched."""
    ref_raw, _ = dcsk.split_reference_and_data(pilot_rx, beta)
    n = min(len(ref_raw), len(clean_carrier))
    return wiener_taps(clean=np.asarray(clean_carrier)[:n], noisy=ref_raw[:n], n_taps=n_taps)


def _correlate_denoised(rx_waveform: np.ndarray, beta: int, denoise) -> tuple:
    ref_raw, data_raw = dcsk.split_reference_and_data(rx_waveform, beta)
    t0 = time.perf_counter()
    ref_hat = denoise(ref_raw)
    data_hat = denoise(data_raw)
    elapsed = time.perf_counter() - t0
    bits = dcsk.demodulate_denoised(ref_hat, data_hat, beta)
    x_hat = np.full((len(ref_hat), 3), np.nan)
    x_hat[:, 0] = ref_hat
    return bits, elapsed, x_hat, ref_raw


def receive_ma_with_estimate(rx_waveform: np.ndarray, beta: int, p: int) -> tuple:
    """Moving-average receiver. Returns (bits, time_s, x_hat_ref, ref_raw)."""
    return _correlate_denoised(rx_waveform, beta, lambda v: moving_average(v, p))


def receive_wiener_with_estimate(rx_waveform: np.ndarray, beta: int, taps: np.ndarray) -> tuple:
    """Wiener receiver with pre-fitted taps. Same four-tuple contract."""
    w = np.asarray(taps, dtype=float)
    return _correlate_denoised(rx_waveform, beta, lambda v: apply_fir(v, w))
