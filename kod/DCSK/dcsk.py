"""Classical Differential Chaos Shift Keying (DCSK) modulation/demodulation.

Each bit occupies two half-bit segments of `beta` samples (the spreading
factor): a chaotic *reference* segment taken verbatim from a continuously
running chaotic carrier, followed by a *data* segment that is the same
segment either copied (bit = 0) or inverted (bit = 1). Consecutive bits use
non-overlapping, continuously-advancing chunks of the same chaotic
trajectory (Kolumban et al. DCSK convention).

The carrier is used VERBATIM: it is not normalized, per bit or globally.
The per-bit energy of a 2*beta cut therefore varies with where the
trajectory happens to be (std/mean 0.036 at the configured chip rate,
carrier_decimation = 60, measured 2026-10-10 in `decimation_sweep.py`; it
was 0.106 at 10). The analytic curve in `linkbudget` assumes a constant Eb
and, more importantly, is the Gaussian approximation (GA) of the correlator
output. At the configured chip rate the energy spread costs only +3.0% in
BER at Eb/N0 = 14 dB, while the GA's pessimistic tail puts the exact BER at
0.611 times the GA there (Kolumban et al. 2002, eq. (13)), so
`analysis.chain_validation` reads 0.994-1.003 at 2-8 dB, 0.964 at 11 dB and
0.703 at 14 dB for a correct chain (review item 5e, 2026-10-14: the
simulated correlator is consistent with the exact model at all five SNRs).
Per-SEGMENT normalization would remove the
variation, but it changes the modulation and the Eb bookkeeping with it, so
it is a deliberate open decision rather than an oversight.

The classical (non-learned) receiver recovers each bit by correlating the
reference half against the data half of the received waveform:
    bit_hat = 0 if corr > 0 else 1

Because both halves pass through the SAME channel, the classical decision is
invariant to the channel's sign/gain. A learned receiver must preserve that
property: both halves have to be brought into the same domain (both raw, or
both denoised by the same estimator) before correlation -- see
`demodulate_denoised`.
"""
from __future__ import annotations
import numpy as np


def modulate(bits: np.ndarray, carrier: np.ndarray, beta: int) -> np.ndarray:
    """Map bits -> continuous DCSK baseband waveform.

    carrier: a long chaotic trajectory (e.g. Chua x(t)), used as-is.
    beta: spreading factor (samples per half-bit).
    Returns waveform of length len(bits) * 2 * beta.
    """
    n_bits = len(bits)
    needed = n_bits * beta
    if len(carrier) < needed:
        raise ValueError(f"carrier too short: need {needed} samples, have {len(carrier)}")
    ref = carrier[:needed].reshape(n_bits, beta)
    sign = np.where(bits == 0, 1.0, -1.0).reshape(n_bits, 1)
    data = ref * sign
    waveform = np.concatenate([ref, data], axis=1).reshape(-1)  # (n_bits, 2*beta) -> flat
    return waveform


def demodulate_classical(rx_waveform: np.ndarray, beta: int) -> np.ndarray:
    """Correlation-based classical DCSK receiver (no denoising)."""
    n_bits = len(rx_waveform) // (2 * beta)
    frames = rx_waveform[:n_bits * 2 * beta].reshape(n_bits, 2 * beta)
    ref = frames[:, :beta]
    data = frames[:, beta:]
    corr = np.sum(ref * data, axis=1)
    return np.where(corr > 0, 0, 1).astype(np.uint8)


def demodulate_denoised(x_hat_ref: np.ndarray, x_hat_data: np.ndarray, beta: int) -> np.ndarray:
    """Correlation-based demodulation using ESN/PI-ESN-denoised estimates of
    BOTH halves (each obtained with `esn.infer` on the corresponding
    concatenated half-stream of the received waveform).

    Both estimates live in the same (clean, pre-channel) domain, so the
    decision inherits the classical receiver's invariance to the channel's
    sign and gain. Correlating a clean-domain reference estimate against the
    raw channel-domain data half instead is wrong: a channel with negative
    effective DC gain (sum of taps < 0) then inverts every bit even with a
    perfect denoiser (see tests/test_dcsk_sign_invariance.py).
    """
    n_bits = min(len(x_hat_ref), len(x_hat_data)) // beta
    ref = x_hat_ref[:n_bits * beta].reshape(n_bits, beta)
    data = x_hat_data[:n_bits * beta].reshape(n_bits, beta)
    corr = np.sum(ref * data, axis=1)
    return np.where(corr > 0, 0, 1).astype(np.uint8)


def split_reference_and_data(rx_waveform: np.ndarray, beta: int) -> tuple[np.ndarray, np.ndarray]:
    """Split a received interleaved DCSK waveform into the concatenated
    reference-half stream and the concatenated data-half stream."""
    n_bits = len(rx_waveform) // (2 * beta)
    frames = rx_waveform[:n_bits * 2 * beta].reshape(n_bits, 2 * beta)
    return frames[:, :beta].reshape(-1), frames[:, beta:].reshape(-1)


def ber(tx_bits: np.ndarray, rx_bits: np.ndarray) -> float:
    """Bit error rate over EVERY transmitted bit.

    A length mismatch raises instead of comparing the common prefix: a
    receiver that returned fewer bits than were sent would otherwise score
    BER 0 on the bits it did return (found 2026-10-07, see
    tests/test_link_accounting.py).
    """
    if len(tx_bits) != len(rx_bits):
        raise ValueError(f"received {len(rx_bits)} bits for {len(tx_bits)} transmitted; "
                         "BER is defined over every transmitted bit")
    if len(tx_bits) == 0:
        return float("nan")
    return float(np.mean(tx_bits != rx_bits))
