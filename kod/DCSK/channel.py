"""Channel models: AWGN and a simple multipath (Rayleigh-tap) baseband channel.

Both operate on the real-valued continuous DCSK waveform. SNR is defined
per-sample as the ratio of TRANSMITTED signal power to added noise power --
also under multipath, where the noise is scaled to the pre-fading power
(2026-10-12; before that the multipath noise followed the faded power, which
normalized the fading loss away and left only the ISI).

Fading model and channel *realization* semantics
------------------------------------------------
The multipath channel is **block fading**: one real FIR (a fixed set of
Rayleigh-magnitude taps at random integer delays) is drawn per transmission
and held constant for its whole duration. The experiment harness makes two
transmissions per (channel, snr_db, repeat) cell -- a pilot/training
transmission the learned receiver is calibrated on, and a test transmission
it is scored on -- and how their FIRs relate is a modelling choice:

  * ``"shared"``      -- the taps drawn for the pilot phase are reused for the
                         test transmission. This models pilot-based
                         calibration: the receiver is evaluated on the very
                         channel it was trained on (the classical DCSK framing
                         of "train a receiver for this link").
  * ``"independent"`` -- pilot and test transmissions draw separate FIRs. This
                         models generalization across fading realizations:
                         the receiver must denoise a channel shape it has
                         never seen. This was the (implicit) pre-workflow
                         behaviour.

To support both, the tap draw is factored out of ``multipath_rayleigh`` into
``draw_multipath_taps`` / ``apply_taps`` so a caller can draw once and hand
the same ``taps`` to both transmissions. Noise draws are ALWAYS independent
between the two transmissions (the noise rng is advanced by each call);
AWGN has no taps and is unaffected by the realization setting. With
``taps=None`` every function reproduces the pre-workflow output bit for bit
(same rng draw order), so "independent" results are unchanged by the
refactor -- see tests/test_channel_realization.py.
"""
from __future__ import annotations
import numpy as np


# Memory of the block-fading FIR: taps sit at random integer delays in
# 0..MAX_DELAY, so a transmitted sample is spread over MAX_DELAY + 1 received
# samples. [2026-10-12, code-scan finding #1] This is the quantity the ODE
# residual's seam guard must cover (CONFIG["phys_seam_guard"]), not
# n_taps - 1: with n_taps = 3 the largest delay exceeds 2 in ~97% of draws
# (tests/test_seam_guard_fir_memory.py).
MAX_DELAY = 6


def awgn(signal: np.ndarray, snr_db: float, rng: np.random.Generator,
         ref_power: float | None = None) -> np.ndarray:
    """Add white Gaussian noise at `snr_db` relative to `ref_power` (default:
    the power of `signal` itself). The multipath path passes the TRANSMITTED
    power here (2026-10-12, code-scan finding #3), so the SNR definition in
    the module docstring holds after fading too."""
    sig_power = float(np.mean(signal ** 2)) if ref_power is None else float(ref_power)
    if not (sig_power > 0):
        raise ValueError(f"reference power must be > 0, got {sig_power}")
    snr_linear = 10.0 ** (snr_db / 10.0)
    noise_power = sig_power / snr_linear
    noise = rng.normal(0.0, np.sqrt(noise_power), size=signal.shape)
    return signal + noise


def draw_multipath_taps(n_taps: int, rng: np.random.Generator,
                        max_delay: int = MAX_DELAY, decay: float = 0.5) -> np.ndarray:
    """Draw one block-fading FIR realization: `n_taps` real taps at distinct
    integer delays in 0..max_delay, returned as a dense impulse response
    `h` of length max_delay + 1 (zeros at unused delays).

    Construction (unchanged from the pre-workflow inline code, and it must
    stay unchanged so seeded results are reproducible): the first sorted
    delay is forced to 0 so a direct-path (line-of-sight) tap is always
    present; magnitudes are Rayleigh-distributed with an exponential power
    decay profile over delay; signs are random (a real-baseband stand-in
    for the phase of a complex Rayleigh tap); the taps are normalized to
    unit total energy so the average channel gain is 1 and the per-sample
    SNR definition in `awgn` stays comparable across conditions.
    """
    delays = np.sort(rng.choice(np.arange(max_delay + 1), size=n_taps, replace=False))
    delays[0] = 0  # ensure a direct-path (line-of-sight) tap at zero delay
    # Rayleigh-distributed magnitudes, random sign, exponential power decay profile
    mags = rng.rayleigh(scale=1.0, size=n_taps) * (decay ** delays)
    signs = rng.choice([-1.0, 1.0], size=n_taps)
    taps = mags * signs
    taps = taps / np.sqrt(np.sum(taps ** 2))  # unit total tap energy -> unit avg gain
    h = np.zeros(max_delay + 1)
    for d, t in zip(delays, taps):
        h[d] += t
    return h


def apply_taps(signal: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Causal FIR filtering of `signal` by the impulse response `h`,
    truncated to len(signal) so the output stays aligned with the DCSK
    frame grid (the tail of the full convolution is discarded)."""
    return np.convolve(signal, h, mode="full")[:len(signal)]


def multipath_rayleigh(signal: np.ndarray, n_taps: int, rng: np.random.Generator,
                        max_delay: int = MAX_DELAY, decay: float = 0.5,
                        taps: np.ndarray | None = None) -> np.ndarray:
    """Apply a short real-valued multipath channel with Rayleigh-magnitude
    taps at random integer delays (0..max_delay), power-normalized so the
    average channel gain is 1 (fair comparison across conditions).

    This is a simplified real-baseband stand-in for a complex Rayleigh
    fading channel -- adequate for a scalar chaotic carrier and documented
    as such; it captures the intersymbol interference / carrier-shape
    distortion that motivates a learned (ESN/PI-ESN) receiver.

    `taps`: an impulse response from `draw_multipath_taps` to reuse (the
    "shared" realization). When given, NOTHING is drawn from `rng`, so the
    caller's subsequent noise draw sequence does not depend on whether the
    taps were supplied or drawn here. When None, taps are drawn from `rng`
    exactly as before the workflow (bit-identical output).
    """
    h = draw_multipath_taps(n_taps, rng, max_delay=max_delay, decay=decay) if taps is None else taps
    return apply_taps(signal, h)


def apply_channel_with_taps(signal: np.ndarray, channel_type: str, snr_db: float,
                            rng: np.random.Generator, n_taps: int = 3,
                            taps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Like `apply_channel` but also return the multipath taps actually used
    (None for AWGN), so a caller can (a) log the realization and (b) hand
    the same taps to a second transmission for the "shared" mode.

    Draw order for multipath is taps-then-noise from the same `rng`, which
    is the pre-workflow order; supplying `taps` skips only the tap draw.
    """
    if channel_type == "awgn":
        return awgn(signal, snr_db, rng), None
    elif channel_type == "multipath":
        h = draw_multipath_taps(n_taps, rng) if taps is None else taps
        faded = apply_taps(signal, h)
        # noise relative to the TRANSMITTED power: a realization that
        # amplifies or attenuates the (correlated) carrier changes the
        # received SNR, which is the fading loss the Eb/N0 axis must show
        # (until 2026-10-12 the noise followed the faded power instead)
        return awgn(faded, snr_db, rng, ref_power=float(np.mean(signal ** 2))), h
    else:
        raise ValueError(f"unknown channel_type {channel_type!r}")


def apply_channel(signal: np.ndarray, channel_type: str, snr_db: float,
                   rng: np.random.Generator, n_taps: int = 3,
                   taps: np.ndarray | None = None) -> np.ndarray:
    """Transmit `signal` through `channel_type` ("awgn" | "multipath") at
    `snr_db`. `taps` (multipath only) reuses a previously drawn FIR; see the
    module docstring for the shared/independent realization semantics."""
    out, _ = apply_channel_with_taps(signal, channel_type, snr_db, rng, n_taps=n_taps, taps=taps)
    return out
