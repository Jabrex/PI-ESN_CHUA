"""One interface for every DCSK receiver: noisy waveform in, bits out.

Before 2026-11-21 each receiver had its own call shape --
``dcsk.demodulate_classical(rx, beta)``, ``linear_receivers.receive_ma_with_estimate(rx, beta, p)``,
``pipeline.receive_ekf_with_estimate(rx, beta, dt, params, R, ...)``,
``pipeline.receive_learned_with_estimate(rx, beta, reservoir, head)`` -- so
"a receiver" was not a thing a caller could hold and swap. Here everything
a receiver needs besides the waveform (spreading factor, model parameters,
noise variance, fitted filter, trained reservoir + readout) is fixed when
the object is BUILT, and every receiver then has the same two entry points:

    receiver(rx_waveform)        -> bits                  (np.uint8, one per full frame)
    receiver.detect(rx_waveform) -> Detection(bits, infer_time_s, x_hat_ref, ref_raw)

``detect`` is the same decision plus what the harness scores besides the
BER: the wall time of the call, the receiver's (T, 3) state estimate of the
reference half-stream (None if the receiver estimates no state; NaN columns
for components it does not estimate) and the raw reference half-stream it
was computed from. ``__call__`` returns ``detect(...).bits``, so the two can
never disagree.

Receivers that learn are fitted BEFORE they are used, through a named
constructor (``WienerReceiver.fit``, ``ESNReceiver.train``) that takes the
pilot; fitting is not part of the waveform -> bits interface.

The algorithms themselves stay where they were (dcsk, linear_receivers,
pipeline, ekf, esn); these classes are the uniform front end over them, so
the bit decisions are exactly those of the functions they wrap
(tests/test_receivers.py).
"""
from __future__ import annotations

import abc
import time
from dataclasses import dataclass

import numpy as np

from chua import ChuaParams

from . import dcsk
from . import ekf as ekf_mod
from . import esn as esn_mod
from . import linear_receivers as lin
from . import pipeline as pl


@dataclass
class Detection:
    """What `Receiver.detect` returns. `bits`: one decision per complete
    2*beta frame (a partial trailing frame is dropped). `x_hat_ref`: (T, 3)
    estimate of the clean reference half-stream, or None. `ref_raw`: the
    received reference half-stream, shape (T,)."""
    bits: np.ndarray
    infer_time_s: float
    x_hat_ref: np.ndarray | None
    ref_raw: np.ndarray

    @property
    def estimates_state(self) -> bool:
        return self.x_hat_ref is not None


class Receiver(abc.ABC):
    """Base class: noisy received DCSK waveform -> estimated bits."""

    #: short label, the `receiver` column of the results CSV
    name: str = "receiver"

    def __init__(self, beta: int):
        beta = int(beta)
        if beta < 1:
            raise ValueError(f"beta must be >= 1, got {beta}")
        self.beta = beta

    @abc.abstractmethod
    def detect(self, rx_waveform: np.ndarray) -> Detection:
        """Bits plus timing and state estimate for one received waveform."""

    def __call__(self, rx_waveform: np.ndarray) -> np.ndarray:
        """The uniform interface: received waveform -> bits."""
        return self.detect(rx_waveform).bits

    def demodulate(self, rx_waveform: np.ndarray) -> np.ndarray:
        """Alias of ``__call__``."""
        return self(rx_waveform)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(beta={self.beta})"


def _as_waveform(rx_waveform) -> np.ndarray:
    x = np.asarray(rx_waveform, dtype=float)
    if x.ndim != 1:
        raise ValueError(f"rx_waveform must be 1-D, got shape {x.shape}")
    return x


# --------------------------------------------------------------------------
# no training data
# --------------------------------------------------------------------------

class ClassicalReceiver(Receiver):
    """Raw correlation receiver (dcsk.demodulate_classical). No state estimate."""
    name = "classical"

    def detect(self, rx_waveform) -> Detection:
        rx = _as_waveform(rx_waveform)
        t0 = time.perf_counter()
        bits = dcsk.demodulate_classical(rx, self.beta)
        elapsed = time.perf_counter() - t0
        ref_raw, _ = dcsk.split_reference_and_data(rx, self.beta)
        return Detection(bits, elapsed, None, ref_raw)


class MovingAverageReceiver(Receiver):
    """Boxcar denoiser on both half-streams, then correlation (the NR-DCSK
    design). Estimates x only (y, z are NaN)."""
    name = "ma"

    def __init__(self, beta: int, window: int):
        super().__init__(beta)
        window = int(window)
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        self.window = window

    def detect(self, rx_waveform) -> Detection:
        bits, t, x_hat, ref_raw = lin.receive_ma_with_estimate(_as_waveform(rx_waveform), self.beta,
                                                               self.window)
        return Detection(bits, t, x_hat, ref_raw)

    def __repr__(self) -> str:
        return f"MovingAverageReceiver(beta={self.beta}, window={self.window})"


class EKFReceiver(Receiver):
    """Extended Kalman filter on the known Chua ODE, both half-streams, then
    correlation (pipeline.receive_ekf_with_estimate). `R` is the
    measurement-noise variance; `for_snr` derives it from the transmitted
    power and the SNR, which is all the receiver is told about the channel."""
    name = "ekf"

    def __init__(self, beta: int, dt: float, chua_params: ChuaParams, R: float,
                 q_diag=ekf_mod.DEFAULT_Q_DIAG, substeps: int = 1):
        super().__init__(beta)
        if not (float(R) > 0):
            raise ValueError(f"R must be > 0, got {R}")
        self.dt, self.chua_params, self.R = float(dt), chua_params, float(R)
        self.q_diag, self.substeps = tuple(q_diag), int(substeps)

    @classmethod
    def for_snr(cls, beta: int, dt: float, chua_params: ChuaParams, signal_power: float, snr_db: float,
                q_diag=ekf_mod.DEFAULT_Q_DIAG, substeps: int = 1) -> "EKFReceiver":
        R = ekf_mod.measurement_noise_variance(float(signal_power), float(snr_db))
        return cls(beta, dt, chua_params, R, q_diag=q_diag, substeps=substeps)

    def detect(self, rx_waveform) -> Detection:
        # looked up on the module at call time, so a test can spy on it
        bits, t, x_hat, ref_raw = pl.receive_ekf_with_estimate(
            _as_waveform(rx_waveform), self.beta, self.dt, self.chua_params, self.R,
            q_diag=self.q_diag, substeps=self.substeps)
        return Detection(bits, t, x_hat, ref_raw)

    def __repr__(self) -> str:
        return f"EKFReceiver(beta={self.beta}, dt={self.dt}, R={self.R:.4g}, substeps={self.substeps})"


# --------------------------------------------------------------------------
# fitted on the pilot
# --------------------------------------------------------------------------

class WienerReceiver(Receiver):
    """Minimum-MSE linear FIR on both half-streams, then correlation. Build
    with fitted taps, or with `WienerReceiver.fit(...)` from a pilot.
    Estimates x only (y, z are NaN). `fit_time_s` is the fit's wall time
    (0 when built from given taps)."""
    name = "wiener"

    def __init__(self, beta: int, taps: np.ndarray, fit_time_s: float = 0.0):
        super().__init__(beta)
        self.taps = np.asarray(taps, dtype=float)
        if self.taps.ndim != 1 or len(self.taps) == 0:
            raise ValueError(f"taps must be a non-empty 1-D array, got shape {self.taps.shape}")
        self.fit_time_s = float(fit_time_s)

    @classmethod
    def fit(cls, beta: int, pilot_rx: np.ndarray, pilot_carrier: np.ndarray,
            n_taps: int = 9) -> "WienerReceiver":
        """Fit on the reference half-stream of a received pilot against the
        clean carrier it was cut from (the supervision the ESN readout gets)."""
        t0 = time.perf_counter()
        w = lin.fit_wiener_from_pilot(pilot_rx, pilot_carrier, beta, n_taps=n_taps)
        return cls(beta, w, fit_time_s=time.perf_counter() - t0)

    def detect(self, rx_waveform) -> Detection:
        bits, t, x_hat, ref_raw = lin.receive_wiener_with_estimate(_as_waveform(rx_waveform), self.beta,
                                                                   self.taps)
        return Detection(bits, t, x_hat, ref_raw)

    def __repr__(self) -> str:
        return f"WienerReceiver(beta={self.beta}, n_taps={len(self.taps)})"


class ESNReceiver(Receiver):
    """A trained reservoir + readout (standard ESN, PI-ESN or the
    noise-trained ESN -- they differ only in how the readout was trained):
    both half-streams denoised, then correlation
    (pipeline.receive_learned_with_estimate). Build from a trained pair, or
    with `ESNReceiver.train(...)` (pipeline.train_receiver); `train_info`
    holds the training diagnostics then."""
    name = "esn"

    def __init__(self, beta: int, reservoir: "esn_mod.ESNCore", head: "esn_mod.ReadoutHead",
                 train_info: dict | None = None, name: str | None = None):
        super().__init__(beta)
        self.reservoir, self.head = reservoir, head
        self.train_info = train_info
        if name is not None:
            self.name = str(name)

    @classmethod
    def train(cls, beta: int, *args, name: str | None = None, **kwargs) -> "ESNReceiver":
        """`pipeline.train_receiver(full_state_train, full_state_colloc,
        n_bits_train, beta, ...)` with this `beta`; see that function for
        the arguments."""
        args = list(args)
        if len(args) < 3:
            raise TypeError("ESNReceiver.train needs (full_state_train, full_state_colloc, n_bits_train, ...)")
        args.insert(3, beta)
        reservoir, head, info = pl.train_receiver(*args, **kwargs)
        if name is None:
            lam = float(kwargs["lambda_phys"] if "lambda_phys" in kwargs else args[8])
            if lam > 0:
                name = "piesn"
            elif int(kwargs.get("noise_aug_draws", 0) or 0) > 0:
                name = "esn_noise"
            else:
                name = "esn"
        return cls(beta, reservoir, head, train_info=info, name=name)

    def detect(self, rx_waveform) -> Detection:
        bits, t, x_hat, ref_raw = pl.receive_learned_with_estimate(_as_waveform(rx_waveform), self.beta,
                                                                   self.reservoir, self.head)
        return Detection(bits, t, x_hat, ref_raw)

    def detect_from_states(self, states_ref, states_data, ref_raw: np.ndarray,
                           pass_time_s: float = 0.0) -> Detection:
        """The same decision from PRECOMPUTED reservoir states of the two
        half-streams (`esn.run_states` with this receiver's reservoir) --
        the harness's per-cell cache runs each pass once and reuses it for
        every readout of the cell. `pass_time_s` (the measured pass time)
        is added so infer_time_s keeps meaning reservoir + readout."""
        x_hat_ref, t_ref = esn_mod.infer_from_states(self.head, states_ref)
        x_hat_data, t_data = esn_mod.infer_from_states(self.head, states_data)
        bits = dcsk.demodulate_denoised(x_hat_ref[:, 0], x_hat_data[:, 0], self.beta)
        return Detection(bits, float(pass_time_s) + t_ref + t_data, x_hat_ref, np.asarray(ref_raw))

    def __repr__(self) -> str:
        return f"ESNReceiver(name={self.name!r}, beta={self.beta}, n_reservoir={self.reservoir.n})"


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

RECEIVER_CLASSES: dict[str, type[Receiver]] = {
    "classical": ClassicalReceiver,
    "ma": MovingAverageReceiver,
    "ekf": EKFReceiver,
    "wiener": WienerReceiver,
    "esn": ESNReceiver,
    "piesn": ESNReceiver,
    "esn_noise": ESNReceiver,
}


def make_receiver(name: str, beta: int, **kwargs) -> Receiver:
    """Build a receiver by its results-CSV label; `kwargs` are the class's
    constructor arguments (e.g. ``make_receiver("ma", 40, window=5)``)."""
    if name not in RECEIVER_CLASSES:
        raise ValueError(f"unknown receiver {name!r}; known: {sorted(RECEIVER_CLASSES)}")
    cls = RECEIVER_CLASSES[name]
    if cls is ESNReceiver:
        kwargs.setdefault("name", name)
    return cls(beta, **kwargs)
