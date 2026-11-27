"""Extended Kalman Filter on the KNOWN Chua ODE: the model-based, non-learned
baseline receiver ("ekf").

Purpose in the thesis ablation
------------------------------
The standard-ESN vs PI-ESN comparison separates "a physics term in the
training loss helps the learned denoiser" from "a learned denoiser helps".
Neither arm answers the question a defense committee will ask next: "if you
know the carrier's ODE exactly, why learn anything at all?" This module is
that third arm. It uses the exact Chua vector field (`chua.py`), observes
only the received scalar x = V_C1 of each half-stream, has no training data
and no channel knowledge, and feeds its state estimate to the SAME DCSK
correlator (`dcsk.demodulate_denoised`) as the learned receivers. So:

  * EKF beats the learned receivers  -> physics knowledge alone suffices
    under those conditions; the learned component is not adding anything;
  * PI-ESN beats the EKF             -> the learned component carries
    information the ODE prior lacks (the channel's FIR shape, the DCSK
    frame structure), which is exactly the case for a learned receiver.

Filter design (and why)
-----------------------
State s = (x, y, z); measurement z_k = x_k + v_k, v_k ~ N(0, R).

* Prediction: the mean is propagated with the same fixed-step RK4 map that
  `chua.simulate` uses to generate the carrier, so on a clean stream the
  model error is exactly zero and the filter isolates the noise/channel
  effect. The covariance is propagated with the ANALYTIC Jacobian of that
  RK4 map (`rk4_step_with_jacobian`): differentiating each RK4 stage with
  the chain rule gives Phi = I + dt/6 (J1 + 2 J2 + 2 J3 + J4), where J_i is
  the vector-field Jacobian at stage i times the Jacobian of that stage's
  input. This keeps the covariance propagation consistent with the mean
  propagation to the same order (an Euler linearization I + dt J would
  be inconsistent with an RK4 mean step, and at dt = 0.01 with
  alpha = 15.6 the difference is not negligible).
* The Chua diode is piecewise linear, so its slope f'(x) is m0 for |x| < 1
  and m1 outside; the Jacobian is exact within each segment and only the
  (measure-zero) breakpoints are ambiguous. f'(x) depends on |x| only,
  hence J(-s) = J(s): the covariance and gain sequences of the filter on an
  inverted stream are identical to those on the original, and since the
  vector field is odd the estimate on -u is exactly -(estimate on u).
  That is why the receiver is invariant to a sign-inverting channel
  without knowing the channel (see `pipeline.receive_ekf_with_estimate`).
* Update: scalar innovation (H = [1, 0, 0]), Joseph-form covariance update
  P = (I - K H) P (I - K H)^T + K R K^T, which stays symmetric positive
  semi-definite in floating point where the textbook (I - K H) P can lose
  definiteness after tens of thousands of steps.
* R is passed in explicitly by the caller: the harness knows the
  transmitted signal power and the cell's snr_db, so R = power / 10^(snr/10)
  is the noise variance `channel.awgn` actually adds. A tiny floor keeps
  the innovation covariance invertible for a noise-free (infinite-SNR)
  stream. Q is a small diagonal from the harness CONFIG: the model is exact
  on a clean carrier, but a strictly-zero Q would drive the gain to zero
  and make the filter ignore the measurements entirely; more importantly
  the DCSK data half-stream is NOT a continuous Chua trajectory (it is the
  carrier with a sign flip at every bit whose value differs from the
  previous one), and Q is what lets the filter re-acquire after each flip.
  A larger Q therefore trades denoising strength on the reference half for
  re-acquisition speed on the data half; the default is documented in
  run_experiment.CONFIG["ekf_q_diag"].
* Initialization at the stream start: x from the first measurement, y and
  z at 0 (the attractor is symmetric about the origin, so 0 is the prior
  mean), with a broad diagonal P0. Each half-stream is filtered as its own
  sequence from this initialization, mirroring the learned receivers whose
  reservoir restarts from the zero state on each half-stream.
* Non-finite measurements are treated as missing (prediction only), so a
  dropped sample cannot poison the estimate.

Reading the EKF's est_* columns
-------------------------------
Under AWGN the EKF's `est_mse_x` / `est_snr_gain_db` measure denoising the
same way they do for the learned receivers. Under multipath they do NOT:
the filter has no channel knowledge, so its estimate lives in the
channel's domain -- for a FIR with negative effective gain it converges to
roughly -(x, y, z), and est_mse_x against the clean carrier is then ~4 E[x^2]
even though every bit is decoded correctly (the correlator is sign-blind
and both halves are filtered alike). The pilot-trained readouts, by
contrast, learn the channel's sign/gain in the calibration phase, so their
gain rewards equalization as well as denoising. For the multipath channel
compare receivers on BER (and on the paired vs-ekf test in analysis.py),
not on est_*; the quick run illustrates this (EKF BER below classical in
every repeat, est_snr_gain_db ~ 0 dB).

Cost: the filter is a Python loop over time with 3x3 matrix products per
step. Several equal-length streams can be filtered in one batched pass
(`u` of shape (B, T)), which is how the receiver processes the reference
and data halves together -- the Python overhead per step is what
dominates, not the arithmetic.
"""
from __future__ import annotations
import time
import numpy as np

from chua import ChuaParams, chua_rhs

# Defaults documented in the module docstring; the harness overrides q_diag
# from CONFIG["ekf_q_diag"].
DEFAULT_Q_DIAG = (1e-4, 1e-4, 1e-4)
DEFAULT_P0_DIAG = (1.0, 1.0, 10.0)   # broad prior: y is small, z spans ~ +-3.6 on the attractor
R_FLOOR = 1e-12                      # keeps S = P_xx + R > 0 for a noise-free stream


def measurement_noise_variance(signal_power: float, snr_db: float) -> float:
    """Per-sample noise variance implied by an SNR: `channel.awgn` adds
    N(0, signal_power / 10^(snr_db/10)), so this is the exact R for the
    filter. Floored at R_FLOOR so an infinite SNR (noise-free stream) still
    yields a well-posed filter."""
    snr_linear = 10.0 ** (float(snr_db) / 10.0)
    if not np.isfinite(snr_linear) or snr_linear <= 0:
        return R_FLOOR
    return max(float(signal_power) / snr_linear, R_FLOOR)


def chua_diode_slope(x: np.ndarray, p: ChuaParams) -> np.ndarray:
    """f'(x) of the piecewise-linear Chua diode: m0 on the inner segment
    (|x| < 1), m1 on the outer segments. Even in x."""
    return np.where(np.abs(x) < 1.0, p.m0, p.m1)


def chua_jacobian(state: np.ndarray, p: ChuaParams) -> np.ndarray:
    """Analytic Jacobian dF/ds of the Chua vector field at `state`
    (shape (..., 3) -> (..., 3, 3)):

        [ -alpha (1 + f'(x))   alpha   0 ]
        [        1              -1     1 ]
        [        0            -beta    0 ]
    """
    state = np.asarray(state, dtype=float)
    x = state[..., 0]
    J = np.zeros(state.shape[:-1] + (3, 3), dtype=float)
    J[..., 0, 0] = -p.alpha * (1.0 + chua_diode_slope(x, p))
    J[..., 0, 1] = p.alpha
    J[..., 1, 0] = 1.0
    J[..., 1, 1] = -1.0
    J[..., 1, 2] = 1.0
    J[..., 2, 1] = -p.beta
    return J


def rk4_step_with_jacobian(state: np.ndarray, dt: float, p: ChuaParams) -> tuple[np.ndarray, np.ndarray]:
    """One RK4 step of the Chua ODE (identical arithmetic to `chua.rk4_step`)
    together with the analytic Jacobian of the step map, obtained by
    differentiating each stage with the chain rule:

        k1 = F(s)             J1 = J(s)
        k2 = F(s + dt/2 k1)   J2 = J(s + dt/2 k1) (I + dt/2 J1)
        k3 = F(s + dt/2 k2)   J3 = J(s + dt/2 k2) (I + dt/2 J2)
        k4 = F(s + dt k3)     J4 = J(s + dt k3)   (I + dt J3)
        Phi = I + dt/6 (J1 + 2 J2 + 2 J3 + J4)

    Works on a batch: state (..., 3) -> (new_state (..., 3), Phi (..., 3, 3)).
    """
    s = np.asarray(state, dtype=float)
    I = np.eye(3)
    k1 = chua_rhs(s, p)
    J1 = chua_jacobian(s, p)
    s2 = s + 0.5 * dt * k1
    k2 = chua_rhs(s2, p)
    J2 = chua_jacobian(s2, p) @ (I + 0.5 * dt * J1)
    s3 = s + 0.5 * dt * k2
    k3 = chua_rhs(s3, p)
    J3 = chua_jacobian(s3, p) @ (I + 0.5 * dt * J2)
    s4 = s + dt * k3
    k4 = chua_rhs(s4, p)
    J4 = chua_jacobian(s4, p) @ (I + dt * J3)
    new_state = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    Phi = I + (dt / 6.0) * (J1 + 2 * J2 + 2 * J3 + J4)
    return new_state, Phi


def rk4_steps_with_jacobian(state: np.ndarray, dt: float, p: ChuaParams,
                            substeps: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """`rk4_step_with_jacobian` applied `substeps` times with dt/substeps,
    the transition matrices composed (Phi = Phi_m ... Phi_1). With
    substeps = 1 it IS `rk4_step_with_jacobian`, bit for bit.

    Why (2026-10-10): the harness's prediction step is the chip period. At
    carrier_decimation = 60 that is 0.6 of Chua time, over which one RK4
    step of a system with alpha = 15.6 is a poor integrator
    (tests/test_residual_form.py: m = 1 is more than 10x worse than
    m = 16). The substeps keep the prediction's accuracy set by dt/m, as
    the one-step-map residual of esn.py does for the same reason.
    """
    m = int(substeps)
    if m < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps}")
    if m == 1:
        return rk4_step_with_jacobian(state, dt, p)
    s = np.asarray(state, dtype=float)
    h = dt / m
    s, Phi = rk4_step_with_jacobian(s, h, p)
    for _ in range(m - 1):
        s, F = rk4_step_with_jacobian(s, h, p)
        Phi = F @ Phi
    return s, Phi


def ekf_filter(u: np.ndarray, dt: float, p: ChuaParams, R: float,
               q_diag=DEFAULT_Q_DIAG, p0_diag=DEFAULT_P0_DIAG,
               x0: np.ndarray | None = None, substeps: int = 1) -> tuple[np.ndarray, dict]:
    """Run the Chua EKF over one scalar measurement stream `u` of shape (T,),
    or over a batch of B independent equal-length streams of shape (B, T)
    (each with its own state and covariance, re-initialised at its start).

    Returns (estimate, info): estimate has shape (T, 3) or (B, T, 3) and
    holds the POSTERIOR state (x_hat, y_hat, z_hat) at every sample -- the
    quantity the correlator and `esn.state_estimation_metrics` consume, so
    it lines up 1:1 with the clean carrier state the stream was cut from.
    `x0` (shape (3,) or (B, 3)) overrides the default initial state
    (first measurement, 0, 0). See the module docstring for R, Q, P0.
    `substeps`: RK4 substeps per prediction step (`rk4_steps_with_jacobian`);
    1 (the default) is the original filter.
    """
    if int(substeps) < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps}")
    u = np.asarray(u, dtype=float)
    squeeze = (u.ndim == 1)
    if squeeze:
        u = u[None, :]
    if u.ndim != 2:
        raise ValueError(f"u must have shape (T,) or (B, T), got {u.shape}")
    B, T = u.shape
    if not (dt > 0):
        raise ValueError(f"dt must be > 0, got {dt}")
    q = np.asarray(q_diag, dtype=float).reshape(-1)
    p0 = np.asarray(p0_diag, dtype=float).reshape(-1)
    if q.shape != (3,) or p0.shape != (3,):
        raise ValueError("q_diag and p0_diag must have 3 entries")
    R = max(float(R), R_FLOOR)
    Q = np.diag(q)
    I = np.eye(3)

    # --- initialization: x from the first measurement, y = z = 0 ----------
    if x0 is None:
        first = np.where(np.isfinite(u[:, 0]), u[:, 0], 0.0)
        s = np.zeros((B, 3))
        s[:, 0] = first
    else:
        s = np.array(np.broadcast_to(np.asarray(x0, dtype=float), (B, 3)), dtype=float)
    P = np.broadcast_to(np.diag(p0), (B, 3, 3)).copy()

    est = np.empty((B, T, 3))
    n_missing = 0
    t0 = time.perf_counter()
    for t in range(T):
        # step 0 is the initialization itself: the measurement was already
        # used to place x, so only the update (no prediction) is applied,
        # which lets y/z start correcting from the first sample.
        if t > 0:
            s, F = rk4_steps_with_jacobian(s, dt, p, substeps)
            P = F @ P @ np.swapaxes(F, -1, -2) + Q
        z = u[:, t]
        have = np.isfinite(z)
        if not have.all():
            n_missing += int((~have).sum())
        if have.any():
            # scalar innovation with H = [1, 0, 0]
            S = P[:, 0, 0] + R                       # (B,)
            K = P[:, :, 0] / S[:, None]              # (B, 3)
            nu = np.where(have, z - s[:, 0], 0.0)    # missing -> zero correction
            K = K * have[:, None]                    # missing -> P unchanged
            s = s + K * nu[:, None]
            I_KH = I - K[:, :, None] * I[None, 0, :][None, :, :]   # I - K e0^T
            P = I_KH @ P @ np.swapaxes(I_KH, -1, -2) + R * (K[:, :, None] * K[:, None, :])
            P = 0.5 * (P + np.swapaxes(P, -1, -2))
        est[:, t, :] = s
    filter_time = time.perf_counter() - t0

    info = {"n_steps": int(T), "n_streams": int(B), "R": R, "q_diag": [float(v) for v in q],
            "p0_diag": [float(v) for v in p0], "n_missing": int(n_missing),
            "filter_time_s": filter_time}
    return (est[0] if squeeze else est), info
