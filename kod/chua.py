"""Chua's circuit: dimensionless double-scroll ODE + fixed-step RK4 integrator.

Canonical dimensionless form (Matsumoto, Chua & Komuro 1985 for the
normalization; Chua, Komuro & Matsumoto 1986 for this equation form):

    dx/dt = alpha * (y - x - f(x))
    dy/dt = x - y + z
    dz/dt = -beta * y

    f(x) = m1*x + 0.5*(m0 - m1)*(|x+1| - |x-1|)   (piecewise-linear Chua diode)

Default parameters: alpha=15.6, beta=28, m0=-8/7, m1=-5/7. Provenance,
stated precisely because a jury will ask:

  * m0, m1 are Kennedy's (1992) op-amp realization slopes -8/7 and -5/7,
    EXACT (until 2026-10-07 they were rounded to -1.143 / -0.714, a 1e-4
    relative difference from the PoDiNN setup below and from the component
    table, which was already computed for the exact pair). NOTE the
    notation collision: some sources name the OUTER slope m0. Here m0 is
    the INNER segment (|x| < 1).
  * alpha = 15.6 with that slope pair is the family Chua's own tutorial
    sweeps (beta from 25 to 51) and that Alligood, Sauer & Yorke (1997,
    p. 421) use; beta = 28 sits inside its double-scroll band.
  * the exact pair (15.6, 28) with (-8/7, -5/7) is used, at dt = 0.01 and in
    THIS equation form, by Khosrovian, Yaguchi, Yoshimura & Matsubara (ICLR
    2025) App. F.3(e) -- one of the thesis' two core papers, which cites
    Chua (2007) for the circuit. So the point is not the repository's
    invention, and the thesis' Chua setup is directly comparable to PoDiNN's.
    What no source establishes is its historical ORIGIN: the
    Chua/Komuro/Matsumoto 1986 bifurcation map stops around alpha ~ 15, so
    the thesis cites usage, not a first appearance.
  * Instead the regime is VERIFIED numerically and the verification is a
    test (tests/test_attractor_regime.py, tests/test_chua_characterization.py).
    Historical short run (2026-10-07, exact diode slopes): one trajectory
    integrated by RK4 for 300 000 steps at dt = 0.002 (600 tau) gave
    (+0.44782, -0.00603, -4.15733) per tau and Kaplan-Yorke dimension
    2.10627 (characterize_chua.py, chua_characterization/lyapunov.csv).
    The thesis reference is the mean lambda_1 = 0.431694 +/- 0.000640
    per tau (standard error) across 64 bounded trajectories, each observed
    for 10 000 tau after transient and tangent alignment, using the
    piecewise-analytic flow and Benettin QR method (chua_verification.py,
    lyapunov_pooled.csv, Task1_Chua_Verification_Summary.pdf).
    A separate historical carrier simulation spent 39.8% / 36.2% of the
    time on the two outer segments (simulate_chua.py, 50 000 samples). The
    double-scroll band is narrow -- alpha=13 or beta=36 leaves a single
    scroll, and periodic windows sit at alpha=15.35 / 15.95 and beta=27.1-27.2 /
    28.6-30.0, within 1.6-2.9% of the point -- which is why the WP4
    parameter-mismatch sweep has to check the regime at every point, not
    only the BER.

Units: the model is DIMENSIONLESS. x = V_C1/Bp, y = V_C2/Bp, z = R*I_L/Bp and
tau = t/(R*C2) (Bp = diode breakpoint voltage). `dt` is a step in tau, not in
seconds; x, y, z are not volts/amperes. Under this normalization
alpha = C2/C1, beta = R^2*C2/L, m0 = R*Ga and m1 = R*Gb, with Ga and Gb the
inner and outer slopes of the Chua diode.

`circuit_components.py` inverts that map and reports a buildable set --
C1 = 10 nF, C2 = 156 nF (100 nF || 56 nF), L = 18 mH, R = 1.797 kohm
trimmer, Ga = -635.8 uS, Gb = -397.4 uS, Bp = 1 V -- and verifies it by
integrating the physical equations in volts and seconds. One tau is
R*C2 = 280.4 us there, which is what turns the dimensionless time axis into
a chip rate and a bit rate: 5.94 kchip/s and 74.3 bit/s at the configured
carrier_decimation = 60 (one chip = 0.6 tau; 35.7 kchip/s and 446 bit/s at
the decimation of 10 used until 2026-10-10).

NOTE PoDiNN (ICLR 2025, App. F.3(e)) normalizes differently -- R1 = 1,
alpha = 1/C, beta = 1/L -- so its state variables are the raw V_C1, V_C2 and
I_L. Same dimensionless ODE, same numbers, different physical meaning; only
the normalization above maps back to components.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class ChuaParams:
    alpha: float = 15.6
    beta: float = 28.0
    m0: float = -8 / 7
    m1: float = -5 / 7


def chua_diode(x: np.ndarray, p: ChuaParams) -> np.ndarray:
    return p.m1 * x + 0.5 * (p.m0 - p.m1) * (np.abs(x + 1.0) - np.abs(x - 1.0))


def chua_rhs(state: np.ndarray, p: ChuaParams) -> np.ndarray:
    x, y, z = state[..., 0], state[..., 1], state[..., 2]
    fx = chua_diode(x, p)
    dx = p.alpha * (y - x - fx)
    dy = x - y + z
    dz = -p.beta * y
    return np.stack([dx, dy, dz], axis=-1)


def rk4_step(state: np.ndarray, dt: float, p: ChuaParams) -> np.ndarray:
    k1 = chua_rhs(state, p)
    k2 = chua_rhs(state + 0.5 * dt * k1, p)
    k3 = chua_rhs(state + 0.5 * dt * k2, p)
    k4 = chua_rhs(state + dt * k3, p)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def residual_floor_central(s: np.ndarray, dt: float, p: ChuaParams = ChuaParams()) -> float:
    """RMS Chua residual of a CLEAN (T, 3) trajectory sampled every `dt`,
    with the time derivative taken by CENTRAL DIFFERENCES: the best any
    estimator can score under that discretization. It is O(dt^2): 0.18 at
    dt = 0.1, 1.13 at 0.27, 4.06 at 0.60 (tests/test_residual_form.py).
    The esn.py training loss in its default `residual_form="central"` scores
    the MEAN SQUARE of the same quantity, i.e. this value squared."""
    s = np.asarray(s, dtype=float)
    deriv = (s[2:] - s[:-2]) / (2 * dt)
    return float(np.sqrt(((deriv - chua_rhs(s[1:-1], p)) ** 2).sum(1).mean()))


def residual_floor_map(s: np.ndarray, dt: float, substeps: int = 16,
                       p: ChuaParams = ChuaParams()) -> float:
    """Same quantity for the ONE-STEP-MAP residual: || s_{k+1} - RK4^m(s_k,
    dt/m) || / dt, RMS over consecutive pairs. With substeps the floor is set
    by RK4 accuracy at dt/m rather than by the sample spacing, so it stays
    far below any residual an estimator will reach at every chip rate
    (1.5e-3 at dt = 0.60 with m = 16, against 4.06 for central
    differences). This is the numpy reference the torch implementation in
    esn.py is tested against."""
    s = np.asarray(s, dtype=float)
    if substeps < 1:
        raise ValueError(f"substeps must be >= 1, got {substeps}")
    state = s[:-1].copy()
    h = dt / substeps
    for _ in range(substeps):
        state = rk4_step(state, h, p)
    return float(np.sqrt((((s[1:] - state) / dt) ** 2).sum(1).mean()))


def _check_step(dt: float, n_steps: int, transient: int) -> None:
    if not (dt > 0):
        raise ValueError(f"dt must be > 0, got {dt}")
    if n_steps < 0 or transient < 0:
        raise ValueError(f"n_steps and transient must be >= 0, got {n_steps}, {transient}")


def simulate(n_steps: int, dt: float = 0.01, p: ChuaParams = ChuaParams(),
             x0: np.ndarray | None = None, transient: int = 2000) -> np.ndarray:
    """Integrate the Chua system for n_steps (after discarding a transient).

    Returns an (n_steps, 3) array of [x, y, z] states.
    """
    _check_step(dt, n_steps, transient)
    if x0 is None:
        x0 = np.array([0.7, 0.0, 0.0])
    state = np.asarray(x0, dtype=float).copy()
    if state.shape != (3,):
        raise ValueError(f"x0 must have shape (3,), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"x0 must be finite, got {state}")
    for _ in range(transient):
        state = rk4_step(state, dt, p)
    out = np.empty((n_steps, 3), dtype=float)
    for i in range(n_steps):
        state = rk4_step(state, dt, p)
        out[i] = state
    return out


def simulate_batch(n_steps: int, batch: int, dt: float = 0.01, p: ChuaParams = ChuaParams(),
                    seed: "int | np.random.SeedSequence" = 0, transient: int = 2000,
                    x0_jitter: float = 0.3, record_every: int = 1) -> np.ndarray:
    """Integrate `batch` independent Chua trajectories in parallel (vectorized
    over the batch axis -- same wall time as one trajectory since Python-loop
    overhead dominates, not array width). Independent initial conditions are
    drawn by jittering around a base point so each batch row settles onto an
    uncorrelated point of the double-scroll attractor after the transient.

    `seed` is anything `np.random.default_rng` accepts; the experiment
    harness passes `seeding.trajectory_seq(base_seed)`, the trajectory node
    of the master seed tree.

    `record_every=k` keeps only every k-th state, exactly what slicing the
    full output with [:, ::k] gives, without ever holding the full array.

    Returns an (batch, ceil(n_steps / record_every), 3) array.
    """
    _check_step(dt, n_steps, transient)
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    if record_every < 1:
        raise ValueError(f"record_every must be >= 1, got {record_every}")
    rng = np.random.default_rng(seed)
    base = np.array([0.7, 0.0, 0.0])
    state = base[None, :] + rng.uniform(-x0_jitter, x0_jitter, size=(batch, 3))
    for _ in range(transient):
        state = rk4_step(state, dt, p)
    out = np.empty((batch, -(-n_steps // record_every), 3), dtype=float)
    for i in range(n_steps):
        state = rk4_step(state, dt, p)
        if i % record_every == 0:
            out[:, i // record_every, :] = state
    return out

