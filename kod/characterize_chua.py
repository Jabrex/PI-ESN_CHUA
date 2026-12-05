"""Characterize the Chua attractor: equilibria, Lyapunov spectrum, RK4
step-size convergence and a bifurcation diagram. Everything lands in CSVs.

    python characterize_chua.py                       # all four, default grids
    python characterize_chua.py --skip bifurcation    # the cheap three
    python characterize_chua.py --outdir chua_out

Outputs (in --outdir):
    equilibria.csv          the three fixed points, their Jacobian
                            eigenvalues and the resulting stability type
    lyapunov.csv            the three Lyapunov exponents, their sum, the
                            Kaplan-Yorke dimension
    rk4_convergence.csv     error vs step size, and the fitted order
    bifurcation_alpha.csv   local maxima of x over an alpha sweep, each row
                            labelled with its regime (stable equilibrium /
                            periodic / chaotic), its scroll count and the
                            largest Lyapunov exponent of that column
    bifurcation_beta.csv    ... and over a beta sweep
    bifurcation.png         both sweeps side by side -- the screen overview
    bifurcation_alpha.*     ONE sweep per file, sized and typeset for a
    bifurcation_beta.*      thesis/paper column (png + pdf by default)
"""
from __future__ import annotations
import argparse
import inspect
import math
import os

import numpy as np

import chua
import provenance as pv

DEFAULT_PARAMS = chua.ChuaParams()
# Where every Lyapunov / bifurcation integration starts (before its transient)
# and the two RK4 convergence spans; the manifest records them from here.
TRAJECTORY_X0 = (0.7, 0.0, 0.0)
RK4_SPANS = (("smooth", 0.20, (1.60, 0.05, -1.80)),     # stays inside one linear segment
             ("crossing", 1.00, (0.70, 0.00, 0.00)))    # crosses a diode breakpoint


# --------------------------------------------------------------------------
# equilibria and their stability
# --------------------------------------------------------------------------

def equilibria(p: chua.ChuaParams) -> np.ndarray:
    """The three fixed points of the dimensionless Chua system.

    dz/dt = -beta*y = 0 gives y = 0 at every equilibrium. dy/dt = x - y + z
    then gives z = -x, and dx/dt = alpha*(y - x - f(x)) gives x + f(x) = 0.

    On the inner segment f(x) = m0*x, so x(1 + m0) = 0 and, since m0 != -1,
    x = 0: the origin. On the outer segments f(x) = m1*x + (m0 - m1)*sign(x),
    so x = (m1 - m0)/(1 + m1) * sign(x) -- the pair P+ and P-, which are
    genuine equilibria only when |x| > 1.
    """
    x_outer = (p.m1 - p.m0) / (1.0 + p.m1)
    return np.array([[0.0, 0.0, 0.0],
                     [x_outer, 0.0, -x_outer],
                     [-x_outer, 0.0, x_outer]])


def jacobian(state: np.ndarray, p: chua.ChuaParams) -> np.ndarray:
    """Analytic Jacobian. f'(x) = m0 inside |x| < 1, m1 outside; the two
    breakpoints are corners where the derivative is undefined, and no
    equilibrium sits on one for the parameters used here."""
    x = float(state[0])
    slope = p.m0 if abs(x) < 1.0 else p.m1
    return np.array([
        [-p.alpha * (1.0 + slope), p.alpha, 0.0],
        [1.0, -1.0, 1.0],
        [0.0, -p.beta, 0.0],
    ])


def _stability_label(ev: np.ndarray) -> str:
    """Name the fixed point from the signs of its eigenvalues' real parts.

    A saddle-focus -- one real eigenvalue of one sign and a complex pair of
    the other -- is what Shilnikov's criterion needs, and it is why the
    double scroll exists at all: the trajectory spirals out along the unstable
    plane of one outer equilibrium and is reinjected along the stable
    direction, then handed to the other one."""
    re = ev.real
    n_pos, n_neg = int((re > 1e-9).sum()), int((re < -1e-9).sum())
    complex_pair = bool(np.any(np.abs(ev.imag) > 1e-9))
    if n_pos and n_neg:
        kind = "saddle-focus" if complex_pair else "saddle"
        return f"{kind} ({n_pos} unstable, {n_neg} stable)"
    if n_pos == 3:
        return "unstable focus/node" if complex_pair else "unstable node"
    if n_neg == 3:
        return "stable focus/node" if complex_pair else "stable node"
    return "non-hyperbolic"


def equilibrium_table(p: chua.ChuaParams) -> list[dict]:
    rows = []
    for name, eq in zip(("origin", "P+", "P-"), equilibria(p)):
        ev = np.linalg.eigvals(jacobian(eq, p))
        ev = ev[np.argsort(-ev.real)]
        row = {"name": name, "x": eq[0], "y": eq[1], "z": eq[2],
               "on_outer_segment": bool(abs(eq[0]) > 1.0),
               "stability": _stability_label(ev)}
        for i, v in enumerate(ev, start=1):
            row[f"eig{i}_re"] = float(v.real)
            row[f"eig{i}_im"] = float(v.imag)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Lyapunov spectrum
# --------------------------------------------------------------------------

def lyapunov_spectrum(p: chua.ChuaParams, dt: float = 0.002, n_steps: int = 300_000,
                      transient: int = 20_000, renorm_every: int = 10) -> np.ndarray:
    """Benettin's algorithm: evolve three tangent vectors alongside the
    trajectory and Gram-Schmidt them periodically, accumulating the log of
    each growth factor.

    The tangent flow is integrated with the same RK4 step as the state, using
    the analytic Jacobian. Chua's f(x) is piecewise linear, so the Jacobian
    is piecewise constant and the only approximation is at the two
    breakpoints, which the trajectory crosses transversally.
    """
    state = chua.simulate(n_steps=1, dt=dt, p=p, transient=transient, x0=np.array(TRAJECTORY_X0))[0]
    Q = np.eye(3)
    totals = np.zeros(3)
    n_renorm = 0

    def rhs_tangent(s, V):
        return jacobian(s, p) @ V

    for step in range(n_steps):
        # RK4 on the coupled (state, tangent) system
        k1s, k1v = chua.chua_rhs(state[None, :], p)[0], rhs_tangent(state, Q)
        s2, v2 = state + 0.5 * dt * k1s, Q + 0.5 * dt * k1v
        k2s, k2v = chua.chua_rhs(s2[None, :], p)[0], rhs_tangent(s2, v2)
        s3, v3 = state + 0.5 * dt * k2s, Q + 0.5 * dt * k2v
        k3s, k3v = chua.chua_rhs(s3[None, :], p)[0], rhs_tangent(s3, v3)
        s4, v4 = state + dt * k3s, Q + dt * k3v
        k4s, k4v = chua.chua_rhs(s4[None, :], p)[0], rhs_tangent(s4, v4)
        state = state + (dt / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s)
        Q = Q + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)

        if (step + 1) % renorm_every == 0:
            Q, R = np.linalg.qr(Q)
            d = np.diag(R)
            Q = Q * np.sign(d)           # keep the orientation fixed
            totals += np.log(np.abs(d))
            n_renorm += 1

    return totals / (n_renorm * renorm_every * dt)


def kaplan_yorke(exps: np.ndarray) -> float:
    """D_KY = j + (sum of the first j exponents) / |lambda_{j+1}|, where j is
    the largest index whose partial sum is still non-negative."""
    e = np.sort(exps)[::-1]
    total = 0.0
    for j, lam in enumerate(e):
        if total + lam < 0:
            return j + total / abs(lam) if j else 0.0
        total += lam
    return float(len(e))


# --------------------------------------------------------------------------
# RK4 step-size convergence
# --------------------------------------------------------------------------

def _crosses_breakpoint(x0, t_end: float, p: chua.ChuaParams, dt: float = 1e-5) -> bool:
    """Does |x| cross 1 anywhere in the span? That is where f(x) has a corner."""
    s = np.asarray(x0, dtype=float)
    inside = abs(s[0]) < 1.0
    for _ in range(int(round(t_end / dt))):
        s = chua.rk4_step(s, dt, p)
        if (abs(s[0]) < 1.0) != inside:
            return True
    return False


def rk4_convergence(p: chua.ChuaParams, t_end: float = 1.0,
                    steps: tuple[float, ...] = (0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125),
                    x0=(0.7, 0.0, 0.0), label: str = "") -> list[dict]:
    """Integrate a FIXED time span at several step sizes and compare each to a
    reference run at one sixteenth of the smallest step.

    A short span is the point: the system is chaotic, so over long horizons
    every step size diverges from every other no matter how accurate the
    integrator. What is testable is the LOCAL order, and RK4's is 4 -- the
    error should fall by ~16x per halving.

    It only does so where the vector field is SMOOTH. Chua's f(x) is
    piecewise linear with corners at x = +-1, and a Runge-Kutta step that
    straddles a corner evaluates stages on both sides of it, which destroys
    the cancellation the order-4 estimate depends on. Across a breakpoint the
    observed order becomes ERRATIC instead of settling at 4, because the error
    depends on where the corner happens to fall inside a step: measured
    2026-10-07, 1.78 / 1.45 / 2.08 / 0.75 / 3.40 for dt = 0.02 ... 0.00125
    (an earlier version said "roughly 1-2 however small the step is"; the
    3.40 contradicts that). That
    is a property of the system, not a bug, and it has two consequences the
    thesis has to live with: the trajectory is less accurate than the nominal
    order suggests near a crossing, and the same corners bound how well any
    finite-difference ODE residual (`esn.physics_residual`) or EKF prediction
    step can do there. Hence both spans are reported.
    """
    def integrate(dt):
        n = int(round(t_end / dt))
        s = np.asarray(x0, dtype=float)
        for _ in range(n):
            s = chua.rk4_step(s, dt, p)
        return s

    crossing = _crosses_breakpoint(x0, t_end, p)
    ref = integrate(min(steps) / 16.0)
    rows, prev = [], None
    for dt in sorted(steps, reverse=True):
        err = float(np.linalg.norm(integrate(dt) - ref))
        order = float(np.log2(prev / err)) if prev and err > 0 else float("nan")
        rows.append({"span": label, "x0_x": float(x0[0]), "t_end": t_end,
                     "crosses_breakpoint": crossing, "dt": dt, "abs_error": err,
                     "error_per_unit": err / t_end, "observed_order": order})
        prev = err
    return rows


# --------------------------------------------------------------------------
# bifurcation diagram
# --------------------------------------------------------------------------

def _rhs_vec(state: np.ndarray, alpha: np.ndarray, beta: np.ndarray,
             m0: float, m1: float) -> np.ndarray:
    """Chua's vector field for a whole PARAMETER SWEEP at once.

    `state` is (n_params, 3) and `alpha` / `beta` are (n_params,), so one
    call advances every parameter value in the sweep. Running the sweep as a
    Python loop over `chua.simulate` costs tens of millions of scalar RK4
    steps; batching over the parameter axis makes it one vectorized pass and
    turns half an hour into seconds. The arithmetic is identical to
    `chua.chua_rhs` -- tests/test_chua_characterization.py asserts that.
    """
    x, y, z = state[:, 0], state[:, 1], state[:, 2]
    fx = m1 * x + 0.5 * (m0 - m1) * (np.abs(x + 1.0) - np.abs(x - 1.0))
    return np.stack([alpha * (y - x - fx), x - y + z, -beta * y], axis=1)


def _jac_apply_vec(state: np.ndarray, tangent: np.ndarray, alpha: np.ndarray,
                   beta: np.ndarray, m0: float, m1: float) -> np.ndarray:
    """J(state) @ tangent, for a whole parameter sweep at once.

    f(x) is piecewise linear, so the Jacobian is piecewise CONSTANT: the only
    state dependence is which slope applies, m0 inside |x| < 1 and m1
    outside. That makes the tangent flow as cheap as the state flow.
    """
    x = state[:, 0]
    slope = np.where(np.abs(x) < 1.0, m0, m1)
    v0, v1, v2 = tangent[:, 0], tangent[:, 1], tangent[:, 2]
    return np.stack([-alpha * (1.0 + slope) * v0 + alpha * v1,
                     v0 - v1 + v2,
                     -beta * v1], axis=1)


def _rk4_vec_with_tangent(state, tangent, alpha, beta, m0, m1, dt):
    """One RK4 step of the coupled (state, tangent) system."""
    k1s = _rhs_vec(state, alpha, beta, m0, m1)
    k1v = _jac_apply_vec(state, tangent, alpha, beta, m0, m1)
    s2, v2 = state + 0.5 * dt * k1s, tangent + 0.5 * dt * k1v
    k2s = _rhs_vec(s2, alpha, beta, m0, m1)
    k2v = _jac_apply_vec(s2, v2, alpha, beta, m0, m1)
    s3, v3 = state + 0.5 * dt * k2s, tangent + 0.5 * dt * k2v
    k3s = _rhs_vec(s3, alpha, beta, m0, m1)
    k3v = _jac_apply_vec(s3, v3, alpha, beta, m0, m1)
    s4, v4 = state + dt * k3s, tangent + dt * k3v
    k4s = _rhs_vec(s4, alpha, beta, m0, m1)
    k4v = _jac_apply_vec(s4, v4, alpha, beta, m0, m1)
    return (state + (dt / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s),
            tangent + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v))


def contraction_ratio(x: np.ndarray) -> float:
    """std(second half of the window) / std(first half).

    ~1 for a limit cycle or a chaotic orbit, which hold their amplitude;
    well below 1 while a trajectory is still spiralling into a fixed point.
    Scale-free, so it needs no assumption about how small "settled" is --
    which is what lets it work right up to the Hopf bifurcation, where both
    the residual amplitude and the Lyapunov exponent go to zero together.
    Returns +inf when the first half is already numerically constant.
    """
    half = len(x) // 2
    if half < 2:
        return float("inf")
    s1 = float(np.std(x[:half]))
    s2 = float(np.std(x[half:]))
    return float("inf") if s1 <= 0.0 else s2 / s1


def classify_regime(x: np.ndarray, lle: float) -> tuple[str, int]:
    """What kind of attractor is this, and how many scrolls does it have?

    The two questions are INDEPENDENT and the diagram used to conflate them:
    anything that failed to visit both lobes was labelled "single scroll",
    which is wrong twice over.

      * Below the Hopf bifurcation of the outer equilibria (alpha = 10.093 at
        beta = 28, where the real part of P+'s complex eigenvalue pair
        crosses zero; "~10.06" here until 2026-10-17 was not that root
        [2026-10-17, K4]) the trajectory settles onto the stable fixed
        point P+.
        That is not a scroll of any number -- it is an equilibrium, and
        `equilibrium_table` predicts it: at alpha = 8.2 the largest
        eigenvalue real part at P+ is -0.133.
      * Visiting both lobes does not establish chaos either. Chua's circuit
        has periodic windows inside the double-scroll region (Chua 2007), and
        a period-n orbit can straddle both lobes. Only the Lyapunov exponent
        settles that.

    TWO tests answer the first question, and both are needed, because the
    stable branch becomes arbitrarily weakly attracting as the Hopf
    bifurcation is approached (the eigenvalue real part passes through zero)
    and neither test survives that limit alone:

    1. Has it settled? Measured on the last `FIXED_POINT_TAIL` of the window,
       not on all of it. At alpha = 9.5 the eigenvalue real part is -0.0406
       (exact slopes; -0.0405 with the rounded ones until 2026-10-17, K4),
       a decay time of 25 tau, so the ringdown is still visible at the start
       of the window and inflates the overall std above the threshold while
       the tail is already at 1e-13. This test fails once the decay time
       approaches the window length.
    2. Is the amplitude still contracting? A limit cycle holds its amplitude;
       a spiral into a fixed point loses it geometrically. Comparing the
       standard deviation of the second half of the window against the first
       needs no threshold on how SMALL anything is, only that it is
       shrinking, so it keeps working exactly where test 1 fades out. At
       alpha = 10.0 (eigenvalue -0.0063, decay time 159 tau against a 600-tau
       window; -0.0062 / 162 tau with the rounded slopes until 2026-10-17, K4) this is the only one of the two that fires.

    NOT a test: "the largest Lyapunov exponent is strictly negative". It is
    true in theory -- a limit cycle has exactly one zero exponent, along the
    flow -- but a finite-length Benettin estimate on a limit cycle with a
    strongly contracting transverse direction comes out slightly negative,
    and using it as a rule labels periodic orbits as equilibria. With the
    exact slopes (2026-10-07 sweep, chua_characterization/bifurcation_alpha.csv)
    that happens e.g. at alpha = 13.05 on the single-lobe periodic branch
    (exponent -0.0068, tail_std 0.65) and at alpha = 15.95, a two-lobe
    window inside the double-scroll band (-0.0367, tail_std 1.44), both with
    no contraction at all (tests/test_chua_characterization.py pins them).
    [2026-10-17, K4: the example used to be the rounded-slope sweep of
    2026-09-22, where the rule mislabelled alpha = 14.10 and 16.90
    (-0.021 / -0.028, tail_std 0.65 / 1.42); with the exact slopes those
    columns read +0.0045 / +0.0029.] An oscillation holding an amplitude of
    1.4 is not at a fixed point whatever the exponent estimate says, so the
    amplitude tests decide and the exponent is used only to separate
    chaotic from periodic.

    Returns (regime, n_scrolls) with regime in
    {"fixed_point", "periodic", "chaotic"} and n_scrolls in {0, 1, 2}.
    """
    tail = x[-max(1, int(len(x) * FIXED_POINT_TAIL)):]
    if float(np.std(tail)) < FIXED_POINT_TOL:          # (1) settled
        return "fixed_point", 0
    if contraction_ratio(x) < CONTRACTION_RATIO:       # (2) still decaying
        return "fixed_point", 0
    pos, neg = float((x > 1).mean()), float((x < -1).mean())
    scrolls = 2 if min(pos, neg) > 0.05 else 1
    return ("chaotic" if lle > LYAPUNOV_TOL else "periodic"), scrolls


def _rk4_vec(state, alpha, beta, m0, m1, dt):
    k1 = _rhs_vec(state, alpha, beta, m0, m1)
    k2 = _rhs_vec(state + 0.5 * dt * k1, alpha, beta, m0, m1)
    k3 = _rhs_vec(state + 0.5 * dt * k2, alpha, beta, m0, m1)
    k4 = _rhs_vec(state + dt * k3, alpha, beta, m0, m1)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


DIVERGENCE_BOUND = 20.0   # the attractor lives inside |x| < 2.5
FIXED_POINT_TOL = 1e-6    # std of x over the window TAIL, below which it has settled
FIXED_POINT_TAIL = 0.25   # fraction of the window used for that test
LYAPUNOV_TOL = 0.02       # largest exponent above this counts as chaotic
CONTRACTION_RATIO = 0.5   # std(2nd half)/std(1st half) below this = still decaying


def bifurcation(param: str, values: np.ndarray, base: chua.ChuaParams,
                dt: float = 0.005, n_steps: int = 120_000, transient: int = 40_000,
                max_points: int = 220, renorm_every: int = 10
                ) -> tuple[list[dict], list[float]]:
    """Local maxima of x(t) after the transient, one column per parameter
    value, each labelled with the REGIME it belongs to.

    A periodic orbit contributes a few distinct maxima and a chaotic one a
    smear, which is what makes the bands visible -- but the maxima alone
    cannot name the attractor, so every column also carries its largest
    Lyapunov exponent and a `regime` from `classify_regime`. The earlier
    version called everything that failed to visit both lobes a "single
    scroll", which mislabelled two different things: the stable-equilibrium
    region below the Hopf bifurcation (alpha < 10.093 at beta = 28 ["~10.06"
    until 2026-10-17, K4], where the
    trajectory settles on P+ and there is no scroll at all) and the periodic
    windows, where a closed orbit can straddle both lobes without being
    chaotic (Chua 2007).

    The exponent is computed in the same pass: one tangent vector per
    parameter column, renormalized every `renorm_every` steps (Benettin).
    Chua's Jacobian is piecewise constant, so this roughly doubles the cost
    of a sweep that was already one vectorized pass.

    Every parameter value is integrated simultaneously (`_rhs_vec`), from a
    common initial condition. Sweeps like this can be hysteretic -- a
    coexisting attractor would be reached from a different start -- so this
    is one branch of the diagram, not a claim about all of them.

    Outside the bounded region the Chua system has no attractor and the
    trajectory runs away (|x| reaching 1e160 and beyond before overflowing).
    Such a column has no local maxima worth plotting and, left in, its scale
    flattens the entire diagram, so diverged values are dropped from the rows
    and returned separately.

    Returns (rows, diverged_values).
    """
    if param not in ("alpha", "beta"):
        raise ValueError(f"param must be 'alpha' or 'beta', got {param!r}")
    n = len(values)
    alpha = np.full(n, base.alpha) if param == "beta" else np.asarray(values, dtype=float)
    beta = np.full(n, base.beta) if param == "alpha" else np.asarray(values, dtype=float)

    state = np.tile(np.array(TRAJECTORY_X0), (n, 1))
    for _ in range(transient):
        state = _rk4_vec(state, alpha, beta, base.m0, base.m1, dt)

    d0 = 1e-8
    tangent = np.tile(np.array([d0, 0.0, 0.0]), (n, 1))
    log_growth = np.zeros(n)
    n_renorm = 0
    xs = np.empty((n_steps, n))
    for i in range(n_steps):
        state, tangent = _rk4_vec_with_tangent(
            state, tangent, alpha, beta, base.m0, base.m1, dt)
        xs[i] = state[:, 0]
        if (i + 1) % renorm_every == 0:
            norm = np.linalg.norm(tangent, axis=1)
            ok = np.isfinite(norm) & (norm > 0)
            log_growth[ok] += np.log(norm[ok] / d0)
            tangent[ok] *= (d0 / norm[ok])[:, None]
            tangent[~ok] = np.array([d0, 0.0, 0.0])
            n_renorm += 1
    lles = log_growth / max(n_renorm * renorm_every * dt, 1e-30)

    rows, diverged = [], []
    for j, v in enumerate(values):
        x = xs[:, j]
        if not np.all(np.isfinite(x)) or np.abs(x).max() > DIVERGENCE_BOUND:
            diverged.append(float(v))
            continue
        lle = float(lles[j]) if np.isfinite(lles[j]) else float("nan")
        regime, scrolls = classify_regime(x, lle)
        pos, neg = float((x > 1).mean()), float((x < -1).mean())
        tail = x[-max(1, int(len(x) * FIXED_POINT_TAIL)):]
        common = {param: float(v), "regime": regime, "n_scrolls": scrolls,
                  "lyapunov_max": lle,
                  # the evidence behind the label, so a reader can audit it
                  "tail_std": float(np.std(tail)),
                  "contraction_ratio": contraction_ratio(x),
                  "frac_upper_scroll": pos, "frac_lower_scroll": neg}
        if regime == "fixed_point":
            # no oscillation, hence no local maxima: report the equilibrium
            # itself so the branch is visible on the diagram. Averaged over
            # the settled TAIL -- the mean of the whole window still carries
            # the ringdown when the equilibrium is weakly attracting.
            rows.append({**common, "x_max": float(np.mean(tail))})
            continue
        peak = (x[1:-1] > x[:-2]) & (x[1:-1] > x[2:])
        peaks = x[1:-1][peak]
        if len(peaks) > max_points:             # keep the CSV bounded
            peaks = peaks[np.linspace(0, len(peaks) - 1, max_points).astype(int)]
        for pk in peaks:
            rows.append({**common, "x_max": float(pk)})
    return rows, diverged


def regime_at_value(rows: list[dict], key: str, value: float) -> tuple[str, int] | None:
    """(regime, n_scrolls) of the swept column at `value`, matched with a
    tolerance: np.linspace(8, 20, 241) yields 15.600000000000001, and an exact
    lookup silently dropped the thesis-point line for alpha from the summary."""
    return next(((r["regime"], int(r["n_scrolls"])) for r in rows
                 if math.isclose(float(r[key]), value, rel_tol=0.0, abs_tol=1e-9)), None)


def regime_runs(rows: list[dict], key: str, diverged=()) -> list[tuple[str, int, float, float, int]]:
    """Contiguous runs of one label along the swept parameter, as
    (regime, n_scrolls, first value, last value, number of values); diverged
    values are ("diverged", 0) in place.

    One [min, max] per regime -- what the summary printed until 2026-10-07 --
    merges interleaved runs: a lone periodic value at beta = 32.80 inside a
    chaotic single-scroll stretch read as "periodic [32.80, 40.00]", and the
    notes repeated it as "beta > 32.80 is periodic"."""
    label: dict[float, tuple[str, int]] = {}
    for r in rows:
        label.setdefault(float(r[key]), (r["regime"], int(r["n_scrolls"])))
    for v in diverged:
        label.setdefault(float(v), ("diverged", 0))
    runs: list[tuple[str, int, float, float, int]] = []
    for v in sorted(label):
        regime, n = label[v]
        if runs and runs[-1][:2] == (regime, n):
            runs[-1] = (regime, n, runs[-1][2], v, runs[-1][4] + 1)
        else:
            runs.append((regime, n, v, v, 1))
    return runs


# --------------------------------------------------------------------------

def _write_csv(path: str, rows: list[dict]) -> None:
    import csv
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, float) else v) for k, v in r.items()})


# (regime, n_scrolls) -> (colour, legend label). Four classes, not two: the
# old figure coloured only by scroll count and so labelled the stable-
# equilibrium branch "single scroll".
REGIME_STYLE = {
    ("fixed_point", 0): ("#2c8c3c", "stable equilibrium"),
    ("periodic", 1): ("#e08a1e", "periodic, 1 lobe"),
    ("periodic", 2): ("#8e44ad", "periodic, 2 lobes"),
    ("chaotic", 1): ("#9aa5ad", "chaotic, single scroll"),
    ("chaotic", 2): ("#1f5c8b", "chaotic, double scroll"),
}


def _draw_bifurcation_pair(ax, ax_l, rows: list[dict], key: str, base: chua.ChuaParams,
                           point_size: float, font: float) -> None:
    """Draw one parameter's diagram (ax) and its Lyapunov trace (ax_l).

    Factored out so the same panels can be rendered both into the combined
    overview and into a standalone, publication-sized figure -- the combined
    one is unreadable once it is scaled to a column width.
    """
    v = np.array([r[key] for r in rows])
    xm = np.array([r["x_max"] for r in rows])
    cls = [(r["regime"], r["n_scrolls"]) for r in rows]
    for kind, (colour, label) in REGIME_STYLE.items():
        m = np.array([c == kind for c in cls])
        if not m.any():
            continue
        ax.scatter(v[m], xm[m], s=point_size, alpha=0.5, color=colour, label=label)
    ax.axvline(getattr(base, key), color="#c0392b", lw=1.2, ls="--",
               label=rf"thesis: $\{key} = {getattr(base, key)}$")
    ax.set_ylabel("local maxima of $x$", fontsize=font)
    # "best" rather than a fixed corner: the empty quadrant moves between the
    # two sweeps, and a legend parked on top of the scatter hides exactly the
    # periodic windows the figure exists to show
    ax.legend(loc="best", fontsize=font - 2, markerscale=6.0 / point_size,
              framealpha=0.92, borderpad=0.4, labelspacing=0.3)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=font - 1)

    first = {}
    for r in rows:
        first.setdefault(r[key], r["lyapunov_max"])
    pv = np.array(sorted(first))
    pl = np.array([first[k] for k in pv])
    ax_l.axhline(0.0, color="#888", lw=0.8)
    ax_l.axhline(LYAPUNOV_TOL, color="#c0392b", lw=0.8, ls=":",
                 label=f"chaos threshold {LYAPUNOV_TOL}")
    ax_l.plot(pv, pl, lw=1.0, color="#333")
    ax_l.axvline(getattr(base, key), color="#c0392b", lw=1.2, ls="--")
    ax_l.set_xlabel(rf"$\{key}$", fontsize=font)
    ax_l.set_ylabel("largest Lyapunov\nexponent", fontsize=font - 1)
    ax_l.legend(loc="lower right", fontsize=font - 2, framealpha=0.92)
    ax_l.grid(alpha=0.2)
    ax_l.tick_params(labelsize=font - 1)


def _plot_bifurcation(outdir: str, rows_a: list[dict], rows_b: list[dict],
                      base: chua.ChuaParams, dpi: int = 200,
                      formats: tuple[str, ...] = ("png", "pdf")) -> list[str]:
    """Write one combined overview plus a STANDALONE figure per parameter.

    The combined 2x2 is for reading on screen. A thesis or a paper places
    one figure per column, so `bifurcation_alpha.*` and `bifurcation_beta.*`
    are sized for that (7 x 5.5 in, larger type, bigger markers) and are
    written in vector form as well -- a scatter of this density loses its
    fine structure the moment a raster is downscaled.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    sweeps = ((rows_a, "alpha", rf"$\beta = {base.beta}$"),
              (rows_b, "beta", rf"$\alpha = {base.alpha}$"))

    # combined overview (screen)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9),
                             gridspec_kw={"height_ratios": [3, 1]})
    for col, (rows, key, held) in enumerate(sweeps):
        _draw_bifurcation_pair(axes[0, col], axes[1, col], rows, key, base,
                               point_size=0.5, font=10)
        axes[0, col].set_title(rf"Bifurcation in $\{key}$   ({held})", fontsize=12)
    fig.tight_layout()
    out = os.path.join(outdir, "bifurcation.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    written.append(out)

    # one standalone figure per parameter (print)
    for rows, key, held in sweeps:
        fig, (ax, ax_l) = plt.subplots(
            2, 1, figsize=(7.0, 5.5), sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})
        _draw_bifurcation_pair(ax, ax_l, rows, key, base, point_size=1.2, font=11)
        ax.set_title(rf"Bifurcation diagram in $\{key}$   ({held})", fontsize=12)
        fig.tight_layout()
        for ext in formats:
            path = os.path.join(outdir, f"bifurcation_{key}.{ext}")
            fig.savefig(path, dpi=dpi)
            written.append(path)
        plt.close(fig)
    return written


def planned_outputs(outdir: str, skip=(), formats=("png", "pdf")) -> list[str]:
    """Every path main() writes into `outdir` for these --skip / --formats,
    its manifest included (step 18, 2026-10-17: main refuses to start when
    one of them exists)."""
    names = [name for step, name in (("equilibria", "equilibria.csv"), ("lyapunov", "lyapunov.csv"),
                                     ("rk4", "rk4_convergence.csv")) if step not in skip]
    if "bifurcation" not in skip:
        names += ["bifurcation_alpha.csv", "bifurcation_beta.csv", "bifurcation.png",
                  *(f"bifurcation_{key}.{ext}" for key in ("alpha", "beta") for ext in formats)]
    return [os.path.join(outdir, n) for n in names + ["characterize_chua.manifest.json"]]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default="chua_characterization")
    ap.add_argument("--alpha", type=float, default=DEFAULT_PARAMS.alpha)
    ap.add_argument("--beta", type=float, default=DEFAULT_PARAMS.beta)
    ap.add_argument("--m0", type=float, default=DEFAULT_PARAMS.m0)
    ap.add_argument("--m1", type=float, default=DEFAULT_PARAMS.m1)
    # The documented regime boundaries (alpha step 0.05, beta step 0.1) come
    # from this grid; a coarser default once silently halved the resolution
    # of a regeneration (2026-10-07), so the bare command now reproduces it.
    ap.add_argument("--alpha-range", type=float, nargs=3, default=[8.0, 20.0, 241],
                    metavar=("LO", "HI", "N"))
    ap.add_argument("--beta-range", type=float, nargs=3, default=[14.0, 40.0, 261],
                    metavar=("LO", "HI", "N"))
    ap.add_argument("--lyap-steps", type=int, default=300_000)
    ap.add_argument("--dpi", type=int, default=200,
                    help="raster resolution of the standalone figures")
    ap.add_argument("--formats", nargs="*", default=["png", "pdf"],
                    help="file types for the standalone figures (pdf/svg keep the "
                         "scatter sharp at any size)")
    ap.add_argument("--skip", nargs="*", default=[],
                    choices=["equilibria", "lyapunov", "rk4", "bifurcation"])
    args = ap.parse_args(argv)
    args.outdir = pv.results_path(args.outdir, __file__)
    # [2026-10-17, step 18 (D3)] the files this run writes must not exist in --outdir.
    # Not analysis.py's "non-empty --outdir" rule: the README recipe redirects
    # stdout into chua_characterization/characterize_chua.log, which the shell
    # creates before this runs, and circuit_components.py writes its CSV into
    # the same folder. The default folder holds the frozen WP2 files.
    pv.refuse_existing_output(*planned_outputs(args.outdir, args.skip, args.formats),
                              what="--outdir", script="characterize_chua")

    os.makedirs(args.outdir, exist_ok=True)
    p = chua.ChuaParams(alpha=args.alpha, beta=args.beta, m0=args.m0, m1=args.m1)
    print(f"parameters: alpha={p.alpha} beta={p.beta} m0={p.m0} m1={p.m1}\n")
    outputs: list[str] = []

    if "equilibria" not in args.skip:
        rows = equilibrium_table(p)
        _write_csv(os.path.join(args.outdir, "equilibria.csv"), rows)
        outputs.append("equilibria.csv")
        print("--- equilibria ---")
        for r in rows:
            ev = "  ".join(
                f"{r[f'eig{i}_re']:+.4f}{r[f'eig{i}_im']:+.4f}j" for i in (1, 2, 3))
            print(f"  {r['name']:>6}  ({r['x']:+.4f}, {r['y']:+.4f}, {r['z']:+.4f})  "
                  f"{r['stability']}")
            print(f"          eigenvalues: {ev}")
        print()

    if "lyapunov" not in args.skip:
        exps = lyapunov_spectrum(p, n_steps=args.lyap_steps)
        d_ky = kaplan_yorke(exps)
        row = {"lambda1": exps[0], "lambda2": exps[1], "lambda3": exps[2],
               "sum": float(exps.sum()), "kaplan_yorke_dimension": d_ky,
               "n_steps": args.lyap_steps}
        _write_csv(os.path.join(args.outdir, "lyapunov.csv"), [row])
        outputs.append("lyapunov.csv")
        print("--- Lyapunov spectrum (per unit of tau) ---")
        print(f"  lambda = ({exps[0]:+.4f}, {exps[1]:+.4f}, {exps[2]:+.4f})   "
              f"sum = {exps.sum():+.4f}")
        print(f"  Kaplan-Yorke dimension = {d_ky:.4f}")
        print("  (one positive, one near zero along the flow, one strongly negative:")
        print("   the signature of a dissipative chaotic flow)\n")

    if "rk4" not in args.skip:
        # A span that stays inside one linear segment, and one that crosses a
        # diode breakpoint. RK4 is order 4 only on the first.
        rows = [r for label, t_end, x0 in RK4_SPANS
                for r in rk4_convergence(p, t_end=t_end, x0=x0, label=label)]
        _write_csv(os.path.join(args.outdir, "rk4_convergence.csv"), rows)
        outputs.append("rk4_convergence.csv")
        print("--- RK4 step-size convergence ---")
        for label in ("smooth", "crossing"):
            sub = [r for r in rows if r["span"] == label]
            if not sub:
                continue
            note = ("crosses a diode breakpoint" if sub[0]["crosses_breakpoint"]
                    else "stays inside one linear segment")
            print(f"  [{label}] t_end={sub[0]['t_end']}, x0_x={sub[0]['x0_x']}  ({note})")
            print(f"  {'dt':>9} {'|error|':>12} {'observed order':>15}")
            for r in sub:
                o = "--" if np.isnan(r["observed_order"]) else f"{r['observed_order']:.2f}"
                print(f"  {r['dt']:>9.5f} {r['abs_error']:>12.3e} {o:>15}")
            print()
        print("  RK4's order 4 holds only where f(x) is smooth. A step straddling a")
        print("  corner at x = +-1 evaluates stages on both sides of it, and the order")
        print("  becomes erratic instead of settling at 4 (the error depends on where")
        print("  the corner falls inside a step). Same corners bound the")
        print("  finite-difference ODE residual and the EKF prediction step.\n")

    if "bifurcation" not in args.skip:
        a_lo, a_hi, a_n = args.alpha_range
        b_lo, b_hi, b_n = args.beta_range
        print(f"--- bifurcation sweeps (alpha: {int(a_n)} points, "
              f"beta: {int(b_n)} points; this is the slow part) ---")
        rows_a, div_a = bifurcation("alpha", np.linspace(a_lo, a_hi, int(a_n)), p)
        _write_csv(os.path.join(args.outdir, "bifurcation_alpha.csv"), rows_a)
        rows_b, div_b = bifurcation("beta", np.linspace(b_lo, b_hi, int(b_n)), p)
        _write_csv(os.path.join(args.outdir, "bifurcation_beta.csv"), rows_b)
        figs = _plot_bifurcation(args.outdir, rows_a, rows_b, p,
                                 dpi=args.dpi, formats=tuple(args.formats))
        outputs += ["bifurcation_alpha.csv", "bifurcation_beta.csv"] + [os.path.basename(f) for f in figs]

        for key, rows, div in (("alpha", rows_a, div_a), ("beta", rows_b, div_b)):
            # contiguous runs, not one [min, max] per regime: the latter merges
            # interleaved windows (see regime_runs)
            print(f"  {key} (thesis uses {getattr(p, key)}), contiguous runs:")
            for regime, n, lo, hi, count in regime_runs(rows, key, div):
                label = ("diverged (no attractor)" if regime == "diverged"
                         else REGIME_STYLE[(regime, n)][1])
                span = f"{lo:.2f}" if count == 1 else f"[{lo:.2f}, {hi:.2f}]"
                print(f"      {label:<24} {span:<16} {count:>4} value{'s' if count > 1 else ''}")
            here = regime_at_value(rows, key, getattr(p, key))
            if here:
                print(f"      -> at the thesis point: {REGIME_STYLE[here][1]}")
        for f in figs:
            print(f"  wrote {f}")

    # provenance: the settings behind every number, read from the functions
    # that produced them, not restated
    def _defaults(fn) -> dict:
        return {k: v.default for k, v in inspect.signature(fn).parameters.items()
                if v.default is not inspect.Parameter.empty}

    settings = {"lyapunov": {**_defaults(lyapunov_spectrum), "n_steps": args.lyap_steps,
                             "x0": list(TRAJECTORY_X0)},
                "bifurcation": {**_defaults(bifurcation), "x0": list(TRAJECTORY_X0)},
                "rk4_convergence": [{"label": label, "t_end": t_end, "x0": list(x0)}
                                    for label, t_end, x0 in RK4_SPANS]}
    pv.write_manifest(args.outdir, "characterize_chua.py", argv, params=pv.params_dict(p),
                      alpha_range=args.alpha_range, beta_range=args.beta_range,
                      skip=args.skip, settings=settings, outputs=outputs,
                      dpi=args.dpi, formats=list(args.formats))
    print(f"\nall outputs in {args.outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
