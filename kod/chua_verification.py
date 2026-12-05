"""Task 1 -- numerical verification of the Chua carrier and evidence of chaos.

    py -3.11 chua_verification.py --outdir ../sonuclar/chua_verification_new        # full analysis
    py -3.11 chua_verification.py --quick --outdir tmp_cv                           # dry run only

The output folder must be new: an existing result is never written over.

`--quick` is a DRY RUN. (Software jargon calls this a "smoke test": switch the
machine on and see that nothing burns.) Every stage runs with tiny sizes, only to
confirm that the script works from start to finish. Its numbers are NOT results
and its checks table carries no weight. Thesis numbers come from the full run.

Dimensionless Chua system (chua.py) at the operating point of the thesis
proposal: alpha = 15.6, beta_C = 28, m0 = -8/7, m1 = -5/7; RK4, dt = 0.01.

The judge of every comparison is the EXACT solution of the piecewise-linear
system (`ExactSolution`), not another numerical solver: inside each linear
region s(t) = e_r + exp(A_r t)(s0 - e_r), and region changes at the |x| = 1
planes are located by root finding. It has no truncation error, only round-off.

Questions and outputs (all under --outdir):

 1. Does RK4 at dt = 0.01 solve the system correctly?        convergence.*
    Step halving 0.04 ... 0.000625, observed order p = log2(e(h) / e(h/2)), in
    four cases: a window inside one linear region (order 4 expected), a window
    with one breakpoint crossing, an ensemble on the attractor, and the same
    ensemble with a breakpoint-aware RK4. f(x) has a kink at |x| = 1; an RK4
    step that straddles it has local error O(h^2), so the global order on the
    attractor is 2, and the breakpoint-aware variant must restore order 4.

 2. Do independent solvers give the same answer?
    2a. One trajectory, 100 tau: RK4, DOP853, exact.           rk4_dop853.*
    2b. Ensemble of start points on the attractor, a ladder of RK4 step sizes
        and a ladder of DOP853 tolerances, each against the exact solution:
        error at t = 1 and t = 10, predictability horizon (first time the error
        exceeds 0.1), cost.                                    solver_ensemble.*
        In a chaotic system every error grows like e^{lambda1 t}, so solvers
        MUST separate eventually; what must hold is that the horizon grows by
        ln(10) / lambda1 for every decade of accuracy. The slope is fitted and
        compared with lambda1 of section 3.
    2c. Beyond the horizon only statistics can agree. Many long independent
        trajectories per solver; mean, spread, region occupancy, crossing
        rates, autocorrelation at the chip lag; each with a standard error and
        a z-score against the exact solution.                  invariant_statistics.*

 3. Is it really chaotic?                                     lyapunov_*.*
    3a. Benettin's method (tangent flow + QR) with RK4 at five step sizes, many
        independent initial conditions, standard errors across them.
    3b. The same spectrum from the EXACT flow (tangent map = exp(A_r t); the
        field is continuous at the breakpoints, so the saltation matrix is the
        identity): a truncation-free reference for the exponents.
    3c. Independent checks: lambda1 from the two-trajectory method, the
        identity sum(lambda_i) = <tr J> (Liouville), lambda2 = 0 (flow
        direction), independence of the re-orthonormalisation interval and of
        the perturbation size, the error growth rate of section 2b.

 4. What does the signal look like?                phase_portrait.*, x_time_series.*

summary.md collects all tables; checks.csv lists every pass/fail criterion (the
criteria are fixed in `build_checks`, not chosen after looking at the numbers);
chua_verification.log is the run log; chua_verification.manifest.json records
parameters, sizes and code version.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# Every matrix here is 3 x 3, so BLAS threads buy nothing, and a worker process that
# starts one BLAS thread per CPU thread commits several hundred MB of memory for them
# (14 workers exhausted the page file of a 16 GB machine). Must be set before numpy loads;
# worker processes inherit the environment.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq
from scipy.signal import welch

import chua
import provenance as pv
from characterize_chua import equilibria, kaplan_yorke

P = chua.ChuaParams()
DT = 0.01                    # the thesis step size (in units of tau)
X0 = (0.7, 0.0, 0.0)         # default initial condition of chua.simulate
DECIMATION = 60              # carrier decimation: one chip = 60 * dt = 0.6 tau
DT_LIST = (0.04, 0.02, 0.01, 0.005, 0.0025, 0.00125, 0.000625)   # convergence study
GRID = 0.04                  # common time grid on which trajectories are compared
FIG_W = 5.51                 # thesis text-block width (14 cm), inches
HORIZON_THRESHOLD = 0.1      # predictability horizon: first time ||error|| exceeds this
PAIRED_TOL = 1e-12
PAIRED_THRESHOLDS = (1e-6, 1e-3, HORIZON_THRESHOLD)
HIST_BINS = np.linspace(-2.6, 2.6, 105)
ACF_MAX_TAU = 15.0
T_TRANSIENT = 200.0          # Lyapunov: discarded before anything is measured
T_ALIGN = 50.0               # Lyapunov: tangent vectors relax onto their directions, discarded

SCRIPT = "chua_verification.py"

_T0 = time.perf_counter()
_LOG = None


def log(msg: str = "") -> None:
    line = f"[{time.perf_counter() - _T0:7.1f} s] {msg}" if msg else ""
    print(line, flush=True)
    if _LOG is not None:
        _LOG.write(line + "\n")
        _LOG.flush()


# ==========================================================================
# Exact (truncation-free) solution
# ==========================================================================

class ExactSolution:
    """Truncation-free solution of the piecewise-linear Chua system.

    In region r in {-1, 0, +1} (x < -1, |x| <= 1, x > 1) the system is affine
    linear: s' = A_r s + b_r. The solution is s(t) = e_r + exp(A_r t)(s(0) - e_r),
    with e_r = -A_r^{-1} b_r the equilibrium of that region.

    `h` is only a scan interval for detecting region changes; it does not set
    the accuracy. At the end of every interval:
      * if x is beyond a breakpoint, the crossing time is found with brentq to
        machine precision and the step continues in the new region;
      * if x is still inside but dx/dt changed sign, x had an extremum inside
        the interval; the extremum is located and, if it lies beyond a
        breakpoint, x left and re-entered (a grazing double crossing), which is
        then resolved the same way. `n_graze` counts these.
    Two extrema of x inside one interval would escape this; the fastest
    oscillation of either region has a period above 1.3 tau (|Im eig| < 4.6),
    so an interval of 0.01 tau cannot hold two. The reference is also run with
    two values of h and compared with itself.

    The tangent map of one step (d s(t+h) / d s(t)) is the product of the
    exp(A_r t) factors of its segments: the vector field is continuous across
    the breakpoint planes, so the saltation matrix there is the identity.
    """

    def __init__(self, p: chua.ChuaParams = P, h: float = 0.005):
        self.p, self.h = p, float(h)
        self.A, self.e, self.Phi, self.trace = {}, {}, {}, {}
        for r in (-1, 0, 1):
            m = p.m0 if r == 0 else p.m1
            c = 0.0 if r == 0 else (p.m0 - p.m1) * r     # f(x) = m x + c
            A = np.array([[-p.alpha * (1.0 + m), p.alpha, 0.0],
                          [1.0, -1.0, 1.0],
                          [0.0, -p.beta, 0.0]])
            b = np.array([-p.alpha * c, 0.0, 0.0])
            self.A[r] = A
            self.e[r] = -np.linalg.solve(A, b)
            self.Phi[r] = expm(A * self.h)
            self.trace[r] = float(np.trace(A))
        self.reset_counters()

    def reset_counters(self) -> None:
        self.t_inner = 0.0      # time spent in |x| <= 1
        self.n_cross = 0        # breakpoint-plane crossings
        self.n_graze = 0        # of which found by the extremum search

    @staticmethod
    def region(x: float) -> int:
        return 0 if abs(x) <= 1.0 else (1 if x > 0 else -1)

    @staticmethod
    def _outside(r: int, x: float) -> bool:
        return abs(x) > 1.0 if r == 0 else r * x < 1.0

    def _expm(self, r: int, t: float):
        return self.Phi[r] if t == self.h else expm(self.A[r] * t)

    def _flow(self, s, r: int, t: float):
        return self.e[r] + self._expm(r, t) @ (s - self.e[r])

    def _xdot(self, s, r: int) -> float:
        return float(self.A[r][0] @ (s - self.e[r]))

    def _extremum(self, s, r: int, t_max: float) -> float:
        return brentq(lambda t: self._xdot(self._flow(s, r, t), r), 0.0, t_max, xtol=1e-15)

    def _root(self, s, r: int, xb: float, lo: float, hi: float) -> float:
        return brentq(lambda t: self._flow(s, r, t)[0] - xb, lo, hi,
                      xtol=1e-16, rtol=4 * np.finfo(float).eps)

    def _exit(self, s, r: int, t_max: float, new):
        """First time in [0, t_max] at which x leaves region r, as (t_c, xb);
        None if it stays inside. `new` = flow(s, r, t_max)."""
        if self._outside(r, new[0]):
            xb = (1.0 if new[0] > 0 else -1.0) if r == 0 else float(r)
            lo = 0.0
            if s[0] == xb and self._xdot(s, r) * self._xdot(new, r) < 0.0:
                # s sits on the plane it has just crossed and x returns through the same
                # plane: bracket the return from the extremum of x in between
                lo = self._extremum(s, r, t_max)
                self.n_graze += 1
            return self._root(s, r, xb, lo, t_max), xb
        if self._xdot(s, r) * self._xdot(new, r) < 0.0:
            t_e = self._extremum(s, r, t_max)
            x_e = float(self._flow(s, r, t_e)[0])
            if self._outside(r, x_e):                     # left and re-entered
                xb = (1.0 if x_e > 0 else -1.0) if r == 0 else float(r)
                self.n_graze += 1
                return self._root(s, r, xb, 0.0, t_e), xb
        return None

    def step(self, s, r: int, h: float, tangent: bool = False):
        """Advance by h (<= self.h). Returns (s, r, M); M is the tangent map of the
        step when `tangent` is set, else None."""
        M = None
        left = h
        for _ in range(64):
            new = self._flow(s, r, left)
            hit = self._exit(s, r, left, new)
            if hit is None:
                if r == 0:
                    self.t_inner += left
                if tangent:
                    E = self._expm(r, left)
                    M = E if M is None else E @ M
                return new, r, M
            t_c, xb = hit
            if tangent:
                E = expm(self.A[r] * t_c)
                M = E if M is None else E @ M
            s = self._flow(s, r, t_c)
            s[0] = xb
            if r == 0:
                self.t_inner += t_c
            r = int(xb) if r == 0 else 0
            left -= t_c
            self.n_cross += 1
            if left <= 0.0:
                return s, r, (np.eye(3) if tangent and M is None else M)
        raise RuntimeError("ExactSolution.step: more than 64 crossings inside one scan interval")

    def advance(self, s, r: int, T: float):
        """Advance state s (in region r) by T -> (s, r)."""
        n_full = int(T / self.h + 1e-9)
        rest = T - n_full * self.h
        for _ in range(n_full):
            s, r, _ = self.step(s, r, self.h)
        if rest > 1e-12:
            s, r, _ = self.step(s, r, rest)
        return s, r

    def trajectory(self, s0, dt_rec: float, n_rec: int):
        """(n_rec + 1, 3) trajectory including s0, and the number of crossings."""
        s = np.asarray(s0, dtype=float).copy()
        r = self.region(s[0])
        out = np.empty((n_rec + 1, 3))
        out[0] = s
        c0 = self.n_cross
        for k in range(1, n_rec + 1):
            s, r = self.advance(s, r, dt_rec)
            out[k] = s
        return out, self.n_cross - c0


def orbit_points(n: int, spacing: float, transient: float = 100.0, p: chua.ChuaParams = P):
    """n points along ONE orbit: the exact solution from X0, after `transient`
    tau, then one point every `spacing` tau.

    These are NOT independent start points. The exact solution is deterministic,
    so a trajectory started from point k retraces the orbit through points k+1,
    k+2, ...: long runs from them are shifted copies of one another. (The first
    full run of this script took its statistics start points this way; the 32
    "independent" exact trajectories were one trajectory, their standard error
    was ~0 and every z-score against them was meaningless.) Use
    `independent_points` whenever the samples must be independent."""
    ex = ExactSolution(p)
    s, r = ex.advance(np.array(X0), ExactSolution.region(X0[0]), transient)
    out = np.empty((n, 3))
    for i in range(n):
        out[i] = s
        if i < n - 1:
            s, r = ex.advance(s, r, spacing)
    return out


def independent_points(n: int, seed: int, jitter: float = 0.3, transient: float = 200.0,
                       p: chua.ChuaParams = P):
    """n INDEPENDENT points on the attractor, by the recipe of chua.simulate_batch
    (the thesis carrier generator): X0 plus a uniform jitter of ± `jitter` per
    coordinate, then an RK4 (dt = 0.01) transient. Different orbits, so
    trajectories started from them are independent samples for every solver.
    The whole jitter box lies inside the basin of attraction (`basin_check`)."""
    rng = np.random.default_rng(seed)
    s = np.array(X0) + rng.uniform(-jitter, jitter, (n, 3))
    for _ in range(int(round(transient / DT))):
        s = chua.rk4_step(s, DT, p)
    if not np.all(np.abs(s[:, 0]) < 20.0):
        raise RuntimeError("independent_points: a start point left the basin of attraction")
    return s


# ==========================================================================
# RK4 helpers
# ==========================================================================

def rk4_grid(s0, dt: float, T: float, dt_rec: float, p: chua.ChuaParams = P):
    """RK4 from (..., 3) initial state(s) over T, recorded every dt_rec.
    Returns (..., K+1, 3), K = T / dt_rec."""
    s = np.array(s0, dtype=float, copy=True)
    steps, every = int(round(T / dt)), int(round(dt_rec / dt))
    if abs(steps * dt - T) > 1e-9 or abs(every * dt - dt_rec) > 1e-12 or steps % every:
        raise ValueError(f"T={T} and dt_rec={dt_rec} must be integer multiples of dt={dt}")
    out = np.empty(s.shape[:-1] + (steps // every + 1, 3))
    out[..., 0, :] = s
    for i in range(1, steps + 1):
        s = chua.rk4_step(s, dt, p)
        if i % every == 0:
            out[..., i // every, :] = s
    return out


def rk4_breakpoint_aware(s0, dt: float, T: float, dt_rec: float, p: chua.ChuaParams = P):
    """FOR COMPARISON ONLY, not the thesis generator: breakpoint-aware RK4.

    In every step the affine field of the current region (A_r s + b_r) is
    "frozen", i.e. the same smooth field is used even when a stage lands on
    the other side of the kink. If the end of the step leaves the region, the
    crossing time is found with brentq on the frozen RK4 step as a function of
    the step length, and the step is split there. Each sub-step lies in a
    smooth field, so order 4 should return; if it does, the order loss of
    plain RK4 is caused by the kink.
    (s0: (N, 3); a double crossing within one step is ignored.)"""
    ex = ExactSolution(p)
    A = np.stack([ex.A[r] for r in (-1, 0, 1)])
    b = np.stack([-ex.A[r] @ ex.e[r] for r in (-1, 0, 1)])

    def step1(s, r, h):                       # one member, frozen field
        F = lambda x: A[r + 1] @ x + b[r + 1]
        k1 = F(s); k2 = F(s + 0.5 * h * k1); k3 = F(s + 0.5 * h * k2); k4 = F(s + h * k3)
        return s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    s = np.array(s0, dtype=float, copy=True)
    r = np.where(np.abs(s[:, 0]) <= 1.0, 0, np.sign(s[:, 0])).astype(int)
    steps, every = int(round(T / dt)), int(round(dt_rec / dt))
    out = np.empty((len(s), steps // every + 1, 3))
    out[:, 0] = s
    for i in range(1, steps + 1):
        Ar, br = A[r + 1], b[r + 1]
        F = lambda x: np.einsum("nij,nj->ni", Ar, x) + br
        k1 = F(s); k2 = F(s + 0.5 * dt * k1); k3 = F(s + 0.5 * dt * k2); k4 = F(s + dt * k3)
        new = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        x = new[:, 0]
        left = np.where(r == 0, np.abs(x) > 1.0, r * x < 1.0)
        for j in np.flatnonzero(left):
            xb = (1.0 if x[j] > 0 else -1.0) if r[j] == 0 else float(r[j])
            sj, rj = s[j], int(r[j])
            tc = brentq(lambda t: step1(sj, rj, t)[0] - xb, 0.0, dt, xtol=1e-16,
                        rtol=4 * np.finfo(float).eps)
            mid = step1(sj, rj, tc)
            r[j] = int(xb) if rj == 0 else 0
            new[j] = step1(mid, int(r[j]), dt - tc)
        s = new
        if i % every == 0:
            out[:, i // every] = s
    return out


# ==========================================================================
# 1. Convergence
# ==========================================================================

def _max_error(a, b):
    """Maximum over time of the Euclidean error on the common grid (last axis = 3)."""
    return np.linalg.norm(a - b, axis=-1).max(axis=-1)


def _order(e):
    e = np.asarray(e, dtype=float)
    out = np.full(len(e), np.nan)
    ok = (e[:-1] > 0) & (e[1:] > 0)
    out[1:][ok] = np.log2(e[:-1][ok] / e[1:][ok])
    return out


def convergence(N: int):
    ex = ExactSolution()
    s_start = orbit_points(1, 0.0)[0]
    # an exact trajectory on the attractor, used to pick the windows
    ref, _ = ex.trajectory(s_start, GRID, int(round(200.0 / GRID)))
    region = np.where(np.abs(ref[:, 0]) <= 1.0, 0, np.sign(ref[:, 0])).astype(int)

    # (a) smooth: the longest stay inside one region
    bounds = np.flatnonzero(np.diff(region)) + 1
    runs = np.split(np.arange(len(region)), bounds)
    longest = max(runs, key=len)
    i0 = longest[1]
    T_smooth = min(GRID * max(5, int((len(longest) - 3) * 0.9)), 1.0)
    smooth = {"name": "smooth (no crossing)", "s0": ref[i0], "T": T_smooth}

    # (b) single crossing: 1-tau window with exactly one crossing, near its middle
    T_single = 1.0
    w = int(round(T_single / GRID))
    candidates = [i for i in range(len(region) - w)
                  if np.count_nonzero(np.diff(region[i:i + w + 1])) == 1
                  and w // 3 < np.flatnonzero(np.diff(region[i:i + w + 1]))[0] < 2 * w // 3]
    single = {"name": "single crossing", "s0": ref[candidates[0]], "T": T_single}

    # (c) ensemble, plain and breakpoint-aware RK4
    T_ens = 2.0
    idx = np.linspace(0, len(ref) - int(T_ens / GRID) - 1, N).astype(int)
    ensemble = {"name": f"ensemble (N={N})", "s0": ref[idx], "T": T_ens}
    aware = {"name": f"ensemble (N={N}), breakpoint-aware RK4", "s0": ref[idx], "T": T_ens,
             "aware": True}

    rows, curves, references = [], {}, {}
    for case in (smooth, single, ensemble, aware):
        s0 = np.atleast_2d(case["s0"])
        n_rec = int(round(case["T"] / GRID))
        key = (s0.tobytes(), case["T"])
        if key not in references:
            trajs, crossings = zip(*(ex.trajectory(s, GRID, n_rec) for s in s0))
            references[key] = (np.stack(trajs), np.array(crossings))
        exact, crossings = references[key]
        solver = rk4_breakpoint_aware if case.get("aware") else rk4_grid
        rk = {dt: solver(s0, dt, case["T"], GRID) for dt in DT_LIST}
        e = np.stack([_max_error(rk[dt], exact) for dt in DT_LIST])          # (n_dt, N)
        # step halving only, no reference (Richardson): |y_h - y_{h/2}|
        e_self = np.stack([_max_error(rk[a], rk[b]) for a, b in zip(DT_LIST, DT_LIST[1:])]
                          + [np.full(len(s0), np.nan)])
        med, p10, p90 = (np.percentile(e, q, axis=1) for q in (50, 10, 90))
        rms = np.sqrt((e ** 2).mean(axis=1))
        med_self = np.median(e_self, axis=1)        # last row (no h/2) stays NaN
        o_med, o_rms, o_self = _order(med), _order(rms), _order(med_self)
        curves[case["name"]] = dict(med=med, p10=p10, p90=p90, o=o_med, o_self=o_self,
                                    single=len(s0) == 1)
        for j, dt in enumerate(DT_LIST):
            rows.append({
                "case": case["name"], "N": len(s0), "T_tau": case["T"],
                "mean_crossings": float(crossings.mean()), "dt": dt,
                "error_median": med[j], "error_p10": p10[j], "error_p90": p90[j], "error_rms": rms[j],
                "order_median": o_med[j], "order_rms": o_rms[j],
                "diff_h_h2_median": med_self[j], "order_step_halving": o_self[j],
            })
    return rows, curves


def plot_convergence(curves, outdir, formats):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W, 7.8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    dts = np.array(DT_LIST)

    def colour(name):
        if "breakpoint-aware" in name:
            return "#8e44ad"
        if name.startswith("ensemble"):
            return "#2c8c3c"
        return "#1f5c8b" if name.startswith("smooth") else "#e08a1e"

    for name, c in curves.items():
        col = colour(name)
        label = name if c["single"] else f"{name}: median, 10–90 % band"
        a1.loglog(dts, c["med"], "o-", color=col, ms=4, lw=1.3, label=label)
        if not c["single"]:
            a1.fill_between(dts, c["p10"], c["p90"], color=col, alpha=0.15, lw=0)
        a2.semilogx(dts[1:], c["o"][1:], "o-", color=col, ms=4, lw=1.3)
        if not c["single"] and "breakpoint-aware" not in name:
            # o_self[j] = log2(|y_h - y_h/2| / |y_h/2 - y_h/4|), h = dts[j-1]; drawn at the
            # same x position (h/2) as the order of e(h)
            a2.semilogx(dts[1:-1], c["o_self"][1:-1], "s--", color=col, ms=3.5, lw=1.0, mfc="none",
                        label=r"ensemble, reference-free order: $\log_2(|y_h-y_{h/2}|\,/\,|y_{h/2}-y_{h/4}|)$")
    # guide slopes, shifted so they do not sit on top of the data
    g = dts / dts[0]
    smooth = curves[next(iter(curves))]["med"]
    a1.loglog(dts, 0.15 * smooth[0] * g ** 4, ":", color="#333", lw=1.2, label=r"$\propto dt^4$")
    ens = curves[[k for k in curves if k.startswith("ensemble")][0]]["med"]
    a1.loglog(dts, 3.0 * ens[0] * g ** 2, "--", color="#333", lw=1.0, label=r"$\propto dt^2$")
    for a in (a1, a2):
        a.axvline(DT, color="#c0392b", lw=1, ls="-.")
        a.grid(alpha=0.25, which="both")
    a1.text(DT * 1.07, a1.get_ylim()[0] * 3, "dt = 0.01\n(thesis)", color="#c0392b", fontsize=8)
    a1.set_ylabel("max. error ‖RK4 − exact‖₂")
    a1.set_title("RK4 step-size convergence\n(reference: exact piecewise-linear solution)", fontsize=10)
    a2.axhline(4, color="#333", ls=":", lw=1.2)
    a2.axhline(2, color="#333", ls="--", lw=1.0)
    a2.set_ylabel("observed order\n" r"$\log_2(e_h / e_{h/2})$")
    a2.set_xlabel("step size dt (tau)")
    a2.margins(y=0.08)
    h1, l1 = a1.get_legend_handles_labels()
    h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=1, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    return _save(fig, outdir, "convergence", formats)


# ==========================================================================
# 2a. One trajectory: RK4, DOP853, exact
# ==========================================================================

def _rhs(_t, s):
    return chua.chua_rhs(s, P)


def single_trajectory():
    s0 = orbit_points(1, 0.0)[0]
    T = 100.0
    n = int(round(T / DT))
    t = np.arange(n + 1) * DT

    timing = {}
    t0 = time.perf_counter()
    rk = rk4_grid(s0, DT, T, DT)
    timing["rk4"] = time.perf_counter() - t0
    rk_half = rk4_grid(s0, DT / 2, T, DT)
    t0 = time.perf_counter()
    sol = solve_ivp(_rhs, (0.0, t[-1]), s0, method="DOP853", rtol=1e-12, atol=1e-12, t_eval=t)
    timing["dop853"] = time.perf_counter() - t0
    dop = sol.y.T
    ex = ExactSolution(h=0.005)
    exact, crossings = ex.trajectory(s0, DT, n)
    exact2, _ = ExactSolution(h=0.0025).trajectory(s0, DT, n)

    nrm = lambda a, b: np.linalg.norm(a - b, axis=1)
    e = {"RK4 − DOP853": nrm(rk, dop), "RK4 − exact": nrm(rk, exact),
         "RK4(dt/2) − exact": nrm(rk_half, exact), "DOP853 − exact": nrm(dop, exact),
         "exact(h) − exact(h/2)": nrm(exact, exact2)}

    def horizon(err):
        k = np.flatnonzero(err > HORIZON_THRESHOLD)
        return float(t[k[0]]) if len(k) else float("nan")

    summary = [{"comparison": name,
                "error_t1": float(err[int(round(1 / DT))]), "error_t10": float(err[int(round(10 / DT))]),
                "error_t20": float(err[int(round(20 / DT))]), "horizon_tau": horizon(err)}
               for name, err in e.items()]
    info = {"s0": s0.tolist(), "T": T, "crossings_in_100_tau": int(crossings),
            "grazing_double_crossings": int(ex.n_graze),
            "dop853_nfev": int(sol.nfev), "rk4_rhs_calls": 4 * n, "time_s": timing}
    data = {"t": t, "rk": rk, "dop": dop, "exact": exact, "e": e}
    return summary, info, data


def plot_single(v, lambda1, outdir, formats):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W, 6.0), gridspec_kw={"height_ratios": [1, 1.5]})
    t = v["t"]
    a1.plot(t, v["dop"][:, 0], color="#1f5c8b", lw=0.9, label="DOP853 (rtol = 1e-12)")
    a1.plot(t, v["rk"][:, 0], color="#e08a1e", lw=0.9, ls="--", label="RK4 (dt = 0.01)")
    a1.set_xlim(0, t[-1])
    a1.set_ylabel("x(t)")
    a1.set_xlabel("t (tau)")
    a1.legend(fontsize=7, loc="upper left", ncol=2, framealpha=0.92)
    a1.set_title("RK4 and DOP853 from the same initial condition", fontsize=10)
    # RK4 − DOP853 and RK4 − exact nearly coincide (the DOP853 error is ~6 orders
    # of magnitude smaller than RK4's): thick red underneath, thin orange on top
    style = {"RK4 − DOP853": ("#c0392b", "-", 2.6, 0.55), "RK4 − exact": ("#e08a1e", "-", 0.8, 1.0),
             "RK4(dt/2) − exact": ("#8e44ad", "-", 0.8, 1.0), "DOP853 − exact": ("#1f5c8b", "-", 0.9, 1.0),
             "exact(h) − exact(h/2)": ("#7f8c8d", ":", 1.0, 1.0)}
    for name, err in v["e"].items():
        c, ls, lw, al = style[name]
        a2.semilogy(t[1:], np.maximum(err[1:], 1e-17), color=c, ls=ls, lw=lw, alpha=al, label=name)
    # e^{lambda1 t} guide, anchored on the RK4 − exact curve over 2..15 tau
    e0 = v["e"]["RK4 − exact"]
    m = (t > 2) & (t < 15)
    c0 = np.mean(np.log(e0[m]) - lambda1 * t[m])
    tt = t[t < 30]
    a2.semilogy(tt, np.exp(c0 + lambda1 * tt) * 10, color="k", lw=0.9, ls="--",
                label=rf"Guide: $\propto e^{{\lambda_1 t}}$, $\lambda_1$ = {lambda1:.3f}")
    a2.axhline(HORIZON_THRESHOLD, color="#888", lw=0.7, ls="-.")
    a2.set_ylim(1e-16, 10)
    a2.set_xlim(0, t[-1])
    a2.set_ylabel("‖difference‖₂")
    a2.set_xlabel("t (tau)")
    a2.grid(alpha=0.25)
    a2.legend(fontsize=6.5, loc="lower right", ncol=2, framealpha=0.92)
    fig.tight_layout()
    return _save(fig, outdir, "rk4_dop853", formats)


# ==========================================================================
# 2b. Ensemble: RK4 step ladder and DOP853 tolerance ladder against the exact solution
# ==========================================================================

def job_ensemble(s0s, tols, T, grid, h):
    """Worker: exact (scan h and h/2) and DOP853 at every tolerance, for a chunk of start points."""
    n = int(round(T / grid))
    t = np.arange(n + 1) * grid
    ex, ex2 = ExactSolution(h=h), ExactSolution(h=h / 2)
    exact = np.stack([ex.trajectory(s, grid, n)[0] for s in s0s])
    exact_half = np.stack([ex2.trajectory(s, grid, n)[0] for s in s0s])
    dop, nfev = {}, {}
    for tol in tols:
        ys, nf = [], []
        for s in s0s:
            sol = solve_ivp(_rhs, (0.0, t[-1]), s, method="DOP853", rtol=tol, atol=tol, t_eval=t)
            if not sol.success or sol.y.shape[1] != n + 1:
                raise RuntimeError(f"DOP853 failed at tol={tol}: {sol.message}")
            ys.append(sol.y.T)
            nf.append(sol.nfev)
        dop[tol] = np.stack(ys)
        nfev[tol] = np.array(nf)
    return {"exact": exact, "exact_half": exact_half, "dop": dop, "nfev": nfev,
            "crossings": ex.n_cross, "grazings": ex.n_graze}


def _growth(e, t, t_lo=2.0, hi=1e-2, min_span=5.0):
    """Slope of the ensemble mean of ln(error) over [t_lo, first time the 90th
    percentile of the error exceeds `hi`): the mean exponential growth rate
    while the error is still small. NaN if that window is shorter than min_span."""
    p90 = np.percentile(e, 90, axis=0)
    k = np.flatnonzero((p90 > hi) & (t > t_lo))
    t_end = t[k[0]] if len(k) else t[-1]
    if t_end - t_lo < min_span:
        return float("nan")
    m = (t >= t_lo) & (t < t_end)
    L = np.log(np.maximum(e[:, m], 1e-300)).mean(axis=0)
    return float(np.polyfit(t[m], L, 1)[0])


def _ensemble_row(family, setting, cost, e, t):
    k1, k10 = int(round(1.0 / GRID)), int(round(10.0 / GRID))
    above = e > HORIZON_THRESHOLD
    reached = above.any(axis=1)
    hz = np.where(reached, t[above.argmax(axis=1)], np.inf)      # not reached: beyond the window

    def pct(q):                       # "nearest": no interpolation between a finite value and inf
        v = float(np.percentile(hz, q, method="nearest"))
        return v if np.isfinite(v) else float("nan")

    return {"solver": family, "setting": setting, "rhs_evals_per_tau": cost,
            "error_t1_median": float(np.median(e[:, k1])),
            "error_t1_p10": float(np.percentile(e[:, k1], 10)),
            "error_t1_p90": float(np.percentile(e[:, k1], 90)),
            "error_t10_median": float(np.median(e[:, k10])),
            "error_t10_max": float(e[:, k10].max()),
            "horizon_mean": float(hz.mean()) if reached.all() else float("nan"),
            "horizon_median": pct(50), "horizon_p10": pct(10), "horizon_p90": pct(90),
            # the shortest horizon of the ensemble: one start point on which a solver (or the
            # reference) mishandled a single event would show up here as an outlier
            "horizon_min": float(hz.min()) if reached.any() else float("nan"),
            "reached_fraction": float(reached.mean()), "growth_rate": _growth(e, t)}


def _horizon_fit(rows, family):
    """horizon_mean = a + b ln(error at t = 1) over the ladder of one solver family.
    If errors grow like e^{lambda t}, b = -1 / lambda."""
    pts = [(math.log(r["error_t1_median"]), r["horizon_mean"]) for r in rows
           if r["solver"] == family and np.isfinite(r["horizon_mean"])]
    if len(pts) < 2:
        return None
    x, y = np.array(pts).T
    b, a = np.polyfit(x, y, 1)
    return {"slope": float(b), "intercept": float(a), "implied_rate": float(-1.0 / b), "n_settings": len(pts)}


def analyse_ensemble(parts, s0s, cfg):
    T, tols = cfg["ens_T"], cfg["ens_tol"]
    if PAIRED_TOL not in tols:
        raise ValueError(f"The ensemble must include DOP853 tolerance {PAIRED_TOL:g}")
    n = int(round(T / GRID))
    t = np.arange(n + 1) * GRID
    exact = np.concatenate([p["exact"] for p in parts])
    exact_half = np.concatenate([p["exact_half"] for p in parts])
    err = lambda a: np.linalg.norm(a - exact, axis=-1)
    rows, curves = [], {}

    def add(family, setting, cost, e):
        rows.append(_ensemble_row(family, setting, cost, e, t))
        curves[f"{family} {setting}"] = np.median(e, axis=0)

    rk_main = rk4_grid(s0s, DT, T, GRID)
    for dt in cfg["ens_rk4"]:
        rk = rk_main if dt == DT else rk4_grid(s0s, dt, T, GRID)
        add("RK4", f"dt = {dt:g}", 4.0 / dt, err(rk))
    for tol in tols:
        dop = np.concatenate([p["dop"][tol] for p in parts])
        nfev = np.concatenate([p["nfev"][tol] for p in parts])
        add("DOP853", f"rtol = atol = {tol:.0e}", float(nfev.mean() / T), err(dop))
        if tol == PAIRED_TOL:
            paired_distances = np.linalg.norm(rk_main - dop, axis=-1)
    add("exact", "scan h/2 vs h (self-check)", float("nan"), err(exact_half))
    fits = {f: _horizon_fit(rows, f) for f in ("RK4", "DOP853")}
    info = {"N": len(s0s), "T": T, "crossings_total": int(sum(p["crossings"] for p in parts)),
            "grazing_double_crossings": int(sum(p["grazings"] for p in parts)), "horizon_fits": fits}
    return rows, {"t": t, "curves": curves, "paired_distances": paired_distances}, info


def analyse_paired(distances, t, s0s):
    """Describe first strict sampled exceedances and interpolate their entry brackets."""
    if not np.all(np.isfinite(distances)):
        raise ValueError("Paired trajectory distances must be finite")

    def passage(series, threshold):
        above = np.flatnonzero(series > threshold)
        if not above.size:
            return None, None
        k = above[0]
        first = float(t[k])
        if k == 0:
            return first, first
        fraction = (threshold - series[k - 1]) / (series[k] - series[k - 1])
        return first, float(t[k - 1] + fraction * (t[k] - t[k - 1]))

    def median_passage(values):
        # Right censoring only occurs at a common end time, after every observed passage.
        ordered = sorted(value if value is not None else np.inf for value in values)
        lo, hi = ordered[(len(ordered) - 1) // 2], ordered[len(ordered) // 2]
        return float((lo + hi) / 2) if np.isfinite(hi) else None

    med = np.median(distances, axis=0)
    end = float(t[-1])
    curves = [{"t_tau": float(tau), "median_distance": float(value)}
              for tau, value in zip(t, med)]
    passages, summary = [], []
    for threshold in PAIRED_THRESHOLDS:
        samples, interpolated = [], []
        for i, ((x, y, z), distance) in enumerate(zip(s0s, distances), start=1):
            first, estimate = passage(distance, threshold)
            passages.append({"initial_condition": i, "x0": float(x), "y0": float(y), "z0": float(z),
                             "threshold": threshold, "first_sample_above_tau": first,
                             "interpolated_passage_tau": estimate, "right_censored": first is None,
                             "observation_end_tau": end})
            samples.append(first)
            interpolated.append(estimate)
        curve_first, curve_estimate = passage(med, threshold)
        n_censored = samples.count(None)
        summary.append({"threshold": threshold, "n_start_points": len(samples),
                        "n_reached": len(samples) - n_censored, "n_censored": n_censored,
                        "observation_end_tau": end, "sampling_step_tau": float(t[1] - t[0]),
                        "median_first_sample_above_tau": median_passage(samples),
                        "median_interpolated_passage_tau": median_passage(interpolated),
                        "median_curve_first_sample_above_tau": curve_first,
                        "median_curve_interpolated_passage_tau": curve_estimate})
    return curves, passages, summary


def plot_ensemble(rows, data, info, lambda1, outdir, formats):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W, 7.8), gridspec_kw={"height_ratios": [1.5, 1]})
    t = data["t"]
    fam = {f: [r for r in rows if r["solver"] == f] for f in ("RK4", "DOP853", "exact")}
    cols = {"RK4": plt.cm.YlOrRd(np.linspace(0.35, 0.95, max(1, len(fam["RK4"])))),
            "DOP853": plt.cm.Blues(np.linspace(0.4, 1.0, max(1, len(fam["DOP853"])))),
            "exact": ["#7f8c8d"]}
    for f, rs in fam.items():
        for r, c in zip(rs, cols[f]):
            a1.semilogy(t[1:], np.maximum(data["curves"][f"{f} {r['setting']}"][1:], 1e-17),
                        color=c, lw=1.0, ls=":" if f == "exact" else "-", label=f"{f}, {r['setting']}")
    tt = t[(t > 2) & (t < 40)]
    a1.semilogy(tt, 1e-12 * np.exp(lambda1 * tt), "k--", lw=0.9,
                label=rf"$\propto e^{{\lambda_1 t}}$, $\lambda_1$ = {lambda1:.3f}")
    a1.axhline(HORIZON_THRESHOLD, color="#888", lw=0.7, ls="-.")
    a1.set_ylim(1e-16, 10)
    a1.set_xlim(0, t[-1])
    a1.set_xlabel("t (tau)")
    a1.set_ylabel("median ‖solver − exact‖₂")
    a1.set_title(f"Error against the exact solution, {info['N']} start points on the attractor", fontsize=10)
    a1.grid(alpha=0.25)
    a1.legend(fontsize=6, ncol=2, loc="lower right", framealpha=0.92)

    for f, mk, c in (("RK4", "o", "#c0392b"), ("DOP853", "s", "#1f5c8b")):
        rs = [r for r in fam[f] if np.isfinite(r["horizon_median"])]
        if not rs:
            continue
        x = np.array([r["error_t1_median"] for r in rs])
        y = np.array([r["horizon_median"] for r in rs])
        lo = y - np.array([r["horizon_p10"] for r in rs])
        hi = np.array([r["horizon_p90"] if np.isfinite(r["horizon_p90"]) else r["horizon_median"]
                       for r in rs]) - y
        a2.errorbar(x, y, yerr=[lo, hi], fmt=mk, color=c, ms=4, lw=0.9, capsize=2,
                    label=f"{f}: median, 10–90 %")
        fit = info["horizon_fits"].get(f)
        if fit:
            xx = np.array([x.min() / 3, x.max() * 3])
            a2.semilogx(xx, fit["intercept"] + fit["slope"] * np.log(xx), color=c, lw=0.9, ls="--",
                        label=f"{f} fit to mean horizons: {fit['implied_rate']:.3f} / tau")
    a2.set_xscale("log")
    a2.set_xlabel("median error at t = 1 tau")
    a2.set_ylabel(f"horizon: first t with error > {HORIZON_THRESHOLD:g} (tau)")
    a2.set_title(rf"Every decade of accuracy buys ln(10)/$\lambda_1$ = {math.log(10) / lambda1:.1f} tau of agreement",
                 fontsize=9)
    a2.grid(alpha=0.25, which="both")
    a2.legend(fontsize=6.5, framealpha=0.92)
    fig.tight_layout()
    return _save(fig, outdir, "solver_ensemble", formats)


# ==========================================================================
# 2c. Invariant statistics: long independent trajectories per solver
# ==========================================================================

STAT_KEYS = ("mean_x", "std_x", "P_inner", "breakpoint_crossings_per_tau", "zero_crossings_per_tau",
             "acf_chip_lag", "max_abs_x")
Z_KEYS = STAT_KEYS[:-1]          # max_abs_x is an extreme value, not a mean: reported, not z-tested


def _traj_stats(x, step):
    """Statistics of one sampled x(t). The autocorrelation is taken about 0, the
    exact mean of x by the symmetry s -> -s, not about the sample mean."""
    n = len(x)
    T = (n - 1) * step
    inner = np.abs(x) <= 1.0
    L = int(round(ACF_MAX_TAU / step))
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    F = np.fft.rfft(x, nfft)
    acov = np.fft.irfft(F * np.conj(F), nfft)[:L + 1] / (n - np.arange(L + 1))
    acf = acov / acov[0]
    stats = {"mean_x": float(x.mean()), "std_x": float(x.std()), "P_inner": float(inner.mean()),
             "breakpoint_crossings_per_tau": float(np.count_nonzero(inner[1:] != inner[:-1]) / T),
             "zero_crossings_per_tau": float(np.count_nonzero((x[1:] > 0) != (x[:-1] > 0)) / T),
             "acf_chip_lag": float(acf[int(round(DECIMATION * DT / step))]),
             "max_abs_x": float(np.abs(x).max())}
    hist, _ = np.histogram(x, bins=HIST_BINS, density=True)
    return stats, hist, acf


def job_stats(kind, param, s0s, T, step):
    """Worker: x(t) sampled every `step` over T for each start point, reduced to statistics.
    kind = 'rk4' (param = dt, vectorised), 'dop853' (param = rtol = atol) or 'exact' (param = scan h)."""
    n = int(round(T / step))
    s0s = np.atleast_2d(np.asarray(s0s, dtype=float))
    if kind == "rk4":
        every = int(round(step / param))
        if abs(every * param - step) > 1e-12:
            raise ValueError(f"step={step} must be a multiple of dt={param}")
        s = s0s.copy()
        xs = np.empty((len(s), n + 1))
        xs[:, 0] = s[:, 0]
        for i in range(1, n * every + 1):
            s = chua.rk4_step(s, param, P)
            if i % every == 0:
                xs[:, i // every] = s[:, 0]
    elif kind == "dop853":
        t = np.arange(n + 1) * step
        xs = []
        for s0 in s0s:
            sol = solve_ivp(_rhs, (0.0, t[-1]), s0, method="DOP853", rtol=param, atol=param, t_eval=t)
            if not sol.success or sol.y.shape[1] != n + 1:
                raise RuntimeError(f"DOP853 failed: {sol.message}")
            xs.append(sol.y[0])
    elif kind == "exact":
        xs = [ExactSolution(h=param).trajectory(s0, step, n)[0][:, 0] for s0 in s0s]
    else:
        raise ValueError(kind)
    return [_traj_stats(np.asarray(x), step) for x in xs]


def analyse_statistics(results):
    """results: {solver label: list of (stats, hist, acf)}; 'exact' is the reference."""
    table = {}
    for label, lst in results.items():
        n = len(lst)
        vals = {k: np.array([s[k] for s, _, _ in lst]) for k in STAT_KEYS}
        acf = np.array([a for _, _, a in lst])
        table[label] = {"n": n, "mean": {k: float(v.mean()) for k, v in vals.items()},
                        "se": {k: float(v.std(ddof=1) / math.sqrt(n)) for k, v in vals.items()},
                        "hist": np.mean([h for _, h, _ in lst], axis=0),
                        "acf": acf.mean(axis=0), "acf_se": acf.std(axis=0, ddof=1) / math.sqrt(n)}
    ref = table["exact"]
    rows = []
    for label, tb in table.items():
        for k in STAT_KEYS:
            z = float("nan")
            if label != "exact" and k in Z_KEYS:
                z = (tb["mean"][k] - ref["mean"][k]) / math.hypot(tb["se"][k], ref["se"][k])
            rows.append({"solver": label, "statistic": k, "n_trajectories": tb["n"],
                         "mean": tb["mean"][k], "se": tb["se"][k], "z_vs_exact": z})
    return rows, table


def plot_statistics(table, cfg, outdir, formats):
    import matplotlib.pyplot as plt
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(FIG_W, 8.2))
    rk, dop = f"RK4 dt={DT:g}", f"DOP853 rtol={cfg['stat_tol']:.0e}"
    centres = 0.5 * (HIST_BINS[1:] + HIST_BINS[:-1])
    width = HIST_BINS[1] - HIST_BINS[0]
    a1.bar(centres, table["exact"]["hist"], width=width, color="#7f8c8d", alpha=0.4, label="exact")
    a1.step(centres, table[rk]["hist"], where="mid", color="#e08a1e", lw=1.1, label=rk)
    a1.step(centres, table[dop]["hist"], where="mid", color="#1f5c8b", lw=0.9, ls="--", label=dop)
    a1.set_xlabel("x")
    a1.set_ylabel("probability density")
    a1.set_title(f"Invariant distribution of x ({table['exact']['n']} trajectories × {cfg['stat_T']:g} tau "
                 "per solver)", fontsize=9)
    a1.legend(fontsize=7, framealpha=0.92)

    lag = np.arange(len(table["exact"]["acf"])) * GRID
    chip = DECIMATION * DT
    a2.plot(lag, table["exact"]["acf"], color="#7f8c8d", lw=2.2, alpha=0.6, label="exact")
    a2.plot(lag, table[rk]["acf"], color="#e08a1e", lw=1.0, label=rk)
    a2.plot(lag, table[dop]["acf"], color="#1f5c8b", lw=0.9, ls="--", label=dop)
    a2.axvline(chip, color="#c0392b", lw=0.8, ls="-.", label=f"chip spacing ({chip:g} tau)")
    a2.axhline(0, color="#888", lw=0.6)
    a2.set_xlim(0, ACF_MAX_TAU)
    a2.set_xlabel("lag (tau)")
    a2.set_ylabel("autocorrelation of x")
    a2.legend(fontsize=7, framealpha=0.92, ncol=2)
    a2.grid(alpha=0.25)

    ex = table["exact"]
    band = 2 * np.hypot(table[rk]["acf_se"], ex["acf_se"])
    a3.fill_between(lag, -band, band, color="#7f8c8d", alpha=0.3, lw=0, label="± 2 SE of the difference")
    a3.plot(lag, table[rk]["acf"] - ex["acf"], color="#e08a1e", lw=1.0, label=f"{rk} − exact")
    a3.plot(lag, table[dop]["acf"] - ex["acf"], color="#1f5c8b", lw=0.9, ls="--", label=f"{dop} − exact")
    a3.axhline(0, color="#888", lw=0.6)
    a3.set_xlim(0, ACF_MAX_TAU)
    a3.set_xlabel("lag (tau)")
    a3.set_ylabel("autocorrelation difference")
    a3.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    a3.grid(alpha=0.25)
    fig.tight_layout()
    return _save(fig, outdir, "invariant_statistics", formats)


# ==========================================================================
# 3. Lyapunov exponents
# ==========================================================================

def is_bounded(x0s, dt=DT, T=200.0, bound=20.0):
    """Does each initial condition stay within |x| < bound for T tau (basin of attraction)?"""
    s = np.array(x0s, dtype=float)
    ok = np.ones(len(s), dtype=bool)
    with np.errstate(all="ignore"):
        for _ in range(int(round(T / dt))):
            s = chua.rk4_step(s, dt, P)
            ok &= np.isfinite(s).all(axis=1) & (np.abs(s[:, 0]) < bound)
            s[~ok] = 0.0                       # avoid overflow; the verdict is already "diverged"
    return ok


def initial_conditions(n: int = 8, seed: int = 2026):
    """n INDEPENDENT initial conditions: three named ones, the rest random.

    No mirror pairs (s and -s): f is odd, so the system is symmetric under
    s -> -s and the trajectory from -s is the exact mirror of the one from s,
    even in floating point; it gives the same Lyapunov exponents and is not an
    independent sample (`symmetry_check`).

    Random candidates are drawn from [-1, 1]^3 in a fixed order. The basin of
    attraction of the double scroll does not cover that whole box (in the
    piecewise-linear Chua system, orbits outside the basin escape to infinity),
    so a candidate that fails `is_bounded` is rejected and the next one is
    taken. Returns (ics, rejected)."""
    rng = np.random.default_rng(seed)
    ics = [("canonical", (0.7, 0.0, 0.0)),
           ("near origin", (1e-3, 0.0, 0.0)),
           ("near P+", (1.5 + 1e-3, 0.0, -1.5))]
    rejected = []
    while len(ics) < n:
        cand = np.round(rng.uniform(-1, 1, (max(8, 2 * (n - len(ics))), 3)), 4)
        for c, ok in zip(cand, is_bounded(cand)):
            if len(ics) >= n:
                break
            c = tuple(float(v) for v in c)
            if ok:
                ics.append((f"random-{len(ics) - 2}", c))
            else:
                rejected.append(c)
    return ics, rejected


def basin_check(n=2000, jitter=0.3, seed=7):
    """Is the initial-condition box of chua.simulate_batch, X0 ± jitter, entirely
    inside the basin? The [-1, 1]^3 box for comparison."""
    rng = np.random.default_rng(seed)
    box = np.array(X0) + rng.uniform(-jitter, jitter, (n, 3))
    wide = rng.uniform(-1, 1, (n, 3))
    return {"simulate_batch_box": f"X0 ± {jitter}", "n": n,
            "bounded_fraction_simulate_batch": float(is_bounded(box).mean()),
            "bounded_fraction_[-1,1]^3": float(is_bounded(wide).mean())}


def symmetry_check(dt=DT, T=50.0):
    """Are the RK4 trajectories from s and -s exact mirrors? (max |s + s_mirror|)"""
    a = rk4_grid(np.array(X0), dt, T, dt)
    b = rk4_grid(-np.array(X0), dt, T, dt)
    return float(np.abs(a + b).max())


def _jv(s, V, p):
    m = np.where(np.abs(s[:, 0]) < 1.0, p.m0, p.m1)[:, None]
    V0, V1, V2 = V[:, 0, :], V[:, 1, :], V[:, 2, :]
    return np.stack([-p.alpha * (1.0 + m) * V0 + p.alpha * V1, V0 - V1 + V2, -p.beta * V1], axis=1)


def _rk4_tangent(s, V, dt, p):
    """One RK4 step of the state and of its tangent vectors (columns of V). The
    tangent stages use the Jacobian at the state stages, so V is advanced by the
    exact derivative of the RK4 map itself."""
    f = lambda x: chua.chua_rhs(x, p)
    k1s, k1v = f(s), _jv(s, V, p)
    s2, v2 = s + 0.5 * dt * k1s, V + 0.5 * dt * k1v
    k2s, k2v = f(s2), _jv(s2, v2, p)
    s3, v3 = s + 0.5 * dt * k2s, V + 0.5 * dt * k2v
    k3s, k3v = f(s3), _jv(s3, v3, p)
    s4, v4 = s + dt * k3s, V + dt * k3v
    k4s, k4v = f(s4), _jv(s4, v4, p)
    return (s + dt / 6.0 * (k1s + 2 * k2s + 2 * k3s + k4s),
            V + dt / 6.0 * (k1v + 2 * k2v + 2 * k3v + k4v))


def _qr(V):
    """Re-orthonormalise (batched or single). Returns (Q with positive diagonal of R, log |diag R|)."""
    Q, R = np.linalg.qr(V)
    d = np.diagonal(R, axis1=-2, axis2=-1)
    return Q * np.sign(d)[..., None, :], np.log(np.abs(d))


def lyapunov_rk4(x0s, dt, T_avg, renorm_tau=0.2, d0=None, blocks=10, rec_tau=10.0, p=P):
    """Benettin's method with RK4, batched over the initial conditions x0s.

    Timeline per initial condition: T_TRANSIENT (state onto the attractor) ->
    T_ALIGN (tangent vectors onto their directions; removes the 1/T start-up
    bias of the estimate) -> T_avg (measured). QR every `renorm_tau`.
    With d0: also the two-trajectory estimate of lambda1 (a second trajectory at
    distance d0 along the leading tangent direction, rescaled at every QR)."""
    t_start = time.perf_counter()
    s = np.array(x0s, dtype=float)
    n = len(s)
    renorm = int(round(renorm_tau / dt))
    if renorm < 1 or abs(renorm * dt - renorm_tau) > 1e-12:
        raise ValueError(f"renorm_tau={renorm_tau} must be a multiple of dt={dt}")
    for _ in range(int(round(T_TRANSIENT / dt))):
        s = chua.rk4_step(s, dt, p)
    V = np.repeat(np.eye(3)[None], n, axis=0)
    for _ in range(int(round(T_ALIGN / renorm_tau))):
        for _ in range(renorm):
            s, V = _rk4_tangent(s, V, dt, p)
        V, _ = _qr(V)
    twin = None if d0 is None else s + d0 * V[:, :, 0]
    n_ren = int(round(T_avg / renorm_tau))
    n_ren -= n_ren % blocks
    per_block = n_ren // blocks
    rec_every = max(1, int(round(rec_tau / renorm_tau)))
    log_qr = np.zeros((n, blocks, 3))
    cum = np.zeros((n, 3))
    log_tw = np.zeros(n)
    outer = np.zeros(n)
    max_x = np.abs(s[:, 0]).copy()
    t_rec, l_rec = [], []
    for k in range(n_ren):
        for _ in range(renorm):
            outer += np.abs(s[:, 0]) >= 1.0
            s, V = _rk4_tangent(s, V, dt, p)
            if twin is not None:
                twin = chua.rk4_step(twin, dt, p)
        V, logd = _qr(V)
        log_qr[:, k // per_block, :] += logd
        cum += logd
        if twin is not None:
            diff = twin - s
            nr = np.linalg.norm(diff, axis=1)
            log_tw += np.log(nr / d0)
            twin = s + diff * (d0 / nr)[:, None]
        max_x = np.maximum(max_x, np.abs(s[:, 0]))
        if not np.all(np.isfinite(s)) or max_x.max() > 50:
            raise RuntimeError(f"a trajectory diverged (|x| > 50) at dt={dt}")
        if (k + 1) % rec_every == 0:
            t_rec.append((k + 1) * renorm_tau)
            l_rec.append(cum / ((k + 1) * renorm_tau))
    T_total = n_ren * renorm_tau
    lam_block = log_qr / (per_block * renorm_tau)              # (n, blocks, 3)
    outer_fraction = outer / (n_ren * renorm)
    tr_in, tr_out = -p.alpha * (1.0 + p.m0) - 1.0, -p.alpha * (1.0 + p.m1) - 1.0
    return {"lam": cum / T_total, "se_block": lam_block.std(axis=1, ddof=1) / math.sqrt(blocks),
            "lam_twin": None if twin is None else log_tw / T_total,
            # <tr J> along the RK4 trajectory, region sampled at the start of every step
            "trace_mean": tr_in + (tr_out - tr_in) * outer_fraction,
            "outer_fraction": outer_fraction, "max_x": max_x,
            "t_rec": np.array(t_rec), "l_rec": np.array(l_rec), "T_avg": T_total,
            "seconds": time.perf_counter() - t_start}


def lyapunov_exact(x0s, T_avg, h=0.01, renorm_tau=0.2, blocks=10, p=P):
    """The same spectrum from the EXACT flow: no step-size error in the state or
    in the tangent map. Same timeline as `lyapunov_rk4`. <tr J> is exact too:
    the residence time in each region is known to machine precision, and
    det exp(A t) = exp(t tr A), so sum(lambda) = <tr J> must hold to round-off."""
    t_start = time.perf_counter()
    per = int(round(renorm_tau / h))
    n_ren = int(round(T_avg / renorm_tau))
    n_ren -= n_ren % blocks
    per_block = n_ren // blocks
    T_total = n_ren * renorm_tau
    lam, se, trace_mean, outer, max_x, crossings, grazings = [], [], [], [], [], [], []
    for x0 in np.atleast_2d(np.asarray(x0s, dtype=float)):
        ex = ExactSolution(p, h)
        s, r = ex.advance(x0.copy(), ExactSolution.region(x0[0]), T_TRANSIENT)
        V = np.eye(3)
        for _ in range(int(round(T_ALIGN / renorm_tau))):
            for _ in range(per):
                s, r, M = ex.step(s, r, h, tangent=True)
                V = M @ V
            V, _ = _qr(V)
        ex.reset_counters()
        log_qr = np.zeros((blocks, 3))
        mx = abs(s[0])
        for k in range(n_ren):
            for _ in range(per):
                s, r, M = ex.step(s, r, h, tangent=True)
                V = M @ V
            V, logd = _qr(V)
            log_qr[k // per_block] += logd
            mx = max(mx, abs(s[0]))
            if not mx < 50:
                raise RuntimeError(f"exact trajectory from {x0} diverged (|x| > 50)")
        lam_block = log_qr / (per_block * renorm_tau)
        lam.append(log_qr.sum(axis=0) / T_total)
        se.append(lam_block.std(axis=0, ddof=1) / math.sqrt(blocks))
        trace_mean.append((ex.t_inner * ex.trace[0] + (T_total - ex.t_inner) * ex.trace[1]) / T_total)
        outer.append(1.0 - ex.t_inner / T_total)
        max_x.append(mx)
        crossings.append(ex.n_cross)
        grazings.append(ex.n_graze)
    return {"lam": np.array(lam), "se_block": np.array(se), "lam_twin": None,
            "trace_mean": np.array(trace_mean), "outer_fraction": np.array(outer),
            "max_x": np.array(max_x), "crossings": np.array(crossings), "grazings": np.array(grazings),
            "T_avg": T_total, "seconds": time.perf_counter() - t_start}


def _merge(parts):
    """Concatenate chunked worker results (dicts of per-initial-condition arrays)."""
    out = dict(parts[0])
    for k, v in parts[0].items():
        if isinstance(v, np.ndarray) and k not in ("t_rec", "l_rec"):
            out[k] = np.concatenate([p[k] for p in parts])
    out["seconds"] = float(sum(p["seconds"] for p in parts))
    return out


def pool_lyapunov(label, dt, r, ref=None):
    """Mean over the independent initial conditions; SE = std across them / sqrt(n)."""
    lam = r["lam"]
    n = len(lam)
    mean, se = lam.mean(axis=0), lam.std(axis=0, ddof=1) / math.sqrt(n)
    dky = np.array([kaplan_yorke(v) for v in lam])
    row = {"method": label, "dt": dt, "n_ic": n, "T_avg_tau": r["T_avg"], "total_tau": n * r["T_avg"]}
    for i in range(3):
        row[f"lambda{i + 1}"] = float(mean[i])
        row[f"lambda{i + 1}_se"] = float(se[i])
    row.update({"sum": float(lam.sum(axis=1).mean()), "trace_J_mean": float(r["trace_mean"].mean()),
                "max_abs_sum_minus_trace": float(np.abs(lam.sum(axis=1) - r["trace_mean"]).max()),
                "D_KY": float(dky.mean()), "D_KY_se": float(dky.std(ddof=1) / math.sqrt(n)),
                "outer_region_fraction": float(r["outer_fraction"].mean()),
                "max_abs_x": float(r["max_x"].max()), "cpu_seconds": float(r["seconds"])})
    for i in range(3):
        z = float("nan")
        if ref is not None:
            z = (row[f"lambda{i + 1}"] - ref[f"lambda{i + 1}"]) / math.hypot(row[f"lambda{i + 1}_se"],
                                                                         ref[f"lambda{i + 1}_se"])
        row[f"z{i + 1}_vs_exact"] = z
    return row


ROBUST_VARIANTS = (("baseline: QR every 0.2 tau, d0 = 1e-8", 0.2, 1e-8),
                   ("QR every 0.01 tau", 0.01, None),
                   ("QR every 1 tau", 1.0, None),
                   ("d0 = 1e-6", 0.2, 1e-6),
                   ("d0 = 1e-10", 0.2, 1e-10))


def analyse_robustness(results):
    """results: [(name, lyapunov_rk4 result)] in ROBUST_VARIANTS order, same trajectories.
    The state does not depend on the tangent vectors, so every variant measures the
    same trajectories and any difference is purely algorithmic."""
    base = results[0][1]
    rows = []
    for name, r in results:
        row = {"variant": name,
               "max_abs_dlambda_vs_baseline": float(np.abs(r["lam"] - base["lam"]).max()),
               "max_abs_twin_minus_tangent": float("nan")}
        if r["lam_twin"] is not None:
            row["max_abs_twin_minus_tangent"] = float(np.abs(r["lam_twin"] - r["lam"][:, 0]).max())
        rows.append(row)
    return rows


def plot_lyapunov_convergence(r, exact_row, outdir, formats):
    """Running estimates at dt = DT against averaging time, and their spread across
    initial conditions (which must fall like T^-1/2 if the estimate is converging)."""
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W, 6.6))
    t, l = r["t_rec"], r["l_rec"]                      # (n_rec,), (n_rec, n_ic, 3)
    for i in range(l.shape[1]):
        a1.semilogx(t, l[:, i, 0], lw=0.5, color="#1f5c8b", alpha=0.3,
                    label="each initial condition" if i == 0 else None)
    a1.semilogx(t, l[:, :, 0].mean(axis=1), lw=1.6, color="#c0392b", label="mean over initial conditions")
    lo = exact_row["lambda1"] - 2 * exact_row["lambda1_se"]
    hi = exact_row["lambda1"] + 2 * exact_row["lambda1_se"]
    a1.axhspan(lo, hi, color="#2c8c3c", alpha=0.35, lw=0,
               label=f"exact flow: {exact_row['lambda1']:.4f} ± 2 SE")
    a1.axhline(0, color="#888", lw=0.8)
    a1.set_ylim(exact_row["lambda1"] - 0.2, exact_row["lambda1"] + 0.2)
    a1.set_xlabel("averaging time (tau)")
    a1.set_ylabel(r"$\lambda_1$ estimate (1/tau)")
    a1.set_title(f"Largest Lyapunov exponent, {l.shape[1]} initial conditions (RK4, dt = {DT:g})", fontsize=10)
    a1.grid(alpha=0.25, which="both")
    a1.legend(fontsize=7, loc="upper right", framealpha=0.92)

    spread = l.std(axis=1, ddof=1)                    # (n_rec, 3)
    for i, c in enumerate(("#c0392b", "#2c8c3c", "#1f5c8b")):
        a2.loglog(t, spread[:, i], color=c, lw=1.1, label=rf"$\lambda_{i + 1}$")
    a2.loglog(t, spread[-1, 0] * np.sqrt(t[-1] / t), "k--", lw=0.9, label=r"$\propto T^{-1/2}$")
    a2.set_xlabel("averaging time T (tau)")
    a2.set_ylabel("std across initial conditions")
    a2.set_title("Statistical convergence of the estimates", fontsize=9)
    a2.grid(alpha=0.25, which="both")
    a2.legend(fontsize=7, framealpha=0.92, ncol=4)
    fig.tight_layout()
    return _save(fig, outdir, "lyapunov_convergence", formats)


def plot_lyapunov_dt(pooled, outdir, formats):
    """Pooled exponents against the RK4 step size, with the exact-flow value as a band."""
    import matplotlib.pyplot as plt
    exact = pooled[0]
    rk = [r for r in pooled[1:]]
    dts = np.array([r["dt"] for r in rk])
    fig, axes = plt.subplots(3, 1, figsize=(FIG_W, 7.4), sharex=True)
    for i, ax in enumerate(axes, start=1):
        m, se = exact[f"lambda{i}"], exact[f"lambda{i}_se"]
        ax.axhspan(m - 2 * se, m + 2 * se, color="#2c8c3c", alpha=0.3, lw=0, label="exact flow ± 2 SE")
        ax.axhline(m, color="#2c8c3c", lw=0.9)
        ax.errorbar(dts, [r[f"lambda{i}"] for r in rk], yerr=[2 * r[f"lambda{i}_se"] for r in rk],
                    fmt="o-", color="#1f5c8b", ms=4, lw=1.0, capsize=2.5, label="RK4 (Benettin-QR) ± 2 SE")
        ax.axvline(DT, color="#c0392b", lw=1, ls="-.")
        ax.set_xscale("log")
        ax.set_ylabel(rf"$\lambda_{i}$ (1/tau)")
        ax.grid(alpha=0.25, which="both")
    axes[0].legend(fontsize=7, framealpha=0.92)
    axes[0].set_title("Lyapunov exponents against the RK4 step size\n"
                      f"({exact['n_ic']} initial conditions × {exact['T_avg_tau']:g} tau per method)", fontsize=9.5)
    axes[-1].set_xticks(dts)
    axes[-1].set_xticklabels([f"{d:g}" for d in dts])
    axes[-1].minorticks_off()
    axes[-1].set_xlabel("step size dt (tau); dash-dot line: thesis dt = 0.01")
    fig.tight_layout()
    return _save(fig, outdir, "lyapunov_dt", formats)


# ==========================================================================
# 4. Phase portrait and x(t)
# ==========================================================================

def plot_signal(outdir, formats, quick):
    import matplotlib.pyplot as plt
    T_port = 300.0
    traj = chua.simulate(n_steps=int(T_port / DT), dt=DT, p=P)       # the carrier generator, as is
    written = []

    fig = plt.figure(figsize=(FIG_W, 4.6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], lw=0.25, color="#1f5c8b", alpha=0.85)
    eq = equilibria(P)
    ax.scatter(eq[:, 0], eq[:, 1], eq[:, 2], color="#c0392b", s=14, depthshade=False,
               label="equilibria (0, P+, P−)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    ax.view_init(elev=22, azim=-58)
    ax.set_title(f"Chua double-scroll attractor (α = 15.6, β$_C$ = 28; RK4 dt = 0.01; {T_port:.0f} tau)",
                 fontsize=9)
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    written += _save(fig, outdir, "phase_portrait", formats)

    T_long = 400.0 if quick else 2000.0
    long_x = chua.simulate(n_steps=int(T_long / DT), dt=DT, p=P)[:, 0]
    t = np.arange(len(traj)) * DT
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(FIG_W, 7.0))
    k = int(200 / DT)
    a1.plot(t[:k], traj[:k, 0], lw=0.5, color="#1f5c8b")
    a1.set_xlim(0, 200)
    a1.set_ylabel("x(t)")
    a1.set_xlabel("t (tau)")
    a1.set_title("Carrier x(t), 200 tau", fontsize=9)
    k = int(20 / DT)
    a2.plot(t[:k], traj[:k, 0], lw=0.9, color="#1f5c8b", label="x(t), dt = 0.01")
    a2.plot(t[:k:DECIMATION], traj[:k:DECIMATION, 0], "o", ms=3, color="#e08a1e",
            label=f"chip samples (every {DECIMATION} steps = {DECIMATION * DT:g} tau)")
    for xb in (1, -1):
        a2.axhline(xb, color="#c0392b", lw=0.7, ls="--",
                   label="x = ±1 (diode breakpoints)" if xb == 1 else None)
    a2.set_xlim(0, 20)
    a2.set_ylim(-2.6, 2.6)
    a2.set_ylabel("x(t)")
    a2.set_xlabel("t (tau)")
    a2.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    f, pxx = welch(long_x - long_x.mean(), fs=1 / DT, nperseg=2 ** 13)
    a3.semilogy(f, pxx, lw=0.8, color="#1f5c8b")
    f_nyq = 1 / (2 * DECIMATION * DT)
    a3.axvline(f_nyq, color="#e08a1e", ls="--", lw=1,
               label=f"Nyquist limit of the chip rate ({f_nyq:.3f} / tau)")
    a3.set_xlim(0, 3)
    a3.set_ylim(pxx[f < 3].max() * 1e-7, pxx.max() * 3)
    a3.set_xlabel("frequency (1/tau)")
    a3.set_ylabel("PSD (Welch)")
    a3.set_title(f"Power spectral density of x(t) ({T_long:.0f} tau)", fontsize=9)
    a3.legend(fontsize=7, framealpha=0.92)
    a3.grid(alpha=0.25)
    fig.tight_layout()
    written += _save(fig, outdir, "x_time_series", formats)
    return written


# ==========================================================================
# output helpers
# ==========================================================================

def _save(fig, outdir, name, formats):
    import matplotlib.pyplot as plt
    out = []
    for ext in formats:
        path = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(path, dpi=300)
        out.append(path)
    plt.close(fig)
    return out


def _csv(path, rows):
    import csv
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9g}" if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})
    return path


def _md(rows, columns, fmt=None):
    """Markdown table. columns: [(header, key)]; fmt: {key: format string} (right-aligned)."""
    fmt = fmt or {}
    head = "| " + " | ".join(k for k, _ in columns) + " |"
    sep = "|" + "|".join("---:" if fmt.get(a) else ":---" for _, a in columns) + "|"
    lines = []
    for r in rows:
        cells = []
        for _, a in columns:
            v = r[a]
            is_nan = isinstance(v, (float, np.floating)) and np.isnan(v)
            cells.append("–" if is_nan else (fmt[a].format(v) if fmt.get(a) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *lines])


OUTPUT_TABLES = ("convergence.csv", "rk4_dop853.csv", "rk4_dop853_summary.csv", "solver_ensemble.csv",
                 "paired_rk4_dop853_curves.csv", "paired_rk4_dop853_first_passage.csv",
                 "paired_rk4_dop853_summary.csv",
                 "solver_ensemble_curves.csv", "invariant_statistics.csv", "lyapunov_table.csv",
                 "lyapunov_pooled.csv", "lyapunov_robustness.csv", "checks.csv", "summary.md",
                 "chua_verification.log", "chua_verification.manifest.json")
OUTPUT_FIGURES = ("convergence", "rk4_dop853", "solver_ensemble", "invariant_statistics",
                  "lyapunov_convergence", "lyapunov_dt", "phase_portrait", "x_time_series")


def planned_outputs(outdir, formats):
    names = list(OUTPUT_TABLES) + [f"{f}.{e}" for f in OUTPUT_FIGURES for e in formats]
    return [os.path.join(outdir, n) for n in names]


def sizes(quick: bool) -> dict:
    """Run sizes. The quick set is a dry run only (see the module docstring)."""
    if quick:
        return dict(conv_n=32, ens_n=12, ens_T=60.0, ens_rk4=(0.04, 0.02, 0.01),
                    ens_tol=(1e-6, 1e-10, PAIRED_TOL), stat_n=4, stat_T=400.0, stat_rk4=(0.02, 0.01),
                    stat_tol=1e-10, lyap_n=8, lyap_T=300.0, lyap_dt=(0.02, 0.01), rob_n=4, rob_T=100.0)
    return dict(conv_n=256, ens_n=200, ens_T=100.0, ens_rk4=(0.04, 0.02, 0.01, 0.005, 0.0025),
                ens_tol=(1e-6, 1e-8, 1e-10, PAIRED_TOL, 1e-13), stat_n=32, stat_T=10000.0,
                stat_rk4=(0.04, 0.02, 0.01, 0.005), stat_tol=1e-10, lyap_n=64, lyap_T=10000.0,
                lyap_dt=(0.04, 0.02, 0.01, 0.005, 0.0025), rob_n=8, rob_T=2000.0)


class _Inline:
    """Stand-in for ProcessPoolExecutor with --workers 1: every job runs at submit()."""

    class _Done:
        def __init__(self, value):
            self._value = value

        def result(self):
            return self._value

    def submit(self, fn, *a, **k):
        return self._Done(fn(*a, **k))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _chunks(a, size):
    return np.array_split(a, max(1, math.ceil(len(a) / size)))


def job_robust(x0s, T, renorm_tau, d0):
    return lyapunov_rk4(x0s, DT, T, renorm_tau=renorm_tau, d0=d0)


def lyapunov_rows(label, dt, r, ics):
    rows = []
    for i, (name, x0) in enumerate(ics):
        lam = r["lam"][i]
        rows.append({
            "method": label, "dt": dt, "initial_condition": name, "x0": x0[0], "y0": x0[1], "z0": x0[2],
            "T_avg_tau": r["T_avg"],
            "lambda1": lam[0], "lambda1_se_block": r["se_block"][i, 0],
            "lambda2": lam[1], "lambda2_se_block": r["se_block"][i, 1],
            "lambda3": lam[2], "lambda3_se_block": r["se_block"][i, 2],
            "lambda1_two_trajectory": float("nan") if r["lam_twin"] is None else r["lam_twin"][i],
            "sum": lam.sum(), "trace_J_mean": r["trace_mean"][i], "D_KY": kaplan_yorke(lam),
            "outer_region_fraction": r["outer_fraction"][i], "max_abs_x": r["max_x"][i]})
    return rows


# ==========================================================================
# Checks. The criteria were fixed here before the first full run; the one
# exception (the independence guard of 2c) is marked where it is added.
# ==========================================================================

def build_checks(cv_rows, ens_rows, ens_info, stat_rows, pooled, rk_main, robust_rows, symmetry, basin, cfg):
    rows = []

    def add(name, measured, criterion, ok):
        rows.append({"check": name, "measured": measured, "criterion": criterion,
                     "result": "PASS" if bool(ok) else "FAIL"})

    def orders(select):
        return np.array([r["order_median"] for r in cv_rows
                         if select(r["case"]) and np.isfinite(r["order_median"])])

    o = orders(lambda c: c.startswith("smooth"))
    add("1. RK4 order, window inside one linear region", f"{o.min():.2f} to {o.max():.2f}",
        "every halving within 4 ± 0.1", np.all(np.abs(o - 4) <= 0.1))
    o = orders(lambda c: "breakpoint-aware" in c)
    add("1. breakpoint-aware RK4 order, attractor ensemble", f"{o.min():.2f} to {o.max():.2f}",
        "every halving within 4 ± 0.15", np.all(np.abs(o - 4) <= 0.15))
    o = orders(lambda c: c.startswith("ensemble") and "breakpoint-aware" not in c)
    add("1. plain RK4 order, attractor ensemble (kink-limited)",
        f"mean {o.mean():.2f} ({o.min():.2f} to {o.max():.2f})", "mean within 2 ± 0.3", abs(o.mean() - 2) <= 0.3)

    exact = pooled[0]
    l1 = exact["lambda1"]

    def ens(solver, prefix):
        return next((r for r in ens_rows if r["solver"] == solver and r["setting"].startswith(prefix)), None)

    for solver, prefix, key, label, limit in (
            ("exact", "scan", "error_t10_median", "exact reference against itself (scan h/2 vs h), median error at t = 10", 1e-9),
            ("DOP853", "rtol = atol = 1e-12", "error_t10_median", "DOP853 (1e-12) vs exact, median error at t = 10", 1e-6),
            ("RK4", f"dt = {DT:g}", "error_t1_median", "RK4 (dt = 0.01) vs exact, median error at t = 1", 1e-3)):
        r = ens(solver, prefix)
        v = float("nan") if r is None else r[key]
        add(f"2b. {label}", f"{v:.2e}", f"< {limit:g}", v < limit)
    for fam in ("RK4", "DOP853"):
        fit = ens_info["horizon_fits"].get(fam)
        rate = fit["implied_rate"] if fit else float("nan")
        add(f"2b. error growth rate implied by horizon vs accuracy, {fam} ladder",
            f"{rate:.3f} (λ1 = {l1:.3f})", "within 20 % of λ1 (exact flow)", abs(rate / l1 - 1) <= 0.2)

    # Guard added AFTER the first full run (the only criterion not fixed beforehand): that run
    # took its start points along one orbit, the exact trajectories were shifted copies of one
    # another, and their standard error collapsed to ~0 (see `orbit_points`). Independent
    # samples of equal length must have comparable standard errors for every solver.
    se = {r["solver"]: r["se"] for r in stat_rows if r["statistic"] == "std_x"}
    ratio = se["exact"] / se[f"RK4 dt={DT:g}"]
    add("2c. samples are independent: SE of std x, exact / RK4 dt=0.01", f"{ratio:.2f}",
        "between 0.5 and 2", 0.5 <= ratio <= 2.0)
    for label in (f"RK4 dt={DT:g}", f"DOP853 rtol={cfg['stat_tol']:.0e}"):
        zs = [(abs(r["z_vs_exact"]), r["statistic"]) for r in stat_rows
              if r["solver"] == label and np.isfinite(r["z_vs_exact"])]
        zmax, which = max(zs) if zs else (float("nan"), "none")
        add(f"2c. statistics of {label} vs exact, largest |z| of {len(zs)} statistics",
            f"{zmax:.2f} ({which})", "< 3.5", zmax < 3.5)

    rk = next(r for r in pooled if r["dt"] == DT)
    for row, name in ((exact, "exact flow"), (rk, f"RK4 dt = {DT:g}")):
        z = row["lambda1"] / row["lambda1_se"]
        add(f"3. λ1 > 0 ({name})", f"{row['lambda1']:.4f} ± {row['lambda1_se']:.4f} (λ1 / SE = {z:.0f})",
            "λ1 / SE > 10", z > 10)
    add("3. λ2 = 0, the flow direction (exact flow)",
        f"{exact['lambda2']:+.5f} ± {exact['lambda2_se']:.5f}", "|λ2| ≤ 3 SE",
        abs(exact["lambda2"]) <= 3 * exact["lambda2_se"])
    add("3. Σλ = ⟨tr J⟩ (exact flow), largest deviation over initial conditions",
        f"{exact['max_abs_sum_minus_trace']:.1e}", "< 1e-9", exact["max_abs_sum_minus_trace"] < 1e-9)
    add(f"3. Σλ = ⟨tr J⟩ (RK4 dt = {DT:g}), largest deviation over initial conditions",
        f"{rk['max_abs_sum_minus_trace']:.1e}", "< 2e-3", rk["max_abs_sum_minus_trace"] < 2e-3)
    for i in (1, 3):
        d = rk[f"lambda{i}"] - exact[f"lambda{i}"]
        se = math.hypot(rk[f"lambda{i}_se"], exact[f"lambda{i}_se"])
        add(f"3. λ{i}: RK4 dt = {DT:g} against the exact flow", f"Δ = {d:+.4f} (z = {d / se:+.1f})",
            "|Δ| ≤ max(3 SE, 2 % of |λ|)", abs(d) <= max(3 * se, 0.02 * abs(exact[f"lambda{i}"])))
    add(f"3. λ2 at RK4 dt = {DT:g}", f"{rk['lambda2']:+.4f} ± {rk['lambda2_se']:.4f}", "|λ2| < 0.01",
        abs(rk["lambda2"]) < 0.01)
    twin = float(np.abs(rk_main["lam_twin"] - rk_main["lam"][:, 0]).max())
    add(f"3. two-trajectory λ1 against tangent λ1 (RK4 dt = {DT:g}), largest difference", f"{twin:.1e}",
        "< 1e-4", twin < 1e-4)
    qr = max(r["max_abs_dlambda_vs_baseline"] for r in robust_rows if r["variant"].startswith("QR"))
    add("3. exponents independent of the QR interval (0.01 / 0.2 / 1 tau)", f"{qr:.1e}", "< 1e-8", qr < 1e-8)
    add("symmetry: RK4 trajectories from X0 and −X0 are exact mirrors", f"{symmetry:.1e}", "= 0",
        symmetry == 0.0)
    add("basin: all start points of chua.simulate_batch (X0 ± 0.3) stay bounded",
        f"{basin['bounded_fraction_simulate_batch']:.4f}", "= 1", basin["bounded_fraction_simulate_batch"] == 1.0)
    return rows


# ==========================================================================

def main(argv=None) -> int:
    global _LOG, _T0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outdir", default="chua_verification")
    ap.add_argument("--quick", action="store_true",
                    help="diagnostic run: reduced sizes, exit status ignores scientific check failures")
    ap.add_argument("--workers", type=int, default=0,
                    help="parallel processes (default: half of the CPU threads, at most 8; "
                         "1 = no process pool). Each worker needs roughly 150-300 MB of memory")
    ap.add_argument("--lyap-ics", type=int, help="Lyapunov: number of initial conditions")
    ap.add_argument("--lyap-time", type=float, help="Lyapunov: averaging time per initial condition (tau)")
    ap.add_argument("--lyap-dt", type=float, nargs="+", help="Lyapunov: RK4 step sizes")
    ap.add_argument("--stat-traj", type=int, help="statistics: trajectories per solver")
    ap.add_argument("--stat-time", type=float, help="statistics: length of each trajectory (tau)")
    ap.add_argument("--ens-n", type=int, help="solver ensemble: number of start points")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"])
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")       # Windows console is cp1254: λ, ‖ etc.

    cfg = sizes(args.quick)
    for key, value in (("lyap_n", args.lyap_ics), ("lyap_T", args.lyap_time), ("stat_n", args.stat_traj),
                       ("stat_T", args.stat_time), ("ens_n", args.ens_n)):
        if value is not None:
            cfg[key] = value
    if args.lyap_dt:
        cfg["lyap_dt"] = tuple(args.lyap_dt)
    if DT not in cfg["lyap_dt"]:
        ap.error(f"--lyap-dt must contain the thesis step {DT}")
    if cfg["lyap_n"] < 4 or cfg["stat_n"] < 2 or cfg["ens_n"] < 2:
        ap.error("need --lyap-ics >= 4, --stat-traj >= 2, --ens-n >= 2")
    workers = args.workers or max(1, min(8, (os.cpu_count() or 2) // 2))

    args.outdir = pv.results_path(args.outdir, __file__)
    pv.refuse_existing_output(*planned_outputs(args.outdir, args.formats), what="--outdir",
                              script="chua_verification")
    os.makedirs(args.outdir, exist_ok=True)
    out = lambda name: os.path.join(args.outdir, name)
    _T0 = time.perf_counter()
    _LOG = open(out("chua_verification.log"), "w", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                                "xtick.labelsize": 8, "ytick.labelsize": 8})
    log(f"parameters: {pv.params_dict(P)}, dt = {DT}")
    log(("DRY RUN (--quick): sizes too small for results. " if args.quick else "FULL RUN. ")
        + f"sizes: {cfg}; workers: {workers}")
    written: list[str] = []

    # --- start points
    ics, rejected = initial_conditions(cfg["lyap_n"])
    x0s = np.array([v for _, v in ics])
    ens_s0 = independent_points(cfg["ens_n"], seed=11)
    stat_s0 = independent_points(cfg["stat_n"], seed=12)
    log(f"start points ready: {len(ics)} Lyapunov initial conditions ({len(rejected)} candidates rejected), "
        f"{len(ens_s0)} ensemble points, {len(stat_s0)} statistics points")

    # --- heavy jobs go to the pool, longest first; the main process does the light sections meanwhile
    pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else _Inline()
    with pool:
        f_lyap = [(dt, pool.submit(lyapunov_rk4, x0s, dt, cfg["lyap_T"], d0=1e-8 if dt == DT else None))
                  for dt in sorted(cfg["lyap_dt"])]
        f_sdop = [pool.submit(job_stats, "dop853", cfg["stat_tol"], s0, cfg["stat_T"], GRID) for s0 in stat_s0]
        f_srk = [(dt, pool.submit(job_stats, "rk4", dt, stat_s0, cfg["stat_T"], GRID))
                 for dt in sorted(cfg["stat_rk4"])]
        f_sex = [pool.submit(job_stats, "exact", 0.005, c, cfg["stat_T"], GRID) for c in _chunks(stat_s0, 4)]
        f_ens = [pool.submit(job_ensemble, c, cfg["ens_tol"], cfg["ens_T"], GRID, 0.005)
                 for c in _chunks(ens_s0, 10)]
        f_lex = [pool.submit(lyapunov_exact, c, cfg["lyap_T"]) for c in _chunks(x0s, 4)]
        f_rob = [(name, pool.submit(job_robust, x0s[:cfg["rob_n"]], cfg["rob_T"], rt, d0))
                 for name, rt, d0 in ROBUST_VARIANTS]
        n_jobs = len(f_lyap) + len(f_sdop) + len(f_srk) + len(f_sex) + len(f_ens) + len(f_lex) + len(f_rob)
        log(f"{n_jobs} jobs submitted to {workers} worker(s)")

        symmetry = symmetry_check()
        basin = basin_check(n=500 if args.quick else 2000)
        log(f"symmetry and basin checks done: mirror difference {symmetry:.1e}, basin {basin}")

        cv_rows, cv_curves = convergence(cfg["conv_n"])
        written.append(_csv(out("convergence.csv"), cv_rows))
        written += plot_convergence(cv_curves, args.outdir, args.formats)
        log("section 1 (RK4 convergence) done")

        sg_summary, sg_info, sg_data = single_trajectory()
        log("section 2a (single trajectory) done")
        written += plot_signal(args.outdir, args.formats, args.quick)
        log("section 4 (signal figures) done; waiting for the pool")

        ens_parts = [f.result() for f in f_ens]
        log("pool: solver ensemble done")
        stat_results = {"exact": [x for f in f_sex for x in f.result()]}
        log("pool: statistics, exact done")
        for dt, f in sorted(f_srk, reverse=True):
            stat_results[f"RK4 dt={dt:g}"] = f.result()
            log(f"pool: statistics, RK4 dt = {dt:g} done")
        stat_results[f"DOP853 rtol={cfg['stat_tol']:.0e}"] = [x for f in f_sdop for x in f.result()]
        log("pool: statistics, DOP853 done")
        ly_exact = _merge([f.result() for f in f_lex])
        log(f"pool: Lyapunov, exact flow done ({ly_exact['seconds']:.0f} CPU s)")
        robust = [(name, f.result()) for name, f in f_rob]
        log("pool: Lyapunov robustness variants done")
        ly_rk = {}
        for dt, f in sorted(f_lyap, reverse=True):
            ly_rk[dt] = f.result()
            log(f"pool: Lyapunov, RK4 dt = {dt:g} done ({ly_rk[dt]['seconds']:.0f} CPU s)")

    # --- 3. Lyapunov
    pooled = [pool_lyapunov("exact flow", float("nan"), ly_exact)]
    ly_rows = lyapunov_rows("exact flow", float("nan"), ly_exact, ics)
    for dt in sorted(ly_rk, reverse=True):
        pooled.append(pool_lyapunov(f"RK4 dt={dt:g}", dt, ly_rk[dt], ref=pooled[0]))
        ly_rows += lyapunov_rows(f"RK4 dt={dt:g}", dt, ly_rk[dt], ics)
    lambda1 = pooled[0]["lambda1"]
    robust_rows = analyse_robustness(robust)
    written += [_csv(out("lyapunov_table.csv"), ly_rows), _csv(out("lyapunov_pooled.csv"), pooled),
                _csv(out("lyapunov_robustness.csv"), robust_rows)]
    written += plot_lyapunov_convergence(ly_rk[DT], pooled[0], args.outdir, args.formats)
    written += plot_lyapunov_dt(pooled, args.outdir, args.formats)

    pm = lambda r, k, d=4, sign="+": f"{r[k]:{sign}.{d}f} ± {r[k + '_se']:.{d}f}"
    pooled_md = _md([{**r, "size": f"{r['n_ic']} × {r['T_avg_tau']:g} tau", "l1": pm(r, "lambda1"),
                      "l2": pm(r, "lambda2", 5), "l3": pm(r, "lambda3"), "dky": pm(r, "D_KY", 4, "")}
                     for r in pooled],
                    [("method", "method"), ("size", "size"), ("λ1 ± SE", "l1"), ("λ2 ± SE", "l2"),
                     ("λ3 ± SE", "l3"), ("Σλ", "sum"), ("⟨tr J⟩", "trace_J_mean"), ("D_KY ± SE", "dky"),
                     ("z(λ1)", "z1_vs_exact"), ("z(λ2)", "z2_vs_exact"), ("z(λ3)", "z3_vs_exact")],
                    {"sum": "{:.4f}", "trace_J_mean": "{:.4f}", "z1_vs_exact": "{:+.1f}",
                     "z2_vs_exact": "{:+.1f}", "z3_vs_exact": "{:+.1f}"})
    names8 = [name for name, _ in ics[:8]]
    per_ic = [r for r in ly_rows if r["initial_condition"] in names8
              and (r["method"] == "exact flow" or r["dt"] == DT)]
    per_ic_md = _md([{**r, "x0yz": f"({r['x0']:.4g}, {r['y0']:.4g}, {r['z0']:.4g})",
                      "l1": f"{r['lambda1']:.4f} ± {r['lambda1_se_block']:.4f}"} for r in per_ic],
                    [("method", "method"), ("initial condition", "initial_condition"), ("(x0, y0, z0)", "x0yz"),
                     ("λ1 ± block SE", "l1"), ("λ1 (two-trajectory)", "lambda1_two_trajectory"),
                     ("λ2", "lambda2"), ("λ3", "lambda3"), ("Σλ", "sum"), ("⟨tr J⟩", "trace_J_mean"),
                     ("D_KY", "D_KY")],
                    {"lambda1_two_trajectory": "{:.4f}", "lambda2": "{:+.4f}", "lambda3": "{:.4f}",
                     "sum": "{:.4f}", "trace_J_mean": "{:.4f}", "D_KY": "{:.4f}"})
    robust_md = _md(robust_rows, [("variant", "variant"),
                                  ("max abs Δλ vs baseline", "max_abs_dlambda_vs_baseline"),
                                  ("max abs (two-trajectory λ1 − tangent λ1)", "max_abs_twin_minus_tangent")],
                    {"max_abs_dlambda_vs_baseline": "{:.1e}", "max_abs_twin_minus_tangent": "{:.1e}"})
    ly_notes = [
        f"Timeline per initial condition: {T_TRANSIENT:g} tau transient, {T_ALIGN:g} tau tangent alignment "
        f"(both discarded), then {cfg['lyap_T']:g} tau measured. SE = std across the independent initial "
        "conditions / sqrt(n). z = difference from the exact flow in units of the combined SE.",
        f"Exact flow: {int(ly_exact['crossings'].sum())} breakpoint crossings, of which "
        f"{int(ly_exact['grazings'].sum())} grazing double crossings were resolved by the extremum search.",
        f"Symmetry: RK4 trajectories from X0 and −X0 over 50 tau, max |s + s_mirror| = {symmetry:.1e} "
        "(exact mirror), hence no mirror pair among the initial conditions.",
        f"Basin of attraction: {len(rejected)} random candidates from [−1, 1]³ were rejected (escape to "
        f"infinity). Bounded fraction: {basin['bounded_fraction_simulate_batch']:.4f} for the "
        f"chua.simulate_batch box {basin['simulate_batch_box']}, {basin['bounded_fraction_[-1,1]^3']:.4f} "
        f"for [−1, 1]³ (n = {basin['n']}, 200 tau).",
    ]
    rk_row = next(r for r in pooled if r["dt"] == DT)
    ly_notes.insert(1, (
        f"Step-size bias at the thesis step dt = {DT:g}, against the exact flow: "
        f"λ1 {rk_row['lambda1'] - pooled[0]['lambda1']:+.4f} "
        f"({100 * (rk_row['lambda1'] - pooled[0]['lambda1']) / abs(pooled[0]['lambda1']):+.1f} % of |λ1|), "
        f"λ3 {rk_row['lambda3'] - pooled[0]['lambda3']:+.4f} "
        f"({100 * (rk_row['lambda3'] - pooled[0]['lambda3']) / abs(pooled[0]['lambda3']):+.2f} % of |λ3|), "
        f"λ2 = {rk_row['lambda2']:+.4f} instead of 0. The RK4 map is not a flow, so its middle exponent "
        "need not vanish. A likely source of these biases, not isolated here, is the Jacobian of RK4 "
        "steps that straddle a breakpoint. The biases are not monotone at coarse steps and shrink as "
        "dt → 0 (table above). The exact-flow row is the value to quote."))
    log("section 3 (Lyapunov) assembled")
    print("\n" + pooled_md + "\n", flush=True)

    # --- 1. convergence table
    cv_md = _md(cv_rows, [("case", "case"), ("dt", "dt"), ("error (median)", "error_median"),
                          ("order", "order_median"), ("‖y_h − y_h/2‖", "diff_h_h2_median"),
                          ("order (reference-free)", "order_step_halving")],
                {"dt": "{:g}", "error_median": "{:.3e}", "order_median": "{:.2f}",
                 "diff_h_h2_median": "{:.3e}", "order_step_halving": "{:.2f}"})

    # --- 2a. single trajectory
    series = [{"t": float(t), "x_rk4": float(a[0]), "x_dop853": float(b[0]), "x_exact": float(c[0]),
               **{f"diff_{k}": float(e[i]) for k, e in sg_data["e"].items()}}
              for i, (t, a, b, c) in enumerate(zip(sg_data["t"], sg_data["rk"], sg_data["dop"],
                                                   sg_data["exact"]))]
    written += [_csv(out("rk4_dop853.csv"), series), _csv(out("rk4_dop853_summary.csv"), sg_summary)]
    written += plot_single(sg_data, lambda1, args.outdir, args.formats)
    sg_md = _md(sg_summary, [("comparison", "comparison"), ("t = 1", "error_t1"), ("t = 10", "error_t10"),
                             ("t = 20", "error_t20"), ("horizon (tau)", "horizon_tau")],
                {"error_t1": "{:.2e}", "error_t10": "{:.2e}", "error_t20": "{:.2e}", "horizon_tau": "{:.1f}"})

    # --- 2b. ensemble
    ens_rows, ens_data, ens_info = analyse_ensemble(ens_parts, ens_s0, cfg)
    paired_curves, paired_passages, paired_summary = analyse_paired(
        ens_data["paired_distances"], ens_data["t"], ens_s0)
    written += [_csv(out("paired_rk4_dop853_curves.csv"), paired_curves),
                _csv(out("paired_rk4_dop853_first_passage.csv"), paired_passages),
                _csv(out("paired_rk4_dop853_summary.csv"), paired_summary)]
    passage_cols = [("threshold", "threshold"), ("reached", "n_reached"), ("censored", "n_censored"),
                    ("median first sample (tau)", "median_first_sample_above_tau"),
                    ("median interpolated passage (tau)", "median_interpolated_passage_tau"),
                    ("median curve first sample (tau)", "median_curve_first_sample_above_tau"),
                    ("median curve interpolated passage (tau)", "median_curve_interpolated_passage_tau")]
    paired_md = _md([{k: float("nan") if v is None else v for k, v in r.items()} for r in paired_summary],
                    passage_cols, {"threshold": "{:g}", **{key: "{:.3f}" for _, key in passage_cols[3:]}})
    written.append(_csv(out("solver_ensemble.csv"), ens_rows))
    written.append(_csv(out("solver_ensemble_curves.csv"),
                        [{"t": float(t), **{k: float(v[i]) for k, v in ens_data["curves"].items()}}
                         for i, t in enumerate(ens_data["t"])]))
    written += plot_ensemble(ens_rows, ens_data, ens_info, lambda1, args.outdir, args.formats)
    ens_md = _md(ens_rows, [("solver", "solver"), ("setting", "setting"), ("RHS calls / tau", "rhs_evals_per_tau"),
                            ("error t = 1", "error_t1_median"), ("error t = 10", "error_t10_median"),
                            ("worst error t = 10", "error_t10_max"),
                            ("horizon median", "horizon_median"), ("10 %", "horizon_p10"),
                            ("90 %", "horizon_p90"), ("shortest", "horizon_min"),
                            ("reached", "reached_fraction"), ("growth rate", "growth_rate")],
                 {"rhs_evals_per_tau": "{:.0f}", "error_t1_median": "{:.2e}", "error_t10_median": "{:.2e}",
                  "error_t10_max": "{:.2e}", "horizon_median": "{:.1f}", "horizon_p10": "{:.1f}", "horizon_p90": "{:.1f}",
                  "horizon_min": "{:.1f}", "reached_fraction": "{:.2f}", "growth_rate": "{:.3f}"})
    log("section 2b (solver ensemble and paired comparison) assembled")
    print("\n" + ens_md + "\n\n" + paired_md + "\n", flush=True)

    # --- 2c. statistics
    stat_rows, stat_table = analyse_statistics(stat_results)
    written.append(_csv(out("invariant_statistics.csv"), stat_rows))
    written += plot_statistics(stat_table, cfg, args.outdir, args.formats)
    stat_cols = [("solver", "solver"), ("⟨x⟩", "mean_x"), ("std x", "std_x"), ("P(inner)", "P_inner"),
                 ("breakpoint crossings / tau", "breakpoint_crossings_per_tau"),
                 ("zero crossings / tau", "zero_crossings_per_tau"), ("ACF at chip lag", "acf_chip_lag"),
                 ("max abs x", "max_abs_x")]
    stat_md = _md([{"solver": lb,
                    **{k: f"{tb['mean'][k]:{'+' if k == 'mean_x' else ''}.4f} ± {tb['se'][k]:.4f}"
                       for k in STAT_KEYS}}
                   for lb, tb in stat_table.items()], stat_cols)
    z_md = _md([{"solver": lb, **{r["statistic"]: r["z_vs_exact"] for r in stat_rows if r["solver"] == lb}}
                for lb in stat_table if lb != "exact"],
               [c for c in stat_cols if c[1] in ("solver",) + Z_KEYS], {k: "{:+.2f}" for k in Z_KEYS})
    log("section 2c (invariant statistics) assembled")
    print("\n" + stat_md + "\n\n" + z_md + "\n", flush=True)

    # --- checks
    checks = build_checks(cv_rows, ens_rows, ens_info, stat_rows, pooled, ly_rk[DT], robust_rows,
                          symmetry, basin, cfg)
    written.append(_csv(out("checks.csv"), checks))
    checks_md = _md(checks, [("check", "check"), ("measured", "measured"), ("criterion", "criterion"),
                             ("result", "result")])
    n_fail = sum(c["result"] == "FAIL" for c in checks)
    print("\n" + checks_md + "\n", flush=True)
    log(f"checks: {len(checks) - n_fail} PASS, {n_fail} FAIL" + (" (dry run: no weight)" if args.quick else ""))

    # --- summary.md
    fit_txt = "; ".join(f"{fam}: {fit['implied_rate']:.3f} / tau from {fit['n_settings']} settings"
                        for fam, fit in ens_info["horizon_fits"].items() if fit)
    with open(out("summary.md"), "w", encoding="utf-8") as fh:
        w = lambda s="": fh.write(s + "\n")
        w("# Task 1 – Chua simulation and verification: numerical summary\n")
        if args.quick:
            w("**DRY RUN (`--quick`). Sizes are too small for results; this file only shows that the "
              "script runs from start to finish. Do not quote any number below.**\n")
        w(f"Parameters: α = {P.alpha}, β_C = {P.beta}, m0 = −8/7, m1 = −5/7; thesis step dt = {DT}. "
          "Time unit tau (dimensionless). The reference for solver accuracy is the exact solution of the "
          "piecewise-linear system (matrix exponentials inside each linear region, breakpoint crossings "
          "located by root finding), which has no step-size error.\n")
        w("## Checks\n")
        w("Each criterion is written in `chua_verification.py` (`build_checks`) and was fixed before the "
          "first full run, with one exception: the independence guard of 2c was added after that run, "
          "whose statistics start points turned out not to be independent (they lay on one orbit; see "
          f"`orbit_points`). Result: **{len(checks) - n_fail} PASS, {n_fail} FAIL**.\n")
        w(checks_md + "\n")
        w("## 1. RK4 convergence against the exact solution\n")
        w("Order = log2(error(h) / error(h/2)). Order 4 inside one linear region; order 2 on the attractor, "
          "because f(x) has a kink at |x| = 1 and a step that straddles it loses accuracy; the "
          "breakpoint-aware RK4 (comparison only) restores order 4, which identifies the kink as the cause. "
          "On the single-crossing window the order is erratic, because the error depends on where the "
          "kink falls inside the step; the ensemble median is the measurement.\n")
        w(cv_md + "\n")
        w("## 2a. One trajectory, 100 tau: RK4 (dt = 0.01), DOP853 (rtol = 1e-12), exact\n")
        w(sg_md + "\n")
        w(f"Start point {np.round(sg_info['s0'], 6).tolist()}; {sg_info['crossings_in_100_tau']} breakpoint "
          f"crossings in 100 tau; DOP853 used {sg_info['dop853_nfev']} right-hand-side calls, RK4 "
          f"{sg_info['rk4_rhs_calls']}. Horizon = first time the difference exceeds {HORIZON_THRESHOLD:g}. "
          "Separation after the horizon is the expected behaviour of a chaotic system, not a solver fault. "
          "One trajectory is an illustration only: the error injected at a breakpoint crossing depends on "
          "where the crossing falls inside the step, so on a single trajectory a smaller step can even "
          "separate earlier. Section 2b is the measurement.\n")
        w(f"## 2b. Solver ensemble: {ens_info['N']} independent start points on the attractor, "
          f"{ens_info['T']:g} tau each\n")
        w("Errors are ‖solver − exact‖₂, medians over the ensemble. `reached` is the fraction of start points "
          "whose error passed the horizon threshold inside the window. `growth rate` is the slope of the "
          "ensemble mean of ln(error) while the error is small; expect λ1 or somewhat above it, because "
          "new error keeps being injected while the old error grows and the window is finite. "
          "`worst error` and `shortest` expose outliers: the adaptive step control of DOP853 does not "
          "bound the error at the kink, and on some start points a single breakpoint crossing injects an "
          "error far above the tolerance, which shortens that horizon.\n")
        w(ens_md + "\n")
        w(f"Growth rate implied by fitting mean horizons against log initial accuracy ({fit_txt}). "
          f"The markers show median horizons. λ1 of the exact flow is "
          f"{lambda1:.4f} / tau, i.e. ln(10) / λ1 = {math.log(10) / lambda1:.2f} tau of agreement per decade "
          f"of accuracy. Exact reference: {ens_info['crossings_total']} breakpoint crossings, "
          f"{ens_info['grazing_double_crossings']} of them grazing double crossings resolved by the "
          "extremum search. The reference itself is limited by round-off (last row): horizons close to "
          "that row are a ceiling of double precision, not of the solver.\n")
        w("### Paired RK4 and DOP853 trajectories\n")
        w(f"For the same {ens_info['N']} starting states, the direct Euclidean distance uses all three "
          f"state components of RK4 (dt = {DT:g}) and DOP853 (rtol = atol = {PAIRED_TOL:g}) on the common "
          f"{GRID:g} tau observation grid from 0 to {ens_info['T']:g} tau. The first passage requires a sample "
          "strictly greater than the threshold. Linear interpolation estimates the threshold boundary between "
          "that sample and the preceding sample. A brief excursion between samples can be missed. A trajectory "
          "with no strict exceedance by the last sample is right-censored. The sample median averages the two "
          "middle observations for even sample sizes and is left blank if a middle observation is censored. "
          "The median curve is computed across trajectories at each time. Its first passage is computed "
          "from that curve and can occur at a different time from the median of the individual passages.\n")
        w(paired_md + "\n")
        w(f"## 2c. Invariant statistics: {cfg['stat_n']} trajectories × {cfg['stat_T']:g} tau per solver\n")
        w(f"x sampled every {GRID:g} tau. mean ± SE across the independent trajectories. P(inner) = fraction "
          "of time with |x| ≤ 1; crossings are counted on the sampled grid; ACF at chip lag = "
          f"autocorrelation of x at {DECIMATION * DT:g} tau.\n")
        w(stat_md + "\n")
        w("z-scores against the exact solution (difference / combined SE; |z| < 2 is ordinary scatter, "
          "and with this many comparisons a single |z| near 2.5 is still expected by chance):\n")
        w(z_md + "\n")
        zmax = {lb: max(abs(r["z_vs_exact"]) for r in stat_rows
                        if r["solver"] == lb and np.isfinite(r["z_vs_exact"]))
                for lb in stat_table if lb != "exact"}
        w("Largest |z| per solver: " + "; ".join(f"{lb}: {v:.2f}" for lb, v in zmax.items())
          + ". A solver setting whose statistics are biased shows several |z| above 3 at once.\n")
        w("## 3. Lyapunov exponents (1/tau)\n")
        w("Pooled over the initial conditions:\n")
        w(pooled_md + "\n")
        w(f"First {len(names8)} initial conditions, exact flow and RK4 dt = {DT:g} (block SE = standard "
          "error from 10 time blocks of that one trajectory):\n")
        w(per_ic_md + "\n")
        w(f"Algorithm variants on the same {cfg['rob_n']} trajectories ({cfg['rob_T']:g} tau, RK4 dt = {DT:g}):\n")
        w(robust_md + "\n")
        for s in ly_notes:
            w(f"- {s}")
    written.append(out("summary.md"))

    pv.write_manifest(args.outdir, SCRIPT, argv, params=pv.params_dict(P), dt=DT, x0=list(X0),
                      quick=args.quick, sizes=cfg, workers=workers, scipy_version=scipy.__version__,
                      symmetry_max_diff=symmetry, basin=basin, dt_list=list(DT_LIST),
                      t_transient=T_TRANSIENT, t_align=T_ALIGN,
                      initial_conditions=[(a, list(map(float, v))) for a, v in ics],
                      rejected_candidates=[list(v) for v in rejected],
                      single_trajectory=sg_info, solver_ensemble=ens_info,
                      paired_rk4_dop853={"rk4_dt_tau": DT, "dop853_rtol": PAIRED_TOL,
                                         "dop853_atol": PAIRED_TOL, "sampling_step_tau": GRID,
                                         "initial_condition_seed": 11, "first_passage": "first strict sample",
                                         "interpolation": "linear in distance over the first observed bracket",
                                         "summary": paired_summary},
                      run_status="diagnostic" if args.quick else ("failed" if n_fail else "passed"),
                      exit_code=int(bool(n_fail) and not args.quick),
                      checks_pass=len(checks) - n_fail, checks_fail=n_fail,
                      outputs=[os.path.basename(p) for p in written] + ["chua_verification.log"])
    log(f"outputs in {args.outdir}")
    _LOG.close()
    _LOG = None
    return int(bool(n_fail) and not args.quick)


if __name__ == "__main__":
    raise SystemExit(main())
