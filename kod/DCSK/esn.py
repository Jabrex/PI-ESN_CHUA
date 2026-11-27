"""Echo State Network receiver front-end, with an optional physics-informed
(Chua-ODE-residual) training loss.

Architecture: a single fixed random leaky-integrator reservoir drives three
linear readout heads that reconstruct the full Chua state (x_hat, y_hat,
z_hat) from the noisy scalar received DCSK waveform. Only the readout is
trained (standard ESN practice); reservoir weights (Win, W) are fixed random
draws, held identical across the "standard ESN" (lambda_phys=0) and "PI-ESN"
(lambda_phys>0) conditions in any single ablation run, so the two differ
ONLY in the training loss.

Loss = data MSE(x_hat,y_hat,z_hat vs ground truth) + ridge*||readout||^2
       + lambda_phys * Chua-ODE-residual(x_hat,y_hat,z_hat)   [no extra labels]

The denoised x_hat(t) is then fed to the same classical DCSK correlator
(dcsk.demodulate_denoised, both half-streams denoised) used by the
non-learned baselines too, isolating
"does physics-informed denoising improve bit decisions" as the sole
research question.

Fairness invariant (the thesis ablation): every training refinement in this
module -- reservoir washout, the closed-form ridge warm start, per-component
target normalization, precomputed-state injection -- is applied identically
to both conditions and is evaluated BEFORE lambda_phys is ever consulted.
`tests/test_esn_training.py` asserts that with `epochs_finetune=0` the two
conditions yield bit-identical readouts.
"""
from __future__ import annotations
import time
import numpy as np
import torch
import torch.nn as nn

from chua import ChuaParams, chua_diode


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ESNCore:
    """Fixed random leaky-integrator reservoir (not trained)."""

    def __init__(self, n_reservoir: int, spectral_radius: float = 0.9,
                 sparsity: float = 0.1, leak: float = 0.6, input_scale: float = 1.0,
                 seed: int = 0, device: torch.device | None = None):
        self.n = n_reservoir
        self.leak = leak
        self.spectral_radius = spectral_radius
        self.device = device or get_device()
        g = torch.Generator(device="cpu").manual_seed(seed)

        Win = (torch.rand(n_reservoir, 1, generator=g) * 2 - 1) * input_scale
        W = (torch.rand(n_reservoir, n_reservoir, generator=g) * 2 - 1)
        mask = (torch.rand(n_reservoir, n_reservoir, generator=g) < sparsity).float()
        W = W * mask
        eigvals = torch.linalg.eigvals(W)
        rho = torch.max(torch.abs(eigvals)).real
        if rho > 0:
            W = W * (spectral_radius / rho)

        self.Win = Win.to(self.device)
        self.W = W.to(self.device)

    @torch.no_grad()
    def run(self, u: torch.Tensor) -> torch.Tensor:
        """u: (T,) input sequence -> states: (T, n_reservoir)."""
        T = u.shape[0]
        state = torch.zeros(self.n, device=self.device)
        states = torch.empty(T, self.n, device=self.device)
        Win = self.Win.squeeze(-1)
        for t in range(T):
            pre = Win * u[t] + self.W @ state
            state = (1 - self.leak) * state + self.leak * torch.tanh(pre)
            states[t] = state
        return states


def run_states(reservoir: ESNCore, u: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Drive the reservoir with a scalar sequence `u` (ndarray or tensor,
    shape (T,)) and return the (T, n_reservoir) float32 state tensor on the
    reservoir's device.

    Exposed so a caller can compute the (Python-loop-bound, hence slow)
    reservoir pass ONCE per training input and hand the result to several
    `train_readout` calls via `states_train` / `states_colloc` -- the
    lambda-sweep of the ablation reuses the same reservoir and the same
    inputs across lambda values, so re-running the reservoir per lambda is
    pure waste.
    """
    u_t = torch.as_tensor(u, dtype=torch.float32, device=reservoir.device)
    return reservoir.run(u_t)


def _coerce_states(states, reservoir: ESNCore, name: str) -> torch.Tensor:
    """Accept a precomputed (T, n_reservoir) state tensor/ndarray; validate
    the width so a stale cache from a different reservoir size cannot be
    silently multiplied into the readout."""
    st = torch.as_tensor(states, dtype=torch.float32, device=reservoir.device)
    if st.ndim != 2 or st.shape[1] != reservoir.n:
        raise ValueError(f"{name} must have shape (T, {reservoir.n}), got {tuple(st.shape)}")
    return st


class ReadoutHead(nn.Module):
    """Linear readout: reservoir state -> (x_hat, y_hat, z_hat)."""

    def __init__(self, n_reservoir: int, device: torch.device):
        super().__init__()
        self.lin = nn.Linear(n_reservoir, 3).to(device)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.lin(states)


@torch.no_grad()
def _init_readout_(head: ReadoutHead, seed: int) -> None:
    """Re-draw the readout's weight and bias from nn.Linear's default
    distribution, U(-1/sqrt(fan_in), 1/sqrt(fan_in)) (kaiming_uniform with
    a = sqrt(5) reduces to this bound), using a CPU generator local to the
    call. Deterministic in `seed` and independent of the global torch RNG,
    hence of whatever other threads are doing (see train_readout)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    fan_in = head.lin.in_features
    bound = 1.0 / float(np.sqrt(fan_in)) if fan_in > 0 else 0.0
    w = (torch.rand(head.lin.weight.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound
    b = (torch.rand(head.lin.bias.shape, generator=g, dtype=torch.float32) * 2 - 1) * bound
    head.lin.weight.copy_(w.to(head.lin.weight.device))
    head.lin.bias.copy_(b.to(head.lin.bias.device))


def _interior_mask(n_stencil: int, segment_len: int | None, seam_guard: int,
                   offset: int, device) -> torch.Tensor | None:
    """Which central-difference stencils are usable when the prediction is a
    concatenation of `segment_len`-sample segments.

    The reference half-streams of consecutive DCSK bits are contiguous cuts
    of the SAME carrier, so the concatenated stream is a genuine Chua
    trajectory and the ODE residual is meaningful across it. What is not
    contiguous is the CHANNEL: a multipath FIR spreads each data half into
    the first `channel.MAX_DELAY` (6) samples of the next reference half --
    the taps sit at random delays up to that, not at n_taps - 1 -- and the
    reservoir carries its own transient across the join. Stencils that touch
    those samples measure the seam, not a physics violation.

    `offset` is the index (in the full prediction) of the stencil's centre
    sample 1, i.e. the washout already dropped.
    """
    if segment_len is None or segment_len <= 0:
        return None
    idx = torch.arange(n_stencil, device=device) + offset + 1   # centre sample
    pos = idx % segment_len
    # drop a stencil when its centre, or either neighbour, lies in a guarded
    # prefix of a segment
    bad = (pos < max(seam_guard, 1)) | ((idx - 1) % segment_len < seam_guard) |           ((idx + 1) % segment_len == 0)
    return ~bad


RESIDUAL_FORMS = ("central", "map")


def _validate_residual_form(residual_form: str, map_substeps: int) -> None:
    if residual_form not in RESIDUAL_FORMS:
        raise ValueError(f"residual_form must be one of {RESIDUAL_FORMS}, got {residual_form!r}")
    if int(map_substeps) < 1:
        raise ValueError(f"map_substeps must be >= 1, got {map_substeps}")


def _chua_rhs_t(state: torch.Tensor, p: ChuaParams) -> torch.Tensor:
    """`chua.chua_rhs` in torch, same operation order, autograd-safe
    (`torch.abs` has a subgradient at the diode corners)."""
    x, y, z = state[..., 0], state[..., 1], state[..., 2]
    fx = p.m1 * x + 0.5 * (p.m0 - p.m1) * (torch.abs(x + 1.0) - torch.abs(x - 1.0))
    dx = p.alpha * (y - x - fx)
    dy = x - y + z
    dz = -p.beta * y
    return torch.stack([dx, dy, dz], dim=-1)


def _rk4_step_t(state: torch.Tensor, dt: float, p: ChuaParams) -> torch.Tensor:
    """`chua.rk4_step` in torch, same operation order (the float64 floor
    test compares the two to 1e-6)."""
    k1 = _chua_rhs_t(state, p)
    k2 = _chua_rhs_t(state + 0.5 * dt * k1, p)
    k3 = _chua_rhs_t(state + 0.5 * dt * k2, p)
    k4 = _chua_rhs_t(state + dt * k3, p)
    return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def _pair_mask(n_pairs: int, segment_len: int | None, seam_guard: int,
               offset: int, device) -> torch.Tensor | None:
    """Which consecutive-sample pairs (k, k+1) the one-step-map residual may
    use when the prediction is a concatenation of `segment_len`-sample
    segments: the counterpart of `_interior_mask` for a two-sample stencil.
    A pair is dropped when either sample lies in a segment's guarded prefix
    (the first max(seam_guard, 1) samples), which also drops every pair that
    crosses a join. `offset` is the full-stream index of pair 0's first
    sample (the washout already dropped)."""
    if segment_len is None or segment_len <= 0:
        return None
    i = torch.arange(n_pairs, device=device) + offset
    g = max(seam_guard, 1)
    bad = (i % segment_len < g) | ((i + 1) % segment_len < g)
    return ~bad


def physics_residual(pred: torch.Tensor, dt: float, p: ChuaParams,
                     segment_len: int | None = None, seam_guard: int = 0,
                     offset: int = 0, residual_form: str = "central",
                     map_substeps: int = 16) -> torch.Tensor:
    """Mean-squared Chua-ODE residual of a predicted (T,3) trajectory.

    `residual_form` selects the discretization of the time derivative:

    "central" (default; the original)
        r_k = (s_{k+1} - s_{k-1}) / (2 dt) - f(s_k), interior stencils.
        Its floor on a CLEAN trajectory is O(dt^2) -- 0.034 (MSE) at
        dt = 0.1, unusable beyond dt ~ 0.3 (tests/test_residual_form.py).
    "map" (2026-10-10)
        r_k = (s_{k+1} - RK4^m(s_k, dt/m)) / dt over consecutive pairs, with
        m = `map_substeps` RK4 substeps of the exact vector field. The floor
        is set by RK4 accuracy at dt/m, not by the sample spacing: 1e-8 (MSE)
        at dt = 0.1, 2e-6 at dt = 0.6 against 16 for central differences.
        Costs 4m vector-field evaluations per pair, autograd through them.
        Numpy reference: `chua.residual_floor_map` (RMS; this is its square).

    `segment_len` / `seam_guard` / `offset`: when the prediction is the
    concatenation of per-bit reference halves, stencils (central) or pairs
    (map) that straddle a segment join are excluded -- see `_interior_mask`
    and `_pair_mask`. With segment_len=None (the default) every interior
    stencil / pair is used, which is correct for a single continuous
    trajectory such as a collocation window.
    """
    _validate_residual_form(residual_form, map_substeps)
    if residual_form == "map":
        if pred.shape[0] < 2:
            raise ValueError("the map residual needs at least 2 samples")
        state = pred[:-1]
        m = int(map_substeps)
        h = dt / m
        for _ in range(m):
            state = _rk4_step_t(state, h, p)
        r = (pred[1:] - state) / dt
        sq = (r ** 2).sum(dim=1)
        mask = _pair_mask(sq.shape[0], segment_len, seam_guard, offset, sq.device)
        if mask is None:
            return sq.mean()
        if not bool(mask.any()):
            raise ValueError(
                f"no usable pair left: segment_len={segment_len}, seam_guard={seam_guard}, "
                f"T={pred.shape[0]}")
        return sq[mask].mean()
    x, y, z = pred[:, 0], pred[:, 1], pred[:, 2]
    dxdt = (x[2:] - x[:-2]) / (2 * dt)
    dydt = (y[2:] - y[:-2]) / (2 * dt)
    dzdt = (z[2:] - z[:-2]) / (2 * dt)
    xm, ym, zm = x[1:-1], y[1:-1], z[1:-1]
    fx = xm.new_tensor(p.m1) * xm + 0.5 * (p.m0 - p.m1) * (torch.abs(xm + 1) - torch.abs(xm - 1))
    r_x = dxdt - p.alpha * (ym - xm - fx)
    r_y = dydt - (xm - ym + zm)
    r_z = dzdt + p.beta * ym
    sq = r_x ** 2 + r_y ** 2 + r_z ** 2
    mask = _interior_mask(sq.shape[0], segment_len, seam_guard, offset, sq.device)
    if mask is None:
        return sq.mean()
    if not bool(mask.any()):
        raise ValueError(
            f"no usable stencil left: segment_len={segment_len}, seam_guard={seam_guard}, "
            f"T={pred.shape[0]}")
    return sq[mask].mean()


def data_loss(pred: torch.Tensor, target: torch.Tensor,
              scale: torch.Tensor | None = None) -> torch.Tensor:
    """Data-fit term: mean over samples and components of the squared error,
    with each component's error divided by `scale[k]` first (when given).

    Why per-component scaling: on the double-scroll attractor the Chua y
    component has roughly 1/64 the variance of x (its std is ~1/8 of x's).
    A plain MSE over (x,y,z) therefore lets the optimizer trade a sizable
    relative error in y for a negligible absolute gain in x -- y ends up
    effectively unconstrained, and the physics residual (which couples the
    components through dy/dt = x - y + z, dz/dt = -beta*y) is then compared
    against a poorly fitted y. Dividing each component's error by its
    training std makes "a 10% error in y" cost exactly what "a 10% error in
    x" costs. The readout itself is NOT rescaled: it still outputs (x,y,z)
    in physical units, so `physics_residual` and the DCSK correlator see
    unchanged quantities.
    """
    err = pred - target
    if scale is not None:
        err = err / scale
    return torch.mean(err ** 2)


def ridge_closed_form(states: torch.Tensor, targets: torch.Tensor,
                      ridge: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Tikhonov-regularized least-squares readout (the standard ESN training
    rule, Doan et al. 2019 PI-ESN warm start):

        W = Y X^T (X X^T + ridge I)^-1,   b = mean(Y) - W mean(X)

    with X (n, T) the mean-removed reservoir states and Y (3, T) the
    mean-removed targets, so the bias absorbs the mean offset. Solved in
    float64 (the reservoir Gram matrix X X^T is badly conditioned for
    strongly correlated states) and cast back to the readout's float32.

    `ridge` is used literally as the Tikhonov constant, matching the
    contract's formula rather than the T-scaled constant that would make it
    the exact minimizer of `data_loss + ridge*||W||^2` (a mean-vs-sum
    convention difference); the warm start is a starting point for Adam,
    and for the zero-epoch case it is exactly the textbook ridge readout.

    Returns (W (3, n), b (3,)) as float32 tensors on `states`' device.
    """
    X = states.to(torch.float64)
    Y = targets.to(torch.float64)
    xm, ym = X.mean(dim=0), Y.mean(dim=0)
    Xc, Yc = X - xm, Y - ym
    n = X.shape[1]
    A = Xc.T @ Xc + ridge * torch.eye(n, dtype=torch.float64, device=X.device)
    B = Xc.T @ Yc                      # (n, 3)
    Wt = torch.linalg.solve(A, B)      # (n, 3) == W^T  (A is symmetric)
    W = Wt.T
    b = ym - W @ xm
    return W.to(torch.float32), b.to(torch.float32)


GRAD_DIAG_KEYS = ("grad_norm_data", "grad_norm_phys", "grad_norm_phys_eff",
                  "grad_ratio", "grad_ratio_unit", "grad_cosine",
                  "grad_norm_ridge", "grad_norm_total")


def _flat_grad(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> torch.Tensor:
    """d(loss)/d(params), flattened into one vector. Zeros for parameters the
    loss does not touch, so the two gradients always have the same layout."""
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1)
                      for g, p in zip(grads, params)])


def gradient_diagnostics(head: ReadoutHead, states_fit: torch.Tensor, y_fit: torch.Tensor,
                         scale: torch.Tensor, dt: float, chua_params: ChuaParams,
                         lambda_phys: float, phys_kwargs: dict,
                         states_phys: torch.Tensor | None = None,
                         ridge: float | None = None) -> dict:
    """How visible is the physics term to the optimizer, and where did
    training end?

    Returns
      grad_norm_data      ||d L_data / d W||
      grad_norm_phys      ||d L_phys / d W||           (unweighted)
      grad_norm_phys_eff  ||lambda * d L_phys / d W||  (what Adam actually sees)
      grad_ratio          grad_norm_phys_eff / grad_norm_data
      grad_ratio_unit     grad_norm_phys / grad_norm_data (lambda-free)
      grad_cosine         cos(d L_data/dW, d L_phys/dW)
      grad_norm_ridge     ||2 * ridge * theta||        (NaN without `ridge`)
      grad_norm_total     ||d (L_data + ridge ||theta||^2 + lambda L_phys) / d theta||
                          -- the whole fine-tune objective; ~0 at a
                          stationary point whatever the ratio says
                          (NaN without `ridge`)

    The last two were added on 2026-10-17 (external review item 2 -> side
    finding K6, vault 11): without the ridge gradient the trained-point ratio
    and cosine cannot tell "balanced against the ridge term" from "not
    stationary". theta is every readout parameter (weights and bias), the
    set the ridge term of `train_readout` penalizes, flattened in the order
    of the other two gradients. Recording only: autograd on the current
    head, no optimizer step, no random draw.

    WHERE these are measured decides whether they mean anything. The
    fine-tune objective of `train_readout` is L_data + ridge * ||theta||^2 +
    lambda * L_phys (theta = all readout parameters, weights and bias), so
    at a stationary point d L_data/dtheta + lambda * d L_phys/dtheta =
    -2 * ridge * theta, not 0: `grad_ratio` and `grad_cosine` reach 1 and -1
    only where the ridge gradient is small next to the other two, and only
    if the optimizer got there within its epoch budget. Neither is
    guaranteed, and the WP3 CSVs do not record the ridge gradient (external review
    2026-10-13, item 2: in results_full_v2.csv the pair is within 1% of
    (1, -1) in 150 / 144 of 150 rows at lambda 1e-3 / 1e-2, in none at 1e-5
    and in 80 at 0.1; see analysis.physics_term_diagnostics). `train_readout`
    therefore reports the set twice:

      grad0_*   at the DATA-ONLY reference point (after the ridge warm start
                and the data-only pretrain epochs, before any physics epoch).
                That point is identical for every lambda, so these numbers
                are comparable ACROSS the lambda sweep and are the ones to
                read.
      grad_*    at the trained point, which is where the arm actually ended
                up. A convergence check, never a comparison of lambdas.

    Read `grad0_*` in this order. `grad0_ratio_unit` is the scale factor
    between the two objectives: the lambda that makes the physics term an
    x% perturbation of the data term is x/100 divided by it. If
    `grad0_ratio` is ~0 the physics term was numerically invisible and the
    sweep measured nothing -- rescale, do not conclude that physics does not
    help. `grad0_cosine` is reported but is NOT a conflict detector
    (withdrawn 2026-10-10, vault 09 §1): at the data-only reference point
    the data gradient is the residual of Adam's oscillation around its
    optimum, so the cosine is bimodal per seed (+0.9 or -0.8) and flips sign
    with the number of pretrain epochs (0 / 25 / 49 / 50 / 51 / 100 measured).
    The scale of lambda is read from `grad0_ratio_unit` and from the
    loss-value ratio, and lambda itself is selected on the validation window
    (validate_lambda.py); the earlier reading "cosine -1 = the objectives
    conflict, no scalar lambda can win" (Liu, Chu & Thuerey, ICLR 2025) is
    not supported by this diagnostic as measured here.

    Evaluate this on the VALIDATION window when using it to CHOOSE lambda.
    Using the test window to decide lambda, lr or the epoch budget would
    make the reported BER a training-set number.

    `states_phys` supplies a different state block for the physics term
    (the collocation window in `phys_target='collocation'` mode); by
    default both gradients come from the same prediction.
    """
    params = [p for p in head.parameters() if p.requires_grad]
    pred = head(states_fit)
    g_data = _flat_grad(data_loss(pred, y_fit, scale), params)
    pred_phys = pred if states_phys is None else head(states_phys)
    g_phys = _flat_grad(physics_residual(pred_phys, dt, chua_params, **phys_kwargs), params)
    n_data = float(g_data.norm())
    n_phys = float(g_phys.norm())
    denom = n_data * n_phys
    if ridge is None:
        n_ridge = n_total = float("nan")
    else:
        g_ridge = 2.0 * float(ridge) * torch.cat([p.detach().reshape(-1) for p in params])
        n_ridge = float(g_ridge.norm())
        n_total = float((g_data + float(lambda_phys) * g_phys + g_ridge).norm())
    return {
        "grad_norm_data": n_data,
        "grad_norm_phys": n_phys,
        "grad_norm_phys_eff": float(abs(lambda_phys)) * n_phys,
        "grad_ratio": (float(abs(lambda_phys)) * n_phys / n_data) if n_data > 0 else float("nan"),
        "grad_ratio_unit": (n_phys / n_data) if n_data > 0 else float("nan"),
        "grad_cosine": (float(torch.dot(g_data, g_phys)) / denom) if denom > 0 else float("nan"),
        "grad_norm_ridge": n_ridge,
        "grad_norm_total": n_total,
    }


def train_readout(reservoir: ESNCore, u_train: np.ndarray | None, target_train: np.ndarray,
                   dt: float, chua_params: ChuaParams, lambda_phys: float,
                   u_colloc: np.ndarray | None = None,
                   ridge: float = 1e-4, epochs_pretrain: int = 150, epochs_finetune: int = 150,
                   lr: float = 1e-2, seed: int = 0,
                   washout: int = 0, ridge_init: bool = False, normalize_targets: bool = False,
                   states_train: torch.Tensor | np.ndarray | None = None,
                   states_colloc: torch.Tensor | np.ndarray | None = None,
                   target_colloc: np.ndarray | None = None,
                   phys_target: str = "prediction",
                   phys_segment_len: int | None = None,
                   phys_seam_guard: int = 0,
                   residual_form: str = "central",
                   map_substeps: int = 16) -> tuple[ReadoutHead, dict]:
    """Two-phase training with a FIXED total epoch budget for a fair
    standard-ESN vs PI-ESN ablation.

    Phase A (epochs_pretrain): data-only loss for both conditions -- a warm
    start that avoids collapsing to the Chua system's trivial (x=y=z=0)
    equilibrium, a known degenerate minimizer of the physics residual.
    Phase B (epochs_finetune): data loss + lambda_phys * physics residual.

    `phys_target` selects WHERE the residual lives, and it is the single
    most consequential setting in this file.

    "prediction" (default, 2026-09-22)
        The residual is evaluated on the SAME prediction the data loss sees:
        the readout's (x_hat, y_hat, z_hat) for reservoir states driven by
        the NOISY received reference half-stream. The derivative is taken
        from the readout output, never from the raw observation, so the
        1/dt noise amplification the old default worried about acts on a
        quantity the optimizer controls -- which is the point: suppressing
        it IS the regularization. This is the operating point, so a term
        that helps here is a term that helps at test time.
    "collocation" (the old default, kept for the ablation)
        The residual is evaluated on a separate CLEAN, unlabeled trajectory
        (`u_colloc`) run through the same reservoir. Standard PINN practice
        for a forward solve, but for a denoiser it constrains the readout on
        inputs that never occur at test time, and the thesis measured no
        effect on BER from it (15 paired seeds, p=0.55). Keep it as the
        control that isolates what moving the residual bought.

    `residual_form` ("central", the default, or "map") selects the
    discretization of the residual's time derivative in BOTH modes -- see
    `physics_residual`. The default is the original central difference, so
    an unchanged caller trains a bit-identical readout; "map" scores the
    one-step RK4 map with `map_substeps` substeps, whose clean floor does not
    grow with the chip period. `info["phys_loss_floor"]` is computed with
    the same form, so `final_phys_loss` is always read against its own floor.

    `phys_segment_len` / `phys_seam_guard` matter only in "prediction" mode:
    the training stream is a concatenation of per-bit reference halves, and
    stencils straddling a join measure the channel's seam rather than a
    physics violation (`_interior_mask`). Pass the spreading factor beta.

    lambda_phys=0.0 (standard-ESN baseline) skips the residual entirely and
    gets the identical total epoch budget as PI-ESN.

    Optional refinements (all lambda-independent, applied to both conditions):

    washout
        The first `washout` reservoir states are dropped from BOTH the data
        loss and the physics residual (residual on colloc states[washout:]).
        The reservoir starts from the zero state, so its first ~1/leak
        samples are a transient that no linear readout can map to the
        target; fitting them wastes capacity and, worse, the central
        differences of the physics term pick up the transient's spurious
        slope.
    ridge_init
        Initialize the readout at the closed-form ridge solution
        (`ridge_closed_form`, fitted on states[washout:]) instead of
        nn.Linear's random draw. This is the textbook ESN readout and the
        Doan et al. PI-ESN warm start: Adam then refines from a point that
        already fits the data, so Phase A can be short (even 0 epochs) and
        Phase B is guaranteed to start away from the x=y=z=0 collapse.
    normalize_targets
        Divide each component's error by that component's training std
        (computed on targets[washout:]) inside the data loss -- see
        `data_loss` for why. The readout still OUTPUTS un-normalized (x,y,z),
        so `infer`, the physics residual and the DCSK correlator are
        unchanged; `info["target_scale"]` records the stds used and
        `info["final_data_loss"]` is the normalized value that was optimized
        (`info["final_data_mse_unnormalized"]` keeps the raw MSE).
    states_train / states_colloc
        Precomputed (T, n_reservoir) reservoir states (see `run_states`).
        When given, `u_train` / `u_colloc` are not run through the reservoir
        (and `u_train` may be None), so a lambda sweep can share one
        reservoir pass; `tests/test_esn_training.py` asserts the result is
        identical to the internal computation.
    target_colloc
        Optional clean (T, 3) state of the collocation trajectory. Used ONLY
        to report `info["phys_loss_floor"]`, the central-difference residual
        of the exact trajectory the physics term is compared against (the
        irreducible floor of the finite-difference scheme at this dt, see
        tests/test_chua.py). When absent the floor is computed on the clean
        training target after washout -- the same scheme on another exact
        segment of the same attractor -- so the CSV column is always filled;
        it is NaN only if neither is available.

    Returns (head, info) with per-phase and final losses, train_time_s, the
    epoch budget and the settings above (washout, ridge_init,
    normalize_targets, target_scale, lambda_phys, phys_loss_floor).
    """
    device = reservoir.device
    # [2026-11-21] No torch.manual_seed(seed) here any more: it reseeded the
    # PROCESS-GLOBAL torch generator, which the CPU path's joblib threads
    # share -- two cells training at once could interleave the seeding and
    # the readout's random init, so a row depended on thread timing. The
    # init is now drawn from a generator local to this call
    # (`_init_readout_`), so `seed` fully determines it in any thread.

    # The timer starts HERE, before the reservoir passes: they are training
    # work, and the standard-ESN condition runs one of them while PI-ESN runs
    # two (the extra one over the collocation segment). Timing only the Adam
    # loop hid that asymmetry -- the pass is a Python-loop over the whole
    # segment and dominates the readout fit, so `cost_table` and the
    # scenario-4 paragraph would have understated PI-ESN's training cost.
    # A caller that injects precomputed states is charged nothing here and
    # must add the time it measured itself (see `info["n_state_passes"]`).
    t0 = time.perf_counter()
    n_state_passes = 0

    # --- reservoir states (precomputed or computed here) -----------------
    if states_train is not None:
        states = _coerce_states(states_train, reservoir, "states_train")
    else:
        if u_train is None:
            raise ValueError("u_train is required when states_train is not given")
        states = run_states(reservoir, u_train)
        n_state_passes += 1
    y_t = torch.as_tensor(target_train, dtype=torch.float32, device=device)
    if y_t.ndim != 2 or y_t.shape[0] != states.shape[0]:
        raise ValueError(f"target_train must be (T, 3) with T={states.shape[0]}, got {tuple(y_t.shape)}")

    T = states.shape[0]
    if washout < 0 or washout >= T:
        raise ValueError(f"washout must satisfy 0 <= washout < T={T}, got {washout}")
    states_fit = states[washout:]
    y_fit = y_t[washout:]

    # Colloc states are only needed when the physics term is active; the
    # standard-ESN condition never touches them (and skips the reservoir
    # pass), exactly as before.
    if phys_target not in ("prediction", "collocation"):
        raise ValueError(f"phys_target must be 'prediction' or 'collocation', got {phys_target!r}")
    _validate_residual_form(residual_form, map_substeps)
    form_kwargs = dict(residual_form=residual_form, map_substeps=int(map_substeps))
    phys_kwargs = dict(segment_len=phys_segment_len, seam_guard=phys_seam_guard, offset=washout,
                       **form_kwargs)

    colloc_fit = None
    if lambda_phys > 0 and phys_target == "collocation":
        if states_colloc is not None:
            sc = _coerce_states(states_colloc, reservoir, "states_colloc")
        elif u_colloc is not None:
            sc = run_states(reservoir, u_colloc)
            n_state_passes += 1
        else:
            sc = None
        if sc is not None:
            if sc.shape[0] - washout < 3:
                raise ValueError("collocation segment must keep >= 3 samples after washout "
                                 "for the central-difference residual")
            colloc_fit = sc[washout:]

    # --- per-component target scale (lambda-independent) ----------------
    if normalize_targets:
        # population std (ddof=0) of the post-washout targets; the clamp only
        # guards a constant component from producing 0/0
        scale = torch.clamp(y_fit.std(dim=0, unbiased=False), min=1e-12)
    else:
        scale = torch.ones(y_fit.shape[1], device=device)

    # --- residual floor of the exact trajectory (information only) ------
    # In "prediction" mode the residual runs on the training window, so the
    # floor is that window's own clean state under the same masking -- the
    # exact number `final_phys_loss` should be read against. In
    # "collocation" mode it is the collocation window's. Diagnostic only:
    # nothing in the loss uses it.
    if phys_target == "prediction":
        floor_src, floor_kwargs = target_train, phys_kwargs
    else:
        floor_src = target_colloc if target_colloc is not None else target_train
        floor_kwargs = form_kwargs
    if floor_src is not None and len(floor_src) - washout >= 3:
        with torch.no_grad():
            floor_t = torch.as_tensor(np.asarray(floor_src)[washout:], dtype=torch.float64)
            phys_loss_floor = physics_residual(floor_t, dt, chua_params, **floor_kwargs).item()
    else:
        phys_loss_floor = float("nan")

    # --- readout init: random (nn.Linear's distribution, local generator) or closed-form ridge --
    head = ReadoutHead(reservoir.n, device)
    _init_readout_(head, seed)
    if ridge_init:
        W0, b0 = ridge_closed_form(states_fit, y_fit, ridge)
        with torch.no_grad():
            head.lin.weight.copy_(W0)
            head.lin.bias.copy_(b0)
    opt = torch.optim.Adam(head.parameters(), lr=lr)

    def _step(lam):
        opt.zero_grad()
        pred = head(states_fit)
        d_loss = data_loss(pred, y_fit, scale)
        reg = sum((p ** 2).sum() for p in head.parameters())
        if lam > 0 and phys_target == "prediction":
            phys_loss = physics_residual(pred, dt, chua_params, **phys_kwargs)
        elif lam > 0 and colloc_fit is not None:
            phys_loss = physics_residual(head(colloc_fit), dt, chua_params, **form_kwargs)
        else:
            phys_loss = torch.tensor(0.0, device=device)
        loss = d_loss + ridge * reg + lam * phys_loss
        loss.backward()
        opt.step()
        return loss.item(), d_loss.item(), (phys_loss.item() if lam > 0 else float("nan"))

    def _diagnostics_at_current_point() -> dict:
        if lambda_phys > 0 and phys_target == "collocation" and colloc_fit is None:
            return {k: float("nan") for k in GRAD_DIAG_KEYS}
        kwargs = phys_kwargs if phys_target == "prediction" else dict(form_kwargs)
        extra = {} if phys_target == "prediction" else {"states_phys": colloc_fit}
        if phys_target == "collocation" and colloc_fit is None:
            # lambda == 0 and no collocation states: score the physics gradient
            # on the training window anyway, so the "could a non-zero lambda
            # have mattered?" question still gets an answer
            kwargs, extra = phys_kwargs, {}
        return gradient_diagnostics(head, states_fit, y_fit, scale, dt, chua_params,
                                    lambda_phys, kwargs, ridge=ridge, **extra)

    for _ in range(epochs_pretrain):
        _step(0.0)

    # The DATA-ONLY reference point: ridge warm start plus the data-only
    # pretrain epochs, and nothing else. It does not depend on lambda_phys,
    # so the diagnostics taken here are comparable across the whole sweep --
    # unlike the same numbers at the trained point, which depend on where
    # training ended (see `gradient_diagnostics`).
    grad0 = _diagnostics_at_current_point()

    final = {}
    for _ in range(epochs_finetune):
        loss_v, data_v, phys_v = _step(lambda_phys)
        final = {"final_loss": loss_v, "final_data_loss": data_v, "final_phys_loss": phys_v}
    if not final:
        # no fine-tune epoch ran (e.g. pure ridge readout): report the loss
        # of the head as it stands so the info dict has the same keys
        with torch.no_grad():
            pred = head(states_fit)
            data_v = data_loss(pred, y_fit, scale).item()
            if lambda_phys > 0 and phys_target == "prediction":
                phys_v = physics_residual(pred, dt, chua_params, **phys_kwargs).item()
            elif lambda_phys > 0 and colloc_fit is not None:
                phys_v = physics_residual(head(colloc_fit), dt, chua_params, **form_kwargs).item()
            else:
                phys_v = float("nan")
        final = {"final_loss": data_v, "final_data_loss": data_v, "final_phys_loss": phys_v}

    train_time = time.perf_counter() - t0
    with torch.no_grad():
        final["final_data_mse_unnormalized"] = data_loss(head(states_fit), y_fit).item()
    final["train_time_s"] = train_time
    final["n_state_passes"] = n_state_passes
    final["epochs_pretrain"] = epochs_pretrain
    final["epochs_finetune"] = epochs_finetune
    final["lambda_phys"] = float(lambda_phys)
    final["washout"] = int(washout)
    final["ridge_init"] = bool(ridge_init)
    final["normalize_targets"] = bool(normalize_targets)
    final["target_scale"] = [float(s) for s in scale.detach().cpu().tolist()]
    final["phys_loss_floor"] = phys_loss_floor
    # Gradient visibility of the physics term. `grad0_*` is the comparable
    # one (data-only reference point, identical for every lambda); `grad_*`
    # is the trained point, a convergence check that reaches ratio 1 /
    # cosine -1 only where the data and physics gradients balance (see
    # `gradient_diagnostics`). Both are on the training window, never test.
    final.update({f"grad0_{k.split('grad_', 1)[1]}": v for k, v in grad0.items()})
    final.update(_diagnostics_at_current_point())
    # ||theta|| at the trained point (K6, 2026-10-17): with grad_norm_ridge /
    # grad_norm_total it says what the stationarity of the trained point rests on
    with torch.no_grad():
        final["theta_norm"] = float(torch.cat([p.reshape(-1) for p in head.parameters()]).norm())
    final["phys_target"] = phys_target
    final["residual_form"] = residual_form
    final["map_substeps"] = int(map_substeps)
    final["phys_segment_len"] = (int(phys_segment_len) if phys_segment_len else None)
    final["phys_seam_guard"] = int(phys_seam_guard)
    return head, final


@torch.no_grad()
def infer(reservoir: ESNCore, head: ReadoutHead, u_test: np.ndarray) -> tuple[np.ndarray, float]:
    device = reservoir.device
    u_t = torch.as_tensor(u_test, dtype=torch.float32, device=device)
    t0 = time.perf_counter()
    states = reservoir.run(u_t)
    pred = head(states)
    infer_time = time.perf_counter() - t0
    return pred.cpu().numpy(), infer_time


@torch.no_grad()
def infer_from_states(head: ReadoutHead, states: torch.Tensor | np.ndarray) -> tuple[np.ndarray, float]:
    """Apply a trained readout to PRECOMPUTED reservoir states (`run_states`).

    `infer` is reservoir pass + readout. Within one ablation cell the
    reservoir and the received test waveform are identical for every
    lambda_phys value, so the harness runs the (Python-loop-bound, hence
    dominant) pass once per cell and calls this per lambda instead. On the
    same states the prediction is bit-identical to `infer`'s -- the readout
    is the same matmul on the same tensor -- which is what lets the cached
    harness reproduce ber / est_* exactly (tests/test_state_caching.py).
    `infer` itself is unchanged for callers that hold a raw waveform.

    Returns (pred (T,3) ndarray, readout_time_s). The time covers ONLY the
    readout application: the caller adds the pass time it measured when it
    computed `states`, so a results row's infer_time_s keeps meaning
    "reservoir + readout" and still scales with n_reservoir (the matched-cost
    scenario in analysis.py compares inference times across reservoir
    sizes). The width is validated against the head so a cache entry from
    another reservoir size cannot be silently applied.
    """
    device = head.lin.weight.device
    n = head.lin.in_features
    st = torch.as_tensor(states, dtype=torch.float32, device=device)
    if st.ndim != 2 or st.shape[1] != n:
        raise ValueError(f"states must have shape (T, {n}), got {tuple(st.shape)}")
    t0 = time.perf_counter()
    pred = head(st)
    infer_time = time.perf_counter() - t0
    return pred.cpu().numpy(), infer_time


def state_estimation_metrics(pred: np.ndarray, truth: np.ndarray, u_raw: np.ndarray,
                             washout: int = 0) -> dict:
    """Quality of the receiver's state estimate, independent of bit decisions.

    pred  : (T, 3) readout output (x_hat, y_hat, z_hat) for the reference
            half-stream;
    truth : (T, 3) clean carrier state the stream was cut from;
    u_raw : (T,)  the raw noisy channel-domain reference stream the readout
            was fed.

    All quantities are computed on indices [washout:] (same transient
    exclusion as training; the reservoir is restarted from zero at test
    time too) and, defensively, on the common length of the three inputs.

    Returns est_mse_{x,y,z} (per-component test MSE) and
    est_snr_gain_db = 10 log10( MSE(u_raw, x) / est_mse_x ): how many dB the
    x estimate is closer to the clean carrier than the raw input was. This
    separates "the physics term improved the signal estimate" from "the
    physics term improved BER" -- the correlator's sign decisions can be
    unchanged even when the estimate is measurably better, and the thesis
    defense needs to be able to say which of the two happened. Note that for
    a multipath channel MSE(u_raw, x) also contains the channel's gain/sign
    distortion, so the gain rewards equalization as well as denoising.
    +inf when the estimate is exact, negative when it is worse than the raw
    input.
    """
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    u_raw = np.asarray(u_raw, dtype=np.float64).reshape(-1)
    n = min(len(pred), len(truth), len(u_raw))
    if n - washout < 1:
        raise ValueError(f"washout={washout} leaves no samples out of {n}")
    p = pred[washout:n]
    t = truth[washout:n]
    u = u_raw[washout:n]

    mse = np.mean((p - t) ** 2, axis=0)
    raw_mse = float(np.mean((u - t[:, 0]) ** 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = 10.0 * np.log10(raw_mse / mse[0]) if raw_mse > 0 else float("nan")
    return {
        "est_mse_x": float(mse[0]),
        "est_mse_y": float(mse[1]),
        "est_mse_z": float(mse[2]),
        "est_snr_gain_db": float(gain),
    }
