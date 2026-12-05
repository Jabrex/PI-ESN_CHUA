"""Analysis of run_experiment.py output: BER-vs-SNR / BER-vs-train-size /
BER-vs-lambda plots with confidence intervals, a computational-cost table,
paired significance tests per condition (standard ESN vs PI-ESN = physics-loss
on/off; classical DCSK vs PI-ESN; EKF vs PI-ESN when the model-based baseline
was run), a matched-cost test (PI-ESN at N vs standard ESN at the next larger
N), and automatic selection of which of the candidate thesis-defense
paragraphs the actual results support.

Design notes (why the analysis is shaped this way):

* The results CSV is a sweep over BOTH lambda_phys and n_reservoir, so the
  paired ablation runs once per (channel, snr_db, train_bits, n_reservoir,
  lambda_phys>0) cell, always pairing a PI-ESN row with the standard-ESN row
  of the SAME cell (same reservoir size, lambda_phys = 0) and the same
  `repeat` (same reservoir seed / Chua realization / channel draw).  Pairing
  across reservoir sizes would confound the physics-loss effect with the
  capacity effect.
* The thesis verdict (scenarios 1/2/3/5/6/7) is evaluated on the PRIMARY
  (lambda, n) cell only.  Sweeping lambda and n and then reporting the best
  cell would be a garden-of-forking-paths result; the sweep is reported
  separately as a sensitivity table (`lambda_sensitivity`) and the
  matched-cost comparison (scenario 4).
* BER is quantized to 1/n_test_bits, so every paired BER test runs on the
  integer error-count differences (`error_counts`, `signed_rank_p`;
  external review 2026-10-13, K10): zero differences are discarded
  (Wilcoxon's rule), ties get midranks, and p is the exact two-sided
  sign-flip p (up to EXACT_MAX_N = 53 non-zero differences; more raise,
  never an approximation). Until K10 the test ran on the float
  BER differences, where equal error-count differences became unequal
  floats and scipy's method='auto' switched to the normal approximation
  for any zero or tie once n > 13. When all differences are zero the test
  is undefined and we report NaN rather than p = 1.0 -- and `n_zero_diff`
  is reported so a reader can see how much of a cell's evidence was lost
  to BER resolution. Directions (`*_better_*`, `piesn_not_worse`) come
  from the error-count sums; the continuous est_mse_x keeps scipy's test.
* One p-value per cell across ~40 cells invites false positives; `p_bh` is
  the Benjamini-Hochberg adjusted vs-ESN p-value across all cells.  The
  per-cell `piesn_better_*` flags stay on the raw p (the pre-registered
  scenario rules use per-condition significance); the adjusted column is
  there for the discussion section.  The noise-trained control's two
  comparisons have one BH family per claim, chosen by principle (the tests
  each claim quantifies over; review item 5f, 2026-10-14; sensitivities (B)
  joint 20 and (C) 50-test in vault 11): `p_bh_esn_noise` over the cells
  of each (channel, n_reservoir, lambda_phys), and `p_bh_esn_noise_vs_esn`
  over the DISTINCT control-vs-ESN tests of each (channel, n_reservoir) --
  one per (snr_db, train_bits) cell; the test does not depend on lambda,
  so the table repeats it on every lambda row and it counts once
  (`bh_by_family`).  Their flags stay on the raw p too.

Usage: python analysis.py results_full_v2.csv --outdir ip3_review_2026-10-13/analysis
       [--overwrite] [--primary-lambda 1e-5 --primary-n 100]

`--outdir` has no default and must be empty unless `--overwrite` is given
(external review 2026-10-13, item 3): the old default `analysis_out/` is the
run-1 record, and two runs must never mix in one folder. With `--overwrite`,
files the run does not rewrite are named as `strays` in its manifest, never
claimed. The run writes `analysis.manifest.json` last: the source CSV and its
own manifest by sha256, the requested and the used primary cell, the scipy,
Pillow and matplotlib versions and the default font file matplotlib resolves
(name and sha256; since 2026-10-14), and the sha256 of every file it wrote.
"""
from __future__ import annotations
import argparse
import os
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import PIL
import scipy
from scipy import stats

from DCSK import linkbudget as lb
import provenance as pv

PRIMARY_LAMBDA_DEFAULT = 1e-5   # [2026-10-11] run_experiment.CONFIG["primary_lambda_phys"], validation-selected
PRIMARY_N_DEFAULT = 100
ALPHA = 0.05          # per-cell significance level used by the scenario rules
MIN_PAIRS = 3         # fewer paired repeats than this -> the cell is skipped
MATCHED_COST_FRAC = 0.6

BETA_DEFAULT = 40      # chips per half-bit; only used for the Eb/N0 axis
RECEIVER_LABELS = {"classical": "Classical DCSK", "ekf": "EKF (model-based)",
                   "ma": "Moving average", "wiener": "Wiener filter",
                   "esn": "Standard ESN", "piesn": "PI-ESN", "esn_noise": "Noise-trained ESN"}
# baselines that do not depend on train_bits / n_reservoir / lambda_phys and are
# therefore matched to every learned cell of the same (channel, snr_db, repeat)
MODEL_BASELINES = ("classical", "ekf", "ma", "wiener")
# "esn_noise" (2026-10-11, WP3): the standard ESN trained on a noise-augmented
# pilot, lambda = 0, primary size only -- the control that separates "the ODE
# residual helps" from "any robustness regularizer helps" (Xia, Chen & Ma 2024)
LEARNED = ("esn", "piesn", "esn_noise")
NOISE_CONTROL = "esn_noise"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def ci95(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float(np.mean(x)), 0.0) if n else (float("nan"), float("nan"))
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(n)
    h = se * stats.t.ppf(0.975, n - 1)
    return m, h


def _iter_groups(df: pd.DataFrame, group_cols: list[str]):
    """groupby that always yields a tuple key (pandas changes the key type
    for a length-1 grouper list between versions)."""
    grouper = group_cols if len(group_cols) > 1 else group_cols[0]
    for key, g in df.groupby(grouper, sort=True):
        yield (key if isinstance(key, tuple) else (key,)), g


def summarize(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in _iter_groups(df, group_cols):
        m, h = ci95(g["ber"].values)
        row = dict(zip(group_cols, key))
        row.update({"ber_mean": m, "ber_ci95": h, "n_repeats": len(g),
                    "train_time_mean_s": g["train_time_s"].mean(),
                    "infer_time_mean_s": g["infer_time_s"].mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def _nearest(values, target: float, log: bool = False) -> float:
    """Closest available grid value to `target` (log-distance for lambda,
    since the lambda grid is geometric); ties resolve to the larger value."""
    vals = [float(v) for v in values]
    exact = [v for v in vals if np.isclose(v, target)]
    if exact:
        return exact[0]

    def dist(v):
        if log and v > 0 and target > 0:
            return abs(np.log10(v) - np.log10(target))
        return abs(v - target)
    return min(vals, key=lambda v: (dist(v), -v))


def resolve_primary_cell(table: pd.DataFrame, primary_lambda: float, primary_n: int
                          ) -> tuple[float, int, bool]:
    """Return (lambda_used, n_used, fallback). The quick smoke-test grid does
    not necessarily contain the full-run primaries (e.g. n_reservoir=100), so
    instead of declaring "insufficient data" we evaluate the nearest cell
    that IS present and flag the substitution in the verdict."""
    lams = table["lambda_phys"][table["lambda_phys"] > 0].unique()
    if len(lams) == 0:
        return float(primary_lambda), int(primary_n), True
    lam_used = _nearest(lams, primary_lambda, log=True)
    ns = table.loc[np.isclose(table["lambda_phys"], lam_used), "n_reservoir"].unique()
    n_used = int(_nearest(ns, primary_n)) if len(ns) else int(primary_n)
    fallback = not (np.isclose(lam_used, primary_lambda) and n_used == int(primary_n))
    return float(lam_used), n_used, fallback


def _dedupe_repeats(g: pd.DataFrame) -> pd.DataFrame:
    """`--resume` appends to the CSV; an interrupted run can leave a duplicated
    (cell, repeat) row. Keep the last one so a merge on `repeat` never fans out."""
    return g.drop_duplicates(subset="repeat", keep="last")


# moved to provenance.json_safe (review item K8, 2026-10-14: every manifest is
# written through it now); the old name stays for main(), the 5c test and the
# gate tools that call analysis._json_safe
_json_safe = pv.json_safe


def _learned_at_primary(df: pd.DataFrame, primary_lambda: float, primary_n: int) -> tuple[pd.DataFrame, float, int]:
    """Learned-receiver rows of the primary cell: standard ESN (lambda=0) and
    PI-ESN (lambda=primary) at n_reservoir=primary, with nearest-cell fallback."""
    learned = df[df["receiver"].isin(LEARNED)]
    if learned.empty:
        return learned, float(primary_lambda), int(primary_n)
    n_used = int(_nearest(learned["n_reservoir"].unique(), primary_n))
    pi_lams = learned.loc[learned["receiver"] == "piesn", "lambda_phys"].unique()
    lam_used = float(_nearest(pi_lams, primary_lambda, log=True)) if len(pi_lams) else float(primary_lambda)
    at_n = learned[learned["n_reservoir"] == n_used]
    keep = ((at_n["receiver"] == "esn") | (at_n["receiver"] == NOISE_CONTROL)
            | ((at_n["receiver"] == "piesn") & np.isclose(at_n["lambda_phys"], lam_used)))
    return at_n[keep], lam_used, n_used


# ---------------------------------------------------------------------------
# chain validation
# ---------------------------------------------------------------------------
CHAIN_TOLERANCE = 0.5          # |sim/analytic - 1| allowed before a cell is flagged


def chain_validation(df: pd.DataFrame, beta: int = BETA_DEFAULT,
                     tolerance: float = CHAIN_TOLERANCE) -> pd.DataFrame:
    """Compare the SIMULATED classical correlator against the analytic
    constant-Eb DCSK BER, per AWGN (snr_db) cell.

    This validates the whole chain -- modulator, channel, SNR definition,
    correlator -- without involving any learned component. The analytic
    curve is the Gaussian approximation (GA), whose tail is pessimistic: a
    correct chain is expected at about 1.00 / 1.00 / 0.99 / 0.92 / 0.63 of it
    at Eb/N0 = 2 / 5 / 8 / 11 / 14 dB (exact DCSK BER, Kolumban et al. 2002
    eq. (13), averaged over the measured bit energies; review item 5e,
    2026-10-14). Far from those values the axis or the modulator is wrong
    and every learned result in the same file is being read against the
    wrong Eb/N0. Run it before interpreting anything else.

    Only AWGN cells are used: the closed form is the AWGN one, and comparing
    a multipath cell against it would flag a correct simulation.
    """
    need = {"channel", "snr_db", "receiver", "ber"}
    if not need <= set(df.columns):
        return pd.DataFrame(columns=["channel", "snr_db", "ebn0_db", "ber_classical",
                                     "ber_analytic", "ratio", "n_repeats", "within_tolerance"])
    cl = df[(df["receiver"] == "classical") & (df["channel"] == "awgn")]
    rows = []
    groups = list(_iter_groups(cl, ["snr_db"])) if len(cl) else []
    for (snr,), g in groups:
        ebn0 = float(np.asarray(lb.snr_db_to_ebn0_db(float(snr), beta)))
        sim = float(g["ber"].mean())
        ana = float(np.asarray(lb.dcsk_ber_awgn(ebn0, beta)))
        ratio = sim / ana if ana > 0 else float("nan")
        rows.append({"channel": "awgn", "snr_db": float(snr), "ebn0_db": ebn0,
                     "ber_classical": sim, "ber_analytic": ana, "ratio": ratio,
                     "n_repeats": int(len(g)),
                     "within_tolerance": bool(np.isfinite(ratio) and abs(ratio - 1.0) <= tolerance)})
    return pd.DataFrame(rows, columns=["channel", "snr_db", "ebn0_db", "ber_classical",
                                       "ber_analytic", "ratio", "n_repeats", "within_tolerance"])


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
# What every BER figure states (review item K1, 2026-10-14): the bars are
# `ber_ci95`, the 95 % CI of the mean over repeats -- the lambda_sensitivity.csv
# number -- with the sample size behind each point, and on a log axis the two
# cases a log axis cannot show are marked, never drawn at an invented value.
CI_CUT_LABEL = "95 % CI reaches BER ≤ 0: bar cut at axis"
ZERO_BER_LABEL = "BER 0 in every repeat (below the axis)"
# Print size (review item K1 v3/v4): every figure is at most as wide as the
# thesis text block -- 14.0 cm (Ege FBE thesis guide, section 2.2 and Ek 1) =
# 5.51 in -- so it prints at 100 % and every text is at its set size: legend
# 8 pt, ticks and axis labels 10 pt, title 12 pt. One figure legend below the
# axes keeps the data area wide and off the curves. Constrained layout counts a
# title's width as one pixel, so a title wider than its axes runs off the
# canvas: the long titles take two lines (K1 v5).
FIG_WIDTH_IN = 5.5
FIG_DPI = 300
LEGEND_BELOW = dict(loc="outside lower center", frameon=False, fontsize=8, handlelength=1.5, columnspacing=1.0)
# Standard ESN and PI-ESN coincide wherever the physics term does not move the
# readout (on the AWGN grid at most points). A hollow ring on a solid line for
# the ESN and a small filled dot on a dashed line, drawn on top, for the PI-ESN
# keep both visible; the values are untouched (review item K1).
SERIES_STYLE = {"esn": dict(markerfacecolor="none", markersize=9, linestyle="-", zorder=2),
                "piesn": dict(markersize=4, linestyle="--", zorder=3)}


def _series_kw(receiver: str, label: str) -> dict:
    return dict(marker="o", capsize=3, label=label, **SERIES_STYLE.get(receiver, {}))


def _ber_ylabel(n_repeats, n_bits=None) -> str:
    """The y label of a BER figure (review item K1): what a point is and how
    many samples are behind it, read from the plotted data -- `n_repeats` of
    every drawn point and the bit count of the rows behind them (a spread
    prints as "12-15"; with no bit-count column the clause is left out)."""
    def span(values):
        v = sorted({int(x) for x in np.asarray(values, dtype=float).ravel() if np.isfinite(x)})
        return "?" if not v else str(v[0]) if len(v) == 1 else f"{v[0]}–{v[-1]}"
    # three short lines: at 10 pt the label fits the axes height of a text-block-wide figure (K1 v3)
    bits = "" if n_bits is None or np.asarray(n_bits).size == 0 else f"\nof {span(n_bits)} test bits each"
    return f"BER: mean over {span(n_repeats)} repeats{bits}\nbars: 95 % CI of the mean"


def _test_bits(rows: pd.DataFrame) -> np.ndarray | None:
    """the bit counts behind BER rows, or None without the column"""
    return rows[QUANTUM].to_numpy(dtype=float) if QUANTUM in rows.columns else None


def _wiener_pilot_bits(source_manifest) -> int | None:
    """The pilot length the Wiener filter was fitted on, from the results
    CSV's own manifest (review item K1). run_experiment fits it on
    `wiener_train_bits or max(train_bits_grid)`, and the CSV stamps Wiener
    rows with the job's train_bits, so the rows cannot tell. None when the
    CSV has no manifest or the manifest no grid: then nothing is claimed."""
    cfg = (source_manifest or {}).get("config") or {}
    grid = cfg.get("train_bits_grid")
    if not grid:
        return None
    return int(cfg.get("wiener_train_bits") or max(grid))


def _ebn0_text(snr_db, beta: int) -> str:
    """'$E_b/N_0$=8.0 dB' for a per-sample SNR grid value: a figure names
    Eb/N0 (`linkbudget.snr_db_to_ebn0_db`), never the simulator's per-sample
    SNR (review item K1)."""
    return rf"$E_b/N_0$={float(np.asarray(lb.snr_db_to_ebn0_db(float(snr_db), beta))):.1f} dB"


def _log_floor(values) -> float:
    """The largest power of ten strictly below every positive value in
    `values`: the bottom of a log BER axis, so every positive mean and CI
    lower end drawn is inside the frame (review item K1). 1e-5 when nothing
    is positive."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if v.size == 0:
        return 1e-5
    floor = 10.0 ** np.floor(np.log10(v.min()))
    return float(floor / 10.0 if floor >= v.min() else floor)


def _draw_ber_series(ax, series) -> tuple[float, bool, bool]:
    """Draw BER lines on a log axis without moving any value (review item K1).

    `series`: one (x, ber_mean, ber_ci95, errorbar kwargs) per line. The frame
    bottom is `_log_floor` of every positive mean and CI lower end, so no
    positive value lies outside the frame (the mean of a cut bar is positive
    and in that set). A CI lower end <= 0, which matplotlib maps far below
    the frame, is cut at the bottom and marked with a filled triangle there.
    A mean of 0 (no error in any repeat) has no place on a log axis: it is
    NaN in the line and marked with an open triangle at the bottom.

    The y limits are fixed here, from the series alone: the bottom is the
    floor, the top is the series' own log autoscale. Nothing drawn later can
    move them, which matters for reference curves: a line drawn with
    scaley=False still enters the data limits, and a curve's values far
    below the frame would widen the autoscale margin. Returns (bottom, any
    bar cut, any zero mean)."""
    pos = []
    for _, m, h, _ in series:
        m, h = np.asarray(m, dtype=float), np.nan_to_num(np.asarray(h, dtype=float))
        pos += [m[m > 0], (m - h)[(m > 0) & (m - h > 0)]]
    floor = _log_floor(np.concatenate(pos) if pos else [])
    cut_any = zero_any = False
    for x, m, h, kw in series:
        x, m = np.asarray(x, dtype=float), np.asarray(m, dtype=float)
        h = np.nan_to_num(np.asarray(h, dtype=float))
        ok = np.isfinite(m) & (m > 0)
        zero = np.isfinite(m) & (m <= 0)
        cut = ok & (m - h <= 0)
        lower = np.where(cut, m - floor, np.where(ok, h, 0.0))
        # yerr as one (2, n) array: a list of arrays sends matplotlib 3.10 through _upcast_err, which warns
        bars = ax.errorbar(x, np.where(ok, m, np.nan), yerr=np.vstack([lower, np.where(ok, h, 0.0)]), **kw)
        color = bars.lines[0].get_color()
        if cut.any():
            ax.plot(x[cut], np.full(int(cut.sum()), floor), "v", color=color,
                    clip_on=False, scalex=False, scaley=False)
            cut_any = True
        if zero.any():
            ax.plot(x[zero], np.full(int(zero.sum()), floor), "v", color=color, markerfacecolor="none",
                    clip_on=False, scalex=False, scaley=False)
            zero_any = True
    ax.set_yscale("log")
    ax.set_ylim(floor, ax.get_ylim()[1])       # the only y-limit call; autoscale is off after it
    return floor, cut_any, zero_any


def _finish_ber_axis(ax, cut_any: bool, zero_any: bool, ylabel: str, ncol: int, **legend_kw) -> None:
    """The y label (`_ber_ylabel`) and the figure legend below the axes, with
    an entry for each marker kind drawn (review item K1); `legend_kw`
    overrides LEGEND_BELOW."""
    ax.set_ylabel(ylabel)
    handles, _ = ax.get_legend_handles_labels()
    if cut_any:
        handles.append(Line2D([], [], marker="v", color="0.3", linestyle="none", label=CI_CUT_LABEL))
    if zero_any:
        handles.append(Line2D([], [], marker="v", color="0.3", markerfacecolor="none", linestyle="none",
                              label=ZERO_BER_LABEL))
    ax.figure.legend(handles=handles, ncol=ncol, **{**LEGEND_BELOW, **legend_kw})


def plot_ber_vs_snr(df: pd.DataFrame, outdir: str, primary_lambda: float = PRIMARY_LAMBDA_DEFAULT,
                    primary_n: int = PRIMARY_N_DEFAULT, beta: int = BETA_DEFAULT,
                    wiener_pilot_bits: int | None = None):
    """BER vs Eb/N0 per (channel, train_bits) at the primary reservoir size.

    The x axis is Eb/N0, not the simulator's per-sample SNR: that is the only
    axis the DCSK literature uses, so it is the only one on which these
    curves can be compared with -- or checked against -- published results
    (`linkbudget.snr_db_to_ebn0_db`).

    The analytic constant-Eb DCSK curve is drawn on every panel. On an AWGN
    panel the simulated classical correlator must lie on it up to the GA
    tail: the curve is the Gaussian approximation, and a correct chain reads
    about 0.63 of it at 14 dB (exact DCSK BER, Kolumban et al. 2002 eq. (13);
    review item 5e, 2026-10-14). If it is off by more than that, the
    modulator or the SNR definition is wrong and no learned curve in the
    figure means anything (`chain_validation` turns that check into a table).
    On a multipath panel the analytic AWGN curve is still drawn, as the
    no-fading reference the fading loss is read against.

    PI-ESN rows are restricted to lambda_phys == primary_lambda: averaging
    over the lambda sweep would blur the curve toward whatever the sweep
    happened to contain.

    Nothing drawn is moved to fit the log axis (review item K1, 2026-10-14).
    The reference curves carry their true values and stay out of the y
    autoscale, so a curve below the data leaves the frame through its
    bottom. Q(sqrt(gamma)) used to be clipped to 1e-5 from 12.6 dB on, which
    read as an error floor. Receiver means are drawn as measured, and the
    frame bottom and the two markers follow `_draw_ber_series`. The bars are
    `ber_ci95`, and the y label gives the repeats and test bits behind each
    point; the analytic curve is labelled as the Gaussian approximation it
    is; the ESN and the PI-ESN stay distinguishable where they coincide
    (`SERIES_STYLE`); the Wiener entry names the pilot it was fitted on
    (`wiener_pilot_bits`, from the results CSV's manifest: the 800-bit fit
    also stands on the 150-bit panel). The figure is the text-block width
    (<= 5.5 in, all text >= 8 pt at print size) with one legend below the
    axes (K1 v3)."""
    learned, lam_used, n_used = _learned_at_primary(df, primary_lambda, primary_n)
    written = []
    tb_values = sorted((learned if not learned.empty else df)["train_bits"].unique())
    labels = dict(RECEIVER_LABELS)
    if wiener_pilot_bits:
        labels["wiener"] = f"{RECEIVER_LABELS['wiener']} (fit on {int(wiener_pilot_bits)}-bit pilot)"
    for channel in df["channel"].unique():
        for train_bits in tb_values:
            fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 5.2), layout="constrained")
            series, reps, bits = [], [], []
            for receiver in ["classical", "ekf", "ma", "wiener", "esn", "piesn", NOISE_CONTROL]:
                if receiver in MODEL_BASELINES:
                    rr = df[(df["channel"] == channel) & (df["receiver"] == receiver)]
                else:
                    rr = learned[(learned["channel"] == channel) & (learned["receiver"] == receiver)
                                 & (learned["train_bits"] == train_bits)]
                if rr.empty:
                    continue
                s = summarize(rr, ["snr_db"]).sort_values("snr_db")
                series.append((np.asarray(lb.snr_db_to_ebn0_db(s["snr_db"].values, beta)), s["ber_mean"].values,
                               s["ber_ci95"].values, _series_kw(receiver, labels.get(receiver, receiver))))
                reps.append(s["n_repeats"].to_numpy(dtype=float))
                if _test_bits(rr) is not None:
                    bits.append(_test_bits(rr))
            if not series:
                plt.close(fig)
                continue
            _, cut_any, zero_any = _draw_ber_series(ax, series)
            lo, hi = ax.get_xlim()
            grid = np.linspace(lo, hi, 200)
            ax.plot(grid, lb.dcsk_ber_awgn(grid, beta), "k--", lw=1.0,
                    label="Analytic DCSK, Gaussian approx. (AWGN)", scaley=False)
            # two reference curves, neither a ceiling for the receivers here
            # (2026-10-12): the NR-DCSK P -> inf limit (noise x noise removed)
            # and the perfect-reference bound Q(sqrt(gamma))
            ax.plot(grid, lb.dcsk_ber_floor(grid), "k:", lw=1.0,
                    label=r"NR-DCSK limit ($P\to\infty$)", scaley=False)
            ax.plot(grid, lb.dcsk_ber_perfect_reference(grid), "k-.", lw=1.0,
                    label=r"Perfect reference $Q(\sqrt{\gamma})$", scaley=False)
            ax.set_xlabel(r"$E_b/N_0$ (dB)")
            # two lines: on one, the 12 pt title ran off the 5.5 in canvas (K1 v5)
            ax.set_title(f"channel={channel}, train_bits={train_bits}\nN={n_used}, lambda={lam_used:g}")
            _finish_ber_axis(ax, cut_any, zero_any,
                             _ber_ylabel(np.concatenate(reps), np.concatenate(bits) if bits else None), ncol=2)
            ax.grid(True, which="both", alpha=0.3)
            fname = os.path.join(outdir, f"ber_vs_ebn0_{channel}_train{train_bits}.png")
            fig.savefig(fname, dpi=FIG_DPI)
            written.append(fname)
            plt.close(fig)
            print("wrote", fname)
    return written


def plot_ber_vs_trainsize(df: pd.DataFrame, outdir: str, primary_lambda: float = PRIMARY_LAMBDA_DEFAULT,
                          primary_n: int = PRIMARY_N_DEFAULT, beta: int = BETA_DEFAULT):
    """BER vs pilot length per channel at the middle grid SNR, primary cell.
    The title names that SNR as Eb/N0 (review item K1: it read "SNR=-8 dB",
    the per-sample SNR, for the 8 dB point). The axis is linear, so the
    `ber_ci95` bars are drawn as they are; the y label gives the sample
    size, the ESN and the PI-ESN stay distinguishable (`SERIES_STYLE`) and
    the figure is the text-block width with its legend below the axes (K1)."""
    learned, lam_used, n_used = _learned_at_primary(df, primary_lambda, primary_n)
    written = []
    for channel in learned["channel"].unique():
        snrs = sorted(learned["snr_db"].unique())
        target_snr = snrs[len(snrs) // 2]
        sub = learned[(learned["channel"] == channel) & (learned["snr_db"] == target_snr)]
        if sub.empty:
            continue
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 4.2), layout="constrained")
        reps = []
        for receiver in LEARNED:
            rr = sub[sub["receiver"] == receiver]
            if rr.empty:
                continue
            s = summarize(rr, ["train_bits"]).sort_values("train_bits")
            ax.errorbar(s["train_bits"].values, s["ber_mean"].values, yerr=s["ber_ci95"].values,
                        **_series_kw(receiver, RECEIVER_LABELS[receiver]))
            reps.append(s["n_repeats"].to_numpy(dtype=float))
        ax.set_xlabel("Training bits")
        ax.set_ylabel(_ber_ylabel(np.concatenate(reps), _test_bits(sub)))
        # two lines: on one, the 12 pt title ran off the 5.5 in canvas (K1 v5)
        ax.set_title(f"channel={channel}, {_ebn0_text(target_snr, beta)}\nN={n_used}, lambda={lam_used:g}")
        fig.legend(*ax.get_legend_handles_labels(), ncol=3, **LEGEND_BELOW)
        ax.grid(True, alpha=0.3)
        fname = os.path.join(outdir, f"ber_vs_trainsize_{channel}.png")
        fig.savefig(fname, dpi=FIG_DPI)
        written.append(fname)
        plt.close(fig)
        print("wrote", fname)
    return written


def lambda_sensitivity(df: pd.DataFrame, primary_n: int = PRIMARY_N_DEFAULT) -> pd.DataFrame:
    """BER mean / 95% CI per (channel, snr_db, train_bits, lambda_phys) for the
    learned receivers at the primary reservoir size (lambda_phys = 0 is the
    standard ESN). The lambda sweep runs only at primary_n (cost bound), so
    restricting to that N is what makes the rows comparable; a quick-run grid
    without primary_n falls back to the nearest N present (`n_reservoir` column).
    The axis is the ESN / PI-ESN pair only: the noise-trained control carries
    lambda = 0 but is a different receiver, not a lambda value (2026-10-12)."""
    learned = df[df["receiver"].isin(("esn", "piesn"))]
    cols = ["channel", "snr_db", "train_bits", "n_reservoir", "lambda_phys", "ber_mean", "ber_ci95",
            "n_repeats", "train_time_mean_s", "infer_time_mean_s"]
    if learned.empty:
        return pd.DataFrame(columns=cols)
    n_used = int(_nearest(learned["n_reservoir"].unique(), primary_n))
    sub = learned[learned["n_reservoir"] == n_used]
    keys = ["channel", "snr_db", "train_bits", "lambda_phys"]
    tab = summarize(sub, keys)
    tab.insert(3, "n_reservoir", n_used)
    if "est_mse_x" in sub.columns:
        est = sub.groupby(keys, sort=True)[["est_mse_x", "est_snr_gain_db"]].mean().reset_index()
        est = est.rename(columns={"est_mse_x": "est_mse_x_mean", "est_snr_gain_db": "est_snr_gain_db_mean"})
        tab = tab.merge(est, on=keys, how="left")
    return tab.sort_values(keys).reset_index(drop=True)


def plot_ber_vs_lambda(df: pd.DataFrame, outdir: str, primary_n: int = PRIMARY_N_DEFAULT,
                       beta: int = BETA_DEFAULT):
    """One figure per channel: BER vs lambda_phys (categorical x-axis so the
    lambda=0 standard-ESN point sits on the same axis as the geometric grid),
    one line per (train_bits, snr_db), labelled by Eb/N0 (review item K1: the
    legend read the per-sample SNR, "SNR=-8 dB" for the 8 dB point). The log
    axis follows `_draw_ber_series`: no value moved, the frame bottom below
    every positive value, `ber_ci95` bars."""
    tab = lambda_sensitivity(df, primary_n)
    written = []
    if tab.empty:
        return written
    for channel in tab["channel"].unique():
        sub = tab[tab["channel"] == channel]
        lambdas = sorted(sub["lambda_phys"].unique())
        xpos = {lam: i for i, lam in enumerate(lambdas)}
        snrs = sorted(sub["snr_db"].unique())
        cmap = plt.get_cmap("viridis")
        linestyles = ["-", "--", "-.", ":"]
        # the (train_bits x snr) legend goes below the axes: inside it would hide the data
        fig, ax = plt.subplots(figsize=(FIG_WIDTH_IN, 5.0), layout="constrained")
        series = []
        for j, tb in enumerate(sorted(sub["train_bits"].unique())):
            for i, snr in enumerate(snrs):
                s = sub[(sub["train_bits"] == tb) & (sub["snr_db"] == snr)].sort_values("lambda_phys")
                if s.empty:
                    continue
                series.append(([xpos[l] for l in s["lambda_phys"]], s["ber_mean"].values, s["ber_ci95"].values,
                               dict(marker="o", capsize=3, color=cmap(i / max(1, len(snrs) - 1)),
                                    linestyle=linestyles[j % len(linestyles)],
                                    label=f"{_ebn0_text(snr, beta)}, train_bits={tb}")))
        _, cut_any, zero_any = _draw_ber_series(ax, series)
        ax.set_xticks(range(len(lambdas)))
        ax.set_xticklabels([f"{lam:g}" for lam in lambdas])
        ax.set_xlabel("lambda_phys (0 = standard ESN)")
        ax.set_title(f"channel={channel}, N={int(sub['n_reservoir'].iloc[0])}")
        rows = df[df["receiver"].isin(("esn", "piesn")) & (df["channel"] == channel)
                  & (df["n_reservoir"] == int(sub["n_reservoir"].iloc[0]))]
        # handles 3 em long: the dashes of the 800-bit lines must read as dashes in the legend (K1 v4)
        _finish_ber_axis(ax, cut_any, zero_any, _ber_ylabel(sub["n_repeats"].to_numpy(dtype=float), _test_bits(rows)),
                         ncol=2, handlelength=3.0)
        ax.grid(True, which="both", alpha=0.3)
        fname = os.path.join(outdir, f"ber_vs_lambda_{channel}.png")
        fig.savefig(fname, dpi=FIG_DPI)
        written.append(fname)
        plt.close(fig)
        print("wrote", fname)
    return written


def cost_table(df: pd.DataFrame) -> pd.DataFrame:
    """Mean training and inference time per (channel, receiver, train_bits,
    n_reservoir), with `n_rows`, the number of results rows behind each mean.

    Training time depends on the pilot length, so each pilot is its own row
    (external review 2026-10-13, item 5a: pooled over the 150- and 800-bit
    pilots, the PI-ESN / ESN training ratio at N = 100 read 4.5x where it is
    9.5x and 3.2x). Rows are pooled over snr_db, repeat and, for the PI-ESN,
    lambda_phys: the training time does not depend on lambda (the residual
    is evaluated in every fine-tune epoch at any lambda > 0) [2026-10-17,
    step 18 (D5): no longer over channel -- each channel is its own row,
    `channel` the first column. Pooled, a WP4 file's AWGN and multipath rows
    would mix (the class of item 5a), e.g. the Wiener fit time on a copy of
    a WP3 CSV resumed with multipath rows (0 in the WP3 rows, K7). On the
    AWGN-only WP3 CSVs the table is the old one plus channel = awgn]. The model
    baselines run once per cell and carry the harness placeholder
    train_bits = train_bits_grid[0] (run_experiment.py, module docstring);
    their cost does not depend on a pilot, so their train_bits is left
    empty. Their train_time_s is 0: nothing is trained per row -- except the
    Wiener FIR's fit on the largest pilot, timed since 2026-10-17 (side
    finding K7; the WP3 CSVs carry 0 for it, a file written since carries
    the fit, the pilot itself not included).
    """
    cols = ["channel", "receiver", "train_bits", "n_reservoir", "n_rows", "train_time_mean_s",
            "infer_time_mean_s"]
    base = df["receiver"].isin(MODEL_BASELINES)
    parts = []
    if (~base).any():
        parts.append(summarize(df[~base], ["channel", "receiver", "train_bits", "n_reservoir"]))
    if base.any():
        parts.append(summarize(df[base], ["channel", "receiver", "n_reservoir"]).assign(train_bits=pd.NA))
    if not parts:
        return pd.DataFrame(columns=cols)
    tab = pd.concat(parts, ignore_index=True).rename(columns={"n_repeats": "n_rows"})
    tab["train_bits"] = tab["train_bits"].astype("Int64")
    return (tab.sort_values(["channel", "receiver", "train_bits", "n_reservoir"], na_position="first")[cols]
            .reset_index(drop=True))


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
QUANTUM = "n_test_bits"   # the per-row bit count of a results CSV (K10)
EXACT_MAX_N = 53          # the exact p is guaranteed to fit float64 up to 53 non-zero differences
PAIRED_TEST = ("BER: Wilcoxon signed-rank on integer error-count differences, zeros dropped, "
               "midranks for ties, exact sign-flip null for n_eff <= EXACT_MAX_N, two-sided "
               "p = min(1, 2 * smaller tail); est_mse_x: scipy.stats.wilcoxon defaults")


def error_counts(ber, n_bits) -> np.ndarray:
    """The error counts k = ber * n_bits behind BER values measured on n_bits
    bits (external review 2026-10-13, K10). A BER is the float k / n_bits;
    rint(ber * n_bits) recovers k under either CSV parser (pandas' default
    one is up to 77 ulps off at 300 bits). ValueError when n_bits is not a
    positive integer, or a value is off the 1/n_bits grid (|ber * n_bits -
    k| > 1e-6) or outside [0, n_bits]: it is not a BER of n_bits bits."""
    n = float(n_bits)
    if not (np.isfinite(n) and n > 0 and n == np.rint(n)):
        raise ValueError(f"n_bits must be a positive integer, got {n_bits!r}")
    x = np.asarray(ber, dtype=float) * n
    k = np.rint(x)
    if not np.all(np.isfinite(x)) or np.any(np.abs(x - k) > 1e-6) or np.any((k < 0) | (k > n)):
        raise ValueError(f"values are not BERs of {int(n)} bits (off the 1/{int(n)} grid)")
    return k.astype(np.int64)


def signed_rank_p(dk) -> float:
    """Two-sided Wilcoxon signed-rank p-value of integer paired differences
    dk, from the exact conditional sign-flip null (K10):

      * zero differences are dropped (zero_method='wilcox'); n_eff is the
        number left, and n_eff = 0 gives NaN (the test is undefined);
      * ties in |dk| get midranks; T+ is the sum of the positive ranks;
      * null: all 2**n_eff sign vectors equally likely, counted exactly by a
        DP over the doubled midranks (Python ints, no sampling);
      * two-sided p = min(1, 2 * min(P(T+ <= t), P(T+ >= t))). The null is
        symmetric about mu = sum(ranks) / 2, so this equals
        P(|T+ - mu| >= |t - mu|); one non-zero difference gives p = 1.

    No normal approximation at any n_eff: at the cited p-values it was off
    by up to a factor 4.8e4 (vault 11, K10). p = min(1, 2 * c / 2**n_eff)
    with c the smaller tail count, an integer. Below the cap 2 * c <=
    2**n_eff, so p is the exact rational in float64 for n_eff <= 53
    (EXACT_MAX_N); a larger n_eff raises instead of rounding or switching
    method. At the centre of the null 2 * c exceeds 2**n_eff and the cap
    gives exactly 1.0 (e.g. dk = [1, -1, 2, -2])."""
    d = np.asarray(dk)
    if not np.issubdtype(d.dtype, np.integer):
        raise TypeError(f"signed_rank_p takes integer differences (error counts), got {d.dtype}")
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float("nan")
    if n > EXACT_MAX_N:
        raise ValueError(f"{n} non-zero differences > EXACT_MAX_N = {EXACT_MAX_N}: the exact p is "
                         "not representable in float64, and no approximation is substituted")
    r2 = [int(v) for v in np.rint(2 * stats.rankdata(np.abs(d), method="average"))]
    t = sum(r for r, v in zip(r2, d) if v > 0)
    total = sum(r2)
    count = [1] + [0] * total               # count[s]: sign vectors with 2 * T+ = s
    for r in r2:
        for s in range(total, r - 1, -1):
            count[s] += count[s - r]
    tail = min(sum(count[:t + 1]), sum(count[t:]))
    return min(1.0, 2 * tail / 2 ** n)


def error_count_sum(a, b, n_bits) -> int:
    """S = sum(k_a - k_b) over the pairs finite on both sides: the direction
    of a paired BER comparison, in integers (K10). The float mean of the BER
    differences can sit 1 ulp off zero where S = 0."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    return int((error_counts(a[ok], n_bits) - error_counts(b[ok], n_bits)).sum())


def pair_quantum(*sides) -> int:
    """The bit count n of ONE paired BER comparison (K10): `sides` are the
    bit-count columns of its pairs, both sides; every value must be the same
    positive integer. Checked per comparison, never per file: a results CSV
    may mix n_test_bits (a --quick run appended)."""
    v = pd.unique(np.concatenate([np.asarray(s, dtype=float).ravel() for s in sides]))
    if len(v) != 1 or not (np.isfinite(v[0]) and v[0] > 0 and v[0] == np.rint(v[0])):
        raise ValueError(f"a paired BER comparison needs one bit count, got {sorted(v.tolist())}")
    return int(v[0])


def need_columns(frame: pd.DataFrame, *cols: str) -> pd.DataFrame:
    """frame[list(cols)], or a ValueError that names the missing columns
    (K10: a BER test without the bit count of each BER cannot be done)."""
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"the paired BER test needs column(s) {missing}: the bit count behind "
                         "each BER (external review 2026-10-13, K10)")
    return frame[list(cols)]


def _wilcoxon_p(a: np.ndarray, b: np.ndarray, *, n_bits) -> float:
    """Paired two-sided Wilcoxon signed-rank p-value of a - b; NaN when the
    test is undefined. `n_bits` is keyword-only without a default, so no BER
    caller falls back to the float path by omission (K10):

      * an int: a and b are BERs of n_bits bits; pairs with a non-finite
        value are dropped and `signed_rank_p` runs on the error-count
        differences;
      * None: a continuous metric (est_mse_x): scipy.stats.wilcoxon with its
        defaults, unchanged.

    scipy < 1.9 raises ValueError for all-zero differences while newer
    versions return p = 1.0 with a RuntimeWarning -- both would let an
    all-tied cell masquerade as "tested and not significant", so the all-zero
    case is NaN on both paths."""
    if n_bits is not None:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        ok = np.isfinite(a) & np.isfinite(b)
        return signed_rank_p(error_counts(a[ok], n_bits) - error_counts(b[ok], n_bits))
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or np.all(d == 0):
        return float("nan")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p = stats.wilcoxon(d)
    except ValueError:
        return float("nan")
    return float(p)


def benjamini_hochberg(p) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted p-values (step-up). NaN inputs (cells
    whose test was undefined) are left NaN and do not count toward m; the
    output is >= the raw p, clipped to 1 and monotone in the raw p."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    mask = np.isfinite(p)
    m = int(mask.sum())
    if m == 0:
        return out
    pv = p[mask]
    order = np.argsort(pv, kind="mergesort")
    ranked = pv[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.clip(adj, 0.0, 1.0)
    out[mask] = res
    return out


# The noise arm's BH families: one family per claim, chosen by principle (the
# tests each claim quantifies over; review item 5f, 2026-10-14; sensitivities
# (B) joint 20 and (C) 50-test in vault 11). The control-vs-ESN test of a cell
# does not depend on lambda: NOISE_VS_ESN_TEST identifies it, and its family is
# the distinct tests of a (channel, n_reservoir). The control-vs-PI-ESN test is
# one per ablation row; its family is the cells of a (channel, n_reservoir,
# lambda). The channel and the reservoir size are in every key: another
# channel's or another size's cells are other tests, and another claim.
NOISE_VS_ESN_TEST = ("channel", "snr_db", "train_bits", "n_reservoir")
NOISE_VS_ESN_FAMILY = ("channel", "n_reservoir")
NOISE_VS_PIESN_FAMILY = ("channel", "n_reservoir", "lambda_phys")


def bh_by_family(table: pd.DataFrame, p_col: str, family, test=None) -> np.ndarray:
    """`benjamini_hochberg` of table[p_col] within each family -- the rows
    sharing the `family` columns -- over the family's DISTINCT tests (review
    item 5f, 2026-10-14). `test` names the columns that identify one test:
    rows sharing them repeat that test, must carry the same p (ValueError
    otherwise), count once in m and all get its adjusted value; test=None:
    every row is its own test. The repeats are removed explicitly instead of
    relying on BH being unchanged when every test is repeated k times: that
    holds only when all tests repeat equally often (a cell missing one
    lambda row breaks it). NaN p (an undefined test, or a row without the
    comparison) stays NaN and does not count in m. Returns an array aligned
    with the rows of `table`."""
    p = table[p_col].to_numpy(dtype=float)
    out = np.full(len(table), np.nan)
    for rows in table.groupby(list(family), sort=False).indices.values():
        if test is None:
            out[rows] = benjamini_hochberg(p[rows])
            continue
        tests = list(table.iloc[rows].groupby(list(test), sort=False).indices.values())
        distinct = np.array([p[rows[t[0]]] for t in tests])
        for t, v in zip(tests, distinct):
            if not np.array_equal(p[rows[t]], np.full(len(t), v), equal_nan=True):
                raise ValueError(f"{p_col}: rows of one test ({', '.join(test)}) carry different p "
                                 f"values {p[rows[t]].tolist()}")
        for t, v in zip(tests, benjamini_hochberg(distinct)):
            out[rows[t]] = v
    return out


def _paired_block(base: pd.DataFrame, pi: pd.DataFrame, name: str, alpha: float = ALPHA) -> dict:
    """vs-<name> comparison of a baseline's BER against PI-ESN BER on matching
    repeats. Delta = baseline - piesn (positive = PI-ESN better); test and
    direction on the error counts of the pairs' own bit count (K10)."""
    cols = ["repeat", "ber", QUANTUM]
    pairs = need_columns(base, *cols).merge(need_columns(pi, *cols), on="repeat",
                                             suffixes=("_base", "_piesn")).sort_values("repeat")
    n = len(pairs)
    if n < MIN_PAIRS:
        return {f"n_pairs_{name}": n, f"mean_delta_{name}_minus_piesn": float("nan"),
                f"wilcoxon_p_{name}": float("nan"), f"piesn_better_{name}": False}
    delta = pairs["ber_base"].values - pairs["ber_piesn"].values
    nb = pair_quantum(pairs[f"{QUANTUM}_base"], pairs[f"{QUANTUM}_piesn"])
    p = _wilcoxon_p(pairs["ber_base"].values, pairs["ber_piesn"].values, n_bits=nb)
    s = error_count_sum(pairs["ber_base"].values, pairs["ber_piesn"].values, nb)
    return {f"n_pairs_{name}": n, f"mean_delta_{name}_minus_piesn": float(delta.mean()),
            f"wilcoxon_p_{name}": p, f"piesn_better_{name}": bool(s > 0 and p < alpha)}


def _noise_control_block(esn_g: pd.DataFrame, noise_g: pd.DataFrame, alpha: float = ALPHA) -> dict:
    """The noise-trained control against the standard ESN of the same cell,
    paired on repeat. Delta = esn - esn_noise (positive = the control better);
    test and direction on error counts (K10)."""
    cols = ["repeat", "ber", QUANTUM]
    pairs = need_columns(esn_g, *cols).merge(need_columns(noise_g, *cols), on="repeat",
                                              suffixes=("_esn", "_noise")).sort_values("repeat")
    n = len(pairs)
    if n < MIN_PAIRS:
        return {"n_pairs_esn_noise_vs_esn": n, "mean_delta_esn_minus_esn_noise": float("nan"),
                "wilcoxon_p_esn_noise_vs_esn": float("nan"), "esn_noise_better_esn": False}
    delta = pairs["ber_esn"].values - pairs["ber_noise"].values
    nb = pair_quantum(pairs[f"{QUANTUM}_esn"], pairs[f"{QUANTUM}_noise"])
    p = _wilcoxon_p(pairs["ber_esn"].values, pairs["ber_noise"].values, n_bits=nb)
    s = error_count_sum(pairs["ber_esn"].values, pairs["ber_noise"].values, nb)
    return {"n_pairs_esn_noise_vs_esn": n, "mean_delta_esn_minus_esn_noise": float(delta.mean()),
            "wilcoxon_p_esn_noise_vs_esn": p, "esn_noise_better_esn": bool(s > 0 and p < alpha)}


def paired_ablation_test(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (channel, snr_db, train_bits, n_reservoir, lambda_phys>0):

      * vs-ESN: PI-ESN BER against the standard-ESN BER of the SAME cell
        (same n_reservoir, lambda_phys = 0), paired on `repeat` (same reservoir
        seed / Chua realization / channel draw, so the pair differs only by
        the physics term) -> n_pairs, n_zero_diff, mean_delta_esn_minus_piesn,
        wilcoxon_p_esn, piesn_better_esn, p_bh (BH-adjusted across all rows);
      * vs-classical and, when ekf rows exist, vs-ekf: those baselines do not
        depend on train_bits / n_reservoir / lambda_phys, so they are matched
        on (channel, snr_db, repeat) to every learned cell;
      * est_mse_x_delta_esn_minus_piesn / est_better: the same paired test on
        the state-estimation MSE, to separate "the physics term improved the
        reconstruction" from "it improved the bit decisions";
      * when esn_noise rows exist (2026-10-11): vs-esn_noise, the PI-ESN
        against the noise-trained control of the same cell (delta =
        esn_noise - piesn, `piesn_better_esn_noise`), and the control
        against the standard ESN (mean_delta_esn_minus_esn_noise,
        wilcoxon_p_esn_noise_vs_esn, esn_noise_better_esn: does a
        physics-free regularizer help at all?). Information for the thesis
        text; the pre-registered scenario rules do not read these columns.
        Each raw p is followed by its BH column (review item 5f,
        2026-10-14), one family per claim (`bh_by_family`):
        `p_bh_esn_noise` over the cells of each (channel, n_reservoir,
        lambda_phys); `p_bh_esn_noise_vs_esn` over the distinct
        control-vs-ESN tests of each (channel, n_reservoir) -- the test of
        a cell does not depend on lambda, so its lambda rows repeat ONE
        test, counted once and given one value. NaN p (an undefined test;
        a row without the control) stays NaN and is not counted; the two
        flags stay on the raw p.

    Cells with fewer than MIN_PAIRS ESN/PI-ESN pairs are skipped. Deltas are
    baseline - piesn (positive = PI-ESN better); `piesn_better_*` requires a
    positive error-count sum (the sign of the mean delta, in integers) AND
    p < ALPHA. Every BER p is `signed_rank_p` on the error counts of the
    comparison's own bit count (`n_test_bits`, one value per comparison;
    K10).
    """
    learned = df[df["receiver"].isin(LEARNED)]
    baselines = {name: need_columns(df[df["receiver"] == name], "channel", "snr_db", "repeat", "ber", QUANTUM)
                 for name in MODEL_BASELINES if (df["receiver"] == name).any()}
    has_est = "est_mse_x" in df.columns
    rows = []
    for (channel, snr, tb, n_res), g in _iter_groups(learned, ["channel", "snr_db", "train_bits", "n_reservoir"]):
        esn_g = _dedupe_repeats(g[g["receiver"] == "esn"])
        pi_all = g[(g["receiver"] == "piesn") & (g["lambda_phys"] > 0)]
        for (lam,), pi_g in _iter_groups(pi_all, ["lambda_phys"]):
            pi_g = _dedupe_repeats(pi_g)
            cols = ["repeat", "ber", QUANTUM]
            pairs = need_columns(esn_g, *cols).merge(need_columns(pi_g, *cols), on="repeat",
                                                     suffixes=("_esn", "_piesn")).sort_values("repeat")
            n = len(pairs)
            if n < MIN_PAIRS:
                continue
            delta = pairs["ber_esn"].values - pairs["ber_piesn"].values
            nb = pair_quantum(pairs[f"{QUANTUM}_esn"], pairs[f"{QUANTUM}_piesn"])
            p = _wilcoxon_p(pairs["ber_esn"].values, pairs["ber_piesn"].values, n_bits=nb)
            s = error_count_sum(pairs["ber_esn"].values, pairs["ber_piesn"].values, nb)
            row = {"channel": channel, "snr_db": snr, "train_bits": tb, "n_reservoir": n_res,
                   "lambda_phys": lam, "n_pairs": n, "n_zero_diff": int(np.sum(delta == 0)),
                   "mean_delta_esn_minus_piesn": float(delta.mean()), "wilcoxon_p_esn": p,
                   "piesn_better_esn": bool(s > 0 and p < ALPHA)}
            for name, base in baselines.items():
                bl = base[(base["channel"] == channel) & (base["snr_db"] == snr)]
                row.update(_paired_block(_dedupe_repeats(bl), pi_g, name))
            noise_g = _dedupe_repeats(g[g["receiver"] == NOISE_CONTROL])
            if len(noise_g):
                row.update(_paired_block(noise_g, pi_g, NOISE_CONTROL))
                row.update(_noise_control_block(esn_g, noise_g))
            est_delta, est_better, n_est = float("nan"), False, 0
            if has_est:
                pe = esn_g[["repeat", "est_mse_x"]].merge(pi_g[["repeat", "est_mse_x"]], on="repeat",
                                                          suffixes=("_esn", "_piesn")).dropna()
                n_est = len(pe)
                if n_est >= MIN_PAIRS:
                    d_e = pe["est_mse_x_esn"].values - pe["est_mse_x_piesn"].values
                    p_e = _wilcoxon_p(pe["est_mse_x_esn"].values, pe["est_mse_x_piesn"].values, n_bits=None)
                    est_delta = float(d_e.mean())
                    est_better = bool(est_delta > 0 and p_e < ALPHA)
            row.update({"n_pairs_est": n_est, "est_mse_x_delta_esn_minus_piesn": est_delta,
                        "est_better": est_better})
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out.insert(out.columns.get_loc("wilcoxon_p_esn") + 1, "p_bh", benjamini_hochberg(out["wilcoxon_p_esn"].values))
        # the noise arm: one BH family per claim, right after each raw p (review item 5f)
        if "wilcoxon_p_esn_noise" in out.columns:
            out.insert(out.columns.get_loc("wilcoxon_p_esn_noise") + 1, "p_bh_esn_noise",
                       bh_by_family(out, "wilcoxon_p_esn_noise", NOISE_VS_PIESN_FAMILY))
        if "wilcoxon_p_esn_noise_vs_esn" in out.columns:
            out.insert(out.columns.get_loc("wilcoxon_p_esn_noise_vs_esn") + 1, "p_bh_esn_noise_vs_esn",
                       bh_by_family(out, "wilcoxon_p_esn_noise_vs_esn", NOISE_VS_ESN_FAMILY,
                                    test=NOISE_VS_ESN_TEST))
    return out


MATCHED_COST_COLS = ["channel", "snr_db", "train_bits", "n_piesn", "n_esn", "n_pairs",
                     "mean_delta_esn_minus_piesn", "wilcoxon_p", "piesn_not_worse",
                     "n_pairs_size", "mean_delta_size", "wilcoxon_p_size", "esn_small_worse",
                     "infer_time_piesn_s", "infer_time_esn_s", "train_time_piesn_s", "train_time_esn_s"]


def matched_cost_test(df: pd.DataFrame, primary_lambda: float = PRIMARY_LAMBDA_DEFAULT,
                      alpha: float = ALPHA) -> pd.DataFrame:
    """Scenario-4 evidence: for every N in the reservoir grid except the
    largest, PI-ESN (lambda = primary) at N against the standard ESN at the
    NEXT LARGER N, paired by repeat within (channel, snr_db, train_bits).

    `piesn_not_worse` is True when the smaller PI-ESN is not significantly
    worse: Wilcoxon p >= alpha, or the error-count sum (ESN@N+ minus
    PI-ESN@N; K10) is favourable, or the test is undefined (all ties). Inference and training
    times of the two paired row sets are averaged so the cost side of the
    claim comes from the same runs as the error side.

    CONTROL ARM (`esn_small_worse`): the same paired test between the
    STANDARD ESN at N and at the next larger N. Without it the comparison is
    uninterpretable -- if capacity buys nothing between N and 2N, then the
    standard ESN at N is also "not worse" at 2N and the matched-cost result
    is reservoir saturation, not a contribution of the physics residual.
    `summarize_matched_cost` therefore requires the control to fire before it
    marks the scenario supported.
    """
    required = {"channel", "snr_db", "train_bits", "n_reservoir", "lambda_phys", "receiver",
                "repeat", "ber", "infer_time_s", "train_time_s"}
    if not required <= set(df.columns):
        return pd.DataFrame(columns=MATCHED_COST_COLS)
    learned = df[df["receiver"].isin(LEARNED)]
    n_grid = sorted(int(v) for v in learned["n_reservoir"].unique())
    rows = []
    cols = ["repeat", "ber", "infer_time_s", "train_time_s", QUANTUM]
    for n_small, n_large in zip(n_grid[:-1], n_grid[1:]):
        pi = learned[(learned["receiver"] == "piesn") & (learned["n_reservoir"] == n_small)
                     & np.isclose(learned["lambda_phys"], primary_lambda)]
        es = learned[(learned["receiver"] == "esn") & (learned["n_reservoir"] == n_large)]
        es_small = learned[(learned["receiver"] == "esn") & (learned["n_reservoir"] == n_small)]
        for (channel, snr, tb), pi_g in _iter_groups(pi, ["channel", "snr_db", "train_bits"]):
            same = lambda d: d[(d["channel"] == channel) & (d["snr_db"] == snr) & (d["train_bits"] == tb)]
            es_g = same(es)
            pairs = need_columns(_dedupe_repeats(es_g), *cols).merge(
                need_columns(_dedupe_repeats(pi_g), *cols), on="repeat",
                suffixes=("_esn", "_piesn")).sort_values("repeat")
            if len(pairs) < MIN_PAIRS:
                continue
            delta = pairs["ber_esn"].values - pairs["ber_piesn"].values
            nb = pair_quantum(pairs[f"{QUANTUM}_esn"], pairs[f"{QUANTUM}_piesn"])
            p = _wilcoxon_p(pairs["ber_esn"].values, pairs["ber_piesn"].values, n_bits=nb)
            s = error_count_sum(pairs["ber_esn"].values, pairs["ber_piesn"].values, nb)
            not_worse = bool(np.isnan(p) or p >= alpha or s > 0)

            # control: does capacity buy the STANDARD ESN anything from N to 2N?
            ctrl = need_columns(_dedupe_repeats(same(es_small)), "repeat", "ber", QUANTUM).merge(
                need_columns(_dedupe_repeats(es_g), "repeat", "ber", QUANTUM), on="repeat",
                suffixes=("_small", "_large")).sort_values("repeat")
            if len(ctrl) >= MIN_PAIRS:
                d_size = ctrl["ber_small"].values - ctrl["ber_large"].values  # >0: smaller is worse
                nb_size = pair_quantum(ctrl[f"{QUANTUM}_small"], ctrl[f"{QUANTUM}_large"])
                p_size = _wilcoxon_p(ctrl["ber_small"].values, ctrl["ber_large"].values, n_bits=nb_size)
                s_size = error_count_sum(ctrl["ber_small"].values, ctrl["ber_large"].values, nb_size)
                size_worse = bool(not np.isnan(p_size) and p_size < alpha and s_size > 0)
                mean_d_size, n_size = float(d_size.mean()), len(ctrl)
            else:
                p_size, size_worse, mean_d_size, n_size = float("nan"), False, float("nan"), len(ctrl)

            rows.append({"channel": channel, "snr_db": snr, "train_bits": tb, "n_piesn": n_small,
                         "n_esn": n_large, "n_pairs": len(pairs),
                         "mean_delta_esn_minus_piesn": float(delta.mean()), "wilcoxon_p": p,
                         "piesn_not_worse": not_worse,
                         "n_pairs_size": n_size, "mean_delta_size": mean_d_size,
                         "wilcoxon_p_size": p_size, "esn_small_worse": size_worse,
                         "infer_time_piesn_s": float(pairs["infer_time_s_piesn"].mean()),
                         "infer_time_esn_s": float(pairs["infer_time_s_esn"].mean()),
                         "train_time_piesn_s": float(pairs["train_time_s_piesn"].mean()),
                         "train_time_esn_s": float(pairs["train_time_s_esn"].mean())})
    return pd.DataFrame(rows, columns=MATCHED_COST_COLS)


def summarize_matched_cost(mc: pd.DataFrame, frac_required: float = MATCHED_COST_FRAC) -> pd.DataFrame:
    """Per (n_piesn, n_esn) pair: fraction of cells where the smaller PI-ESN
    is not worse than the larger standard ESN, the fraction where the control
    fires (capacity actually matters for the standard ESN over the same
    step), mean inference times, and the scenario-4 verdict.

    `supported` requires all three: the smaller PI-ESN keeps up
    (frac_not_worse >= frac_required), capacity is genuinely worth something
    in this range (frac_size_matters >= frac_required -- otherwise the result
    is reservoir saturation and says nothing about the physics term), and the
    smaller receiver is actually cheaper at inference. The time columns are
    means over all cells of the pair, both pilots pooled; the training cost
    per pilot is in `cost_table` (2026-10-13, item 5a)."""
    cols = ["n_piesn", "n_esn", "n_cells", "frac_not_worse", "frac_size_matters",
            "infer_time_piesn_s", "infer_time_esn_s", "infer_time_ratio",
            "train_time_piesn_s", "train_time_esn_s", "supported"]
    if mc.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for (n_small, n_large), g in _iter_groups(mc, ["n_piesn", "n_esn"]):
        t_pi, t_esn = float(g["infer_time_piesn_s"].mean()), float(g["infer_time_esn_s"].mean())
        frac = _frac(g["piesn_not_worse"])
        frac_size = _frac(g["esn_small_worse"]) if "esn_small_worse" in g.columns else 0.0
        rows.append({"n_piesn": int(n_small), "n_esn": int(n_large), "n_cells": int(len(g)),
                     "frac_not_worse": frac, "frac_size_matters": frac_size,
                     "infer_time_piesn_s": t_pi, "infer_time_esn_s": t_esn,
                     "infer_time_ratio": (t_pi / t_esn if t_esn > 0 else float("nan")),
                     "train_time_piesn_s": float(g["train_time_piesn_s"].mean()),
                     "train_time_esn_s": float(g["train_time_esn_s"].mean()),
                     "supported": bool(frac >= frac_required and frac_size >= frac_required
                                       and t_pi < t_esn)})
    return pd.DataFrame(rows, columns=cols)


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
def _frac(series_or_none) -> float:
    """Fraction of True, counting an UNDEFINED comparison (NaN: no matched
    baseline rows, too few pairs, an all-ties Wilcoxon) as not better.

    `np.nan` casts to True, so the previous `astype(bool).mean()` turned
    missing evidence into evidence for PI-ESN. NaN rows stay in the
    denominator: the scenario thresholds are read as "in this fraction of the
    tested conditions", and a condition whose test was undefined was still
    tested.

    No condition at all (None, or an empty series: the multipath rows of an
    AWGN-only grid) gives NaN, not 0.0 -- nothing was tested, so the
    fraction is undefined (review item K9, 2026-10-14). 0.0 read as "better
    in 0 % of the multipath conditions" and let the AWGN-vs-multipath rule
    fire on a grid without multipath; callers that compare it check for NaN
    explicitly."""
    if series_or_none is None or len(series_or_none) == 0:
        return float("nan")
    vals = [bool(v) if pd.notna(v) else False for v in pd.Series(series_or_none)]
    return float(np.mean(vals))


def select_defense_paragraph(df: pd.DataFrame, ablation: pd.DataFrame,
                             primary_lambda: float = PRIMARY_LAMBDA_DEFAULT,
                             primary_n: int = PRIMARY_N_DEFAULT) -> dict:
    """Decide which candidate thesis-defense paragraph the measured results
    actually support, and fill in real numbers.

    Scenarios 1/7/2/3/6/5 are evaluated on the PRIMARY (lambda, n) cell rows
    of `ablation` only (the pre-registered configuration; the sweep is
    reported separately). Scenario 4 uses the matched-cost test on `df`.

      1  PI-ESN significantly better than BOTH standard ESN and classical DCSK
      7  PI-ESN better than standard ESN but NOT than classical DCSK
      2  advantage (vs ESN) confined to the smallest training set
      3  advantage (vs ESN) in multipath, absent in AWGN
      6  advantage (vs ESN) in AWGN, absent in multipath
      4  matched cost: PI-ESN at N not worse than standard ESN at the next
         larger N in >= 60% of cells, with lower inference time
      5  no significant advantage; the closing "signal estimation improved but
         did not translate into bit decisions" sentence is added ONLY when the
         paired est_mse_x test favours PI-ESN in >= 50% of the primary cells
         (claiming it otherwise would be asserting an unmeasured mechanism)
    """
    nan_keys = {"overall_better_frac": float("nan"), "overall_better_classical_frac": float("nan"),
                "overall_better_ekf_frac": float("nan"), "overall_better_both_frac": float("nan"),
                "low_data_better_frac": float("nan"), "high_data_better_frac": float("nan"),
                "awgn_better_frac": float("nan"), "multipath_better_frac": float("nan"),
                "est_better_frac": float("nan")}
    if ablation.empty or "train_bits" not in ablation.columns:
        return {"scenario": None, "insufficient_data": True,
                "paragraph": ("Not enough independent repeats per condition (need >=3) to run the "
                              "paired ablation test -- increase n_repeats in run_experiment.py and rerun."),
                **nan_keys}

    abl = ablation.copy()
    if "piesn_better_classical" not in abl.columns:
        abl["piesn_better_classical"] = False

    if {"lambda_phys", "n_reservoir"} <= set(abl.columns):
        lam_used, n_used, fallback = resolve_primary_cell(abl, primary_lambda, primary_n)
        primary = abl[np.isclose(abl["lambda_phys"], lam_used) & (abl["n_reservoir"] == n_used)]
    else:  # legacy table without sweep columns: everything is the primary cell
        lam_used, n_used, fallback = float(primary_lambda), int(primary_n), False
        primary = abl
    if primary.empty:
        return {"scenario": None, "insufficient_data": True,
                "paragraph": (f"No ablation rows for lambda_phys={lam_used:g}, n_reservoir={n_used} "
                              "-- check the results CSV grid."),
                "primary_lambda_used": lam_used, "primary_n_used": n_used,
                "primary_cell_fallback": bool(fallback), **nan_keys}

    better_esn = primary["piesn_better_esn"].astype(bool)
    better_cl = primary["piesn_better_classical"].astype(bool)
    overall_better = float(better_esn.mean())
    overall_better_cl = float(better_cl.mean())
    overall_better_both = float((better_esn & better_cl).mean())
    overall_better_ekf = _frac(primary["piesn_better_ekf"]) if "piesn_better_ekf" in primary.columns else float("nan")
    est_available = "est_better" in primary.columns
    est_frac = _frac(primary["est_better"]) if est_available else 0.0

    low_data = primary[primary["train_bits"] == primary["train_bits"].min()]
    high_data = primary[primary["train_bits"] == primary["train_bits"].max()]
    low_better = _frac(low_data["piesn_better_esn"])
    high_better = _frac(high_data["piesn_better_esn"])
    awgn_better = _frac(primary.loc[primary["channel"] == "awgn", "piesn_better_esn"])
    # Channel-contrast scenarios compare AWGN with one FIR model at a time.
    fir_channels = [name for name in ("multipath", "rayleigh") if (primary["channel"] == name).any()]
    fir_channel = fir_channels[0] if len(fir_channels) == 1 else None
    multipath_better = _frac(primary.loc[primary["channel"] == fir_channel, "piesn_better_esn"])
    # a channel absent from the primary rows has no fraction (NaN, review item
    # K9): the channel-contrast rules 3 and 6 need both channels and are not
    # evaluated without them, and the paragraph says the channel was not tested
    missing_channels = []
    if not np.isfinite(awgn_better):
        missing_channels.append("AWGN")
    if not fir_channels:
        missing_channels.append("multipath")
    both_channels = not missing_channels and fir_channel is not None
    fir_description = "signed Rayleigh channel" if fir_channel == "rayleigh" else "multipath channel"

    mc = matched_cost_test(df, primary_lambda=lam_used)
    mcs = summarize_matched_cost(mc)
    supported = mcs[mcs["supported"].astype(bool)] if not mcs.empty else mcs
    best_pair = None
    if len(supported):
        best_pair = supported.sort_values(["frac_not_worse", "infer_time_ratio"],
                                          ascending=[False, True]).iloc[0].to_dict()

    cell_txt = f"(lambda_phys={lam_used:g}, N={n_used})"
    if overall_better_both >= 0.6:
        scenario = 1
        para = ("The physics-supported receiver achieved a significantly lower BER than the standard ESN "
                f"in {overall_better*100:.0f}% and than the classical DCSK receiver in "
                f"{overall_better_cl*100:.0f}% of the tested (channel, SNR, training-size) conditions "
                f"{cell_txt} (both in {overall_better_both*100:.0f}%; paired Wilcoxon signed-rank, p<0.05). "
                "These findings support the contribution of physical knowledge to signal estimation under noise.")
    elif overall_better >= 0.6:
        scenario = 7
        para = ("Adding the physics residual improved the learned receiver: PI-ESN achieved a significantly "
                f"lower BER than the standard ESN in {overall_better*100:.0f}% of conditions {cell_txt}. However, "
                f"it was significantly better than the classical DCSK correlator in only {overall_better_cl*100:.0f}% "
                "of conditions, so the contribution is an improvement of the learned receiver rather than an "
                "advantage over the non-learned baseline under the tested conditions.")
    elif low_better >= 0.5 and high_better < 0.5:
        scenario = 2
        para = ("The contribution of the proposed method emerges specifically under limited training data: "
                f"at the smallest training-set size tested, PI-ESN achieved a significantly lower BER than "
                f"the standard ESN in {low_better*100:.0f}% of conditions, versus {high_better*100:.0f}% at "
                f"the largest training-set size {cell_txt}, indicating that physical knowledge can reduce the "
                "data requirement of the receiver.")
    elif both_channels and multipath_better - awgn_better >= 0.3:
        scenario = 3
        para = ("The advantage of PI-ESN depends on the channel condition. In the AWGN experiments "
                f"a significant improvement was observed in only {awgn_better*100:.0f}% of conditions, "
                f"while in the {fir_description} a lower BER was obtained in {multipath_better*100:.0f}% of "
                f"conditions {cell_txt}, indicating the benefit is tied to the presence of channel-induced "
                "distortion of the chaotic carrier.")
    elif both_channels and awgn_better - multipath_better >= 0.3:
        scenario = 6
        para = ("The advantage of PI-ESN depends on the channel condition, but in the opposite direction to "
                f"the expected one: a significantly lower BER than the standard ESN was obtained in "
                f"{awgn_better*100:.0f}% of the AWGN conditions and in only {multipath_better*100:.0f}% of the "
                f"{fir_description} conditions {cell_txt}. The physics residual helps against additive noise, whereas "
                "channel-induced distortion of the chaotic carrier is not captured by the ODE prior.")
    elif best_pair is not None:
        scenario = 4
        saving = (1.0 - best_pair["infer_time_ratio"]) * 100 if np.isfinite(best_pair["infer_time_ratio"]) else float("nan")
        para = (f"At matched cost, the physics-supported receiver with N={int(best_pair['n_piesn'])} reservoir "
                f"units was not significantly worse than the standard ESN with N={int(best_pair['n_esn'])} units in "
                f"{best_pair['frac_not_worse']*100:.0f}% of the (channel, SNR, training-size) cells "
                f"(paired Wilcoxon, alpha={ALPHA}; lambda_phys={lam_used:g}), while its mean inference time was "
                f"{best_pair['infer_time_piesn_s']*1e3:.1f} ms versus {best_pair['infer_time_esn_s']*1e3:.1f} ms "
                f"({saving:.0f}% lower). The comparison is interpretable because the reservoir size does buy the "
                f"standard ESN something over the same step: without the physics term, N={int(best_pair['n_piesn'])} "
                f"was significantly worse than N={int(best_pair['n_esn'])} in "
                f"{best_pair['frac_size_matters']*100:.0f}% of the same cells. The contribution of the physics "
                "residual is therefore a smaller receiver "
                "at an equal error rate rather than a lower error rate at an equal size. NOTE: fast inference "
                f"alone does not indicate fast training -- mean training times were "
                f"{best_pair['train_time_piesn_s']:.2f}s (PI-ESN, N={int(best_pair['n_piesn'])}) vs "
                f"{best_pair['train_time_esn_s']:.2f}s (ESN, N={int(best_pair['n_esn'])}).")
    else:
        scenario = 5
        para = ("Under the tested conditions, adding physical constraints did not produce a significant "
                f"BER gain (PI-ESN significantly better than the standard ESN in only {overall_better*100:.0f}% "
                f"of conditions {cell_txt}).")
        if not est_available:
            para += (" State-estimation metrics (est_mse_x) were not recorded in this results file, so whether "
                     "the physics term improved the reconstruction itself cannot be assessed here.")
        elif est_frac >= 0.5:
            para += (" The state estimate itself did improve: PI-ESN reached a significantly lower x-estimation "
                     f"MSE than the standard ESN in {est_frac*100:.0f}% of conditions, so signal estimation "
                     "improved but did not translate into bit decisions.")
        else:
            para += (" Nor did the reconstruction improve: PI-ESN reached a significantly lower x-estimation "
                     f"MSE than the standard ESN in only {est_frac*100:.0f}% of conditions, so the absence of "
                     "a BER gain is consistent with the physics term not changing the estimate under these settings.")
    if missing_channels:
        para += (f" The {' and '.join(missing_channels)} channel{'s were' if len(missing_channels) > 1 else ' was'} "
                 "not part of this grid, so whether the result depends on the channel was not tested.")
    elif len(fir_channels) > 1:
        para += " The automatic AWGN comparison requires a grid with a single FIR model."

    return {"scenario": scenario, "paragraph": para,
            "primary_lambda_used": float(lam_used), "primary_n_used": int(n_used),
            "primary_cell_fallback": bool(fallback), "n_primary_cells": int(len(primary)),
            "overall_better_frac": overall_better,
            "overall_better_classical_frac": overall_better_cl,
            "overall_better_ekf_frac": overall_better_ekf,
            "overall_better_both_frac": overall_better_both,
            "low_data_better_frac": low_better, "high_data_better_frac": high_better,
            "awgn_better_frac": awgn_better, "multipath_better_frac": multipath_better,
            "est_better_frac": float(est_frac),
            "matched_cost_supported": bool(best_pair is not None),
            "matched_cost_frac_not_worse": (float(best_pair["frac_not_worse"]) if best_pair else float("nan")),
            "matched_cost_pair": ({k: (float(v) if isinstance(v, (float, np.floating)) else
                                       int(v) if isinstance(v, (int, np.integer)) else v)
                                   for k, v in best_pair.items()} if best_pair else None),
            "matched_cost_summary": json.loads(mcs.to_json(orient="records")) if not mcs.empty else []}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
GRAD_COLUMNS = ("grad0_ratio", "grad0_ratio_unit", "grad0_cosine",
                "grad_ratio", "grad_cosine", "final_phys_loss", "phys_loss_floor")


def _diag_stat_columns(grad_cols) -> list[str]:
    """The statistic columns of `physics_term_diagnostics`, in GRAD_COLUMNS
    order: the mean of each, and right after the mean of the heavy-tailed
    `grad0_ratio_unit` its median."""
    cols = []
    for c in grad_cols:
        cols.append(c)
        if c == "grad0_ratio_unit":
            cols.append("grad0_ratio_unit_median")
    return cols


def physics_term_diagnostics(df: pd.DataFrame, primary_n: int) -> pd.DataFrame:
    """Was the physics term visible to the optimizer, and where did
    training end?

    One row per (channel, snr_db, train_bits, lambda_phys) at the primary N
    -- the keys of `lambda_sensitivity`, with its nearest-N fallback for a
    grid without the primary N (the N used is `out.attrs["n_reservoir"]`,
    set on the returned frame last -- read it from the return value, a
    derived frame may not carry it; review side finding K5, 2026-10-17) --
    labelled with its `receiver`
    (lambda_phys = 0 is the standard ESN, > 0 the PI-ESN) and `n_repeats`,
    the number of rows behind it. Every statistic is the mean over repeats;
    `grad0_ratio_unit_median` is the median (see below). ESN and PI-ESN
    share the data-only reference point, so `grad0_ratio_unit`,
    `grad0_cosine` and `phys_loss_floor` agree across the lambda rows of one
    (snr, pilot). The noise-trained control is left out, as in
    `lambda_sensitivity`: it carries lambda = 0 but is a different receiver,
    pretrained on the (K+1)-fold augmented pilot, so its reference point
    (even its floor) is not the ESN's. Until 2026-10-13 (external review,
    item 1; vault 11) the lambda = 0 row averaged ESN and noise-trained ESN
    over both pilots, and the lambda > 0 rows both pilots.

    This table has to be read BEFORE the lambda-sensitivity table, because it
    decides what a null lambda result means:

      * `grad0_ratio` = lambda * ||dL_phys/dW|| / ||dL_data/dW||, at the
        DATA-ONLY reference point. Near zero and the sweep measured nothing
        -- the physics term never moved the readout, so "physics does not
        help" is unsupported. Far above one and the "regularizer" is actually
        the dominant objective. `grad0_ratio_unit` is the same without
        lambda: the lambda that makes physics an x% perturbation is x/100
        divided by it. Per repeat it is heavy-tailed (review 2026-10-13):
        ||dL_data/dW|| at that point is what is left of Adam's oscillation
        (vault 09 §1) and spans almost two decades across repeats
        (0.028-2.3 in results_full_v2.csv, N = 100) while ||dL_phys/dW|| has a
        coefficient of variation of 6-18% [2026-10-17, step 18: both ranges
        rounded outward, were 0.03-2.2 and 7-18%], so repeats with a small
        data gradient inflate the MEAN
        (most at 2 dB, 150 pilot bits: mean 525, median 87).
        Read the scale from `grad0_ratio_unit_median`; the median of
        `grad0_ratio` is lambda times it.
      * `grad0_cosine` = cos(dL_data/dW, dL_phys/dW) at that same point.
        Reported, NOT read as a conflict detector (withdrawn 2026-10-10,
        vault 09 §1): at the data-only reference point the data gradient is
        the residual of Adam's oscillation, so the cosine is bimodal per seed
        and flips sign with the pretrain epoch count. The "cosine -1 = the
        objectives conflict, no scalar lambda can win" reading (Liu, Chu &
        Thuerey, ICLR 2025) is not licensed by this measurement.
      * the UNPREFIXED `grad_ratio` / `grad_cosine` are the trained point: a
        convergence check, never a comparison of lambdas. They reach 1 / -1
        only where the data and physics gradients balance; the fine-tune
        objective also carries ridge * ||theta||^2, whose gradient the WP3
        CSVs do not record (WP4's carry grad_norm_ridge / grad_norm_total and
        theta_norm, side finding K6), and the epoch budget is fixed (external review
        2026-10-13, item 2). In results_full_v2.csv (means over 15 repeats
        per pilot): ~1.00 / ~-1.00 at lambda 1e-3 and 1e-2 (except 800 pilot
        bits, 5 dB, lambda 1e-2: 1.224 / -0.959); 0.30-0.75 / -0.30 to -0.75
        at lambda 1e-5 (0.23-0.85 / -0.85 to -0.13 per repeat, no repeat at
        the balance |ratio - 1| <= 1%, cosine < -0.99) [2026-10-17, step 18:
        rounded outward, were 0.31-0.75 and 0.23-0.84 / -0.84 to -0.14]; at
        lambda 0.1, 70 of 150 rows are off the balance (41 with a positive
        cosine), e.g. 800
        pilot bits 7.68 / +0.77 (2 dB), 4.39 / +0.54 (5 dB), 2.22 / -0.27
        (8 dB) and 150 pilot bits 4.79 / -0.28 (2 dB, per repeat up to 18):
        not stationary after the 200 fine-tune epochs. What lambda >= 1e-3
        costs is read from `lambda_sensitivity`, not from these (the harm
        persists where training did reach the balance).
      * `final_phys_loss` against `phys_loss_floor` says how far the residual
        got; the floor is the same residual on the CLEAN trajectory, i.e. the
        best the discretization allows.

    The reading "the physics prior carries no information in this link" is
    licensed by the validation-window lambda sweep (validate_lambda.py: no
    lambda beats 0, the term invisible below 1e-4 and harmful from 1e-3),
    with `grad0_ratio_unit` only fixing the scale; not by the cosine.
    """
    # `receiver` is in the key so that two receivers can never share a row,
    # whatever the filter; after it, the receiver follows from lambda_phys
    keys = ["channel", "snr_db", "train_bits", "lambda_phys", "receiver"]
    have = [c for c in GRAD_COLUMNS if c in df.columns]
    if not have:
        return pd.DataFrame(columns=[*keys, "n_repeats", *_diag_stat_columns(GRAD_COLUMNS)])
    cols = [*keys, "n_repeats", *_diag_stat_columns(have)]
    learned = df[df["receiver"].isin(("esn", "piesn"))]
    if learned.empty:
        return pd.DataFrame(columns=cols)
    n_used = int(_nearest(learned["n_reservoir"].unique(), primary_n))
    d = learned[learned["n_reservoir"] == n_used]
    d = d[d[have].notna().any(axis=1)]
    if d.empty:
        out = pd.DataFrame(columns=cols)
        out.attrs["n_reservoir"] = n_used
        return out
    g = d.groupby(keys, sort=True)
    parts = [g.size().rename("n_repeats"), g[have].mean()]
    if "grad0_ratio_unit" in have:
        parts.append(g["grad0_ratio_unit"].median().rename("grad0_ratio_unit_median"))
    out = pd.concat(parts, axis=1).reset_index()
    out = out[cols].sort_values(keys).reset_index(drop=True)
    out.attrs["n_reservoir"] = n_used
    return out


def physics_diag_messages(df: pd.DataFrame, diag: pd.DataFrame, primary_n: int) -> list[str]:
    """The console lines that go with `physics_term_diagnostics` (table
    excluded). Until 2026-10-17 (review side finding K5) they lived in
    `main` and (b) called every empty table "no gradient columns", also when
    the columns were there and only the ESN / PI-ESN rows were missing, and
    (c) tested the MEAN grad0_ratio against the invisibility threshold --
    the heavy right tail of grad0_ratio_unit can lift the mean above it
    while the median repeat sits far below. The warning now reads the
    median, lambda * `grad0_ratio_unit_median` (the median of grad0_ratio,
    since lambda is constant within a row)."""
    msgs = []
    if diag.empty:
        if not any(c in df.columns for c in GRAD_COLUMNS):
            msgs.append("physics-term diagnostics: no gradient columns in this file -- SKIPPED "
                        "(rerun run_experiment.py to get them)")
        else:
            msgs.append("physics-term diagnostics: no ESN / PI-ESN row with gradient values in this "
                        "file -- SKIPPED")
        return msgs
    n_used = diag.attrs.get("n_reservoir")
    if n_used is not None and int(n_used) != int(primary_n):
        msgs.append(f"  note: built at N = {int(n_used)}; the primary N = {int(primary_n)} is not "
                    "in this file (nearest N, as in the lambda-sensitivity table)")
    active = diag[diag["lambda_phys"] > 0]
    if len(active):
        if "grad0_ratio_unit_median" in active:
            seen = active["lambda_phys"] * active["grad0_ratio_unit_median"]
        elif "grad0_ratio" in active:
            # only for a table without grad0_ratio_unit (the median column
            # exists whenever grad0_ratio_unit does): the mean is all there is
            seen = active["grad0_ratio"]
        else:
            seen = None
        if seen is not None and (seen < 1e-3).all():
            msgs.append("  WARNING: lambda * ||dL_phys/dW|| is below 0.1% of ||dL_data/dW|| at every "
                        "active lambda (median repeat). The physics term never moved the readout, so "
                        "a null result here is NOT evidence that the physics prior is useless -- "
                        "rescale lambda before drawing any conclusion.")
        if "grad0_cosine" in active and (active["grad0_cosine"] < -0.5).all():
            msgs.append("  note: grad0_cosine < -0.5 at every active lambda. This is NOT read as a "
                        "conflict between the objectives (withdrawn 2026-10-10, vault 09 §1: the "
                        "cosine at the data-only reference point is bimodal per seed and depends on "
                        "the pretrain epoch count); lambda is selected on the validation window.")
    return msgs


def _default_font() -> dict:
    """The default font file of the figures' text -- matplotlib's default
    family, resolved by its font manager -- by name and sha256. The PNG bytes
    and the K1 layout tests (title and legend extents) depend on its glyph
    metrics, and a system font substituted for DejaVu Sans would change them
    without changing any version number (review items K1 / K9, 2026-10-14).
    The mathtext fonts of the `$...$` labels (e.g. DejaVuSans-Oblique,
    STIXSizOneSymReg) are not pinned here: only the matplotlib version, whose
    mpl-data ships them, covers them."""
    path = font_manager.findfont(font_manager.FontProperties())
    return {"file": os.path.basename(path), "sha256": pv.file_sha256(path)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("--outdir", required=True,
                    help="no default: the old default analysis_out/ is the run-1 record (2026-10-13)")
    ap.add_argument("--overwrite", action="store_true",
                    help="allow a non-empty --outdir; files this run does not rewrite are listed as "
                         "`strays` in the manifest")
    ap.add_argument("--primary-lambda", type=float, default=PRIMARY_LAMBDA_DEFAULT,
                    help="lambda_phys of the pre-registered PI-ESN cell the verdict is based on")
    ap.add_argument("--primary-n", type=int, default=PRIMARY_N_DEFAULT,
                    help="n_reservoir of the pre-registered cell the verdict is based on")
    ap.add_argument("--beta", type=int, default=BETA_DEFAULT,
                    help="chips per half-bit; sets the Eb/N0 axis and the analytic curve")
    ap.add_argument("--ip", type=int, default=5, help="work package for relative output (default: 5)")
    args = ap.parse_args(argv)
    args.csv_path = pv.input_path(args.csv_path, __file__, ip=args.ip)
    args.outdir = pv.results_path(args.outdir, __file__, ip=args.ip)
    before = sorted(os.listdir(args.outdir)) if os.path.isdir(args.outdir) else []
    if before and not args.overwrite:
        raise SystemExit(f"[analysis] {args.outdir} is not empty ({len(before)} files); outputs of two runs "
                         "must not mix: use a new --outdir, or --overwrite")
    os.makedirs(args.outdir, exist_ok=True)
    written = []                  # what THIS run wrote (the manifest's `outputs`)

    def out(name: str) -> str:
        path = os.path.join(args.outdir, name)
        written.append(path)
        return path

    df = pd.read_csv(args.csv_path)
    print(f"loaded {len(df)} rows from {args.csv_path}")

    # Chain validation FIRST: everything below is read against the Eb/N0 axis,
    # and if the simulated classical correlator is far from the expected ratios
    # in AWGN (GA tail: about 0.63 at 14 dB, see chain_validation) then the axis
    # or the modulator is wrong and nothing below means anything. Printed as a
    # table so the check is visible, not assumed.
    chain = chain_validation(df, beta=args.beta)
    chain.to_csv(out("chain_validation.csv"), index=False)
    if chain.empty:
        print("\nchain validation: no AWGN classical rows in this file -- SKIPPED")
    else:
        print("\nchain validation (simulated classical DCSK vs analytic, AWGN):\n",
              chain.to_string(index=False))
        bad = chain[~chain["within_tolerance"].astype(bool)]
        if len(bad):
            print(f"  WARNING: {len(bad)}/{len(chain)} AWGN cells are off the analytic curve by "
                  f"more than {CHAIN_TOLERANCE:.0%}. The analytic curve is the Gaussian "
                  "approximation, pessimistic at high Eb/N0 (a correct chain reads about "
                  "0.63 of it at 14 dB; linkbudget docstring), so compare such cells with "
                  "the exact DCSK BER first; otherwise check the carrier sampling "
                  "(CONFIG['carrier_decimation']) and the SNR definition before reading any "
                  "receiver comparison below.")

    # the Wiener filter's pilot is in the results CSV's manifest, not in its rows (review item K1)
    written += plot_ber_vs_snr(df, args.outdir, args.primary_lambda, args.primary_n, beta=args.beta,
                               wiener_pilot_bits=_wiener_pilot_bits(pv.read_manifest(args.csv_path)))
    written += plot_ber_vs_trainsize(df, args.outdir, args.primary_lambda, args.primary_n, beta=args.beta)
    written += plot_ber_vs_lambda(df, args.outdir, args.primary_n, beta=args.beta)

    ct = cost_table(df)
    ct.to_csv(out("cost_table.csv"), index=False)
    print("\ncost table:\n", ct.to_string(index=False))

    diag = physics_term_diagnostics(df, args.primary_n)
    diag_msgs = physics_diag_messages(df, diag, args.primary_n)
    if diag.empty:
        print("\n" + "\n".join(diag_msgs))
    else:
        diag.to_csv(out("physics_diagnostics.csv"), index=False)
        print("\nphysics-term diagnostics (ESN at lambda = 0, PI-ESN above; per (channel, snr_db, "
              "train_bits, lambda_phys) at the primary N; means over repeats, plus the median "
              "unit ratio):\n",
              diag.to_string(index=False))
        for m in diag_msgs:
            print(m)

    lam_tab = lambda_sensitivity(df, args.primary_n)
    lam_tab.to_csv(out("lambda_sensitivity.csv"), index=False)
    print("\nlambda sensitivity (BER mean / CI95 by lambda_phys at the primary N):\n",
          lam_tab.to_string(index=False))

    ablation = paired_ablation_test(df)
    ablation.to_csv(out("ablation_test.csv"), index=False)
    print("\nablation test (PI-ESN vs standard ESN / classical / EKF, paired by repeat):\n",
          ablation.to_string(index=False))

    mc = matched_cost_test(df, args.primary_lambda)
    mc.to_csv(out("matched_cost.csv"), index=False)
    mcs = summarize_matched_cost(mc)
    mcs.to_csv(out("matched_cost_summary.csv"), index=False)
    print("\nmatched-cost test (PI-ESN at N vs standard ESN at next larger N):\n",
          mcs.to_string(index=False) if not mcs.empty else "(needs >= 2 reservoir sizes)")

    verdict = select_defense_paragraph(df, ablation, args.primary_lambda, args.primary_n)
    with open(out("defense_paragraph.json"), "w", encoding="utf-8") as f:
        # strict JSON: NaN / +-Inf -> null in a copy; allow_nan=False makes any miss raise
        json.dump(_json_safe(verdict), f, ensure_ascii=False, indent=2, allow_nan=False)
    # provenance, written only after every output exists (2026-10-13 review, item 3):
    # the source CSV and its manifest by hash, the requested and the used primary
    # cell, and the sha256 of each file THIS run wrote; files that were already in
    # --outdir and were not rewritten are named, never claimed
    outputs = {os.path.basename(p): pv.file_sha256(p) for p in written}
    strays = sorted(set(before) - set(outputs) - {"analysis.manifest.json"})
    src_meta = args.csv_path + ".meta.json"
    pv.write_manifest(args.outdir, "analysis.py", argv,
                      params={"primary_lambda": args.primary_lambda, "primary_n": args.primary_n,
                              "beta": args.beta},
                      primary_cell_used={"lambda": verdict.get("primary_lambda_used"),
                                         "n": verdict.get("primary_n_used"),
                                         "fallback": verdict.get("primary_cell_fallback")},
                      scenario=verdict.get("scenario"),
                      source_csv=args.csv_path, source_csv_sha256=pv.file_sha256(args.csv_path),
                      source_n_rows=len(df), source_manifest=pv.read_manifest(args.csv_path),
                      source_manifest_sha256=pv.file_sha256(src_meta) if os.path.exists(src_meta) else None,
                      settings={"CHAIN_TOLERANCE": CHAIN_TOLERANCE, "ALPHA": ALPHA, "MIN_PAIRS": MIN_PAIRS,
                                "MATCHED_COST_FRAC": MATCHED_COST_FRAC, "EXACT_MAX_N": EXACT_MAX_N,
                                "PAIRED_TEST": PAIRED_TEST},
                      lib_versions={"scipy": scipy.__version__, "Pillow": PIL.__version__,
                                    "matplotlib": matplotlib.__version__,
                                    "matplotlib_default_font": _default_font()},
                      outputs=outputs, strays=strays)
    if strays:
        print(f"WARNING: {len(strays)} file(s) in {args.outdir} were not written by this run and are "
              f"not in its manifest: {strays}")
    print(f"\n=== selected defense scenario: {verdict['scenario']} ===")
    if verdict.get("primary_cell_fallback"):
        print(f"(primary cell not in the grid; used lambda_phys={verdict['primary_lambda_used']:g}, "
              f"N={verdict['primary_n_used']})")
    print(verdict["paragraph"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
