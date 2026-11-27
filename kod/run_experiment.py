"""Medium-scale BER / physics-loss-ablation experiment harness for the
Chua-circuit PI-ESN DCSK receiver study.

Grid (see CONFIG below): channel type (AWGN, multipath-Rayleigh) x SNR x
training-data size x receiver (classical / EKF / ESN / PI-ESN) x lambda_phys
x reservoir size x independent repeats. For every repeat, the SAME underlying
chaotic Chua realization, the SAME test transmission (bits + noise) and the
SAME reservoir random initialization are used across all receivers and,
within the esn/piesn family, across ALL lambda_phys settings -- so any BER
difference between conditions is attributable to (a) the receiver
algorithm, or (b) the physics-loss ablation, not to uncontrolled randomness.
Independent repeats use independent Chua realizations (different initial
conditions) and independent noise/bit draws.

Grid rule (bounds the cost -- sweeping lambda and reservoir size jointly
would multiply the run by ~4 for no thesis question that needs it):
  * the lambda_phys sweep runs only at ``primary_n_reservoir``;
  * the n_reservoir sweep runs only at lambda_phys in {0, primary_lambda_phys}
    (the standard-ESN / PI-ESN pair at every size, for the matched-cost
    comparison in analysis.py);
  * the classical correlator and the model-based EKF baseline (ekf.py; the
    known-Chua-ODE, no-training-data arm of the ablation) do not depend on
    train_bits / n_reservoir / lambda_phys, so each runs once per (channel,
    snr_db, repeat) cell and is written with the placeholders train_bits =
    train_bits_grid[0], n_reservoir = primary_n_reservoir, lambda_phys = 0.0
    so analysis.py can match it to every learned cell of the same (channel,
    snr_db, repeat). The EKF's est_* columns are filled from its own state
    estimate; the classical correlator estimates no state (NaN).

Channel realization (``channel_realization``):
  * "shared"      -- the multipath FIR drawn for the pilot/training phase of
                     a repeat is reused for its test transmission
                     (pilot-based calibration: you are evaluated on the
                     channel you calibrated on). The taps come from the
                     repeat's dedicated channel stream (`draw_cell_taps`)
                     so every job of the repeat -- every SNR (2026-11-21;
                     before, each SNR cell drew its own), lambda, reservoir
                     size and train_bits -- and every resumed run sees the
                     identical FIR.
  * "independent" -- pilot and test transmissions draw separate FIRs
                     (generalization across fading realizations; the
                     pre-workflow behaviour).
  Noise draws are always independent between training and test; AWGN is
  unaffected.

Seeding (2026-11-21, seeding.py): ONE master seed, CONFIG["base_seed"]
(``--seed`` overrides it), determines every random stream of the run. All
of them are nodes of the spawn tree of ``np.random.SeedSequence(base_seed)``:
the trajectories, and per repeat the pilot (bits, own FIR, noise,
augmentation noise), the test transmission (bits, own FIR, noise), the
reservoir weights, the readout initialization and the shared FIR. Changing
``base_seed`` changes all of them; nothing is seeded from a hard-coded
integer any more (the former ``10_000 + repeat`` / ``+ 5000``).
  Common random numbers: no stream depends on snr_db, and only the FIR
  stream on the channel type. Within a repeat every SNR point reuses the
  same bits, the same unit-variance noise sequence (scaled to the SNR) and
  the same FIR. This is deliberate variance reduction for the BER curves;
  the consequence is that the repeat, not the (SNR, repeat) cell, is the
  unit of replication for every interval and test. See seeding.py.
  Device determinism: `seeding.enable_determinism` (CONFIG["deterministic"])
  is applied before any work, and the settings plus the torch / CUDA /
  device stack are written into the manifest ("determinism").
  ``check_reproducibility.py`` runs the harness twice with one seed and
  compares the CSVs (tests/test_reproducibility.py is the in-suite form).

Receivers (2026-11-21, receivers.py): every receiver -- classical, EKF,
moving average, Wiener, ESN / PI-ESN / noise-trained ESN -- is an object
configured at construction (and, if it learns, fitted on the pilot) whose
one entry point is ``detect(rx_waveform)`` / ``__call__(rx_waveform) ->
bits``. The harness evaluates every arm through that interface.

Per-cell state caching (why the jobs are executed cell by cell):
  Within one (channel, snr_db, train_bits, n_reservoir, repeat) cell every
  lambda_phys value drives the SAME reservoir (same seed) with the SAME
  pilot input, the SAME collocation segment and the SAME received test
  waveform; only the readout training differs. The reservoir pass is a
  Python loop over time and dominates the job cost, so re-running it per
  lambda is pure waste. `execute_jobs` therefore groups the job list by
  (channel, snr_db, repeat) (`group_jobs_by_cell`), builds one `CellCache`
  per group and runs each pass at most once: the test transmission and the
  classical / EKF evaluations once per cell, the two test-half passes once
  per reservoir size, the pilot and collocation passes once per (train_bits,
  n_reservoir). Each lambda then trains its readout from the cached states
  (`esn.train_readout(states_train=..., states_colloc=...)`) and is scored
  with `esn.infer_from_states`. The rows are bit-identical (ber, est_*) to
  the original one-job-at-a-time implementation, which is kept as the
  private reference `_run_one_condition_ungrouped` and compared against in
  tests/test_state_caching.py. infer_time_s keeps meaning "reservoir pass +
  readout": the pass time measured once per (cell, n_reservoir) is added to
  every row that reuses it. --resume composes with this naturally: a cell
  whose rows are all present has no pending jobs and is skipped without
  building a cache; a partially written cell recomputes only the passes its
  missing rows need and writes only those rows.

Usage (--out is required; an existing --out, or what a killed run left of
it -- `<out>.meta.json`, `<out>.tmp` -- is refused without --resume; the
WP3 CSVs are frozen and every new run takes a NEW name, 2026-10-13/17;
[2026-10-17, step 18] a path listed in ip3_review_2026-10-13/canonical_index.csv
is refused even with --resume, and the check is provenance's, shared by every
generator):
    python run_experiment.py --quick --out scratch/results_quick.csv   # smoke-test grid
    python run_experiment.py --out <new results file>.csv              # full configured grid
    python run_experiment.py --out <new results file>.csv --resume     # continue an interrupted run

Device: automatic -- uses CUDA if available (torch.cuda.is_available()),
else CPU. On CPU, independent jobs are parallelized across cores with
joblib; on a single GPU, work runs sequentially (concurrent processes would
contend for the same device). Rows are checkpointed to --out every
CHECKPOINT_EVERY completed jobs, and a wall-clock estimate is printed after
the first RUNTIME_ESTIMATE_AFTER completed jobs.

Output: a CSV with one row per (channel, snr_db, train_bits, n_reservoir,
lambda_phys, receiver, repeat) with the columns listed in RESULT_COLUMNS
(analysis.py reads exactly these names): the BER, train/inference times,
the epoch budget, the receiver's state-estimation quality on the reference
half-stream (est_mse_x/y/z against the clean carrier state and the SNR gain
over the raw noisy stream; NaN for receivers that do not estimate state),
and the training settings that were applied identically to both learned
conditions.
"""
from __future__ import annotations
import argparse
import itertools
import time
import sys
import hashlib
import json
import os

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seeding  # first: pins CUBLAS_WORKSPACE_CONFIG before any CUDA work
import chua
import provenance as pv
from DCSK import dcsk
from DCSK import channel as channel_mod
from DCSK import esn as esn_mod
from DCSK import pipeline as pl
from DCSK import receivers as rcv

CHUA_PARAMS = chua.ChuaParams()
DT = 0.01
BETA = 40  # spreading factor (samples per half-bit)

CONFIG = {
    "channels": ["awgn", "multipath"],
    # Per-sample SNR. Eb/N0 = SNR + 10*log10(beta_D) = SNR + 16.02 dB, so this
    # grid is Eb/N0 = 2, 5, 8, 11, 14 dB. The previous grid (15..-5 dB) was
    # Eb/N0 = 31..11 dB, where every receiver except the EKF already hits zero
    # errors: it measured nothing (WP1, 2026-09-22). 14 dB is the top of the
    # informative range; above it the BER of every denoising receiver is 0 at
    # n_test_bits = 2000.
    "snr_db_grid": [-14, -11, -8, -5, -2],
    "train_bits_grid": [150, 800],       # data-scarcity ablation (scenario 2)
    "n_test_bits": 2000,                  # bits per repeat used for the BER estimate (5e-4 resolution)
    # Chip rate of the DCSK carrier, as a decimation of the RK4 integration
    # step. Taking every step (=1) leaves the Chua flow massively
    # oversampled: autocorrelation 0.995 at lag 6, per-bit energy std/mean
    # 0.59 with the weakest bit at 0.5% of the mean, a BER that falls only
    # ~1 decade per 10 dB of Eb/N0 (slow, not a floor: no error in 1e5 bits
    # at 40 dB; README "Carrier chip rate", measured 2026-10-07), and a
    # classical correlator 14.7x off the analytic curve at Eb/N0 = 14 dB. At 10 the spread is 0.11, the weakest bit is 62% of the
    # mean and the correlator is back on the curve (WP1, 2026-09-22;
    # tests/test_carrier_sampling.py). 5 matches the constant-Eb analytic
    # most tightly (there the larger energy spread, std/mean 0.19, offsets the
    # GA tail); >=10 sits BELOW it at high Eb/N0 because that curve is the
    # Gaussian approximation (GA), whose tail is pessimistic (exact/GA = 0.611
    # at 14 dB, Kolumban et al. 2002 eq. (13)); chip correlation plays no
    # part (review item 5e, 2026-10-14; README "Carrier chip rate").
    # [2026-10-10, WP3] 10 -> 60. The decimation sweep (decimation_sweep.py,
    # README "The decimation sweep") measured that at 10 the moving-average
    # baseline wins on the carrier's redundancy alone (classical/MA 4.7x at
    # Eb/N0 = 8 dB) and that the central-difference residual of a noisy
    # readout is 99.75% derivative noise; 60 is the smallest decimation whose
    # classical/MA ratio is <= 2 with its 95% CI ([1.39, 1.72]) while the
    # chain still validates (sim/analytic 1.00 / 0.80 at 8 / 11 dB) and the
    # bit-energy spread is 0.036. At dt_eff = 0.6 only the one-step-map
    # residual carries information (central floor 4.05 RMS), hence
    # residual_form = "map" and ekf_substeps = 16 are switched with it.
    "carrier_decimation": 60,
    "n_repeats": 15,                      # independent Chua realizations + noise draws
    "n_reservoir_grid": [25, 50, 100, 200],   # reservoir-size sweep (matched-cost scenario 4)
    "primary_n_reservoir": 100,           # the size the lambda sweep and the headline result use
    # [2026-10-11, WP3] Selected on the VALIDATION window by validate_lambda.py
    # (validation_lambda.csv, 15 repeats x 3 SNRs, grid 0 / 1e-6 .. 1, rank
    # protocol, rule written before the numbers; vault 09 §11-§12). Every
    # lambda <= 1e-4 is indistinguishable from 0 (identical BER and est_mse_x
    # in 44-45 of 45 cells: the term is invisible, lambda * L_phys / L_data
    # ~ 7e-5 at 1e-5); every lambda >= 1e-3 is monotonically worse (1e-3
    # p = 0.037, 1e-2 p = 6e-5, 1e-1 and 1 p = 5e-8). Best rank 1e-5 (2.33)
    # vs 0 (2.83): gap 0.50 < 1.0 -> the physics term did not earn a place;
    # the x10-epoch budget arm ties too. The primary follows the
    # pre-registered rule (best positive lambda, "least-bad, not better than
    # ESN"); the grid is a dated amendment made on validation data only: the
    # rule's {0, l/10, l, 10 l} = {0, 1e-6, 1e-5, 1e-4} is three values that
    # tie with 0 and would leave the sensitivity axis blind, so the grid is
    # the proposal-era grid [0, 1e-3, 1e-2, 1e-1] plus {1e-5, 1e-4}: it
    # brackets the 1e-4 -> 1e-3 transition and keeps the zero point's 0.01.
    # The old frozen 0.01 was harmful in 15/15 paired repeats at both chip
    # rates (vault 09 §1, §10); ZERO_POINT_LAMBDA in ip3_zero_point.py keeps it.
    # [2026-10-17, K4: the numbers above are the first sweep's as computed on
    # 2026-10-11, and two of its claims need correcting: est_mse_x equals the
    # lambda = 0 value in none of the 45 cells (BER in 45 / 44 / 41 at 1e-6 /
    # 1e-5 / 1e-4); and "ties" for the x10 budget arm meant bit-identity,
    # the notation retired in review item 5b -- the arm does not separate
    # 1e-5 from 0 on BER (v1 5 better / 4 worse, p = 1.0). The canonical
    # sweep is validation_lambda_v2.csv (seam guard 6): on integer error
    # counts 1e-3 p = 0.0678 (not significant), 1e-2 7.3e-6, 1e-1 2.3e-13,
    # 1 2.5e-11, the
    # budget arm 5 better / 6 worse, p = 0.54
    # (ip3_review_2026-10-13/gates/stepK10_cited.txt [B1]-[B2]); ranks and
    # the CONFIG choice unchanged.]
    "lambda_phys_grid": [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],  # 0.0 = standard ESN, >0 = PI-ESN (same architecture)
    "primary_lambda_phys": 1e-5,          # the PI-ESN weight used for the headline comparison
    "epochs_pretrain": 50,                # short: ridge_init already fits the data
    "epochs_finetune": 200,
    "lr": 1e-2,
    "ridge": 1e-4,
    "washout": 100,                       # reservoir transient excluded from loss, residual and est_* metrics
    "input_scale": 1.0,
    "ridge_init": True,                   # closed-form ridge warm start (Doan et al.), both conditions
    "normalize_targets": True,            # per-component target std scaling in the data loss, both conditions
    "channel_realization": "shared",      # "shared" | "independent" (see module docstring)
    # Process-noise diagonal of the model-based EKF baseline (ekf.py). The
    # Chua model is exact on a clean carrier, so Q is not modelling error: it
    # sets how fast the filter re-acquires after the per-bit sign flips of
    # the DCSK data half-stream (which is not a continuous Chua trajectory).
    # Dev check on separate seeds (500 bits, 3 repeats, see notes in ekf.py):
    # Q=1e-4 gives ~15 dB reference-half gain but BER 0.02-0.26 (the filter
    # ignores the flips); Q=1e-2 beats the classical correlator at every
    # tested SNR (AWGN 0 dB 0.017 vs 0.033, multipath 0 dB 0.013 vs 0.037)
    # with a 7-10 dB (AWGN) / 3-4 dB (multipath) gain; Q=1e-1 is similar in
    # BER with a weaker gain. Isotropic because the ambiguity after a flip
    # concerns the whole state, not one component.
    # [2026-10-11, WP3] 1e-2 -> 1e-1 at carrier_decimation = 60, selected on
    # the validation window by validate_ekf_q.py (validation_ekf_q.csv +
    # _ext.csv, 5 repeats x 3 SNRs, isotropic grid 1e-4 .. 1e3; vault 09
    # §14). The BER rule has no interior optimum there: BER(q) falls
    # monotonically to the classical correlator's value as the filter
    # switches itself off (q = 1e3: BER 0.1867 vs 0.1853, gain 0.01 dB), so
    # the pre-registered tie-break est_mse_x was promoted to the headline
    # (dated amendment, `--score est_mse_x`): q = 0.1 is the best state
    # estimator in all 15 validation cells (gain 1.9 dB at Eb/N0 = 8 dB; the
    # ESN's is 9.3 dB). At this chip period no q makes the EKF a competitive
    # decoder: its BER is bounded below by the correlator's at every q.
    "ekf_q_diag": [1e-1, 1e-1, 1e-1],
    # RK4 substeps of the EKF prediction step (ekf.rk4_steps_with_jacobian).
    # The step is the chip period; at carrier_decimation = 60 (dt_eff = 0.6)
    # one RK4 step is a poor integrator and 16 substeps are needed. 1 keeps
    # the original filter bit for bit; raised together with the decimation.
    "ekf_substeps": 16,           # [2026-10-10] switched with carrier_decimation = 60
    # Reservoir (esn.ESNCore): leak rate and spectral radius. These equal the
    # class defaults they replace (chosen for dt_eff = 0.1) and are keys so
    # the validation-window protocol can re-select them at a new chip period.
    # [2026-10-10] 0.6 / 0.9 -> 0.45 / 0.99 at carrier_decimation = 60:
    # validate_reservoir.py (validation window, est_mse_x rank protocol, 7x4
    # grid, 5 then 15 repeats) ranked (0.45, 0.99) first both times (1.50);
    # the frozen (0.6, 0.9) ranked 11 of 28 -> REVISE. The whole grid lies
    # within 9% in est_mse_x, so the choice matters little at this chip rate.
    # Echo-state property: the leaky update's effective matrix (1-a)I + aW has
    # spectral radius <= (1-a) + a*rho = 0.55 + 0.4455 = 0.9955 < 1.
    "reservoir_leak": 0.45,
    "spectral_radius": 0.99,
    # Noise-trained ESN control arm (receiver "esn_noise", lambda_phys = 0;
    # pipeline.augment_pilot_with_noise): the pilot sent this many more times
    # through fresh channel noise and appended to the readout's training set.
    # 0 disables the arm (no job is built). The control the physics term is
    # read against: a regularizer that knows no physics (Xia, Chen & Ma
    # 2024). Selected on the validation window by validate_noise_aug.py.
    # [2026-10-11] 0 -> 4 (validation_noise_aug.csv, 15 repeats x 3 SNRs,
    # K in {0, 1, 2, 4, 8}, the lambda rule): K = 4 ranks 1.5 against 4.0
    # for K = 0, gap 2.5 > 1 -> "earns a place" by the rank rule, but the
    # paired BER effect is small and not significant (0.1232 vs 0.1244,
    # 20 better / 16 worse of 45, p = 0.46); est_mse_x improves with K
    # monotonically and marginally (1.446 -> 1.440). The control is at best
    # marginally better than the ESN it regularizes, which is itself a
    # finding (vault 09 §15).
    "noise_aug_draws": 4,
    # Linear controls. HISTORY: ma_window was first picked by an exploratory
    # sweep at Eb/N0 = 10 dB (P = 1/3/5/9/15/21 -> BER
    # .078/.024/.018/.016/.010/.014, 9 on the flat part); that had no
    # protocol behind it and was replaced by the validation-window selection
    # below. Either way it is not tuned per cell, so it is not given an unfair
    # advantage over the learned arms. wiener_train_bits = None means "fit on
    # the largest pilot in the grid", matching the best-case learned arm.
    # Validation window, reserved per repeat between the pilot and the
    # collocation segment. Nothing in the pre-registered grid selects
    # hyperparameters -- CONFIG is fixed a priori, which is what makes the
    # scenario rules pre-registered rather than chosen after the fact. The
    # window exists so that any later tuning (lambda, lr, spectral radius,
    # the epoch budget) has somewhere to happen that is NOT the test window,
    # and so the test window is never adjacent to the pilot. Set to 0 to
    # disable. Protocol: select on this window, then rerun the frozen
    # configuration on the test window and report only that.
    "validation_bits": 300,
    # Frozen on the VALIDATION window by `validate_hyperparams.py` (2026-09-22),
    # by mean rank across operating points rather than mean BER -- a raw mean
    # is decided by the Eb/N0 = 2 dB cell, where every receiver sits near 0.25
    # and nothing is distinguishable. The earlier 9/9 came from an exploratory
    # sweep on freshly generated data at a single Eb/N0 and had no protocol
    # behind it; it ranks 4.85 / 7.33 against 2.95 / 3.28 here. Re-checked
    # 2026-10-07 after the data-generation change (exact slopes, windows from
    # separate trajectories): MA 17 still best (rank 3.70); Wiener 21 at 4.06
    # vs best 17 at 3.72, inside the 1.0-rank tolerance -> both confirmed.
    "ma_window": 5,                       # [2026-10-10] 17 -> 5 at carrier_decimation = 60 (validate_hyperparams.py, rank 1.30; 17 ranked 8.00)
    "wiener_taps": 21,
    "wiener_train_bits": None,
    "n_taps_multipath": 3,
    # WHERE the ODE residual lives. "prediction" (2026-09-22) evaluates it on
    # the receiver's own output for the noisy pilot -- the operating point --
    # with stencils that straddle the join between two reference halves
    # masked out (`phys_seam_guard` samples per join = channel.MAX_DELAY; the multipath FIR
    # spreads the discarded data half that far). "collocation" is the earlier
    # behaviour, a residual on a separate clean window, kept as the control
    # arm. See esn.train_readout.
    "phys_target": "prediction",
    # [2026-10-12, code-scan finding #1] 2 -> channel.MAX_DELAY (6). The guard
    # has to cover the multipath FIR's memory: the taps sit at random delays
    # in 0..6, so the discarded data half spills up to 6 samples into the
    # next reference half (in ~97% of draws beyond the 2 that "n_taps - 1"
    # assumed). One value for both channels: in AWGN the guard only costs
    # 4 more stencils per 40-sample segment. Every PI-ESN row and every
    # grad0_* diagnostic computed before this date used guard = 2.
    "phys_seam_guard": 6,
    # Discretization of the ODE residual's time derivative (esn.physics_residual):
    # "central" is the original finite difference, whose clean floor is O(dt^2)
    # (MSE 0.034 at dt_eff = 0.1, the chip period until 2026-10-10; RMS 4.05 at
    # the configured 0.6 -- useless beyond dt_eff ~ 0.3);
    # "map" scores the one-step RK4 map with `map_substeps` substeps and keeps
    # the floor negligible at any chip rate (tests/test_residual_form.py).
    # esn.physics_residual's own default stayed "central" when "map" was
    # added (2026-10-10); this CONFIG switched to "map" the same day, together
    # with carrier_decimation = 60 (the WP3 decision, made with the decimation
    # sweep; vault 09 §6-§8) [2026-10-17, K4: this comment called dt_eff = 0.1
    # "the configured chip period" and read as if CONFIG still held "central"]
    "residual_form": "map",       # [2026-10-10] switched with carrier_decimation = 60
    "map_substeps": 16,
    "transient": 2000,
    "x0_jitter": 0.3,
    # [2026-11-21] THE master seed: every random stream of the run is a node
    # of SeedSequence(base_seed)'s spawn tree (seeding.py). Before this date
    # it seeded only the trajectories and the shared FIR; the bits, the noise
    # and the reservoir came from fixed integers. Override with --seed. The
    # value lives in seeding.DEFAULT_BASE_SEED (42), the one place it is
    # written, so the scripts that do not import this module use it too.
    "base_seed": seeding.DEFAULT_BASE_SEED,
    # torch.use_deterministic_algorithms + deterministic cuDNN + no TF32 +
    # pinned cuBLAS workspace (seeding.enable_determinism), applied in main()
    "deterministic": True,
}

# Must stay around a minute on a laptop GPU and still exercise every code
# path analysis.py needs: both lambda values (0 and primary) so the paired
# ablation test runs, two reservoir sizes so the matched-cost comparison
# runs, n_repeats=3 (the minimum for a Wilcoxon signed-rank test), and 200
# test bits. Per repeat: the 4 baselines and 5 learned jobs (ESN and PI-ESN
# at N = 25 and 50, the noise-trained ESN at the primary N), 27 jobs, one
# channel at one SNR: 61-65 s with the trajectory cache filled (measured
# 2026-10-17). Multipath is chosen because it is the only channel that
# exercises the shared tap realization; -8 dB per sample is Eb/N0 = 8 dB,
# where the BER is high enough that paired differences are not all exactly
# zero. [2026-10-17: this said "under ~1 minute ... 12 learned jobs = 3
# cells x 4 conditions ... Multipath at 0 dB" -- before the noise arm
# (2026-10-11) and the WP1 SNR grid.]
QUICK_OVERRIDES = {
    "channels": ["multipath"],
    "snr_db_grid": [-8],
    "train_bits_grid": [100],
    "n_test_bits": 200,
    "n_repeats": 3,
    "n_reservoir_grid": [25, 50],
    "primary_n_reservoir": 50,
    "lambda_phys_grid": [0.0, 0.01],
    "primary_lambda_phys": 0.01,
    "epochs_pretrain": 20,
    "epochs_finetune": 40,
    "washout": 20,
    "carrier_decimation": 60,     # [2026-10-10] the smoke grid mirrors the link's chip rate
}

# Physics-term diagnostics, filled by the learned receivers only (NaN / None
# for the baselines). They decide whether a null lambda result is
# informative at all: `grad0_ratio` says whether Adam could see the physics
# term next to the data term. A sweep with grad0_ratio ~ 0 measured nothing.
# `grad0_cosine` is recorded but NOT read as "the objectives conflict"
# (withdrawn 2026-10-10, vault 09 §1: bimodal per seed, sign depends on the
# pretrain epoch count); lambda is selected on the validation window.
#
# The grad0_* set is taken at the DATA-ONLY reference point (ridge warm start
# + the data-only pretrain epochs), which is identical for every lambda, so
# those numbers are comparable ACROSS the sweep. The unprefixed grad_* set is
# the trained point: read it as a convergence check, never as a comparison.
# It reaches ratio 1 / cosine -1 only where the data and physics gradients
# balance, which the ridge term and the epoch budget can prevent (see
# esn.gradient_diagnostics). Both are on the TRAINING window, never test.
# final_data_loss (2026-10-10, WP3): the normalized data loss at the trained
# point. With final_phys_loss next to it the LOSS-VALUE ratio of the two
# objectives is readable per row, alongside the gradient-norm ratio grad0_*;
# the two scales need not agree (Adam normalizes per parameter), and the
# lambda sweep's range has to cover both.
DIAG_COLUMNS = ("final_data_loss", "final_phys_loss", "phys_loss_floor",
                "grad0_norm_data", "grad0_norm_phys", "grad0_ratio",
                "grad0_ratio_unit", "grad0_cosine",
                "grad_norm_data", "grad_norm_phys", "grad_ratio", "grad_cosine",
                "phys_target", "residual_form",
                # [2026-10-17, side finding K6] the ridge term of the fine-tune
                # objective and the whole objective's gradient, at both points,
                # and ||theta|| at the trained point (esn.gradient_diagnostics);
                # appended at the end so every earlier column keeps its index.
                # The WP3 CSVs predate them (NaN when read with this schema).
                "theta_norm", "grad0_norm_ridge", "grad0_norm_total",
                "grad_norm_ridge", "grad_norm_total")
# the categorical diagnostics: strings, None for the baselines
CATEGORICAL_DIAG = ("phys_target", "residual_form")

# Exact column order of the results CSV -- analysis.py depends on the names.
RESULT_COLUMNS = (
    "channel", "snr_db", "train_bits", "n_reservoir", "lambda_phys", "receiver", "repeat",
    "ber", "train_time_s", "infer_time_s", "n_test_bits", "epochs_pretrain", "epochs_finetune",
    "est_mse_x", "est_mse_y", "est_mse_z", "est_snr_gain_db",
    "channel_realization", "washout", "input_scale", "ridge_init", "normalize_targets",
    *DIAG_COLUMNS,
)
# The columns that identify one job; --resume skips rows whose key is present.
JOB_KEY_COLUMNS = ("channel", "snr_db", "train_bits", "n_reservoir", "lambda_phys", "receiver", "repeat")
EST_COLUMNS = ("est_mse_x", "est_mse_y", "est_mse_z", "est_snr_gain_db")
# Model-based baselines that need no training data: run once per cell with
# the classical placeholders (train_bits_grid[0], primary_n_reservoir,
# lambda_phys=0). "ekf" (ekf.py) is the known-physics, non-learned arm of
# the ablation; unlike "classical" it estimates the state, so its est_*
# columns are filled.
# Linear controls the learned arms must beat before "learning helps" can be
# claimed: a boxcar (the NR-DCSK denoiser, no training data) and the optimal
# linear FIR fitted on the largest pilot of the grid (wiener_train_bits =
# None), i.e. the 800-bit arm's pilot. Measured 2026-09-22 at
# carrier_decimation=10: the 9-tap moving average matched or beat both
# learned arms at every Eb/N0 in AWGN AND in multipath, so it has to be on
# every plot (WP1; tests/test_linear_receivers.py). [2026-10-12] At
# carrier_decimation = 60 with the frozen ma_window = 5 / wiener_taps = 21
# the AWGN grid (README "Results") measured: Wiener best at every Eb/N0 but
# 14 dB, the moving average level with the ESN, the EKF worse than the
# correlator.
BASELINE_RECEIVERS = ("classical", "ekf", "ma", "wiener")
# "esn_noise" (2026-10-11, WP3) is the standard ESN trained on the pilot plus
# CONFIG["noise_aug_draws"] noise-augmented copies of it; its job exists only
# when that count is > 0 (`expected_receivers`).
LEARNED_RECEIVERS = ("esn", "piesn", "esn_noise")
NOISE_RECEIVER = "esn_noise"


def noise_aug_draws(cfg: dict) -> int:
    return int(cfg.get("noise_aug_draws", 0) or 0)


def expected_receivers(cfg: dict) -> set[str]:
    """The receivers `build_job_list(cfg)` emits."""
    recs = set(BASELINE_RECEIVERS) | {"esn", "piesn"}
    if noise_aug_draws(cfg) > 0:
        recs.add(NOISE_RECEIVER)
    return recs
CHANNEL_REALIZATIONS = ("shared", "independent")

RUNTIME_ESTIMATE_AFTER = 10   # completed jobs before the wall-clock estimate is printed
CHECKPOINT_EVERY = 20         # completed jobs between CSV checkpoints (what --resume picks up)


def quick_config() -> dict:
    return {**CONFIG, **QUICK_OVERRIDES}


def validation_samples(cfg: dict) -> int:
    return int(cfg.get("validation_bits", 0)) * BETA


def region_slices(cfg: dict) -> dict:
    """Canonical per-repeat window layout, as slices into a repeat's
    trajectory: pilot | validation | collocation | test. Single source of
    truth -- CellCache, the ungrouped reference path and the tests all read
    it from here, so a change to the layout cannot desynchronize them."""
    max_train = max(cfg["train_bits_grid"]) * BETA
    n_val = validation_samples(cfg)
    n_test = cfg["n_test_bits"] * BETA
    c0 = max_train + n_val
    t0 = c0 + max_train
    return {"train": slice(0, max_train),
            "validation": slice(max_train, max_train + n_val),
            "colloc": slice(c0, c0 + max_train),
            "test": slice(t0, t0 + n_test)}


def samples_needed_per_repeat(cfg: dict) -> int:
    """Window layout per repeat, in chip-rate samples and in this order:
    pilot | validation | collocation | test | margin. The validation window
    separates the pilot from everything downstream and is where any future
    hyperparameter selection must happen (see CONFIG["validation_bits"])."""
    max_train = max(cfg["train_bits_grid"]) * BETA
    colloc = max_train  # collocation window same length as the largest training window
    test = cfg["n_test_bits"] * BETA
    margin = 500
    return max_train + validation_samples(cfg) + colloc + test + margin


def effective_dt(cfg: dict) -> float:
    """Time step BETWEEN CONSECUTIVE SAMPLES of the carrier the whole chain
    sees, i.e. one chip period. The trajectory is integrated at DT for
    accuracy and then decimated, so every downstream consumer -- the ODE
    residual's central differences, the EKF's prediction step -- must use
    this, not DT. Using DT on a decimated series understates the derivative
    by the decimation factor."""
    return DT * int(cfg.get("carrier_decimation", 1))



def phys_kwargs(cfg: dict) -> dict:
    """The physics-residual placement, in the exact form `esn.train_readout`
    takes it. Both the cached production path and the ungrouped reference
    path read it from here: when they drifted apart (the cached path once
    omitted the segment masking) the two produced different readouts for the
    same job, which tests/test_state_caching.py catches only because it
    compares them row for row."""
    return {
        "phys_target": cfg.get("phys_target", "prediction"),
        "phys_segment_len": BETA,
        "phys_seam_guard": int(cfg.get("phys_seam_guard", 0)),
        "residual_form": cfg.get("residual_form", "central"),
        "map_substeps": int(cfg.get("map_substeps", 16)),
    }

WINDOW_ORDER = ("train", "validation", "colloc", "test")
# what the results manifest records about the carriers (see provenance.py)
TRAJECTORY_RECIPE = (
    "per repeat, pilot / validation / collocation / test windows from separate initial "
    "conditions, concatenated in WINDOW_ORDER: chua.simulate_batch(batch=4*n_repeats, "
    "seed=seeding.trajectory_seq(base_seed) = SeedSequence(base_seed, spawn_key=(0,)), "
    "x0=(0.7, 0, 0) + U(-x0_jitter, x0_jitter), transient=transient, dt=DT, "
    "record_every=carrier_decimation)")


TRAJECTORY_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trajectory_cache")


def _window_lengths(cfg: dict) -> list[int]:
    sl = region_slices(cfg)
    n_total = samples_needed_per_repeat(cfg)
    lengths = [sl[k].stop - sl[k].start for k in WINDOW_ORDER]
    lengths[-1] = n_total - sl["test"].start          # the test window carries the margin
    return lengths


def trajectory_recipe(cfg: dict) -> dict:
    """Every ingredient of `build_repeat_trajectories`' output, including the
    integrator's own source hash: two configs with equal recipes produce the
    bit-identical array, and a change to any field (or to chua.py) must
    produce a different cache key."""
    return {"recipe": TRAJECTORY_RECIPE,
            "n_repeats": int(cfg["n_repeats"]), "base_seed": int(cfg["base_seed"]),
            "seed_scheme": seeding.SEED_SCHEME,
            "transient": int(cfg["transient"]), "x0_jitter": float(cfg["x0_jitter"]),
            "carrier_decimation": int(cfg.get("carrier_decimation", 1)), "dt": DT,
            "chua_params": pv.params_dict(CHUA_PARAMS),
            "window_lengths": _window_lengths(cfg), "n_total": samples_needed_per_repeat(cfg),
            "chua_module": pv.code_version()["files"]["chua.py"]}


def trajectory_cache_key(cfg: dict) -> str:
    blob = json.dumps(trajectory_recipe(cfg), sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _load_cached_trajectories(path: str, shape: tuple) -> np.ndarray | None:
    """The cached array, or None if it is missing, unreadable, of the wrong
    shape or not finite -- any of which means recompute, never trust."""
    if not os.path.exists(path):
        return None
    try:
        arr = np.load(path)
    except Exception:
        return None
    if not (isinstance(arr, np.ndarray) and arr.shape == shape and arr.dtype == np.float64
            and np.isfinite(arr).all()):
        return None
    return arr


def _store_cached_trajectories(cache_dir: str, key: str, arr: np.ndarray, recipe: dict) -> None:
    """Write via a temp file and an atomic rename, so an interrupted write
    never leaves a half file a later run could read (results_io lesson)."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{key}.npy")
    tmp = os.path.join(cache_dir, f"{key}.tmp-{os.getpid()}.npy")
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, path)
    with open(os.path.join(cache_dir, f"{key}.json"), "w", encoding="utf-8") as fh:
        json.dump({**recipe, "shape": list(arr.shape), "created": pv._now()}, fh, indent=1, sort_keys=True)


def build_repeat_trajectories(cfg: dict, cache_dir: str | None = TRAJECTORY_CACHE_DIR) -> np.ndarray:
    """(n_repeats, samples_needed_per_repeat, 3) Chua states at CHIP RATE.

    Cached on disk (2026-10-10): the array is keyed by `trajectory_cache_key`
    (every recipe field plus the hash of chua.py) under `cache_dir`
    (`trajectory_cache/` in the package; None disables). A hit returns the
    bit-identical array `simulate_batch` would produce; anything unreadable
    or mismatched is recomputed and rewritten. The key is recorded in the
    manifests of everything that consumes the trajectories. The reason is
    cost: at carrier_decimation = 60 one call integrates ~5 million RK4
    steps per window batch, minutes every time, and every script and several
    tests need the same windows.

    Within a repeat, the pilot, validation, collocation and test windows are
    integrated from their OWN initial conditions and concatenated in the
    canonical order of `region_slices`, so the four sets come from different
    trajectories, as the thesis proposal specifies (2026-10-07; before, a
    repeat was one trajectory cut into adjacent windows). The trailing margin
    belongs to the test window's trajectory. Nothing reads across a window
    boundary (tests/test_window_independence.py checks the continuity).

    One `simulate_batch` call integrates all n_repeats x 4 windows, so the
    wall time follows the longest window rather than the sum, and
    `record_every` keeps only the chip-rate states. Integrated at DT (where
    RK4 is accurate to ~1e-7 over a time unit) and then decimated by
    `carrier_decimation`, so accuracy and chip rate are chosen
    independently. See the CONFIG comment for why the undecimated flow
    cannot be used as a DCSK carrier."""
    dec = int(cfg.get("carrier_decimation", 1))
    if dec < 1:
        raise ValueError(f"carrier_decimation must be >= 1, got {dec}")
    n_total = samples_needed_per_repeat(cfg)
    lengths = _window_lengths(cfg)
    n_rep, n_win = cfg["n_repeats"], len(WINDOW_ORDER)
    key = trajectory_cache_key(cfg) if cache_dir else None
    if cache_dir:
        hit = _load_cached_trajectories(os.path.join(cache_dir, f"{key}.npy"), (n_rep, n_total, 3))
        if hit is not None:
            return hit
    windows = chua.simulate_batch(
        n_steps=max(lengths) * dec, batch=n_rep * n_win, dt=DT, p=CHUA_PARAMS,
        seed=seeding.trajectory_seq(cfg["base_seed"]), transient=cfg["transient"],
        x0_jitter=cfg["x0_jitter"],
        record_every=dec,
    )
    out = np.empty((n_rep, n_total, 3), dtype=float)
    for r in range(n_rep):
        pos = 0
        for w, n in enumerate(lengths):
            out[r, pos:pos + n] = windows[r * n_win + w, :n]
            pos += n
    if cache_dir:
        _store_cached_trajectories(cache_dir, key, out, trajectory_recipe(cfg))
    return out


# --------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------

def learned_conditions(cfg: dict) -> list[tuple[int, float]]:
    """(n_reservoir, lambda_phys) pairs of the learned receivers under the
    grid rule: every lambda at the primary size, only {0, primary lambda} at
    the other sizes. Ordered primary-size-first so the first jobs of a cell
    (which feed the runtime estimate) are the headline conditions."""
    n_primary = cfg["primary_n_reservoir"]
    lam_primary = cfg["primary_lambda_phys"]
    if n_primary not in cfg["n_reservoir_grid"]:
        raise ValueError(f"primary_n_reservoir={n_primary} not in n_reservoir_grid={cfg['n_reservoir_grid']}")
    if lam_primary not in cfg["lambda_phys_grid"]:
        raise ValueError(f"primary_lambda_phys={lam_primary} not in lambda_phys_grid={cfg['lambda_phys_grid']}")
    conds = [(n_primary, lam) for lam in cfg["lambda_phys_grid"]]
    size_sweep_lambdas = [lam for lam in (0.0, lam_primary) if lam in cfg["lambda_phys_grid"]]
    for n in cfg["n_reservoir_grid"]:
        if n == n_primary:
            continue
        conds.extend((n, lam) for lam in size_sweep_lambdas)
    return conds


def receiver_for_lambda(lambda_phys: float) -> str:
    return "esn" if lambda_phys == 0.0 else "piesn"


def build_job_list(cfg: dict) -> list[dict]:
    """One dict per (channel, snr_db, train_bits, n_reservoir, lambda_phys,
    receiver, repeat) job, cell-major (all jobs of one (channel, snr_db,
    repeat) cell are adjacent) so checkpoints and --resume cut at cell
    boundaries as far as possible."""
    if cfg["channel_realization"] not in CHANNEL_REALIZATIONS:
        raise ValueError(f"channel_realization must be one of {CHANNEL_REALIZATIONS}, "
                         f"got {cfg['channel_realization']!r}")
    conds = learned_conditions(cfg)
    jobs = []
    for channel_type, snr_db, repeat in itertools.product(cfg["channels"], cfg["snr_db_grid"], range(cfg["n_repeats"])):
        # model-based baselines: independent of train_bits / n_reservoir / lambda_phys,
        # written with the contract placeholders so analysis.py can join them
        for receiver in BASELINE_RECEIVERS:
            jobs.append(dict(channel=channel_type, snr_db=snr_db, train_bits=cfg["train_bits_grid"][0],
                             n_reservoir=cfg["primary_n_reservoir"], receiver=receiver,
                             lambda_phys=0.0, repeat=repeat))
        for train_bits in cfg["train_bits_grid"]:
            for n_reservoir, lambda_phys in conds:
                jobs.append(dict(channel=channel_type, snr_db=snr_db, train_bits=train_bits,
                                 n_reservoir=n_reservoir, receiver=receiver_for_lambda(lambda_phys),
                                 lambda_phys=lambda_phys, repeat=repeat))
            if noise_aug_draws(cfg) > 0:
                # the noise-trained control: primary size, lambda 0, one job per train_bits
                jobs.append(dict(channel=channel_type, snr_db=snr_db, train_bits=train_bits,
                                 n_reservoir=cfg["primary_n_reservoir"], receiver=NOISE_RECEIVER,
                                 lambda_phys=0.0, repeat=repeat))
    return jobs


# --------------------------------------------------------------------------
# --resume: job identity that survives a CSV round trip
# --------------------------------------------------------------------------

def _normalize_key(channel, snr_db, train_bits, n_reservoir, lambda_phys, receiver, repeat) -> tuple:
    """pandas reads an all-integer column back as int64 and a float column
    with a slightly different repr, so compare on canonical Python types:
    floats rounded well below any grid spacing, integers as int."""
    return (str(channel), round(float(snr_db), 9), int(round(float(train_bits))),
            int(round(float(n_reservoir))), round(float(lambda_phys), 12),
            str(receiver), int(round(float(repeat))))


def job_key(job: dict) -> tuple:
    return _normalize_key(*(job[c] for c in JOB_KEY_COLUMNS))


def completed_job_keys(df: pd.DataFrame) -> set[tuple]:
    if df is None or df.empty:
        return set()
    return {_normalize_key(*vals) for vals in df[list(JOB_KEY_COLUMNS)].itertuples(index=False, name=None)}


def filter_pending_jobs(jobs: list[dict], existing: pd.DataFrame) -> list[dict]:
    done = completed_job_keys(existing)
    return [j for j in jobs if job_key(j) not in done]


def _read_results(path: str) -> pd.DataFrame:
    # float_precision="round_trip" (2026-10-11): pandas' default parser is not
    # round-trip exact (it returned 1.8087442862443237 as 1.808744286244324),
    # so a --resume could move a stored metric by an ulp; the resumed file
    # must equal an uninterrupted run bit for bit (tests/test_results_io.py).
    df = pd.read_csv(path, float_precision="round_trip")
    missing_keys = [c for c in JOB_KEY_COLUMNS if c not in df.columns]
    if missing_keys:
        raise ValueError(f"cannot --resume from {path}: it lacks the job-key column(s) {missing_keys}")
    missing = [c for c in RESULT_COLUMNS if c not in df.columns]
    if missing:
        print(f"[run_experiment] note: {path} lacks column(s) {missing}; filling with NaN")
    return df.reindex(columns=list(RESULT_COLUMNS))


def _complete_leftover_tmp(tmp: str, main: pd.DataFrame | None) -> pd.DataFrame | None:
    """A `.tmp` left by a checkpoint whose rename was refused (see
    `write_results`), if it is COMPLETE: it ends with a newline (to_csv ends
    every row with one; a write cut mid-row does not), parses, has every
    job-key filled, and holds every row of the main file. A half-written tmp
    is exactly what tmp-then-rename exists to avoid, so anything less is
    ignored."""
    if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
        return None
    with open(tmp, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) != b"\n":
            return None
    try:
        df = _read_results(tmp)
    except Exception:
        return None
    if df[list(JOB_KEY_COLUMNS)].isna().any().any():
        return None
    if main is not None and not completed_job_keys(main) <= completed_job_keys(df):
        return None
    return df


def load_existing_results(path: str) -> pd.DataFrame:
    """Rows already written to `path` (empty frame with RESULT_COLUMNS when
    the file does not exist). Rows must carry every JOB_KEY column to be
    resumable; other missing columns (an older schema) are filled with NaN
    so the resumed file is written in the current schema. A complete
    `<path>.tmp` left by a refused checkpoint rename is preferred, since it
    holds every row of `path` and more."""
    main = _read_results(path) if os.path.exists(path) else None
    leftover = _complete_leftover_tmp(f"{path}.tmp", main)
    if leftover is not None and (main is None or len(leftover) >= len(main)):
        if main is None or len(leftover) > len(main):
            print(f"[run_experiment] note: resuming from {path}.tmp ({len(leftover)} rows), left by a "
                  f"checkpoint that could not replace {path}")
        return leftover
    if main is not None:
        return main
    return pd.DataFrame(columns=list(RESULT_COLUMNS))


# os.replace retries on PermissionError: total wait ~3.6 s with the defaults
REPLACE_ATTEMPTS = 8
REPLACE_DELAY_S = 0.05


def _replace_with_retry(tmp: str, path: str, attempts: int, delay: float) -> None:
    """On Windows the rename fails with WinError 5 while ANY other handle
    holds `path` open without FILE_SHARE_DELETE -- Excel showing the results,
    a search indexer, an antivirus scan, a sandboxed reader (reproduced
    2026-10-07; the second external review's three failing save/resume
    tests). Transient holders let go within a second or two, so retry with
    a doubling delay (capped at 1 s); a persistent one raises after the last
    attempt."""
    for i in range(attempts):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)
            delay = min(2 * delay, 1.0)


def write_results(path: str, existing: pd.DataFrame, new_rows: list[dict], checkpoint: bool = False,
                  replace_attempts: int = REPLACE_ATTEMPTS,
                  replace_delay: float = REPLACE_DELAY_S) -> pd.DataFrame:
    """existing rows + new rows -> `path`, written to a temp file first and
    renamed into place so an interrupted checkpoint never leaves a
    half-written CSV behind for --resume to choke on.

    If the rename is still refused after the retries (the file held open, see
    `_replace_with_retry`), an intermediate `checkpoint` warns and returns --
    the complete rows stay in `<path>.tmp`, the next checkpoint retries and
    --resume reads the tmp -- so a long run is never killed by someone
    looking at the CSV; the final write raises and names the tmp, so nothing
    is lost either way."""
    new_df = pd.DataFrame(new_rows, columns=list(RESULT_COLUMNS))
    parts = [d for d in (existing, new_df) if d is not None and not d.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=list(RESULT_COLUMNS))
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False)
    try:
        _replace_with_retry(tmp, path, replace_attempts, replace_delay)
    except PermissionError as e:
        if checkpoint:
            print(f"[run_experiment] WARNING: could not replace {path} ({e}). The checkpoint is "
                  f"intact in {tmp}; close whatever holds {path}. The next checkpoint retries, "
                  f"and --resume reads {tmp}.")
            return df
        raise PermissionError(
            f"could not replace {path} after {replace_attempts} attempts ({e}); all {len(df)} rows "
            f"are intact in {tmp} -- close whatever holds {path}, then rename {tmp} or rerun "
            f"with --resume") from e
    return df


# --------------------------------------------------------------------------
# shared channel realization
# --------------------------------------------------------------------------

def repeat_seeds(cfg: dict, repeat: int) -> seeding.RepeatSeeds:
    """Every random stream of one repeat, from the master seed (seeding.py)."""
    return seeding.repeat_seeds(int(cfg["base_seed"]), int(repeat))


def reproducibility_setup(cfg: dict) -> dict:
    """The first step of every generator that draws or trains (2026-11-21):
    deterministic torch arithmetic per CONFIG["deterministic"]
    (`seeding.enable_determinism`). Returns what to record in the output's
    manifest: the master seed, the seed scheme and the determinism report."""
    report = seeding.enable_determinism(bool(cfg.get("deterministic", True)))
    return {"base_seed": int(cfg["base_seed"]), "seed_scheme": seeding.SEED_SCHEME, "determinism": report}


def draw_cell_taps(cfg: dict, channel_type: str, repeat: int) -> np.ndarray | None:
    """The multipath FIR shared by the training and test transmissions of a
    repeat under channel_realization="shared"; None for AWGN (no taps) and
    for "independent" (each transmission draws its own inside apply_channel).
    Drawn from the repeat's dedicated channel stream
    (`RepeatSeeds.channel_rng`), separate from the bit/noise streams, so
    changing n_test_bits never changes the channel.

    [2026-11-21] No snr_db argument: until this date the FIR seed carried a
    CRC of the (channel, snr_db) label, so every SNR point of a repeat saw a
    different fading realization while it shared the bits and the noise
    base. Now all SNR points of a repeat share the FIR too -- common random
    numbers across the whole BER curve (seeding.py)."""
    realization = cfg["channel_realization"]
    if realization not in CHANNEL_REALIZATIONS:
        raise ValueError(f"channel_realization must be one of {CHANNEL_REALIZATIONS}, got {realization!r}")
    if channel_type != "multipath" or realization != "shared":
        return None
    rng = repeat_seeds(cfg, repeat).channel_rng(channel_type)
    return channel_mod.draw_multipath_taps(cfg["n_taps_multipath"], rng)


def _check_taps_used(cell_taps: np.ndarray | None, info: dict) -> None:
    """The fairness invariant is enforced, not assumed: train_receiver
    reports the FIR it calibrated on; if that is not the cell's FIR the row
    would silently compare a receiver trained on one channel against a test
    on another, so refuse to produce it."""
    if not isinstance(info, dict) or "multipath_taps" not in info:
        return
    if cell_taps is None:
        # No cell FIR to enforce: AWGN has no taps, and under "independent"
        # the pilot legitimately draws its own FIR (that IS the realization
        # semantics), so whatever the pilot reports is by construction fine.
        return
    used = info["multipath_taps"]
    if used is None or not np.array_equal(np.asarray(used), np.asarray(cell_taps)):
        raise RuntimeError("shared channel realization violated: train_receiver used taps "
                           f"{used!r} but the cell's taps are {cell_taps!r}")


# --------------------------------------------------------------------------
# evaluation pieces shared by the cached and the reference path
# --------------------------------------------------------------------------

def _score_detection(det: rcv.Detection, test_region: np.ndarray, cfg: dict) -> dict:
    """est_* columns of one detection: the receiver's estimate of the
    reference half-stream against the clean test-window state (aligned 1:1:
    the reference half is the carrier cut verbatim). NaN for a receiver
    that estimates no state."""
    if not det.estimates_state:
        return {c: float("nan") for c in EST_COLUMNS}
    truth = test_region[:len(det.x_hat_ref)]
    m = esn_mod.state_estimation_metrics(det.x_hat_ref, truth, det.ref_raw, washout=cfg["washout"])
    return {c: float(m[c]) for c in EST_COLUMNS}


def build_baseline_receiver(receiver: str, cfg: dict, wave_test: np.ndarray | None = None,
                            snr_db: float | None = None, pilot_rx: np.ndarray | None = None,
                            pilot_carrier: np.ndarray | None = None) -> rcv.Receiver:
    """A baseline arm as a `receivers.Receiver`, configured from CONFIG.

    classical / ma  need nothing else.
    ekf             needs the cell's SNR and the transmitted test waveform:
                    R is the noise variance the SNR implies for the
                    TRANSMITTED power (what a receiver designer knows; for
                    multipath the unit-energy FIR keeps the faded power
                    close to it). No training data, no channel knowledge.
    wiener          is fitted on the cell's pilot against the clean carrier
                    -- matched to the supervision the ESN readout receives.
                    The fit is timed (`fit_time_s`, since 2026-10-17, K7)
                    and lands in the row's train_time_s; the pilot itself is
                    shared with the learned arms and is not charged to it.
    """
    if receiver == "classical":
        return rcv.ClassicalReceiver(BETA)
    if receiver == "ma":
        return rcv.MovingAverageReceiver(BETA, cfg["ma_window"])
    if receiver == "ekf":
        return rcv.EKFReceiver.for_snr(BETA, effective_dt(cfg), CHUA_PARAMS, float(np.mean(wave_test ** 2)),
                                       snr_db, q_diag=tuple(cfg["ekf_q_diag"]),
                                       substeps=int(cfg.get("ekf_substeps", 1)))
    if receiver == "wiener":
        return rcv.WienerReceiver.fit(BETA, pilot_rx, pilot_carrier, n_taps=cfg["wiener_taps"])
    raise ValueError(f"unknown baseline receiver {receiver!r}")


def _evaluate_baseline(receiver: rcv.Receiver, rx_test: np.ndarray, test_region: np.ndarray,
                       cfg: dict) -> tuple[np.ndarray, float, float, dict]:
    """(rx_bits, train_time, infer_time, est) of a baseline on the cell's
    received test waveform, through the uniform `detect` interface."""
    det = receiver.detect(rx_test)
    train_time = float(getattr(receiver, "fit_time_s", 0.0))
    return det.bits, train_time, det.infer_time_s, _score_detection(det, test_region, cfg)


def _result_row(job: dict, cfg: dict, bits_test: np.ndarray, rx_bits: np.ndarray,
                train_time: float, infer_time: float, est: dict,
                info: dict | None = None) -> dict:
    """`info` is `esn.train_readout`'s dict for the learned receivers; the
    physics/gradient diagnostics are lifted out of it. Baselines pass None
    and get NaN (or None for the categorical `phys_target`)."""
    diag = {c: (None if c in CATEGORICAL_DIAG else float("nan")) for c in DIAG_COLUMNS}
    if info is not None:
        for c in DIAG_COLUMNS:
            if c in info:
                diag[c] = info[c] if c in CATEGORICAL_DIAG else float(info[c])
    values = {
        **diag,
        "channel": job["channel"], "snr_db": job["snr_db"], "train_bits": job["train_bits"],
        "n_reservoir": job["n_reservoir"], "lambda_phys": job["lambda_phys"], "receiver": job["receiver"],
        "repeat": job["repeat"],
        "ber": dcsk.ber(bits_test, rx_bits), "train_time_s": train_time, "infer_time_s": infer_time,
        # the compared count, not the setting: it is the BER denominator downstream
        "n_test_bits": len(bits_test), "epochs_pretrain": cfg["epochs_pretrain"],
        "epochs_finetune": cfg["epochs_finetune"],
        **est,
        "channel_realization": cfg["channel_realization"], "washout": cfg["washout"],
        "input_scale": cfg["input_scale"], "ridge_init": cfg["ridge_init"],
        "normalize_targets": cfg["normalize_targets"],
    }
    return {c: values[c] for c in RESULT_COLUMNS}


# --------------------------------------------------------------------------
# per-cell cache of everything that does not depend on lambda_phys
# --------------------------------------------------------------------------

def cell_group_key(job: dict) -> tuple:
    """(channel, snr_db, repeat): the cell whose jobs share the test
    transmission, the baselines and -- per (train_bits, n_reservoir) --
    every reservoir pass."""
    return (job["channel"], job["snr_db"], job["repeat"])


def group_jobs_by_cell(jobs: list[dict]) -> list[tuple[tuple, list[dict]]]:
    """Split a job list into contiguous runs of equal `cell_group_key`,
    preserving order, so results can still be emitted in job order.
    `build_job_list` is cell-major and `filter_pending_jobs` keeps that
    order, so each cell forms exactly one group; a non-contiguous list would
    merely form more groups (still correct, just less sharing)."""
    groups: list[tuple[tuple, list[dict]]] = []
    for job in jobs:
        key = cell_group_key(job)
        if groups and groups[-1][0] == key:
            groups[-1][1].append(job)
        else:
            groups.append((key, [job]))
    return groups


class CellCache:
    """Lazily computed, memoized intermediates of one (channel, snr_db,
    repeat) cell -- everything that is identical across the cell's jobs.

    What is shared, and why sharing cannot change a result:
      * the test transmission (bits, waveform, received waveform, the two
        half-streams): drawn from the repeat's test stream
        (`seeding.RepeatSeeds.test_rng`) and the repeat's FIR, so it never
        depended on the job;
      * the baseline evaluations: one job per cell anyway, memoized so a
        second request cannot re-run the filter;
      * the reservoir per n_reservoir: `ESNCore(seed=seeds.reservoir_seed)`,
        the same object `pipeline.train_receiver(seed=seeds)` would construct;
      * the two test-half passes per n_reservoir, with the wall time of the
        pass (added to infer_time_s of every row that reuses it, so the
        column keeps meaning reservoir + readout);
      * the pilot transmission per train_bits, built with EXACTLY the draw
        order of `pipeline.train_receiver` (bits -> [taps] -> noise from the
        repeat's pilot stream `seeds.pilot_rng()`) -- the equivalence test
        guards this duplication;
      * the pilot pass and the collocation pass per (train_bits, n_reservoir);
        the collocation pass is only run when a lambda_phys > 0 job asks for
        it, exactly as `train_readout` only runs it for lambda_phys > 0.

    Memory: test states are kept for every size of the cell because the job
    order revisits each size once per train_bits (for the full grid,
    n_test_bits=2000, that is 2 x 80000 x sum(n_reservoir_grid) x 4 B, about
    240 MB on the device); pilot/collocation states are kept only for the
    (train_bits, n_reservoir) currently being processed -- its lambdas are
    adjacent in the job list -- so the footprint is bounded whatever the
    grid. Nothing is computed in the constructor.
    """

    def __init__(self, full_state: np.ndarray, cfg: dict, channel_type: str, snr_db: float, repeat: int):
        self.cfg = cfg
        self.channel_type, self.snr_db, self.repeat = channel_type, snr_db, repeat
        self.seeds = repeat_seeds(cfg, repeat)
        self.cell_taps = draw_cell_taps(cfg, channel_type, repeat)
        sl = region_slices(cfg)
        self.train_region = full_state[sl["train"]]
        self.validation_region = full_state[sl["validation"]]
        self.colloc_region = full_state[sl["colloc"]]
        self.test_region = full_state[sl["test"]]
        self._test: dict | None = None
        self._baselines: dict[str, dict] = {}
        self._reservoirs: dict[int, esn_mod.ESNCore] = {}
        self._test_states: dict[int, tuple] = {}
        self._pilots: dict[int, dict] = {}
        self._pilot_states: dict[tuple[int, int], dict] = {}

    @property
    def key(self) -> tuple:
        return (self.channel_type, self.snr_db, self.repeat)

    def check_job(self, job: dict) -> None:
        if cell_group_key(job) != self.key:
            raise ValueError(f"job {job_key(job)} does not belong to cell {self.key}")

    def test_transmission(self) -> dict:
        """The cell's received test waveform. Depends on the cell only (the
        repeat's test stream and FIR, the cell's SNR), so every receiver /
        lambda / size / train_bits of the cell is scored on the identical
        waveform -- the paired tests in analysis.py rely on this."""
        if self._test is None:
            cfg = self.cfg
            rng_test = self.seeds.test_rng()
            bits_test = rng_test.integers(0, 2, size=cfg["n_test_bits"]).astype(np.uint8)
            wave_test = dcsk.modulate(bits_test, self.test_region[:, 0], BETA)
            rx_test = channel_mod.apply_channel(wave_test, self.channel_type, self.snr_db, rng_test,
                                                n_taps=cfg["n_taps_multipath"], taps=self.cell_taps)
            ref_raw, data_raw = dcsk.split_reference_and_data(rx_test, BETA)
            self._test = dict(bits=bits_test, wave=wave_test, rx=rx_test, ref_raw=ref_raw, data_raw=data_raw)
        return self._test

    def baseline(self, receiver: str) -> dict:
        if receiver not in self._baselines:
            if receiver not in BASELINE_RECEIVERS:
                raise ValueError(f"unknown baseline receiver {receiver!r}")
            test = self.test_transmission()
            pilot = (self.pilot(self.cfg["wiener_train_bits"] or max(self.cfg["train_bits_grid"]))
                     if receiver == "wiener" else {})
            arm = build_baseline_receiver(receiver, self.cfg, wave_test=test["wave"], snr_db=self.snr_db,
                                          pilot_rx=pilot.get("rx_train"),
                                          pilot_carrier=pilot.get("carrier_train"))
            rx_bits, train_time, infer_time, est = _evaluate_baseline(arm, test["rx"], self.test_region,
                                                                      self.cfg)
            self._baselines[receiver] = dict(rx_bits=rx_bits, train_time=train_time,
                                             infer_time=infer_time, est=est)
        return self._baselines[receiver]

    def reservoir(self, n_reservoir: int) -> esn_mod.ESNCore:
        if n_reservoir not in self._reservoirs:
            self._reservoirs[n_reservoir] = esn_mod.ESNCore(
                n_reservoir=n_reservoir, input_scale=self.cfg["input_scale"], seed=self.seeds.reservoir_seed,
                leak=float(self.cfg.get("reservoir_leak", 0.6)),
                spectral_radius=float(self.cfg.get("spectral_radius", 0.9)))
        return self._reservoirs[n_reservoir]

    def test_states(self, n_reservoir: int) -> tuple[torch.Tensor, torch.Tensor, float]:
        """(states of the reference half, states of the data half, wall time
        of the two passes) -- what `pipeline.receive_learned_with_estimate`
        computes inside its two `esn.infer` calls."""
        if n_reservoir not in self._test_states:
            test = self.test_transmission()
            reservoir = self.reservoir(n_reservoir)
            t0 = time.perf_counter()
            st_ref = esn_mod.run_states(reservoir, test["ref_raw"])
            st_data = esn_mod.run_states(reservoir, test["data_raw"])
            pass_time = time.perf_counter() - t0
            self._test_states[n_reservoir] = (st_ref, st_data, pass_time)
        return self._test_states[n_reservoir]

    def pilot(self, train_bits: int) -> dict:
        """The pilot/training transmission for `train_bits`, mirroring
        `pipeline.train_receiver(seed=self.seeds)` step for step (the same
        pilot stream, same draw order bits -> [taps] -> noise, same slices),
        so the states computed from it equal the ones train_receiver would
        compute internally."""
        if train_bits not in self._pilots:
            cfg = self.cfg
            rng = self.seeds.pilot_rng()
            n_samples = train_bits * BETA
            carrier_train = self.train_region[:n_samples, 0]
            target = self.train_region[:n_samples, :]
            target_colloc = self.colloc_region[:n_samples, :]
            bits_train = rng.integers(0, 2, size=train_bits).astype(np.uint8)
            wave_train = dcsk.modulate(bits_train, carrier_train, BETA)
            rx_train, taps_used = channel_mod.apply_channel_with_taps(
                wave_train, self.channel_type, self.snr_db, rng,
                n_taps=cfg["n_taps_multipath"], taps=self.cell_taps)
            _check_taps_used(self.cell_taps, {"multipath_taps": taps_used})
            ref_raw_train, _ = dcsk.split_reference_and_data(rx_train, BETA)
            entry = dict(u_train=ref_raw_train, target=target, target_colloc=target_colloc,
                         u_colloc=target_colloc[:, 0], taps_used=taps_used,
                         rx_train=rx_train, carrier_train=carrier_train)
            k = noise_aug_draws(cfg)
            if k > 0:
                # the noise-trained control's training set: the same rng,
                # continued after the pilot's own noise draw, exactly as
                # pipeline.train_receiver(noise_aug_draws=k) draws it
                entry["u_aug"], entry["target_aug"] = pl.augment_pilot_with_noise(
                    wave_train, ref_raw_train, target, self.channel_type, self.snr_db, rng, k,
                    n_taps=cfg["n_taps_multipath"], taps=taps_used, beta=BETA)
            self._pilots[train_bits] = entry
        return self._pilots[train_bits]

    def pilot_states_augmented_timed(self, train_bits: int, n_reservoir: int) -> tuple[torch.Tensor, float]:
        """(reservoir states of the noise-augmented pilot, pass time). One
        pass per (train_bits, n_reservoir), charged to every esn_noise row
        that uses it -- the arm's own training cost (K + 1 pilot lengths)."""
        key = (train_bits, n_reservoir)
        if key not in self._pilot_states:
            self._pilot_states.clear()
            self._pilot_states[key] = {}
        entry = self._pilot_states[key]
        pilot = self.pilot(train_bits)
        if "u_aug" not in pilot:
            raise ValueError("noise_aug_draws is 0: the noise-trained arm has no augmented pilot")
        if "aug" not in entry:
            reservoir = self.reservoir(n_reservoir)
            t0 = time.perf_counter()
            entry["aug"] = esn_mod.run_states(reservoir, pilot["u_aug"])
            entry["aug_time"] = time.perf_counter() - t0
        return entry["aug"], entry["aug_time"]

    def pilot_states_timed(self, train_bits: int, n_reservoir: int, need_colloc: bool
                           ) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        """(training states, collocation states or None, pass time to charge).

        The passes are computed once per (train_bits, n_reservoir) and reused
        by the cell's whole lambda sweep, but each row is charged the time
        anyway: a row describes one receiver, and that receiver would have to
        run the passes it needs. The standard-ESN condition is charged the
        pilot pass; PI-ESN is charged the pilot pass and, when the residual
        lives on the collocation window (phys_target="collocation"), the
        collocation pass -- the training cost the physics term actually adds.
        Same accounting as `test_states` -> `infer_time_s`.
        """
        key = (train_bits, n_reservoir)
        if key not in self._pilot_states:
            self._pilot_states.clear()
            self._pilot_states[key] = {}
        entry = self._pilot_states[key]
        pilot = self.pilot(train_bits)
        reservoir = self.reservoir(n_reservoir)
        if "train" not in entry:
            t0 = time.perf_counter()
            entry["train"] = esn_mod.run_states(reservoir, pilot["u_train"])
            entry["train_time"] = time.perf_counter() - t0
        if need_colloc and "colloc" not in entry:
            t0 = time.perf_counter()
            entry["colloc"] = esn_mod.run_states(reservoir, pilot["u_colloc"])
            entry["colloc_time"] = time.perf_counter() - t0
        charged = entry["train_time"] + (entry["colloc_time"] if need_colloc else 0.0)
        return entry["train"], (entry["colloc"] if need_colloc else None), charged

    def pilot_states(self, train_bits: int, n_reservoir: int,
                     need_colloc: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
        """(training states, collocation states or None) without the timing."""
        st_train, st_colloc, _ = self.pilot_states_timed(train_bits, n_reservoir, need_colloc)
        return st_train, st_colloc


# --------------------------------------------------------------------------
# one job
# --------------------------------------------------------------------------

def _run_one_condition_cached(job: dict, cfg: dict, cache: CellCache) -> dict:
    """The production path: every reservoir pass comes from `cache`; only the
    readout training (and its scoring) is specific to this job."""
    receiver, lambda_phys = job["receiver"], job["lambda_phys"]
    train_bits, n_reservoir = job["train_bits"], job["n_reservoir"]
    test = cache.test_transmission()

    if receiver in BASELINE_RECEIVERS:
        b = cache.baseline(receiver)
        return _result_row(job, cfg, test["bits"], b["rx_bits"], b["train_time"], b["infer_time"],
                           b["est"])
    if receiver not in LEARNED_RECEIVERS:
        raise ValueError(f"unknown receiver {receiver!r}")

    reservoir = cache.reservoir(n_reservoir)
    pilot = cache.pilot(train_bits)
    if receiver == NOISE_RECEIVER:
        # the noise-trained control: lambda 0 on the augmented pilot's states
        if lambda_phys != 0.0:
            raise ValueError(f"{NOISE_RECEIVER} is a lambda = 0 receiver, got lambda_phys={lambda_phys}")
        states_train, pilot_pass_time = cache.pilot_states_augmented_timed(train_bits, n_reservoir)
        states_colloc, target_train = None, pilot["target_aug"]
    else:
        # The collocation pass is needed -- and charged -- only when the residual
        # lives on the collocation window. Until 2026-10-07 it ran for every
        # PI-ESN job, although train_readout never reads it under the default
        # "prediction" (tests/test_state_caching.py).
        need_colloc = lambda_phys > 0 and phys_kwargs(cfg)["phys_target"] == "collocation"
        states_train, states_colloc, pilot_pass_time = cache.pilot_states_timed(
            train_bits, n_reservoir, need_colloc=need_colloc)
        target_train = pilot["target"]
    # u_train=None: the pilot pass is injected, train_readout must not (and,
    # with None, cannot) re-run it. The settings are the same ones
    # pipeline.train_receiver forwards, applied to both conditions alike.
    head, info = esn_mod.train_readout(
        reservoir, None, target_train, effective_dt(cfg), CHUA_PARAMS, lambda_phys,
        u_colloc=pilot["u_colloc"], ridge=cfg["ridge"],
        epochs_pretrain=cfg["epochs_pretrain"], epochs_finetune=cfg["epochs_finetune"],
        lr=cfg["lr"], seed=cache.seeds.readout_seed,
        washout=cfg["washout"], ridge_init=cfg["ridge_init"], normalize_targets=cfg["normalize_targets"],
        states_train=states_train, states_colloc=states_colloc, target_colloc=pilot["target_colloc"],
        **phys_kwargs(cfg),
    )
    arm = rcv.ESNReceiver(BETA, reservoir, head, train_info=info, name=receiver)
    # ESNReceiver.detect (= pipeline.receive_learned_with_estimate) with the
    # two reservoir passes replaced by the cached ones; infer_time_s = shared
    # pass time + this readout's own two applications.
    st_ref, st_data, pass_time = cache.test_states(n_reservoir)
    det = arm.detect_from_states(st_ref, st_data, test["ref_raw"], pass_time_s=pass_time)
    est = _score_detection(det, cache.test_region, cfg)
    # the injected passes are train_readout's work, done here on its behalf
    # (info["n_state_passes"] == 0), so their time belongs in train_time_s
    train_time = info["train_time_s"] + pilot_pass_time
    return _result_row(job, cfg, test["bits"], det.bits, train_time, det.infer_time_s, est, info)


def _run_one_condition_ungrouped(full_state: np.ndarray, job: dict, cfg: dict) -> dict:
    """REFERENCE implementation: one job, no sharing -- the pre-caching
    harness, kept so tests/test_state_caching.py can assert that the cached
    path reproduces it row for row. It goes through the contract call
    `pipeline.train_receiver` / `receive_learned_with_estimate`, so the
    harness tests that stub those functions exercise this path. Not used by
    `execute_jobs`."""
    channel_type, snr_db, repeat = job["channel"], job["snr_db"], job["repeat"]
    receiver, lambda_phys = job["receiver"], job["lambda_phys"]
    train_bits, n_reservoir = job["train_bits"], job["n_reservoir"]

    _sl = region_slices(cfg)
    full_state_train_region = full_state[_sl["train"]]
    full_state_colloc_region = full_state[_sl["colloc"]]
    full_state_test_region = full_state[_sl["test"]]

    seeds = repeat_seeds(cfg, repeat)
    cell_taps = draw_cell_taps(cfg, channel_type, repeat)

    rng_test = seeds.test_rng()
    bits_test = rng_test.integers(0, 2, size=cfg["n_test_bits"]).astype(np.uint8)
    carrier_test = full_state_test_region[:, 0]
    wave_test = dcsk.modulate(bits_test, carrier_test, BETA)
    rx_test = channel_mod.apply_channel(wave_test, channel_type, snr_db, rng_test,
                                        n_taps=cfg["n_taps_multipath"], taps=cell_taps)

    diag_info = None
    if receiver in BASELINE_RECEIVERS:
        rx_p = carrier_p = None
        if receiver == "wiener":
            # the pilot of pipeline.train_receiver: the repeat's pilot stream,
            # bits -> [taps] -> noise
            wtb = cfg["wiener_train_bits"] or max(cfg["train_bits_grid"])
            rng_p = seeds.pilot_rng()
            n_p = wtb * BETA
            carrier_p = full_state_train_region[:n_p, 0]
            bits_p = rng_p.integers(0, 2, size=wtb).astype(np.uint8)
            rx_p = channel_mod.apply_channel(dcsk.modulate(bits_p, carrier_p, BETA), channel_type,
                                             snr_db, rng_p, n_taps=cfg["n_taps_multipath"], taps=cell_taps)
        arm = build_baseline_receiver(receiver, cfg, wave_test=wave_test, snr_db=snr_db,
                                      pilot_rx=rx_p, pilot_carrier=carrier_p)
        rx_bits, train_time, infer_time, est = _evaluate_baseline(arm, rx_test, full_state_test_region, cfg)
    elif receiver in LEARNED_RECEIVERS:
        reservoir, head, info = pl.train_receiver(
            full_state_train_region, full_state_colloc_region, train_bits, BETA, effective_dt(cfg),
            CHUA_PARAMS, snr_db, channel_type, lambda_phys, n_reservoir,
            cfg["epochs_pretrain"], cfg["epochs_finetune"], seeds,
            n_taps=cfg["n_taps_multipath"], ridge=cfg["ridge"], lr=cfg["lr"],
            taps=cell_taps, washout=cfg["washout"], input_scale=cfg["input_scale"],
            ridge_init=cfg["ridge_init"], normalize_targets=cfg["normalize_targets"],
            phys_target=cfg.get("phys_target", "prediction"),
            phys_seam_guard=int(cfg.get("phys_seam_guard", 0)),
            residual_form=cfg.get("residual_form", "central"),
            map_substeps=int(cfg.get("map_substeps", 16)),
            reservoir_leak=float(cfg.get("reservoir_leak", 0.6)),
            spectral_radius=float(cfg.get("spectral_radius", 0.9)),
            noise_aug_draws=(noise_aug_draws(cfg) if receiver == NOISE_RECEIVER else 0),
        )
        _check_taps_used(cell_taps, info)
        det = rcv.ESNReceiver(BETA, reservoir, head, train_info=info, name=receiver).detect(rx_test)
        rx_bits, infer_time = det.bits, det.infer_time_s
        train_time = info["train_time_s"]
        est = _score_detection(det, full_state_test_region, cfg)
        diag_info = info
    else:
        raise ValueError(f"unknown receiver {receiver!r}")
    return _result_row(job, cfg, bits_test, rx_bits, train_time, infer_time, est, diag_info)


def run_one_condition(full_state: np.ndarray, job: dict, cfg: dict,
                      cache: CellCache | None = None) -> dict:
    """Train (if learned) and evaluate one receiver on one cell's test
    transmission; returns one results row (keys == RESULT_COLUMNS).

    With a `CellCache` (what `execute_jobs` always passes) every reservoir
    pass is taken from the cache, so a cell's lambda sweep runs each pass
    once. Without one, the job is computed from scratch through the
    reference path -- the two are row-for-row identical (ber, est_*) by
    construction and by test; the cache may only be cheaper.
    """
    if cache is None:
        return _run_one_condition_ungrouped(full_state, job, cfg)
    cache.check_job(job)
    return _run_one_condition_cached(job, cfg, cache)


def run_cell_group(group_jobs: list[dict], full_state: np.ndarray, cfg: dict) -> list[dict]:
    """All jobs of one cell, sharing one cache; rows in job order. The unit
    of work for the CPU-parallel path (one cell per worker keeps the cache
    thread-local and the reservoir passes unshared across threads)."""
    key = cell_group_key(group_jobs[0])
    cache = CellCache(full_state, cfg, *key)
    return [run_one_condition(full_state, job, cfg, cache) for job in group_jobs]


# --------------------------------------------------------------------------
# progress / runtime estimate
# --------------------------------------------------------------------------

def should_report_runtime_estimate(n_done: int, previously_done: int) -> bool:
    """True exactly once: when the completed count first reaches
    RUNTIME_ESTIMATE_AFTER (a parallel chunk may jump straight past it)."""
    return previously_done < RUNTIME_ESTIMATE_AFTER <= n_done


def format_runtime_estimate(n_done: int, n_total: int, elapsed_s: float) -> str:
    per_job = elapsed_s / max(n_done, 1)
    remaining = per_job * (n_total - n_done)
    total = per_job * n_total
    return (f"[run_experiment] runtime estimate after {n_done} completed jobs: "
            f"{per_job:.1f} s/job -> ~{remaining / 60:.1f} min remaining, "
            f"~{total / 60:.1f} min total for {n_total} jobs "
            f"(rough: job cost varies with receiver, n_reservoir and n_test_bits, and with "
            f"state caching the first jobs of a cell carry its reservoir passes)")


def format_cell_runtime_estimate(n_cells_done: int, n_cells_total: int, elapsed_s: float) -> str:
    """Extrapolate per completed cell. With state caching the cost of a
    cell is front-loaded onto its first jobs (the reservoir passes), so the
    per-job estimate after RUNTIME_ESTIMATE_AFTER jobs overestimates; a
    whole cell is the unit whose cost repeats."""
    per_cell = elapsed_s / max(n_cells_done, 1)
    remaining = per_cell * (n_cells_total - n_cells_done)
    return (f"[run_experiment] per-cell runtime estimate after {n_cells_done} of {n_cells_total} cells: "
            f"{per_cell / 60:.1f} min/cell -> ~{remaining / 60:.1f} min remaining")


def execute_jobs(jobs: list[dict], trajs: np.ndarray, cfg: dict, device: torch.device,
                 on_progress) -> list[dict]:
    """Run every job cell by cell (`group_jobs_by_cell`, one `CellCache` per
    cell), calling on_progress(n_done_before, results) after each completed
    job (sequential) or chunk of cells (CPU-parallel). Results are returned
    in job order."""
    results: list[dict] = []
    use_parallel = (device.type == "cpu")
    if use_parallel:
        try:
            from joblib import Parallel, delayed
            n_jobs = max(1, (os.cpu_count() or 4) - 1)
            # threading backend: torch CPU ops release the GIL, so this still
            # parallelizes real work, and (unlike the default process-based
            # "loky" backend) it avoids Windows multiprocessing/named-pipe
            # permission issues seen under some sandboxed/locked-down setups.
            # The unit of parallel work is a whole cell so its cache stays
            # inside one worker; a chunk of one cell per worker keeps
            # checkpoints and the runtime estimate possible.
            groups = group_jobs_by_cell(jobs)
            chunk = n_jobs
            print(f"[run_experiment] CPU device -> parallelizing {len(groups)} cells across {n_jobs} threads, "
                  f"chunks of {chunk} cells")
            for start in range(0, len(groups), chunk):
                batch = groups[start:start + chunk]
                out = Parallel(n_jobs=n_jobs, backend="threading")(
                    delayed(run_cell_group)(group, trajs[key[2]], cfg) for key, group in batch)
                before = len(results)
                for rows in out:
                    results.extend(rows)
                on_progress(before, results)
        except Exception as e:  # keep what finished; do the rest sequentially
            print(f"[run_experiment] parallel execution failed ({e!r}); falling back to sequential")
            use_parallel = False
    if not use_parallel:
        reason = "single GPU" if device.type != "cpu" else "parallel fallback"
        pending_groups = group_jobs_by_cell(jobs[len(results):])
        if pending_groups:
            print(f"[run_experiment] running sequentially ({reason}), {len(pending_groups)} cells")
        t_seq = time.perf_counter()
        for gi, (key, group) in enumerate(pending_groups):
            cache = CellCache(trajs[key[2]], cfg, *key)
            for j in group:
                before = len(results)
                results.append(run_one_condition(trajs[j["repeat"]], j, cfg, cache))
                on_progress(before, results)
            del cache  # release the cell's device tensors before the next cell
            if gi == 0 and len(pending_groups) > 1:
                print(format_cell_runtime_estimate(1, len(pending_groups), time.perf_counter() - t_seq))
    return results


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test grid")
    parser.add_argument("--out", required=True,
                        help="output CSV path; an existing one (or its .meta.json / .tmp) is refused "
                             "without --resume -- a new run takes a new name (2026-10-17)")
    parser.add_argument("--resume", action="store_true",
                        help="skip (channel, snr_db, train_bits, n_reservoir, lambda_phys, receiver, "
                             "repeat) rows already present in --out and append the rest; a path listed in "
                             "ip3_review_2026-10-13/canonical_index.csv is refused even so (2026-10-17)")
    parser.add_argument("--channel-realization", choices=list(CHANNEL_REALIZATIONS), default=None,
                        help="override CONFIG['channel_realization']")
    parser.add_argument("--channels", nargs="+", choices=["awgn", "multipath"], default=None,
                        help="restrict CONFIG['channels'] for this invocation (WP3 ran the AWGN rows; "
                             "WP4's multipath rows go to a new file -- the WP3 CSVs are frozen, "
                             "2026-10-13; the job key carries the channel and the manifest records each "
                             "invocation)")
    parser.add_argument("--checkpoint-every", type=int, default=CHECKPOINT_EVERY,
                        help="write the CSV every N completed jobs")
    parser.add_argument("--seed", type=int, default=None,
                        help="the master seed (overrides CONFIG['base_seed']); every random stream of "
                             "the run is derived from it (seeding.py)")
    parser.add_argument("--no-trajectory-cache", action="store_true",
                        help="integrate the Chua trajectories from scratch instead of reading/writing "
                             "trajectory_cache/ (check_reproducibility.py uses this)")
    parser.add_argument("--ip", type=int, default=3, help="work package for relative output (default: 3)")
    args = parser.parse_args(argv)

    cfg = quick_config() if args.quick else dict(CONFIG)
    if args.seed is not None:
        if args.seed < 0:
            raise SystemExit(f"[run_experiment] --seed must be >= 0, got {args.seed}")
        cfg = {**cfg, "base_seed": int(args.seed)}
    if args.channel_realization:
        cfg["channel_realization"] = args.channel_realization
    if args.channels:
        cfg = {**cfg, "channels": [c for c in cfg["channels"] if c in args.channels]}
        if not cfg["channels"]:
            raise SystemExit(f"[run_experiment] --channels {args.channels} selects nothing from CONFIG")
    out_path = pv.results_path(args.out, __file__, ip=args.ip)
    # [2026-10-17] Never write over a results file this run did not open with
    # --resume: a fresh run rewrites the manifest at once (pv.start_run) and
    # the CSV at the first checkpoint, and until this date --out defaulted to
    # results_full.csv, the frozen WP3 run-1 file. A manifest or a checkpoint
    # tmp without the CSV is what a killed run leaves; it counts. Checked
    # before the manifest is touched and before any trajectory is built.
    # There is deliberately no --overwrite.
    # [2026-10-17, step 18 (D3, D3b)] The check is pv.refuse_existing_output,
    # shared by every generator since; and a path listed in
    # ip3_review_2026-10-13/canonical_index.csv (any status: every row is a
    # frozen record) is refused even with --resume, so --resume --out
    # results_full_v2.csv can never append to the canonical grid.
    pv.refuse_frozen_output(out_path, what="--out", script="run_experiment")
    pv.refuse_existing_output(out_path, resume=args.resume, what="--out", script="run_experiment",
                              why="without --resume a run rewrites the manifest at once and the CSV "
                                  "at the first checkpoint")

    # before any tensor work: deterministic kernels, no TF32, pinned cuBLAS
    # workspace (seeding.enable_determinism); recorded in the manifest
    determinism = seeding.enable_determinism(bool(cfg.get("deterministic", True)))
    device = esn_mod.get_device()
    print(f"[run_experiment] device={device}  quick={args.quick}  resume={args.resume}  "
          f"base_seed={cfg['base_seed']}  deterministic={determinism['deterministic_algorithms']}")
    print(f"[run_experiment] config: {cfg}")

    all_jobs = build_job_list(cfg)
    if args.resume:
        existing = load_existing_results(out_path)
        jobs = filter_pending_jobs(all_jobs, existing)
        print(f"[run_experiment] --resume: {len(existing)} rows already in {out_path}; "
              f"{len(all_jobs) - len(jobs)} of {len(all_jobs)} jobs skipped")
    else:
        existing = pd.DataFrame(columns=list(RESULT_COLUMNS))
        jobs = all_jobs
    print(f"[run_experiment] {len(jobs)} (condition, repeat) jobs to run in "
          f"{len(group_jobs_by_cell(jobs))} (channel, snr_db, repeat) cells")
    # provenance: which configuration and which code made this file; one run
    # entry per invocation, so a --resume that mixes code versions says so
    pv.start_run(out_path, "run_experiment.py", argv, resume=args.resume,
                 header={"config": cfg, "chua_params": pv.params_dict(CHUA_PARAMS), "dt": DT,
                         "beta_d": BETA, "trajectories": TRAJECTORY_RECIPE,
                         "trajectory_cache_key": trajectory_cache_key(cfg),
                         "seed_scheme": seeding.SEED_SCHEME},
                 device=str(device), rows_before=len(existing), determinism=determinism)
    if not jobs:
        write_results(out_path, existing, [])
        pv.finish_run(out_path, rows_after=len(existing))
        print(f"[run_experiment] nothing to do; {out_path} already complete ({len(existing)} rows)")
        return

    t0 = time.perf_counter()
    trajs = (build_repeat_trajectories(cfg, cache_dir=None) if args.no_trajectory_cache
             else build_repeat_trajectories(cfg))
    print(f"[run_experiment] generated {cfg['n_repeats']} independent Chua realizations "
          f"({trajs.shape[1]} samples each) in {time.perf_counter() - t0:.1f}s")

    t_run = time.perf_counter()
    checkpoint_every = max(1, args.checkpoint_every)

    def on_progress(before: int, results: list[dict]) -> None:
        n_done = len(results)
        elapsed = time.perf_counter() - t_run
        if should_report_runtime_estimate(n_done, before):
            print(format_runtime_estimate(n_done, len(jobs), elapsed))
        if n_done // 20 > before // 20 or n_done == len(jobs):
            print(f"[run_experiment] {n_done}/{len(jobs)} jobs done ({elapsed:.1f}s elapsed)")
        if n_done // checkpoint_every > before // checkpoint_every and n_done < len(jobs):
            # never fatal: a held-open CSV only postpones this checkpoint
            write_results(out_path, existing, results, checkpoint=True)

    results = execute_jobs(jobs, trajs, cfg, device, on_progress)

    df = write_results(out_path, existing, results)
    pv.finish_run(out_path, rows_after=len(df))
    print(f"[run_experiment] wrote {len(df)} rows ({len(results)} new) to {out_path} "
          f"in {time.perf_counter() - t0:.1f}s total")


if __name__ == "__main__":
    main()
