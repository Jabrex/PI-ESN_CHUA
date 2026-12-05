"""Standalone demonstration of the full requested architecture:

    Text -> UTF-8 bits -> Packetization -> Chua/DCSK -> Channel ->
    Receiver (classical / ESN / PI-ESN) -> Bits -> Text

Run: python demo_text_pipeline.py [--snr 5] [--channel multipath] [--text "..."]
Use --lambda-sweep to report BER and state-estimation metrics for every
physics weight in LAMBDA_SWEEP under the same message and channel conditions.
Use --optuna-trials N for N validation trials per model. The first PI-ESN
trial uses lambda_phys=1.0. Selected settings are then evaluated on the message.

The learned receivers share the harness settings for reservoir washout,
ridge initialization, target normalization and channel realization. The
Optuna mode selects the learning rate and ridge coefficient for each model
using a separate validation transmission.

The CHIP RATE mirrors the harness too, and that is not cosmetic: the
trajectory is integrated at DT = 0.01 and then decimated by
CARRIER_DECIMATION, so one DCSK chip spans EFFECTIVE_DT = 0.6 of Chua time
(0.1 until 2026-10-10; see README "The decimation sweep").
Taking every RK4 step as a chip (what this demo used to do) leaves the
carrier ~180 chips per decorrelation length: the per-bit energy then varies
so much (std/mean 0.6) that the classical BER falls only about one decade
per 10 dB of Eb/N0 (5.7e-2 at 14 dB, 9.2e-4 at 30 dB; README "Carrier chip
rate"), and the ODE residual's time step moves by a factor of sixty
(CARRIER_DECIMATION; ten until 2026-10-10). A demo at
a different chip rate is a demonstration of a different system than the one
the thesis defends.
"""
from __future__ import annotations
import argparse
import sys
import os

import numpy as np

_KOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _KOD_DIR not in sys.path:
    sys.path.insert(0, _KOD_DIR)
import chua
import seeding
from DCSK import textbits
from DCSK import dcsk
from DCSK import channel as channel_mod
from DCSK import esn as esn_mod
from DCSK import pipeline as pl
from DCSK import receivers as rcv

BETA = 40
# [2026-11-21] The master seed: seeding.DEFAULT_BASE_SEED, the same value
# run_experiment.CONFIG["base_seed"] is set from. Every random draw
# of the demo comes from it through named streams of seeding.py: the three
# carrier windows ("demo.carriers"), the message channel -- FIR then noise
# ("demo.message") -- and the receivers' pilot / reservoir / readout streams
# (the "demo" family, repeat 0). Until this date they were the fixed
# integers 0 (carriers, channel) and 1 (receivers).
BASE_SEED = seeding.DEFAULT_BASE_SEED
DT = 0.01                 # RK4 integration step (tau), NOT the chip period
CARRIER_DECIMATION = 60   # keep in step with run_experiment.CONFIG ([2026-10-10] 10 -> 60)
EFFECTIVE_DT = DT * CARRIER_DECIMATION   # one DCSK chip = 60 RK4 steps (10 until 2026-10-10)
N_TAPS_MULTIPATH = 3
LAMBDA_SWEEP = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)

# Training settings applied identically to the standard ESN and the PI-ESN.
# Keep in step with run_experiment.CONFIG (the demo deliberately does not
# import run_experiment, so it stays runnable without pandas).
TRAIN_CONFIG = {
    "epochs_pretrain": 50,        # short: ridge_init already fits the data
    "epochs_finetune": 200,
    "lr": 1e-2,
    "ridge": 1e-4,
    "washout": 100,               # reservoir transient excluded from the loss, residual and metrics
    "input_scale": 1.0,
    "ridge_init": True,           # Doan et al. closed-form warm start, both conditions
    "normalize_targets": True,    # per-component target std scaling in the data loss, both conditions
    "channel_realization": "shared",  # pilot and message pass through the same multipath FIR
    "residual_form": "map",       # discretization of the ODE residual (run_experiment.CONFIG)
    "map_substeps": 16,
    "reservoir_leak": 0.45,       # ESNCore leak rate and spectral radius (run_experiment.CONFIG, 2026-10-10)
    "spectral_radius": 0.99,
}


def carrier_windows(n_msg: int, n_train: int, params: chua.ChuaParams, seed=None
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(message, pilot, collocation) clean (x, y, z) windows at CHIP RATE,
    each integrated from its OWN initial condition -- the harness's layout
    (run_experiment.build_repeat_trajectories), rebuilt here without
    importing it so the demo stays runnable without pandas. Until 2026-10-07
    the demo cut the three from one trajectory while its comment said
    "independent realizations". One simulate_batch call integrates all three;
    record_every keeps only the chip-rate states. `seed` defaults to the
    "demo.carriers" stream of BASE_SEED."""
    if seed is None:
        seed = seeding.aux_seq(BASE_SEED, "demo.carriers")
    longest = max(n_msg, n_train)
    w = chua.simulate_batch(n_steps=longest * CARRIER_DECIMATION, batch=3, dt=DT, p=params,
                            seed=seed, record_every=CARRIER_DECIMATION)
    return w[0, :n_msg], w[1, :n_train], w[2, :n_train]


def tune_with_optuna(score_validation, n_trials: int, sampler_seed: int) -> list[tuple[str, dict]]:
    """Select both models by validation BER, breaking ties with carrier MSE."""
    import optuna

    selected = []
    for model in ("esn", "piesn"):
        use_physics = model == "piesn"
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=sampler_seed))
        initial = {"lr": TRAIN_CONFIG["lr"], "ridge": TRAIN_CONFIG["ridge"]}
        if use_physics:
            initial["lambda_phys"] = 1.0
        study.enqueue_trial(initial)

        def objective(trial):
            lr = trial.suggest_float("lr", 1e-4, 1e-1, log=True)
            ridge = trial.suggest_float("ridge", 1e-6, 1e-2, log=True)
            lambda_phys = trial.suggest_categorical("lambda_phys", LAMBDA_SWEEP[1:]) if use_physics else 0.0
            ber, mse = score_validation(lambda_phys=lambda_phys, lr=lr, ridge=ridge)
            print(f"[validation] {model} trial={trial.number} lambda={lambda_phys} lr={lr:.4g} "
                  f"ridge={ridge:.4g} BER={ber:.4f} est_mse_x={mse:.4g}")
            if not (np.isfinite(ber) and np.isfinite(mse)):
                raise optuna.TrialPruned("Non-finite validation metrics")
            trial.set_user_attr("est_mse_x", mse)
            return ber

        study.optimize(objective, n_trials=n_trials)
        completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if not completed:
            raise RuntimeError(f"No {model} Optuna trial produced finite validation metrics")
        best = min(completed, key=lambda trial: (trial.value, trial.user_attrs["est_mse_x"]))
        settings = {"lambda_phys": 0.0, **best.params}
        print(f"[validation] selected {model}: {settings} BER={best.value:.4f}")
        selected.append((f"{model}-optuna (lambda={settings['lambda_phys']})", settings))
    return selected


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--channel", choices=channel_mod.CHANNELS, default="multipath")
    ap.add_argument("--train-bits", type=int, default=400)
    ap.add_argument("--n-reservoir", type=int, default=100)
    lambda_mode = ap.add_mutually_exclusive_group()
    lambda_mode.add_argument("--lambda-phys", type=float, default=0.01)
    lambda_mode.add_argument("--lambda-sweep", action="store_true",
                             help="compare the standard ESN with six physics weights up to 1.0")
    lambda_mode.add_argument("--optuna-trials", type=int, metavar="N",
                             help="tune both models on separate validation data with N trials each")
    ap.add_argument("--text", type=str,
                    default="Chua devresi ile fizik bilgili haberlesme mimarisi calisma testi.")
    ap.add_argument("--seed", type=int, default=BASE_SEED,
                    help="master seed (default: BASE_SEED = run_experiment.CONFIG['base_seed'])")
    args = ap.parse_args(argv)
    if args.optuna_trials is not None and args.optuna_trials < 1:
        ap.error("--optuna-trials must be at least 1")

    seeding.enable_determinism(True)
    params = chua.ChuaParams()
    device = esn_mod.get_device()
    print(f"device: {device}  base_seed: {args.seed}")
    print(f"training settings (both learned receivers): {TRAIN_CONFIG}")

    # three independent Chua realizations, as in the experiment harness: the
    # message carrier (long enough for this text), the pilot (training)
    # window and the collocation window (read only in collocation mode)
    tx_bits_tmp = textbits.packets_to_bits(textbits.text_to_packets(args.text))
    n_bits_msg = len(tx_bits_tmp)
    n_samples_msg = n_bits_msg * BETA
    n_samples_train = args.train_bits * BETA

    full_state_msg, full_state_train, full_state_colloc = carrier_windows(
        n_samples_msg, n_samples_train, params, seed=seeding.aux_seq(args.seed, "demo.carriers"))
    carrier_msg = full_state_msg[:, 0]             # the clean (x, y, z) above is its ground truth

    tx_bits, wave = pl.transmit(args.text, carrier_msg, BETA)
    print(f"text: {args.text!r}")
    print(f"n_bits={len(tx_bits)}  n_samples={len(wave)}  channel={args.channel}  snr_db={args.snr}")

    # Under "shared", pilot, validation and message share one multipath FIR.
    # Each transmission gets independent noise.
    rng = seeding.aux_rng(args.seed, "demo.message")
    taps = None
    if args.channel in channel_mod.FIR_CHANNELS and TRAIN_CONFIG["channel_realization"] == "shared":
        taps = channel_mod.draw_fir_taps(args.channel, N_TAPS_MULTIPATH, rng)
    rx = channel_mod.apply_channel(wave, args.channel, args.snr, rng, n_taps=N_TAPS_MULTIPATH, taps=taps)

    # All learned models share the pilot, reservoir seed and epoch budget.
    seed = seeding.repeat_seeds(seeding.family_seed(args.seed, "demo"), 0)
    use_validation = args.optuna_trials is not None
    physics_options = {"phys_seam_guard": channel_mod.MAX_DELAY} if args.lambda_sweep or use_validation else {}

    def train(lambda_phys, lr, ridge):
        reservoir, head, info = pl.train_receiver(
            full_state_train, full_state_colloc, args.train_bits, BETA, EFFECTIVE_DT, params,
            args.snr, args.channel, lambda_phys, args.n_reservoir,
            TRAIN_CONFIG["epochs_pretrain"], TRAIN_CONFIG["epochs_finetune"], seed,
            n_taps=N_TAPS_MULTIPATH, ridge=ridge, lr=lr,
            taps=taps, washout=TRAIN_CONFIG["washout"], input_scale=TRAIN_CONFIG["input_scale"],
            ridge_init=TRAIN_CONFIG["ridge_init"], normalize_targets=TRAIN_CONFIG["normalize_targets"],
            residual_form=TRAIN_CONFIG["residual_form"], map_substeps=TRAIN_CONFIG["map_substeps"],
            reservoir_leak=TRAIN_CONFIG["reservoir_leak"], spectral_radius=TRAIN_CONFIG["spectral_radius"],
            **physics_options)
        return rcv.ESNReceiver(BETA, reservoir, head, train_info=info), info

    if use_validation:
        validation_state = chua.simulate_batch(
            n_steps=n_samples_train * CARRIER_DECIMATION, batch=1, dt=DT, p=params,
            seed=seeding.aux_seq(args.seed, "demo.validation.carrier"), record_every=CARRIER_DECIMATION)[0]
        validation_rng = seeding.aux_rng(args.seed, "demo.validation.channel")
        validation_bits = validation_rng.integers(0, 2, size=args.train_bits, dtype=np.uint8)
        validation_wave = dcsk.modulate(validation_bits, validation_state[:, 0], BETA)
        validation_rx = channel_mod.apply_channel(
            validation_wave, args.channel, args.snr, validation_rng, n_taps=N_TAPS_MULTIPATH, taps=taps)

        def score_validation(lambda_phys, lr, ridge):
            receiver, _ = train(lambda_phys, lr, ridge)
            det = receiver.detect(validation_rx)
            metrics = esn_mod.state_estimation_metrics(
                det.x_hat_ref, validation_state, det.ref_raw, washout=TRAIN_CONFIG["washout"])
            return dcsk.ber(validation_bits, det.bits), metrics["est_mse_x"]

        sampler_seed = seeding.aux_int(args.seed, "demo.optuna.sampler", bits=32)
        settings = tune_with_optuna(score_validation, args.optuna_trials, sampler_seed)
    else:
        lambda_values = LAMBDA_SWEEP if args.lambda_sweep else (0.0, args.lambda_phys)
        settings = [
            ("esn (lambda=0)" if index == 0 else f"piesn (lambda={lambda_phys})",
             {"lambda_phys": lambda_phys, "lr": TRAIN_CONFIG["lr"], "ridge": TRAIN_CONFIG["ridge"]})
            for index, lambda_phys in enumerate(lambda_values)
        ]

    rx_bits_classical = rcv.ClassicalReceiver(BETA)(rx)
    out_classical = pl.bits_to_text(rx_bits_classical, tx_text=args.text)
    results = [("classical", dcsk.ber(tx_bits, rx_bits_classical), out_classical, None)]
    for name, params_fit in settings:
        receiver, info = train(**params_fit)
        det = receiver.detect(rx)
        rx_bits, x_hat_ref, ref_raw = det.bits, det.x_hat_ref, det.ref_raw
        # the reference half-stream is the clean carrier cut verbatim, so the
        # message window's full state is its 1:1 ground truth
        metrics = esn_mod.state_estimation_metrics(
            x_hat_ref, full_state_msg[:len(x_hat_ref)], ref_raw, washout=TRAIN_CONFIG["washout"])
        metrics["final_phys_loss"] = info.get("final_phys_loss", float("nan"))
        metrics["phys_loss_floor"] = info.get("phys_loss_floor", float("nan"))
        # whether the optimizer could see the physics term at all, and
        # whether it pulled against the data term -- without these two a
        # lambda comparison is uninterpretable (see esn.gradient_diagnostics)
        for k in ("grad0_ratio", "grad0_ratio_unit", "grad0_cosine"):
            metrics[k] = info.get(k, float("nan"))
        results.append((name, dcsk.ber(tx_bits, rx_bits), pl.bits_to_text(rx_bits, tx_text=args.text), metrics))

    print("\n--- results ---")
    for name, ber_v, out, metrics in results:
        # PER is scored against the sent frames; the CRC alone would miss the
        # corrupted frames it lets through (see textbits.packet_error_stats)
        print(f"\n[{name}] BER={ber_v:.4f}  PER={out['per']:.3f} "
              f"({out['n_crc_fail_packets']} CRC-fail, {out['n_missing_packets']} missing, "
              f"{out['n_undetected_packets']} undetected of {out['n_expected_packets']})")
        if metrics is not None:
            print(f"  state estimate on the reference stream: est_mse_x={metrics['est_mse_x']:.4g}  "
                  f"est_snr_gain_db={metrics['est_snr_gain_db']:.2f}  "
                  f"final_phys_loss={metrics['final_phys_loss']:.3g}  phys_loss_floor={metrics['phys_loss_floor']:.3g}")
            print(f"  physics gradient at the data-only point: "
                  f"ratio={metrics['grad0_ratio']:.3g} "
                  f"(unweighted {metrics['grad0_ratio_unit']:.0f}x)  "
                  f"cosine={metrics['grad0_cosine']:+.3f}")
        print(f"  reconstructed text: {out['text']!r}")


if __name__ == "__main__":
    main()
