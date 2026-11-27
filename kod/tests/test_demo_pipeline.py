"""Tests for demo_text_pipeline.py.

Why (2026-09-21 integration): the demo is step 1 of the README ("quick
sanity check that everything executes end to end"), so it must exercise the
SAME training refinements the experiment harness applies -- washout, the
closed-form ridge warm start, per-component target normalization,
input_scale and the shared channel realization -- otherwise a reader who
runs it sees a different receiver from the one the thesis numbers come
from. The demo also has to keep the ablation fair: its two learned receivers
may differ in nothing but lambda_phys.
"""
import numpy as np
import pytest

from DCSK import demo_text_pipeline as demo
from DCSK import esn as esn_mod

TRAIN_KEYS = ("washout", "ridge_init", "normalize_targets", "input_scale",
              "residual_form", "map_substeps", "reservoir_leak", "spectral_radius")


def test_demo_chip_rate_mirrors_the_harness():
    """2026-09-22: the demo used to take every RK4 step as a DCSK chip while
    the harness decimated by 10. That is a different link -- a ~180-chip
    decorrelation length slows the BER decay to ~1 decade per 10 dB for
    every receiver and moves the ODE residual's time step by 10x -- so the
    demo would be showing a system the thesis does not defend."""
    import run_experiment as rx
    assert demo.CARRIER_DECIMATION == int(rx.CONFIG["carrier_decimation"])
    assert demo.DT == rx.DT
    assert demo.EFFECTIVE_DT == pytest.approx(rx.effective_dt(rx.CONFIG))


def test_demo_passes_the_chip_period_not_the_integration_step(captured_training):
    """The residual and the EKF both discretize with the dt they are given;
    handing them the integration step while the data arrives at the chip rate
    is a silent factor-of-10 error."""
    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8",
               "--snr", "5", "--channel", "awgn", "--lambda-phys", "0.0"])
    assert captured_training, "training was never called"
    for args, _ in captured_training:
        assert args[4] == pytest.approx(demo.EFFECTIVE_DT), (
            f"train_receiver got dt={args[4]}, expected the chip period {demo.EFFECTIVE_DT}")


def test_demo_train_config_mirrors_the_harness_training_settings():
    for k in TRAIN_KEYS + ("epochs_pretrain", "epochs_finetune", "channel_realization"):
        assert k in demo.TRAIN_CONFIG, f"TRAIN_CONFIG lacks {k}"
    assert demo.TRAIN_CONFIG["ridge_init"] is True
    assert demo.TRAIN_CONFIG["normalize_targets"] is True
    assert demo.TRAIN_CONFIG["washout"] > 0
    assert demo.TRAIN_CONFIG["channel_realization"] in ("shared", "independent")


@pytest.fixture
def captured_training(monkeypatch):
    """Replace pipeline.train_receiver with a recorder that hands back an
    untrained (but real) reservoir/head, so the demo's receive path runs for
    real while the test isolates what the demo asks training to do."""
    calls = []

    def fake_train_receiver(*args, **kwargs):
        calls.append((args, dict(kwargs)))
        n_res = args[9]
        reservoir = esn_mod.ESNCore(n_reservoir=n_res, input_scale=kwargs.get("input_scale", 1.0), seed=1)
        head = esn_mod.ReadoutHead(n_res, reservoir.device)
        return reservoir, head, {"train_time_s": 0.0, "multipath_taps": kwargs.get("taps")}

    monkeypatch.setattr(demo.pl, "train_receiver", fake_train_receiver)
    return calls


def test_demo_main_forwards_train_config_identically_to_both_receivers(captured_training, capsys):
    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8",
               "--snr", "5", "--channel", "multipath", "--lambda-phys", "0.01"])
    calls = captured_training
    assert len(calls) == 2, "the demo trains exactly one standard ESN and one PI-ESN"
    (args_esn, kw_esn), (args_pi, kw_pi) = calls
    assert args_esn[8] == 0.0 and args_pi[8] == 0.01          # lambda_phys positional slot
    for kw in (kw_esn, kw_pi):
        for k in TRAIN_KEYS:
            assert kw[k] == demo.TRAIN_CONFIG[k], f"train_receiver did not receive TRAIN_CONFIG[{k}]"
    assert args_esn[10] == demo.TRAIN_CONFIG["epochs_pretrain"]
    assert args_esn[11] == demo.TRAIN_CONFIG["epochs_finetune"]
    # fairness: everything except lambda_phys is identical between the two calls
    assert args_esn[:8] == args_pi[:8] or all(
        np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(args_esn[:8], args_pi[:8]))
    assert args_esn[9:] == args_pi[9:]
    for k in kw_esn:
        a, b = kw_esn[k], kw_pi[k]
        assert (np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b), f"kwarg {k} differs between conditions"
    # shared realization: multipath taps are drawn once and handed to training
    if demo.TRAIN_CONFIG["channel_realization"] == "shared":
        assert isinstance(kw_esn["taps"], np.ndarray) and kw_esn["taps"].shape == (7,)
    out = capsys.readouterr().out
    assert "BER=" in out
    assert "est_snr_gain_db" in out, "the demo reports the state-estimation gain of each learned receiver"


def test_demo_awgn_passes_no_taps(captured_training):
    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8", "--snr", "5", "--channel", "awgn"])
    for _, kw in captured_training:
        assert kw["taps"] is None


def test_lambda_sweep_includes_unit_weight_and_uses_the_harness_guard(captured_training, capsys):
    import run_experiment as rx

    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8",
               "--snr", "5", "--channel", "multipath", "--lambda-sweep"])

    assert [args[8] for args, _ in captured_training] == [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    first_args, first_kwargs = captured_training[0]
    for args, kwargs in captured_training:
        assert args[12] == first_args[12]
        assert kwargs["taps"] is first_kwargs["taps"]
        assert kwargs["phys_seam_guard"] == rx.CONFIG["phys_seam_guard"]

    output = capsys.readouterr().out
    assert "[piesn (lambda=1.0)] BER=" in output
    assert output.count("BER=") == 1 + len(captured_training)


def test_optuna_demo_tries_unit_weight_at_one_trial_per_model(captured_training, monkeypatch, capsys):
    pytest.importorskip("optuna")
    received = []
    detect = demo.rcv.ESNReceiver.detect

    def record_detection(receiver, waveform):
        received.append(waveform)
        return detect(receiver, waveform)

    monkeypatch.setattr(demo.rcv.ESNReceiver, "detect", record_detection)
    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8",
               "--channel", "multipath", "--optuna-trials", "1"])

    assert [args[8] for args, _ in captured_training] == [0.0, 1.0, 0.0, 1.0]
    for _, kwargs in captured_training:
        assert kwargs["lr"] == demo.TRAIN_CONFIG["lr"]
        assert kwargs["ridge"] == demo.TRAIN_CONFIG["ridge"]
        assert kwargs["phys_seam_guard"] == demo.channel_mod.MAX_DELAY
    assert len(received) == 4
    assert received[0] is received[1]
    assert received[2] is received[3]
    assert received[0] is not received[2]
    output = capsys.readouterr().out
    assert "piesn trial=0 lambda=1.0" in output
    assert "[piesn-optuna (lambda=1.0)] BER=" in output


def test_demo_windows_are_independent_trajectories_like_the_harness():
    """2026-10-07 (second external review): the demo cut its message, pilot
    and collocation windows from ONE trajectory while its comment spoke of
    independent realizations, and the harness had moved to one initial
    condition per window the same day. Inside a window consecutive samples
    are one chip period of RK4 apart; across windows they are not."""
    import chua
    p = chua.ChuaParams()
    msg, train, colloc = demo.carrier_windows(400, 300, p)
    assert msg.shape == (400, 3) and train.shape == (300, 3) and colloc.shape == (300, 3)

    def gap(a, b):
        s = a.copy()
        for _ in range(demo.CARRIER_DECIMATION):
            s = chua.rk4_step(s, demo.DT, p)
        return float(np.linalg.norm(s - b))

    for w in (msg, train, colloc):
        assert gap(w[10], w[11]) < 1e-9, "a window must be one continuous chip-rate trajectory"
    assert gap(msg[-1], train[0]) > 1e-3 and gap(train[-1], colloc[0]) > 1e-3
    assert gap(colloc[-1], msg[0]) > 1e-3


def test_demo_is_locked_to_the_master_seed(captured_training):
    """[2026-11-21] The demo's seed is the package's master seed
    (seeding.DEFAULT_BASE_SEED, the value run_experiment.CONFIG uses); its
    carriers, channel and receivers come from named streams of it."""
    import chua
    import run_experiment as rx
    import seeding
    assert demo.BASE_SEED == seeding.DEFAULT_BASE_SEED == rx.CONFIG["base_seed"]
    p = chua.ChuaParams()
    a = demo.carrier_windows(80, 60, p)
    b = demo.carrier_windows(80, 60, p, seed=seeding.aux_seq(demo.BASE_SEED, "demo.carriers"))
    c = demo.carrier_windows(80, 60, p, seed=seeding.aux_seq(demo.BASE_SEED + 1, "demo.carriers"))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    assert not np.array_equal(a[0], c[0])
    demo.main(["--text", "ab", "--train-bits", "20", "--n-reservoir", "8", "--snr", "5", "--channel", "awgn"])
    (args, _), _ = captured_training
    assert args[12] == seeding.repeat_seeds(seeding.family_seed(demo.BASE_SEED, "demo"), 0)
