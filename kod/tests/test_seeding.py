"""The single-master-seed scheme (seeding.py, 2026-11-21).

What is pinned here:
  1. every stream is a node of SeedSequence(base_seed)'s spawn tree, and
     addressing a node by path equals reaching it with .spawn();
  2. changing base_seed changes EVERY stream -- trajectories, pilot bits and
     noise, test bits and noise, reservoir, readout init, shared FIR --
     which was false before (bits/noise/reservoir came from 10_000 + repeat
     and + 5000);
  3. common random numbers across SNR: within a repeat every SNR point gets
     the same bits, the same unit-variance noise sequence and the same FIR;
  4. the harness's cached pilot equals pipeline.train_receiver's pilot under
     the same RepeatSeeds.
"""
from __future__ import annotations

import numpy as np
import pytest

import chua
from DCSK import channel as channel_mod
from DCSK import dcsk
from DCSK import esn as esn_mod
from DCSK import pipeline as pl
import run_experiment as rx
import seeding


# ---------------------------------------------------------------- the tree --

def test_node_by_path_equals_spawning_from_the_root():
    root = np.random.SeedSequence(42)
    traj, rep_parent = root.spawn(2)
    assert np.array_equal(seeding.trajectory_seq(42).generate_state(8), traj.generate_state(8))
    repeats = rep_parent.spawn(4)
    subs = repeats[3].spawn(6)
    rs = seeding.repeat_seeds(42, 3)
    for k in (seeding.SUB_PILOT, seeding.SUB_TEST, seeding.SUB_RESERVOIR, seeding.SUB_READOUT,
              seeding.SUB_VALIDATION):
        assert np.array_equal(rs.seq(k).generate_state(8), subs[k].generate_state(8)), k


def test_streams_are_deterministic_and_distinct():
    rs = seeding.repeat_seeds(7, 0)
    a, b = rs.test_rng().standard_normal(16), rs.test_rng().standard_normal(16)
    np.testing.assert_array_equal(a, b)  # a fresh generator per call
    draws = {
        "pilot": rs.pilot_rng().standard_normal(16),
        "test": rs.test_rng().standard_normal(16),
        "validation": rs.validation_rng().standard_normal(16),
        "channel": rs.channel_rng("multipath").standard_normal(16),
        "other_repeat": seeding.repeat_seeds(7, 1).test_rng().standard_normal(16),
        "trajectory": np.random.default_rng(seeding.trajectory_seq(7)).standard_normal(16),
    }
    names = list(draws)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not np.array_equal(draws[names[i]], draws[names[j]]), (names[i], names[j])
    assert rs.reservoir_seed != rs.readout_seed
    for s in (rs.reservoir_seed, rs.readout_seed):
        assert isinstance(s, int) and 0 <= s < 2 ** 63


@pytest.mark.parametrize("bad", [-1, 1.5, "42", True, None])
def test_base_seed_must_be_a_non_negative_int(bad):
    with pytest.raises((TypeError, ValueError)):
        seeding.repeat_seeds(bad, 0)


def test_changing_base_seed_changes_every_stream():
    a, b = seeding.repeat_seeds(42, 0), seeding.repeat_seeds(43, 0)
    assert not np.array_equal(a.pilot_rng().integers(0, 2, 64), b.pilot_rng().integers(0, 2, 64))
    assert not np.array_equal(a.test_rng().integers(0, 2, 64), b.test_rng().integers(0, 2, 64))
    assert not np.array_equal(a.test_rng().standard_normal(64), b.test_rng().standard_normal(64))
    assert not np.array_equal(a.channel_rng("multipath").random(8), b.channel_rng("multipath").random(8))
    assert a.reservoir_seed != b.reservoir_seed and a.readout_seed != b.readout_seed
    ra = esn_mod.ESNCore(n_reservoir=10, seed=a.reservoir_seed, device=esn_mod.torch.device("cpu"))
    rb = esn_mod.ESNCore(n_reservoir=10, seed=b.reservoir_seed, device=esn_mod.torch.device("cpu"))
    assert not np.array_equal(ra.W.numpy(), rb.W.numpy())
    ta = chua.simulate_batch(n_steps=5, batch=2, seed=seeding.trajectory_seq(42), transient=0)
    tb = chua.simulate_batch(n_steps=5, batch=2, seed=seeding.trajectory_seq(43), transient=0)
    assert not np.array_equal(ta, tb)


# ------------------------------------------------------- the harness wiring --

CFG = dict(
    rx.CONFIG,
    channels=["awgn", "multipath"], snr_db_grid=[-8, 5], train_bits_grid=[10], n_test_bits=12,
    n_repeats=2, n_reservoir_grid=[8], primary_n_reservoir=8, lambda_phys_grid=[0.0, 0.01],
    primary_lambda_phys=0.01, epochs_pretrain=1, epochs_finetune=1, washout=5, transient=50,
    validation_bits=0, carrier_decimation=1, channel_realization="shared",
)


@pytest.fixture(scope="module")
def traj() -> np.ndarray:
    return chua.simulate_batch(n_steps=rx.samples_needed_per_repeat(CFG), batch=1, dt=rx.DT, seed=0,
                               transient=CFG["transient"])[0]


def _noise_base(cache: rx.CellCache) -> np.ndarray:
    """The unit-variance noise sequence of a cell's test transmission:
    (received - noiseless received) / sigma."""
    t = cache.test_transmission()
    taps = cache.cell_taps
    clean = t["wave"] if taps is None else channel_mod.apply_taps(t["wave"], taps)
    sigma = np.sqrt(np.mean(t["wave"] ** 2) / 10 ** (cache.snr_db / 10))
    return (t["rx"] - clean) / sigma


def test_harness_streams_follow_base_seed(traj):
    c42 = rx.CellCache(traj, CFG, "multipath", 5, 0)
    c43 = rx.CellCache(traj, dict(CFG, base_seed=43), "multipath", 5, 0)
    assert not np.array_equal(c42.test_transmission()["bits"], c43.test_transmission()["bits"])
    assert not np.array_equal(_noise_base(c42), _noise_base(c43))
    assert not np.array_equal(c42.pilot(10)["u_train"], c43.pilot(10)["u_train"])
    assert not np.array_equal(c42.cell_taps, c43.cell_taps)
    assert not np.array_equal(c42.reservoir(8).W.cpu().numpy(), c43.reservoir(8).W.cpu().numpy())
    # ... and the same seed reproduces all of it
    again = rx.CellCache(traj, CFG, "multipath", 5, 0)
    np.testing.assert_array_equal(again.test_transmission()["rx"], c42.test_transmission()["rx"])
    np.testing.assert_array_equal(again.pilot(10)["u_train"], c42.pilot(10)["u_train"])
    np.testing.assert_array_equal(again.reservoir(8).W.cpu().numpy(), c42.reservoir(8).W.cpu().numpy())


def test_trajectories_follow_base_seed():
    small = dict(CFG, n_repeats=1)
    a = rx.build_repeat_trajectories(small, cache_dir=None)
    b = rx.build_repeat_trajectories(dict(small, base_seed=43), cache_dir=None)
    np.testing.assert_array_equal(a, rx.build_repeat_trajectories(small, cache_dir=None))
    assert not np.array_equal(a, b)
    assert rx.trajectory_cache_key(small) != rx.trajectory_cache_key(dict(small, base_seed=43))
    assert rx.trajectory_recipe(small)["seed_scheme"] == seeding.SEED_SCHEME


@pytest.mark.parametrize("channel_type", ["awgn", "multipath"])
def test_common_random_numbers_across_snr(traj, channel_type):
    """Design choice (seeding.py): no stream depends on snr_db. Within a
    repeat the SNR points share bits, unit-variance noise and FIR; only the
    noise scale differs."""
    lo = rx.CellCache(traj, CFG, channel_type, -8, 0)
    hi = rx.CellCache(traj, CFG, channel_type, 5, 0)
    np.testing.assert_array_equal(lo.test_transmission()["bits"], hi.test_transmission()["bits"])
    np.testing.assert_allclose(_noise_base(lo), _noise_base(hi), rtol=0, atol=1e-9)
    assert not np.array_equal(lo.test_transmission()["rx"], hi.test_transmission()["rx"])
    if channel_type == "multipath":
        np.testing.assert_array_equal(lo.cell_taps, hi.cell_taps)
    # the pilot is common too: same bits (first draw of the pilot stream),
    # same unit-variance noise
    bits = rx.repeat_seeds(CFG, 0).pilot_rng().integers(0, 2, size=10).astype(np.uint8)
    bases = []
    for cache in (lo, hi):
        p = cache.pilot(10)
        wave = dcsk.modulate(bits, p["carrier_train"], rx.BETA)
        clean = wave if cache.cell_taps is None else channel_mod.apply_taps(wave, cache.cell_taps)
        sigma = np.sqrt(np.mean(wave ** 2) / 10 ** (cache.snr_db / 10))
        bases.append((p["rx_train"] - clean) / sigma)
    np.testing.assert_allclose(bases[0], bases[1], rtol=0, atol=1e-9)
    # different repeats are independent
    other = rx.CellCache(traj, CFG, channel_type, 5, 1)
    assert not np.array_equal(other.test_transmission()["bits"], hi.test_transmission()["bits"])


def test_awgn_and_multipath_share_bits_within_a_repeat(traj):
    a = rx.CellCache(traj, CFG, "awgn", 5, 0)
    m = rx.CellCache(traj, CFG, "multipath", 5, 0)
    np.testing.assert_array_equal(a.test_transmission()["bits"], m.test_transmission()["bits"])


def test_cached_pilot_equals_train_receiver_pilot(traj, monkeypatch):
    """The cache rebuilds pipeline.train_receiver's pilot; under one
    RepeatSeeds both must draw the identical stream (bits -> [taps] -> noise)."""
    captured = {}

    def capture(reservoir, u_train, target_train, *a, **kw):
        captured.update(u_train=np.asarray(u_train).copy(), reservoir=reservoir, seed=kw.get("seed"))
        return esn_mod.ReadoutHead(reservoir.n, reservoir.device), {"train_time_s": 0.0}

    monkeypatch.setattr(pl.esn_mod, "train_readout", capture)
    for realization in ("shared", "independent"):
        cfg = dict(CFG, channel_realization=realization)
        cache = rx.CellCache(traj, cfg, "multipath", 5, 0)
        sl = rx.region_slices(cfg)
        pl.train_receiver(traj[sl["train"]], traj[sl["colloc"]], 10, rx.BETA, rx.effective_dt(cfg),
                          rx.CHUA_PARAMS, 5, "multipath", 0.0, 8, 1, 1, cache.seeds,
                          n_taps=cfg["n_taps_multipath"], taps=cache.cell_taps,
                          input_scale=cfg["input_scale"], reservoir_leak=cfg["reservoir_leak"],
                          spectral_radius=cfg["spectral_radius"])
        np.testing.assert_array_equal(captured["u_train"], cache.pilot(10)["u_train"])
        np.testing.assert_array_equal(captured["reservoir"].W.cpu().numpy(),
                                      cache.reservoir(8).W.cpu().numpy())
        assert captured["seed"] == cache.seeds.readout_seed


def test_train_receiver_rejects_a_non_integer_seed(traj):
    sl = rx.region_slices(CFG)
    with pytest.raises(TypeError):
        pl.train_receiver(traj[sl["train"]], traj[sl["colloc"]], 10, rx.BETA, 0.01, rx.CHUA_PARAMS,
                          5, "awgn", 0.0, 8, 1, 1, "42")


def test_no_hard_coded_seed_offsets_remain():
    """The former 10_000 + repeat / + 5000 seeds must not come back."""
    import inspect
    import io
    import tokenize
    assert not hasattr(pl, "reservoir_seed_for")
    for mod in (rx, pl):
        toks = tokenize.generate_tokens(io.StringIO(inspect.getsource(mod)).readline)
        # code only: strings (docstrings) and comments may mention the old scheme
        numbers = {t.string.replace("_", "") for t in toks if t.type == tokenize.NUMBER}
        assert not numbers & {"5000", "10000"}, mod.__name__


# ------------------------------------------------------------- determinism --

def test_readout_init_is_local_and_deterministic():
    """train_readout no longer reseeds the global torch RNG: the init is a
    function of `seed` alone, whatever the global state."""
    torch = esn_mod.torch
    h1 = esn_mod.ReadoutHead(12, torch.device("cpu"))
    torch.manual_seed(1)
    esn_mod._init_readout_(h1, 123)
    h2 = esn_mod.ReadoutHead(12, torch.device("cpu"))
    torch.manual_seed(999)
    esn_mod._init_readout_(h2, 123)
    assert torch.equal(h1.lin.weight, h2.lin.weight) and torch.equal(h1.lin.bias, h2.lin.bias)
    h3 = esn_mod.ReadoutHead(12, torch.device("cpu"))
    esn_mod._init_readout_(h3, 124)
    assert not torch.equal(h1.lin.weight, h3.lin.weight)
    bound = 1 / np.sqrt(12)
    assert float(h1.lin.weight.abs().max()) <= bound
    before = torch.random.get_rng_state()
    esn_mod._init_readout_(h3, 5)
    assert torch.equal(before, torch.random.get_rng_state()), "the global RNG must be untouched"


def test_enable_determinism_sets_and_reports_the_flags():
    torch = esn_mod.torch
    prev = torch.are_deterministic_algorithms_enabled()
    try:
        rep = seeding.enable_determinism(True)
        assert rep["deterministic_algorithms"] is True
        assert rep["cudnn_deterministic"] is True and rep["cudnn_benchmark"] is False
        assert rep["matmul_allow_tf32"] is False and rep["cudnn_allow_tf32"] is False
        assert rep["cublas_workspace_config"] in (":4096:8", ":16:8")
        assert rep["seed_scheme"] == seeding.SEED_SCHEME
        assert seeding.enable_determinism(False)["deterministic_algorithms"] is False
    finally:
        torch.use_deterministic_algorithms(prev)
