"""Regression checks for the historical FIR and the signed Rayleigh mode."""
import numpy as np
import pytest

from DCSK import channel
import run_experiment as harness


def test_rayleigh_tap_power_is_normalized_over_draws():
    rng = np.random.default_rng(812)
    taps = np.stack([channel.draw_fir_taps("rayleigh", 3, rng) for _ in range(12_000)])
    delays = [0, 3, 6]
    np.testing.assert_array_equal(taps[:, [1, 2, 4, 5]], 0.0)
    np.testing.assert_allclose((taps[:, delays] ** 2).mean(axis=0), np.array([4, 2, 1]) / 7,
                               rtol=0.04)
    np.testing.assert_allclose((taps[:, delays] > 0).mean(axis=0), 0.5, atol=0.02)
    np.testing.assert_allclose(np.var((taps ** 2).sum(axis=1)), 3 / 7, rtol=0.08)


@pytest.mark.parametrize("kind", ["multipath", "rayleigh"])
def test_shared_taps_are_seeded_and_noise_is_referenced_to_transmit_power(kind):
    cfg = dict(harness.CONFIG, channel_realization="shared")
    taps = harness.draw_cell_taps(cfg, kind, 0)
    np.testing.assert_array_equal(taps, harness.draw_cell_taps(cfg, kind, 0))
    assert not np.array_equal(taps, harness.draw_cell_taps(cfg, kind, 1))
    assert harness.draw_cell_taps(dict(cfg, channel_realization="independent"), kind, 0) is None

    signal = np.linspace(-3, 4, 24)
    snr = -2
    rng = np.random.default_rng(23)
    rx, used = channel.apply_channel_with_taps(signal, kind, snr, rng, taps=taps)
    expected = channel.awgn(channel.apply_taps(signal, taps), snr, np.random.default_rng(23),
                            ref_power=float(np.mean(signal ** 2)))
    assert used is taps
    np.testing.assert_array_equal(rx, expected)


def test_legacy_tap_draw_matches_historical_arithmetic_and_rng_order():
    rng = np.random.default_rng(44)
    delays = np.sort(rng.choice(np.arange(7), size=3, replace=False))
    delays[0] = 0
    mags = rng.rayleigh(scale=1.0, size=3) * (0.5 ** delays)
    taps = mags * rng.choice([-1.0, 1.0], size=3)
    expected = np.zeros(7)
    expected[delays] = taps / np.sqrt(np.sum(taps ** 2))
    actual_rng = np.random.default_rng(44)
    np.testing.assert_array_equal(channel.draw_fir_taps("multipath", 3, actual_rng), expected)
    np.testing.assert_array_equal(actual_rng.standard_normal(16), rng.standard_normal(16))


def test_new_rayleigh_mode_requires_three_paths():
    with pytest.raises(ValueError, match="three taps"):
        channel.draw_fir_taps("rayleigh", 2, np.random.default_rng(18))


def test_independent_rayleigh_draw_is_returned_and_reproducible():
    signal = np.linspace(-3, 4, 24)
    rx, taps = channel.apply_channel_with_taps(signal, "rayleigh", -5, np.random.default_rng(100))
    same, same_taps = channel.apply_channel_with_taps(signal, "rayleigh", -5, np.random.default_rng(100))
    _, different_taps = channel.apply_channel_with_taps(signal, "rayleigh", -5, np.random.default_rng(101))
    np.testing.assert_array_equal(rx, same)
    np.testing.assert_array_equal(taps, same_taps)
    assert not np.array_equal(taps, different_taps)
