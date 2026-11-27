"""BER bookkeeping: the denominator is every transmitted bit, never less.

Found 2026-10-07 (external review of WP2): `dcsk.ber` compared only the
common prefix of the transmitted and received streams, so a receiver that
returned fewer bits than were sent scored BER 0 on the bits it did return,
and the harness wrote `n_test_bits` from CONFIG rather than from what was
actually compared. No receiver in the harness shortens the stream today
(the channel truncates its full convolution, the moving average is 'same',
`esn.infer` returns every sample), so nothing reported so far is affected
-- but the failure mode was silent: numerator and denominator would both
have been wrong without a warning.
"""
import numpy as np
import pytest

from DCSK import dcsk
import run_experiment as rx


def test_ber_rejects_a_received_stream_shorter_than_the_transmitted_one():
    tx = np.zeros(320, dtype=np.uint8)
    with pytest.raises(ValueError):
        dcsk.ber(tx, tx[:-1])


def test_ber_rejects_a_received_stream_longer_than_the_transmitted_one():
    tx = np.zeros(10, dtype=np.uint8)
    with pytest.raises(ValueError):
        dcsk.ber(tx, np.zeros(11, dtype=np.uint8))


def test_ber_is_the_error_fraction_over_every_transmitted_bit():
    tx = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=np.uint8)
    got = np.array([0, 1, 0, 0, 1, 0, 0, 1, 1, 0], dtype=np.uint8)   # bits 2 and 9 flipped
    assert dcsk.ber(tx, got) == pytest.approx(0.2)


def test_result_row_records_the_number_of_bits_actually_compared():
    """The CSV's n_test_bits is the BER denominator downstream (resolution,
    zero-error bounds), so it must be the compared count, not the setting."""
    cfg = dict(rx.CONFIG, n_test_bits=2000)
    job = {"channel": "awgn", "snr_db": -8, "train_bits": 150, "n_reservoir": 100,
           "lambda_phys": 0.0, "receiver": "classical", "repeat": 0}
    bits = np.array([0, 1, 1, 0, 1, 0, 0], dtype=np.uint8)
    est = {c: float("nan") for c in rx.EST_COLUMNS}
    row = rx._result_row(job, cfg, bits, bits.copy(), 0.0, 0.0, est)
    assert row["n_test_bits"] == 7
    assert row["ber"] == 0.0
