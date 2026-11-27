"""Text -> UTF-8 -> CRC-8 frames -> bits -> frames -> text.

Frame layout (textbits.py): preamble 0xAA (8 bits) | payload length (16 bits)
| 16 payload bytes, zero-padded (128 bits) | CRC-8, poly 0x07 (8 bits)
= 160 bits per frame.

Until 2026-10-07 this layer had no direct tests, and an external review found
that a truncated final frame was dropped silently: a 17-character message
sent as 320 bits and received as 319 decoded to 16 characters with zero bad
packets. The receiver now reports the partial frame, and
`packet_error_stats` scores the received frames against the transmitted
ones -- the CRC is the receiver's own detector, not the measurement.
"""
import numpy as np
import pytest

from DCSK import pipeline as pl
from DCSK import textbits as tb

FRAME_BITS = 160
PAYLOAD_START = 24      # first payload bit: after preamble (8) and length (16)


def _bits(text: str) -> np.ndarray:
    return tb.packets_to_bits(tb.text_to_packets(text))


def _decode(bits: np.ndarray):
    return tb.packets_to_text(tb.bits_to_packets(bits))


def _flip(bits: np.ndarray, *positions: int) -> np.ndarray:
    out = bits.copy()
    for p in positions:
        out[p] ^= 1
    return out


# --- round trips -----------------------------------------------------------
def test_ascii_text_round_trips():
    text = "Chua devresi ile haberlesme testi."
    assert _decode(_bits(text)) == (text, 0, 3)          # 34 bytes -> 3 frames


def test_turkish_text_round_trips():
    text = "Çağrı ışığı söndü: İğne, ölçü, şüphe."
    assert _decode(_bits(text))[0] == text


def test_multibyte_character_split_across_two_frames_round_trips():
    text = "a" * 15 + "ş" + "b"          # 'ş' is C5 9F in UTF-8: bytes 15 and 16
    frames = tb.text_to_packets(text)
    assert frames[0][3 + 15] == 0xC5 and frames[1][3] == 0x9F, "fixture must straddle the boundary"
    assert _decode(_bits(text)) == (text, 0, 2)


def test_losing_the_second_half_of_a_split_character_gives_a_replacement_not_a_crash():
    text = "a" * 15 + "ş" + "b"
    bits = _flip(_bits(text), FRAME_BITS + PAYLOAD_START + 3)      # a payload bit of frame 2
    assert _decode(bits) == ("a" * 15 + "�", 1, 2)


def test_empty_text_has_no_frames():
    assert tb.text_to_packets("") == []
    assert _decode(_bits("")) == ("", 0, 0)


# --- error detection -------------------------------------------------------
def test_every_single_bit_error_in_a_frame_is_flagged():
    bits = _bits("abcdefghijklmnop")                      # exactly one full frame
    assert len(bits) == FRAME_BITS
    missed = [i for i in range(FRAME_BITS) if tb.bits_to_packets(_flip(bits, i))[0]["ok"]]
    assert missed == []


def test_truncated_final_frame_is_reported_not_silently_dropped():
    text = "abcdefghijklmnopq"                            # 17 bytes -> 2 frames = 320 bits
    bits = _bits(text)
    assert len(bits) == 2 * FRAME_BITS
    decoded = tb.bits_to_packets(bits[:-1])
    assert [d["truncated"] for d in decoded] == [False, True]
    assert tb.packets_to_text(decoded) == ("abcdefghijklmnop", 1, 2)


# --- ground-truth accounting -------------------------------------------------
def test_stats_of_a_clean_reception():
    text = "abcdefghijklmnopq"
    s = tb.packet_error_stats(tb.text_to_packets(text), tb.bits_to_packets(_bits(text)))
    assert (s["n_expected"], s["n_missing"], s["n_crc_fail"], s["n_undetected"], s["per"]) == (2, 0, 0, 0, 0.0)


def test_stats_count_a_whole_missing_frame():
    """Exactly one frame's worth of bits arrives: the receiver alone cannot
    tell, the comparison with what was sent can."""
    text = "abcdefghijklmnopq"
    decoded = tb.bits_to_packets(_bits(text)[:FRAME_BITS])
    assert tb.packets_to_text(decoded)[1:] == (0, 1)      # receiver-side view: nothing wrong
    s = tb.packet_error_stats(tb.text_to_packets(text), decoded)
    assert (s["n_missing"], s["n_errors"], s["per"]) == (1, 1, 0.5)


def test_stats_count_a_truncated_frame_as_missing():
    text = "abcdefghijklmnopq"
    s = tb.packet_error_stats(tb.text_to_packets(text), tb.bits_to_packets(_bits(text)[:-1]))
    assert (s["n_missing"], s["n_crc_fail"], s["per"]) == (1, 0, 0.5)


def test_stats_count_a_crc_failure():
    text = "abcdefghijklmnopq"
    bits = _flip(_bits(text), FRAME_BITS + PAYLOAD_START)
    s = tb.packet_error_stats(tb.text_to_packets(text), tb.bits_to_packets(bits))
    assert (s["n_missing"], s["n_crc_fail"], s["n_undetected"], s["per"]) == (0, 1, 0, 0.5)


def test_stats_count_an_error_the_crc_cannot_see():
    """An error pattern that is a multiple of the generator x^8+x^2+x+1
    (bits 1 0000 0111) leaves the CRC unchanged. Placed inside the payload,
    preamble and length checks cannot catch it either: the frame decodes as
    'ok' with the wrong payload. CRC-8 lets about 1 in 256 corrupted frames
    through this way, which is why PER is scored against the sent frames."""
    text = "abcdefghijklmnop"
    p = PAYLOAD_START + 16                                # payload byte 2, its MSB
    decoded = tb.bits_to_packets(_flip(_bits(text), p, p + 6, p + 7, p + 8))
    assert decoded[0]["ok"], "the generator-multiple pattern must pass the CRC"
    assert decoded[0]["payload"] != b"abcdefghijklmnop"
    s = tb.packet_error_stats(tb.text_to_packets(text), decoded)
    assert (s["n_crc_fail"], s["n_undetected"], s["n_errors"], s["per"]) == (0, 1, 1, 1.0)


def test_stats_reject_more_frames_than_were_sent():
    text = "abcdefghijklmnop"
    bits = np.concatenate([_bits(text), _bits(text)])
    with pytest.raises(ValueError):
        tb.packet_error_stats(tb.text_to_packets(text), tb.bits_to_packets(bits))


def test_stats_of_an_empty_message_leave_per_undefined():
    s = tb.packet_error_stats([], [])
    assert s["n_expected"] == 0 and np.isnan(s["per"])


# --- pipeline entry point ----------------------------------------------------
def test_bits_to_text_scores_against_the_sent_text_when_given_it():
    text = "abcdefghijklmnopq"
    out = pl.bits_to_text(_bits(text)[:-1], tx_text=text)
    assert out["text"] == "abcdefghijklmnop"
    assert (out["n_expected_packets"], out["n_missing_packets"], out["per"]) == (2, 1, 0.5)
