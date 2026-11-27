"""Text <-> UTF-8 bytes <-> bitstream <-> framed packets.

Frame format per packet: [8-bit preamble 0xAA][16-bit payload length]
[payload bytes][8-bit CRC-8 checksum]. Packets are concatenated bit-by-bit
for transmission; on receive, each packet is independently checked so a
single corrupted packet does not corrupt the whole message.
"""
from __future__ import annotations
import numpy as np

PREAMBLE = 0xAA
PACKET_PAYLOAD_BYTES = 16  # bytes of text payload per packet


def _crc8(data: bytes) -> int:
    crc = 0x00
    for b in data:
        crc ^= b
        for _ in range(8):
            if crc & 0x80:
                crc = ((crc << 1) ^ 0x07) & 0xFF
            else:
                crc = (crc << 1) & 0xFF
    return crc


def bytes_to_bits(data: bytes) -> np.ndarray:
    return np.array([(b >> i) & 1 for b in data for i in range(7, -1, -1)], dtype=np.uint8)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    n = len(bits) // 8
    out = bytearray(n)
    for i in range(n):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | int(bits[i * 8 + j])
        out[i] = byte
    return bytes(out)


def text_to_packets(text: str, payload_bytes: int = PACKET_PAYLOAD_BYTES) -> list[bytes]:
    """Every packet is a FIXED total size (header + payload_bytes + CRC) so the
    receiver can slice the bitstream without needing to already know lengths.
    Chunks shorter than payload_bytes (the final chunk) are zero-padded; the
    real length is carried in the header and used to trim padding on receive.
    """
    data = text.encode("utf-8")
    packets = []
    for i in range(0, len(data), payload_bytes):
        chunk = data[i:i + payload_bytes]
        length = len(chunk)
        padded_chunk = chunk + bytes(payload_bytes - length)  # zero-pad to fixed size
        header = bytes([PREAMBLE, (length >> 8) & 0xFF, length & 0xFF])
        body = header + padded_chunk
        crc = _crc8(body)
        packets.append(body + bytes([crc]))
    return packets


def packets_to_bits(packets: list[bytes]) -> np.ndarray:
    return np.concatenate([bytes_to_bits(p) for p in packets]) if packets else np.array([], dtype=np.uint8)


def bits_to_packets(bits: np.ndarray, payload_bytes: int = PACKET_PAYLOAD_BYTES) -> list[dict]:
    """Slice a received bitstream back into fixed-size packet frames and
    validate each one independently. Returns a list of dicts:
    {'ok': bool, 'payload': bytes, 'length': int, 'truncated': bool}.

    A partial trailing frame cannot be checked, but dropping it would make a
    lost tail invisible (a 320-bit message received as 319 bits used to
    decode as one clean frame), so it is reported as a failed frame with
    truncated=True and an empty payload.
    """
    packet_bits = (3 + payload_bytes + 1) * 8
    n_packets = len(bits) // packet_bits
    results = []
    for i in range(n_packets):
        chunk_bits = bits[i * packet_bits:(i + 1) * packet_bits]
        raw = bits_to_bytes(chunk_bits)
        preamble, len_hi, len_lo = raw[0], raw[1], raw[2]
        length = (len_hi << 8) | len_lo
        length_clamped = max(0, min(length, payload_bytes))
        body = raw[:3 + payload_bytes]
        crc_rx = raw[3 + payload_bytes]
        crc_calc = _crc8(body)
        ok = (preamble == PREAMBLE) and (crc_rx == crc_calc) and (0 <= length <= payload_bytes)
        payload = raw[3:3 + length_clamped]
        results.append({"ok": ok, "payload": payload, "length": length, "truncated": False})
    if len(bits) % packet_bits:
        results.append({"ok": False, "payload": b"", "length": 0, "truncated": True})
    return results


def packets_to_text(decoded_packets: list[dict], strict: bool = False) -> tuple[str, int, int]:
    """Reassemble text from decoded packets.

    Returns (text, n_bad_packets, n_total_packets). Bad packets are
    dropped (strict=False) which will corrupt/shorten the text but keeps
    the rest decodable; with strict=True bad packets raise.
    """
    n_bad = sum(1 for p in decoded_packets if not p["ok"])
    if strict and n_bad:
        raise ValueError(f"{n_bad} corrupted packet(s)")
    payload = b"".join(p["payload"] for p in decoded_packets if p["ok"])
    text = payload.decode("utf-8", errors="replace")
    return text, n_bad, len(decoded_packets)


def packet_error_stats(tx_packets: list[bytes], decoded_packets: list[dict]) -> dict:
    """Score received frames against the TRANSMITTED ones.

    Simulation-side accounting: the evaluator knows what was sent, a real
    receiver does not. The CRC is the receiver's own detector, so measuring
    packet errors with it would miss exactly the errors it cannot see.

    Every sent frame lands in exactly one class:
      missing     no complete frame arrived in its slot (lost, or truncated)
      crc_fail    a complete frame arrived and failed preamble/length/CRC
      undetected  it passed every check but its payload differs from the
                  sent one (CRC-8 lets about 1 in 256 corrupted frames pass)
      correct     passed and identical

    PER = (missing + crc_fail + undetected) / expected, NaN for an empty
    message. `n_undetected` is also reported on its own because it is the
    error the receiver cannot see. More frames than were sent means the
    accounting itself is wrong, so it raises.

    Frames are matched BY SLOT (the i-th received frame against the i-th sent
    one). That is valid because every channel in this thesis is
    bit-synchronous: AWGN and the multipath FIR preserve the stream length,
    and `dcsk.ber` refuses a length mismatch. Only a lost TAIL can occur and
    it is classified correctly (missing / truncated). A channel that erases
    or inserts bits at the start or in the middle would shift every later
    slot and misclassify the frames after it; such a channel would need a
    sequence number in the frame header, and tests for it (noted 2026-10-07,
    second external review; not needed for the channels studied here).
    """
    n_expected = len(tx_packets)
    if len(decoded_packets) > n_expected:
        raise ValueError(f"{len(decoded_packets)} frames decoded but only {n_expected} were sent")
    n_missing = n_crc_fail = n_undetected = 0
    for i, sent in enumerate(tx_packets):
        if i >= len(decoded_packets) or decoded_packets[i]["truncated"]:
            n_missing += 1
        elif not decoded_packets[i]["ok"]:
            n_crc_fail += 1
        elif decoded_packets[i]["payload"] != sent[3:3 + ((sent[1] << 8) | sent[2])]:
            n_undetected += 1
    n_errors = n_missing + n_crc_fail + n_undetected
    return {"n_expected": n_expected, "n_missing": n_missing, "n_crc_fail": n_crc_fail,
            "n_undetected": n_undetected, "n_errors": n_errors,
            "per": n_errors / n_expected if n_expected else float("nan")}
