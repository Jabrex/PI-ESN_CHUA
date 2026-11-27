"""DCSK haberleşme protokolü, kanal modelleri ve alıcı paketi.

Alt modüller:
- dcsk:             DCSK modülasyon, klasik ve arındırılmış demodülasyon, BER.
- channel:          AWGN ve blok-sönümlemeli çok yollu Rayleigh kanal modelleri.
- linkbudget:       SNR <-> Eb/N0 dönüşümü ve analitik AWGN DCSK / NR-DCSK BER.
- textbits:         Metin <-> UTF-8 bit akışı <-> CRC-8 çerçeveli paketler.
- linear_receivers: Hareketli ortalama (MA / NR-DCSK) ve pilot-eğitimli Wiener alıcıları.
- ekf:              Chua ODE + analitik RK4 Jacobian tabanlı EKF alıcısı.
- esn:              Echo State Network (ESN) ve fizik bilgili PI-ESN alıcı çekirdeği.
- pipeline:         Verici, alıcı ve pilot eğitim akışı bağlayıcısı.
- receivers:        Tüm alıcılar için ortak Receiver / Detection arayüzü.
"""
from __future__ import annotations

import os
import sys

_KOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _KOD_DIR not in sys.path:
    sys.path.insert(0, _KOD_DIR)

__all__ = [
    "channel",
    "dcsk",
    "ekf",
    "esn",
    "linear_receivers",
    "linkbudget",
    "pipeline",
    "receivers",
    "textbits",
]
