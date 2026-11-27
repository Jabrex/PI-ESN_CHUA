"""DCSK link budget: per-sample SNR <-> Eb/N0, and analytic AWGN BER.

Why this module exists
----------------------
`channel.py` defines its noise level as a per-sample SNR, which is what a
simulator naturally has. The DCSK literature reports BER against Eb/N0 and
nothing else, so every BER curve this thesis produces has to be plotted on
that axis to be comparable with -- or checkable against -- published work.

The conversion (Kaddoum, Richardson & Gagnon 2013, eqs. 10-12; Kaddoum &
Soujeri 2016):

    spreading factor     2 * beta_D chips per bit (beta_D per half-bit)
    bit energy           Eb = E_ref + E_data = 2 * beta_D * E[x^2]   (Tc = 1)
    noise PSD            N0 = 2 * sigma^2                (real baseband)
    =>                   Eb/N0 = beta_D * SNR_sample

The 2 from counting the reference half CANCELS the 2 in N0 = 2 sigma^2, so
the multiplier is beta_D and NOT 2*beta_D. Getting this wrong shifts every
curve by 3 dB, and it is the most common error in the area, so the
cancellation is spelled out here and pinned by tests.

Note that half of Eb is spent on the reference half, which carries no
information (the data-energy-to-bit-energy ratio is 1/2). That energy split
is a property of the modulation, not of any receiver: even a receiver that
knew the reference EXACTLY would decide at Q(sqrt(gamma)), 3.01 dB from
coherent BPSK (`dcsk_ber_perfect_reference`).

Analytic BER
------------
For conventional DCSK over AWGN, with gamma = Eb/N0, the curve used here is
the Gaussian approximation (GA) of the correlator output (Kaddoum &
El-Hajjar 2015, arXiv:1505.02851, eq. (34)):

    BER = 0.5 * erfc( [ 4/gamma + 2*beta_D/gamma^2 ]^(-1/2) )

The first term is the usual signal-times-noise contribution; the second is
the noise-times-noise term produced by correlating two noisy half-slots. It
grows linearly with beta_D, so in this constant-energy approximation a
larger spreading factor only costs. With a chaotic carrier there is a
BER-minimizing spreading length at a given Eb/N0 (Sushchik, Tsimring &
Volkovskii 2000 -- from the abstract, full text not read; review side
finding K3, 2026-10-17); the GA above does not show that optimum. At high
gamma the second term vanishes and the expression
collapses to Q(sqrt(gamma/2)), which is 6.02 dB from coherent BPSK
Q(sqrt(2 gamma)) -- the 4/gamma term still carries the noise x signal
contributions of BOTH half-slots. [Corrected 2026-10-12, code-scan finding
#2: earlier text here and in the tests called this "3 dB".]

The GA uses the exact mean and variance of the decision variable, not its
shape. The EXACT constant-energy BER is the probability that a noncentral
chi-square (noncentrality 2*gamma) falls below a central one, both with
beta_D degrees of freedom; its closed form is Kolumban, Kennedy, Jako & Kis
2002, eq. (13), p. 720, with BT = beta_D/2 (numerically identical; review
item 5e). At beta_D = 40 the GA is pessimistic in the tail -- exact/GA =
0.990 / 0.919 / 0.611 at Eb/N0 = 8 / 11 / 14 dB -- because the decision
variable is positively skewed toward the correct decision. That direction
follows from eq. (13) and was measured on this package (review item 5e,
2026-10-14); it is why `analysis.chain_validation` reads 0.703 at 14 dB for
a correct chain.

`dcsk_ber_awgn_nr` is the NR-DCSK generalization (Kaddoum & Soujeri 2016,
eq. 19): averaging P received samples before correlating divides the
noise-times-noise term by P. P = 1 recovers conventional DCSK; P -> infinity
gives `dcsk_ber_floor`, the limit of that averaging: it removes the noise x
noise term and nothing else. It is NOT a bound for the receivers of this
thesis, which estimate the reference (perfect estimation reaches
`dcsk_ber_perfect_reference`, Q(sqrt(gamma)), 3 dB lower in Eb/N0) or clean
both half-slots (no bound of this form). The figures draw both curves as
references, not as ceilings.
"""
from __future__ import annotations

import numpy as np
from scipy import special


def _check_beta(beta_d: int) -> float:
    b = float(beta_d)
    if not (b > 0):
        raise ValueError(f"beta_d (samples per half-bit) must be > 0, got {beta_d}")
    return b


def snr_db_to_ebn0_db(snr_db, beta_d: int):
    """Per-sample SNR [dB] -> Eb/N0 [dB]. Adds 10*log10(beta_d)."""
    b = _check_beta(beta_d)
    return np.asarray(snr_db, dtype=float) + 10.0 * np.log10(b)


def ebn0_db_to_snr_db(ebn0_db, beta_d: int):
    """Eb/N0 [dB] -> per-sample SNR [dB]. Inverse of `snr_db_to_ebn0_db`."""
    b = _check_beta(beta_d)
    return np.asarray(ebn0_db, dtype=float) - 10.0 * np.log10(b)


def _gamma(ebn0_db):
    return 10.0 ** (np.asarray(ebn0_db, dtype=float) / 10.0)


def dcsk_ber_awgn(ebn0_db, beta: int):
    """Analytic conventional-DCSK BER over AWGN at the given Eb/N0 [dB].

    `beta` is beta_D, the number of chips per HALF-bit (the spreading factor
    is 2*beta_D). Accepts scalars or arrays.
    """
    return dcsk_ber_awgn_nr(ebn0_db, beta, p=1)


def dcsk_ber_awgn_nr(ebn0_db, beta: int, p: int = 1):
    """NR-DCSK BER: P-fold averaging before correlation divides the
    noise-times-noise term by P (Kaddoum & Soujeri 2016, eq. 19).
    P = 1 is conventional DCSK."""
    b = _check_beta(beta)
    if not (float(p) > 0):
        raise ValueError(f"p must be > 0, got {p}")
    g = _gamma(ebn0_db)
    with np.errstate(divide="ignore", over="ignore"):
        arg = (4.0 / g + 2.0 * b / (float(p) * g ** 2)) ** -0.5
    return 0.5 * special.erfc(arg)


def dcsk_ber_floor(ebn0_db):
    """The P -> infinity limit of `dcsk_ber_awgn_nr`: Q(sqrt(gamma/2)), i.e.
    conventional DCSK with the noise x noise term removed and nothing else
    (6.02 dB from coherent BPSK). A reference curve for averaging-type
    reference denoising (the moving average's limit), NOT a bound for a
    receiver that estimates the reference (`dcsk_ber_perfect_reference`) or
    cleans both half-slots. [Relabelled 2026-10-12; it was called "the hard
    ceiling for ANY receiver", which it is not.]"""
    g = _gamma(ebn0_db)
    return 0.5 * special.erfc((4.0 / g) ** -0.5)


def dcsk_ber_perfect_reference(ebn0_db):
    """BER of a correlator whose reference half is known EXACTLY while the
    data half is still received through the channel: Q(sqrt(gamma)), 3.01 dB
    from coherent BPSK. The decision statistic sum(x_ref * (+-x_ref + n))
    has mean +-E_half and variance E_half * sigma^2, and E_half / sigma^2 =
    (Eb/2) / (N0/2) = gamma. The reference curve for a receiver that
    denoises the reference half perfectly; a receiver that also cleans the
    data half is not bounded by it."""
    g = _gamma(ebn0_db)
    return 0.5 * special.erfc(np.sqrt(g / 2.0))
