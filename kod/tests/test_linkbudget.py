"""Link budget: per-sample SNR <-> Eb/N0, and the analytic DCSK BER.

The DCSK literature reports BER against Eb/N0, never against a per-sample
SNR, so every curve this thesis produces has to be convertible. The
conversion is the single most error-prone step in the field:

    Eb  = E_ref + E_data = 2 * beta_D * E[x^2]    (Tc = 1, both halves count)
    N0  = 2 * sigma^2                             (real baseband)
    =>  Eb/N0 = (2 * beta_D * E[x^2]) / (2 * sigma^2) = beta_D * SNR_sample

The factor 2 from the reference half CANCELS the factor 2 in N0 = 2 sigma^2,
so the multiplier is beta_D, NOT 2*beta_D. Sources: Kaddoum, Richardson &
Gagnon (2013), eqs. (10)-(12); Kaddoum & Soujeri (2016), NR-DCSK.

The analytic conventional-DCSK AWGN BER (NR-DCSK eq. (19) at P = 1) is

    BER = 0.5 * erfc( [ 4/gamma + 2*beta_D/gamma^2 ]^(-1/2) ),  gamma = Eb/N0

whose second term is the noise-times-noise penalty of the correlator: it
grows with the spreading factor, which is why a larger beta_D is not simply
better (the optimum with a chaotic carrier: Sushchik, Tsimring & Volkovskii,
2000, from the abstract; review side finding K3).
"""
import numpy as np
import pytest
from scipy import special

from DCSK import linkbudget as lb


def _q(x):
    """Gaussian tail Q(x), the textbook form the asymptote is stated in."""
    return 0.5 * special.erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


# --- conversions ----------------------------------------------------------
def test_conversion_is_beta_not_two_beta():
    """The classic slip. beta_D = 40 -> exactly 10*log10(40) = 16.0206 dB."""
    assert lb.snr_db_to_ebn0_db(0.0, 40) == pytest.approx(16.0206, abs=1e-3)
    assert lb.snr_db_to_ebn0_db(0.0, 40) != pytest.approx(19.03, abs=1e-2)


@pytest.mark.parametrize("snr_db", [-10.0, -5.0, 0.0, 7.5, 15.0])
@pytest.mark.parametrize("beta", [1, 10, 40, 200])
def test_conversion_round_trips(snr_db, beta):
    assert lb.ebn0_db_to_snr_db(lb.snr_db_to_ebn0_db(snr_db, beta), beta) == pytest.approx(snr_db)


def test_conversion_rejects_nonpositive_beta():
    with pytest.raises(ValueError):
        lb.snr_db_to_ebn0_db(0.0, 0)


def test_conversion_matches_the_energy_definition_numerically():
    """Build a waveform whose carrier power and noise variance are known and
    check the ratio of measured bit energy to measured N0 against the formula."""
    rng = np.random.default_rng(3)
    beta = 25
    n_bits = 400
    carrier = rng.normal(0.0, 1.7, size=n_bits * beta)
    ref = carrier.reshape(n_bits, beta)
    wave = np.concatenate([ref, ref], axis=1).reshape(-1)      # all-zero bits
    snr_db = 4.0
    sig_power = float(np.mean(wave ** 2))
    sigma2 = sig_power / 10 ** (snr_db / 10)
    eb = 2.0 * beta * sig_power                                 # both halves
    n0 = 2.0 * sigma2
    assert 10 * np.log10(eb / n0) == pytest.approx(lb.snr_db_to_ebn0_db(snr_db, beta), abs=1e-9)


# --- analytic BER ---------------------------------------------------------
def test_analytic_ber_is_monotone_decreasing_in_ebn0():
    g = np.array([0.0, 4.0, 8.0, 12.0, 16.0, 20.0])
    ber = lb.dcsk_ber_awgn(g, beta=40)
    assert np.all(np.diff(ber) < 0)


def test_analytic_ber_approaches_the_noncoherent_asymptote_at_high_ebn0():
    """With the noise-times-noise term negligible the expression collapses to
    Q(sqrt(gamma/2)) -- 6.02 dB from coherent BPSK (corrected 2026-10-12; the
    docstring used to say 3 dB)."""
    ebn0_db = 30.0
    gamma = 10 ** (ebn0_db / 10)
    assert lb.dcsk_ber_awgn(ebn0_db, beta=1) == pytest.approx(_q(np.sqrt(gamma / 2)), rel=0.05)


def test_analytic_ber_never_beats_coherent_bpsk():
    g = np.linspace(0.0, 25.0, 30)
    gamma = 10 ** (g / 10)
    assert np.all(lb.dcsk_ber_awgn(g, beta=40) > _q(np.sqrt(2 * gamma)))


def test_larger_spreading_factor_costs_ber_at_fixed_ebn0():
    """The noise-cross-noise term grows with beta_D: this is why beta_D = 40
    needs a justification rather than being a free parameter."""
    g = 10.0
    assert lb.dcsk_ber_awgn(g, beta=200) > lb.dcsk_ber_awgn(g, beta=40) > lb.dcsk_ber_awgn(g, beta=5)


def test_noise_reduction_factor_recovers_conventional_dcsk_at_p_one():
    g = np.array([2.0, 8.0, 14.0])
    assert lb.dcsk_ber_awgn_nr(g, beta=40, p=1) == pytest.approx(lb.dcsk_ber_awgn(g, beta=40))


def test_noise_reduction_has_a_floor_that_matches_the_published_bound():
    """As P grows the noise-times-noise term vanishes and the BER tends to
    Q(sqrt(gamma/2)) (Kaddoum & Soujeri 2016) -- the limit of averaging-type
    reference denoising, not a ceiling for receivers that estimate the
    reference or clean both halves (corrected 2026-10-12)."""
    g = 12.0
    gamma = 10 ** (g / 10)
    assert lb.dcsk_ber_awgn_nr(g, beta=40, p=10_000) == pytest.approx(_q(np.sqrt(gamma / 2)), rel=1e-3)
    assert lb.dcsk_ber_floor(g) == pytest.approx(_q(np.sqrt(gamma / 2)), rel=1e-9)


def test_perfect_reference_bound_is_three_db_from_bpsk_and_the_nr_limit_six():
    """[2026-10-12, code-scan finding #2] Q(sqrt(gamma/2)) is the NR-DCSK
    P -> infinity limit: the noise x noise term is removed but the reference's
    noise x signal term remains, so it sits 6.02 dB from coherent BPSK, not
    3 dB as the old docstrings said. A receiver that estimates the reference
    exactly reaches Q(sqrt(gamma)), 3.01 dB from BPSK (the energy split); one
    that cleans both halves has no floor of this kind at all. The unused
    `gain_fraction_recovered`, scaled to the wrong 'ceiling', is gone."""
    g = 10.0
    gamma = 10 ** (g / 10)
    bpsk = _q(np.sqrt(2 * gamma))
    assert lb.dcsk_ber_perfect_reference(g) == pytest.approx(_q(np.sqrt(gamma)), rel=1e-9)
    assert lb.dcsk_ber_perfect_reference(g + 10 * np.log10(2)) == pytest.approx(bpsk, rel=1e-9)
    assert lb.dcsk_ber_floor(g + 10 * np.log10(4)) == pytest.approx(bpsk, rel=1e-9)
    assert lb.dcsk_ber_floor(g) > lb.dcsk_ber_perfect_reference(g) > bpsk
    assert not hasattr(lb, "gain_fraction_recovered")
