"""End-to-end pipeline: Text -> UTF-8 bits -> packets -> Chua/DCSK ->
channel -> receiver (classical / ESN / PI-ESN) -> bits -> packets -> Text.

Three receivers share the same DCSK frame structure and correlation decision
rule; they differ only in whether the received half-bit streams are denoised
before correlation:
  - "classical": raw correlation receiver, no learning.
  - "esn":        reservoir denoises both half-streams, trained on DATA
                  loss only (lambda_phys = 0).
  - "piesn":      identical reservoir/readout/training budget, trained on
                  data loss + a Chua-ODE-residual physics loss (lambda_phys
                  > 0). Where the residual lives is `phys_target`: by default
                  ("prediction") on the readout's own output for the noisy
                  pilot; "collocation", a separate clean window, is the
                  control arm (see esn.train_readout).

The `receive_*` functions below are the algorithmic kernels, each with its
own argument list. The uniform interface -- an object configured (and, if
it learns, trained) up front, then ``receiver(rx_waveform) -> bits`` -- is
`receivers.py` (2026-11-21); new code should hold a `receivers.Receiver`.

Seeding: `train_receiver(seed=...)` takes a `seeding.RepeatSeeds` (one
master seed -> pilot / reservoir / readout streams, see seeding.py) or, as a
standalone convenience, one int.
"""
from __future__ import annotations
import numpy as np

from chua import ChuaParams
import seeding

from . import textbits
from . import dcsk
from . import channel as channel_mod
from . import esn as esn_mod
from . import ekf as ekf_mod


def transmit(text: str, carrier: np.ndarray, beta: int) -> tuple[np.ndarray, np.ndarray]:
    """text -> tx_bits, tx_waveform."""
    packets = textbits.text_to_packets(text)
    tx_bits = textbits.packets_to_bits(packets)
    wave = dcsk.modulate(tx_bits, carrier, beta)
    return tx_bits, wave


def receive_classical(rx_waveform: np.ndarray, beta: int) -> np.ndarray:
    return dcsk.demodulate_classical(rx_waveform, beta)


def receive_learned_with_estimate(rx_waveform: np.ndarray, beta: int, reservoir: "esn_mod.ESNCore",
                                  head: "esn_mod.ReadoutHead") -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Denoise BOTH half-streams with the same trained ESN/PI-ESN readout,
    correlate the two clean-domain estimates, and ALSO return the readout's
    full (x,y,z) estimate of the reference half-stream together with the raw
    reference half-stream it was computed from.

    Returns (rx_bits, inference_time_s, x_hat_ref, ref_raw) with
    x_hat_ref of shape (n_bits*beta, 3) and ref_raw of shape (n_bits*beta,),
    where n_bits = len(rx_waveform) // (2*beta) (a partial trailing frame is
    dropped, as in `dcsk.split_reference_and_data`).

    Why expose the estimate: BER is a coarse, heavily quantized statistic
    (1/n_test_bits resolution), so the harness also scores the receiver as
    a *state estimator* -- MSE of x_hat_ref against the clean carrier state
    and the SNR gain over the raw noisy reference stream
    (`esn.state_estimation_metrics`). The reference half is used because
    it is the continuous carrier segment the readout was trained on; the
    data half carries per-bit sign flips and would confound the estimate
    with the bit decisions. The inference time covers both reservoir
    passes, identical to `receive_learned`.
    """
    ref_raw, data_raw = dcsk.split_reference_and_data(rx_waveform, beta)
    x_hat_ref, t_ref = esn_mod.infer(reservoir, head, ref_raw)
    x_hat_data, t_data = esn_mod.infer(reservoir, head, data_raw)
    rx_bits = dcsk.demodulate_denoised(x_hat_ref[:, 0], x_hat_data[:, 0], beta)
    return rx_bits, t_ref + t_data, x_hat_ref, ref_raw


def receive_learned(rx_waveform: np.ndarray, beta: int, reservoir: "esn_mod.ESNCore",
                     head: "esn_mod.ReadoutHead") -> tuple[np.ndarray, float]:
    """Denoise BOTH half-streams with the same trained ESN/PI-ESN readout and
    correlate the two clean-domain estimates. Returns (rx_bits, inference_time_s)
    where the time covers both reservoir passes.

    The readout is trained on the (continuous) reference stream; the data
    stream is the same carrier with a per-bit sign, so it is a valid Chua
    trajectory piecewise (the Chua vector field is odd) with a short reservoir
    transient at each sign change. Denoising only the reference half and
    correlating against the raw data half mixes clean and channel domains
    and inverts every bit for channels with negative effective gain.

    Thin wrapper over `receive_learned_with_estimate` so both entry points
    are guaranteed to make the identical bit decisions.
    """
    rx_bits, infer_time, _, _ = receive_learned_with_estimate(rx_waveform, beta, reservoir, head)
    return rx_bits, infer_time


def receive_ekf_with_estimate(rx_waveform: np.ndarray, beta: int, dt: float, chua_params: ChuaParams,
                              R: float, q_diag=ekf_mod.DEFAULT_Q_DIAG, substeps: int = 1
                              ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Model-based, NON-learned counterpart of `receive_learned_with_estimate`:
    denoise BOTH half-streams with an Extended Kalman Filter on the known
    Chua ODE (`ekf.ekf_filter`), correlate the two x estimates, and return
    the filter's full (x,y,z) estimate of the reference half-stream together
    with the raw reference stream it was computed from.

    Returns (rx_bits, inference_time_s, x_hat_ref, ref_raw) with exactly the
    shapes of `receive_learned_with_estimate`, so the harness scores the EKF
    with the same `esn.state_estimation_metrics` call and fills the same
    est_* columns. The time covers both filter passes (the two halves are
    run as one batched pass, each stream from its own initialization at the
    stream start -- the model-based analogue of the reservoir restarting
    from the zero state on each half-stream).

    R is the measurement-noise variance the caller derives from the cell's
    SNR (`ekf.measurement_noise_variance`); the filter is given no channel
    knowledge beyond that. Sign invariance without knowing the channel: a
    channel h = -1 inverts both halves; because the Chua vector field is odd
    and its Jacobian even, the filter on an inverted stream produces exactly
    the negated estimate (tests/test_ekf.py), so the product of the two
    estimates -- hence every bit decision -- is unchanged. Filtering only
    the reference half and correlating against the raw data half would
    break this exactly as it did for the learned receiver
    (tests/test_dcsk_sign_invariance.py). Note the invariance is to the
    SIGN only: a gain |h| != 1 or a multi-tap FIR produces a stream that is
    not a Chua trajectory, and the EKF (unlike the pilot-trained readouts)
    has no way to learn that distortion -- this is the limitation the
    baseline is meant to expose.
    """
    ref_raw, data_raw = dcsk.split_reference_and_data(rx_waveform, beta)
    est, info = ekf_mod.ekf_filter(np.stack([ref_raw, data_raw]), dt, chua_params, R, q_diag=q_diag,
                                   substeps=substeps)
    x_hat_ref, x_hat_data = est[0], est[1]
    rx_bits = dcsk.demodulate_denoised(x_hat_ref[:, 0], x_hat_data[:, 0], beta)
    return rx_bits, float(info["filter_time_s"]), x_hat_ref, ref_raw


def bits_to_text(rx_bits: np.ndarray, payload_bytes: int = textbits.PACKET_PAYLOAD_BYTES,
                 tx_text: str | None = None) -> dict:
    """Received bits -> text, with the receiver-side packet counts. Given
    `tx_text` (the evaluator's copy of what was sent) the frames are also
    scored against the transmitted ones, see `textbits.packet_error_stats`."""
    decoded = textbits.bits_to_packets(rx_bits, payload_bytes)
    text, n_bad, n_tot = textbits.packets_to_text(decoded)
    out = {"text": text, "n_bad_packets": n_bad, "n_total_packets": n_tot}
    if tx_text is not None:
        s = textbits.packet_error_stats(textbits.text_to_packets(tx_text, payload_bytes), decoded)
        out.update(n_expected_packets=s["n_expected"], n_missing_packets=s["n_missing"],
                   n_crc_fail_packets=s["n_crc_fail"], n_undetected_packets=s["n_undetected"],
                   per=s["per"])
    return out


def train_receiver(full_state_train: np.ndarray, full_state_colloc: np.ndarray, n_bits_train: int,
                    beta: int, dt: float, chua_params: ChuaParams, snr_db: float,
                    channel_type: str, lambda_phys: float, n_reservoir: int,
                    epochs_pretrain: int, epochs_finetune: int, seed: int,
                    n_taps: int = 3, ridge: float = 1e-4, lr: float = 1e-2,
                    taps: np.ndarray | None = None, washout: int = 0, input_scale: float = 1.0,
                    ridge_init: bool = False, normalize_targets: bool = False,
                    phys_target: str = "prediction", phys_seam_guard: int = 2,
                    residual_form: str = "central", map_substeps: int = 16,
                    reservoir_leak: float = 0.6, spectral_radius: float = 0.9,
                    noise_aug_draws: int = 0):
    """Build+train an ESN/PI-ESN reference-half denoiser under the SAME
    channel condition it will be evaluated in (a pilot/calibration phase),
    using known training bits + the known clean (x,y,z) trajectory as the
    supervised target.

    `phys_target` (default "prediction") puts the ODE residual on the
    receiver's OWN output for the noisy pilot -- the operating point -- with
    `phys_segment_len = beta` so no stencil straddles the join between two
    reference halves and `phys_seam_guard` samples dropped at each join (the
    multipath FIR spreads the discarded data half up to `channel.MAX_DELAY`
    = 6 samples into the next reference half, whatever n_taps is; the
    harness passes CONFIG["phys_seam_guard"] = 6 since 2026-10-12). The
    concatenated reference halves are contiguous cuts of one carrier, which
    is what makes the residual well posed there at all.

    `phys_target="collocation"` restores the earlier behaviour, in which the
    residual is evaluated on `full_state_colloc` -- an independent NOISE-FREE
    Chua window with no bits and no channel. That is the control arm, not
    the default: it regularizes the readout on inputs that never occur at
    test time. `full_state_colloc` is still consumed in that mode and is
    always forwarded as `target_colloc` for the floor diagnostic.

    `taps`: a multipath FIR from `channel.draw_multipath_taps` to calibrate
    on (the "shared" channel realization -- the harness then transmits the
    test bits through the same taps). When None the pilot transmission draws
    its own FIR from the receiver's rng exactly as before ("independent").
    The rng draw order is bits -> [taps] -> noise, so supplying taps changes
    nothing but the tap draw. Ignored for AWGN.

    `washout`, `ridge_init`, `normalize_targets` are forwarded to
    `esn.train_readout` ONLY when non-default. Reason: esn.py evolved in
    parallel and its pre-workflow signature did not accept them; with the
    defaults this call is byte-for-byte the pre-workflow call, and a caller
    who explicitly asks for a feature the installed esn.py lacks gets a loud
    TypeError rather than a silently ignored (and mis-logged) setting.
    `input_scale` goes to `ESNCore`, whose signature already has it. The
    clean (T, 3) collocation state is always forwarded as `target_colloc`:
    it is what lets `info["phys_loss_floor"]` be the finite-difference
    residual of the very trajectory the physics term is compared against
    (the irreducible floor `final_phys_loss` should be read against), rather
    than the training-target fallback.

    Fairness: every one of these settings is applied identically to the
    lambda_phys=0 (standard ESN) and lambda_phys>0 (PI-ESN) conditions;
    only the physics-residual weight differs between them.

    `noise_aug_draws` (2026-10-11, WP3): the noise-trained control arm
    (`augment_pilot_with_noise`). 0 is the standard pilot, bit for bit; K > 0
    appends K further transmissions of the same pilot through fresh channel
    noise to the readout's training set. Used with lambda_phys = 0 as the
    receiver "esn_noise": a robustness regularizer that knows no physics,
    which is what the PI-ESN has to beat before "the ODE residual helps"
    can be distinguished from "any regularizer would".

    `seed` (2026-11-21): a `seeding.RepeatSeeds` -- what the harness passes
    -- gives the pilot its own stream (`pilot_rng`), the reservoir its own
    (`reservoir_seed`) and the readout init its own (`readout_seed`), all
    nodes of the one master-seed tree (seeding.py). A plain int is the
    low-level convenience form for standalone use and unit tests: the same
    integer then seeds the pilot rng, the reservoir and the readout.

    Returns (reservoir, head, train_info); train_info["multipath_taps"] is
    the FIR actually used (None for AWGN) so the harness can log/reuse it.
    """
    rng, reservoir_seed, readout_seed = _receiver_streams(seed)
    n_samples = n_bits_train * beta
    carrier_train = full_state_train[:n_samples, 0]
    target = full_state_train[:n_samples, :]
    target_colloc = full_state_colloc[:n_samples, :]
    u_colloc = target_colloc[:, 0]

    bits_train = rng.integers(0, 2, size=n_bits_train).astype(np.uint8)
    wave_train = dcsk.modulate(bits_train, carrier_train, beta)
    rx_train, taps_used = channel_mod.apply_channel_with_taps(
        wave_train, channel_type, snr_db, rng, n_taps=n_taps, taps=taps)
    ref_raw_train, _ = dcsk.split_reference_and_data(rx_train, beta)
    u_train, target_train = ref_raw_train, target
    if noise_aug_draws:
        u_train, target_train = augment_pilot_with_noise(
            wave_train, ref_raw_train, target, channel_type, snr_db, rng, noise_aug_draws,
            n_taps=n_taps, taps=taps_used, beta=beta)

    reservoir = esn_mod.ESNCore(n_reservoir=n_reservoir, input_scale=input_scale, seed=reservoir_seed,
                                leak=reservoir_leak, spectral_radius=spectral_radius)

    extra_kwargs = {}
    if washout != 0:
        extra_kwargs["washout"] = washout
    if ridge_init:
        extra_kwargs["ridge_init"] = ridge_init
    if normalize_targets:
        extra_kwargs["normalize_targets"] = normalize_targets

    head, info = esn_mod.train_readout(
        reservoir, u_train, target_train, dt, chua_params, lambda_phys,
        u_colloc=u_colloc, ridge=ridge, epochs_pretrain=epochs_pretrain,
        epochs_finetune=epochs_finetune, lr=lr, seed=readout_seed, target_colloc=target_colloc,
        phys_target=phys_target, phys_segment_len=beta, phys_seam_guard=phys_seam_guard,
        residual_form=residual_form, map_substeps=map_substeps,
        **extra_kwargs,
    )
    info["multipath_taps"] = taps_used
    return reservoir, head, info


def augment_pilot_with_noise(wave_train: np.ndarray, ref_raw_train: np.ndarray, target: np.ndarray,
                             channel_type: str, snr_db: float, rng: np.random.Generator, draws: int,
                             n_taps: int = 3, taps: np.ndarray | None = None, beta: int = 40
                             ) -> tuple[np.ndarray, np.ndarray]:
    """The noise-trained control arm's training set (Xia, Chen & Ma 2024,
    AIP Advances 14:115026, a noise-trained reservoir receiver for CSK): the
    SAME pilot -- same bits, same clean carrier, the same FIR `taps` -- sent
    `draws` more times through fresh channel noise, the reference halves
    appended to the pilot's own, the clean (T, 3) target tiled with them.

    The draws continue the pilot's `rng` after its own noise draw (order
    bits -> [taps] -> noise -> augmentation noise 1..K), so the pilot the
    standard ESN and the PI-ESN train on is unchanged by the arm, and the
    harness's cached path and the reference path produce the same input.
    Segments are concatenated without a reservoir reset: the reference
    halves are already contiguous cuts of one carrier joined at every bit,
    the join between two draws falls on such a bit boundary (T is a multiple
    of beta), and the residual's seam guard masks it like any other.

    Returns (u_train, target_train) of length (draws + 1) * T.
    """
    if int(draws) < 0:
        raise ValueError(f"draws must be >= 0, got {draws}")
    us, ts = [ref_raw_train], [target]
    for _ in range(int(draws)):
        rx_k, _ = channel_mod.apply_channel_with_taps(wave_train, channel_type, snr_db, rng,
                                                      n_taps=n_taps, taps=taps)
        ref_k, _ = dcsk.split_reference_and_data(rx_k, beta)
        us.append(ref_k)
        ts.append(target)
    return np.concatenate(us), np.concatenate(ts)


def _receiver_streams(seed) -> tuple[np.random.Generator, int, int]:
    """(pilot rng, reservoir seed, readout seed) for `train_receiver`."""
    if isinstance(seed, seeding.RepeatSeeds):
        return seed.pilot_rng(), seed.reservoir_seed, seed.readout_seed
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an int or a seeding.RepeatSeeds, got {seed!r}")
    return np.random.default_rng(int(seed)), int(seed), int(seed)


# [2026-11-21] `reservoir_seed_for(repeat) = 10_000 + repeat` (and the test
# stream's "+ 5000") were removed: they did not depend on base_seed, so
# changing the master seed left the bits, the noise and the reservoir
# unchanged. Every per-repeat stream now comes from
# `seeding.repeat_seeds(base_seed, repeat)`.
