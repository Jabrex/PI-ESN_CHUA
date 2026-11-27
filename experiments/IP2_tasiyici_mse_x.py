"""Chua–DCSK: temiz doğrulama MSE_x ile ayarlanmış taşıyıcı kestiricileri.

Colab'da bir dosya olarak çalıştırın: python IP2_tasiyici_mse_x.py
Önceki deneydeki kaynak arşivi dosyanın sonunda yer alır. GPU önerilir.
--output ile çalışma klasörünü seçebilirsiniz. Bağlı Drive varsa varsayılan
çıktı oraya yazılır. --smoke yalnızca yazılımı sınayan küçük bir koşudur.
"""
import argparse
from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path)
parser.add_argument("--smoke", action="store_true")
args = parser.parse_args()
drive = Path("/content/drive/MyDrive")
default_root = drive / "CHUA_TEZ_YL" if drive.is_dir() else Path.cwd()
ROOT = args.output or default_root / "IP2_MSE_x"
ROOT.mkdir(parents=True, exist_ok=True)
script_path = Path(__file__).resolve()
script_bytes = script_path.read_bytes()
script_hash = sha256(script_bytes.replace(b"\r\n", b"\n")).hexdigest()
source_hash = "43419cb915f64ba30f44dbb4dddfd38b3f60fde35b15cc31e87852585504ee13"
payload = script_bytes.split(b"\n# === IP2 SOURCE ZIP ===", 1)[1]
archive_bytes = b64decode(b"".join(line[1:].strip() for line in payload.splitlines() if line.startswith(b"#")), validate=True)
if sha256(archive_bytes).hexdigest() != source_hash:
    raise ValueError("Gömülü İP2 kaynak paketinin özeti uyuşmuyor.")
source_dir = tempfile.TemporaryDirectory(prefix="chua_ip2_")
with ZipFile(BytesIO(archive_bytes)) as source_archive:
    source_archive.extractall(source_dir.name)
sys.path.insert(0, source_dir.name)
import chua
import seeding
from DCSK import channel, dcsk, demo_text_pipeline as demo, esn, linear_receivers as lin

TRAIN_SEEDS = list(range(201, 221))
SNR_DB = [-5.0, -2.0]
CHANNEL = "multipath"
PILOT_BITS, VALIDATION_BITS, TEST_BITS = 150, 1000, 1000
TEST_TRAJECTORIES_PER_SEED = 6
N_RESERVOIR = 100
LABEL_FRACTIONS = [1.0, 0.10, 0.01]
LABEL_PATTERNS = ["blok", "daginik"]
PRIMARY_PATTERN = "blok"
RIDGE_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
WEIGHT_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
WIENER_TAPS_GRID = [5, 9, 17, 33]
SELF_CHECK_TOLERANCE = 0.02
ALPHA = 0.05
if args.smoke:
    TRAIN_SEEDS = [901, 902, 903]
    PILOT_BITS, VALIDATION_BITS, TEST_BITS = 12, 9, 10
    TEST_TRAJECTORIES_PER_SEED = 2
    RIDGE_GRID, WEIGHT_GRID, WIENER_TAPS_GRID = [0.01, 0.1], [0.001, 0.1], [5, 9]
    N_RESERVOIR = 12

RULES = """Soru: Mevcut zaman adımındaki temiz Chua x bileşeni daha doğru kestiriliyor mu?
Pilot etiketleri yalnızca eğitim için. Her alıcıya ortak, bağımsız doğrulama
yörüngesinin washout sonrası bütün temiz x değerleri çevrimdışı ayar seçimine
ayrılır. Bu ek etiket bütçesi, çalışma anındaki alıcıya verilmez.
Her tohum/SNR/etiket/kol içinde en düşük doğrulama MSE_x seçilir. Eşitlikte
önceden tanımlı ızgara sırası kullanılır. İkincil eşleştirme aynı adaylar,
aynı tohumlar üzerinde önceki doğrulama bit hatası ve payı kuralını uygular.
Seçilen modeller yeniden eğitilmeden ayrı test yörüngelerinde değerlendirilir.
Birincil uç nokta test MSE_x, karşılaştırma PI-ESN eksi ESN, dört hücre:
iki SNR ve bitişik %10/%1 etiket. Yörüngeler tohum içinde eşit ağırlıklı.
Tohum farklarının ortalamasına iki yönlü tam işaret çevirme testi uygulanır
(sıfır altında eşleştirilmiş fark işaretlerinin değiştirilebilirliği).
Dört birincil p değeri Holm ile düzeltilir; alfa 0,05. Negatif anlamlı
fark PI-ESN lehine, pozitif anlamlı fark ESN lehine yorumlanır.
Fark gösterilememesi eşdeğerlik kanıtı değildir. Yüzdelik bootstrap %95
aralıkları tohum üzerinden ve hücre bazındadır, çokluk düzeltmesi içermez.
Düzgünlük, merkezlenmiş Wiener FIR ve ham referans, tüm etiket/dağınık
düzenler, BER, y/z ve korelasyon ikincil betimsel sonuçlardır.
"""

TC = demo.TRAIN_CONFIG
BETA = demo.BETA
DECIM = demo.CARRIER_DECIMATION
DT_EFF = demo.EFFECTIVE_DT
WASHOUT = TC["washout"]
N_TAPS = demo.N_TAPS_MULTIPATH
MAP_SUBSTEPS = int(TC["map_substeps"])
EPOCHS_PRE, EPOCHS_FINE = int(TC["epochs_pretrain"]), int(TC["epochs_finetune"])

if args.smoke:
    EPOCHS_PRE, EPOCHS_FINE = 2, 3

if TC["residual_form"] != "map" or not TC["ridge_init"] or not TC["normalize_targets"]:
    raise RuntimeError("Bu hücre demo.TRAIN_CONFIG'in map artığı, ridge başlatma ve hedef normalizasyonu "
                       "kullandığını varsayar.")
if len(set(TRAIN_SEEDS)) != len(TRAIN_SEEDS):
    raise ValueError("TRAIN_SEEDS içinde yinelenen tohum var.")
if PRIMARY_PATTERN not in LABEL_PATTERNS or 1.0 not in LABEL_FRACTIONS:
    raise ValueError("PRIMARY_PATTERN LABEL_PATTERNS içinde, 1.0 da LABEL_FRACTIONS içinde olmalı.")

LABEL_SETS = [{"name": "tam", "pattern": "tam", "fraction": 1.0}] + [
    {"name": f"{pattern}_{100 * fraction:g}", "pattern": pattern, "fraction": fraction}
    for pattern in LABEL_PATTERNS for fraction in LABEL_FRACTIONS if fraction < 1.0
]
LABEL_SET_ORDER = [ls["name"] for ls in LABEL_SETS]
PRIMARY_SETS = [ls["name"] for ls in LABEL_SETS if ls["pattern"] == PRIMARY_PATTERN]
ARM_ORDER = ["klasik", "wiener", "esn", "duzgunluk", "piesn"]

# Fizik ve duzgunluk ayarları ardışık dilimlerdir; eğitim döngüsü buna dayanır.
CONFIGS = (
    [{"arm": "esn", "ridge": r, "weight": 0.0} for r in RIDGE_GRID]
    + [{"arm": "piesn", "ridge": r, "weight": w} for r in RIDGE_GRID for w in WEIGHT_GRID]
    + [{"arm": "duzgunluk", "ridge": r, "weight": w} for r in RIDGE_GRID for w in WEIGHT_GRID]
)


seeding.enable_determinism(True)
params = chua.ChuaParams()
device = esn.get_device()
if args.smoke:
    torch.set_num_threads(1)

def simulate_carriers(seeds: list, rows: int, n_chips: int) -> np.ndarray:
    """Bütün tohumların yörüngeleri tek RK4 döngüsünde. Her tohumun satırları, o tohum için
    chua.simulate_batch(seed=aux_seq(tohum, 'sparse.carriers'), batch=rows) çağrısıyla aynıdır."""
    base = np.array([0.7, 0.0, 0.0])
    state = np.concatenate([
        base[None, :] + np.random.default_rng(seeding.aux_seq(s, "sparse.carriers")).uniform(-0.3, 0.3, size=(rows, 3))
        for s in seeds
    ])
    for _ in range(2000):
        state = chua.rk4_step(state, demo.DT, params)
    out = np.empty((len(state), n_chips, 3), dtype=float)
    for i in range(n_chips * DECIM):
        state = chua.rk4_step(state, demo.DT, params)
        if i % DECIM == 0:
            out[:, i // DECIM, :] = state
    return out.reshape(len(seeds), rows, n_chips, 3)


# ------------------------------------------------------------ rezervuar
_batched_reservoir_ok = None


@torch.no_grad()
def run_states_batch(reservoir, arrays: list) -> list:
    """esn.ESNCore.run ile aynı güncelleme, birden çok akış için tek döngüde. Kısa akışlar sonda
    sıfırla doldurulur; rezervuar nedensel olduğundan baş kısımları etkilenmez."""
    longest = max(len(a) for a in arrays)
    u = torch.zeros(len(arrays), longest, dtype=torch.float32, device=reservoir.device)
    for i, a in enumerate(arrays):
        u[i, :len(a)] = torch.as_tensor(a, dtype=torch.float32, device=reservoir.device)
    w_in = reservoir.Win.squeeze(-1)
    w_t = reservoir.W.T.contiguous()
    state = torch.zeros(len(arrays), reservoir.n, device=reservoir.device)
    out = torch.empty(len(arrays), longest, reservoir.n, device=reservoir.device)
    for t in range(longest):
        pre = u[:, t, None] * w_in + state @ w_t
        state = (1 - reservoir.leak) * state + reservoir.leak * torch.tanh(pre)
        out[:, t] = state
    return [out[i, :len(a)] for i, a in enumerate(arrays)]


def reservoir_states(reservoir, arrays: list) -> list:
    global _batched_reservoir_ok
    if _batched_reservoir_ok is None:
        probe = np.asarray(arrays[0][:2000])
        reference = esn.run_states(reservoir, probe)
        got = run_states_batch(reservoir, [probe, probe[:1000]])
        error = max(float((got[0] - reference).abs().max()), float((got[1] - reference[:1000]).abs().max()))
        _batched_reservoir_ok = error < 1e-4
        note = "" if _batched_reservoir_ok else " -> kütüphane yolu kullanılacak (daha yavaş)"
        print(f"[denetim] toplu rezervuar ile esn.run_states arasındaki en büyük fark: {error:.2e}{note}", flush=True)
    if _batched_reservoir_ok:
        return run_states_batch(reservoir, arrays)
    return [esn.run_states(reservoir, a) for a in arrays]


# ------------------------------------------------------------ eğitim
def map_residual(pred: torch.Tensor, pair_weight: torch.Tensor) -> torch.Tensor:
    """esn.physics_residual(residual_form='map') ile aynı artık, (ayar, T, 3) tahminler için."""
    state = pred[:, :-1]
    h = DT_EFF / MAP_SUBSTEPS
    for _ in range(MAP_SUBSTEPS):
        state = esn._rk4_step_t(state, h, params)
    sq = (((pred[:, 1:] - state) / DT_EFF) ** 2).sum(dim=-1)
    return (sq * pair_weight).sum(dim=1) / pair_weight.sum()


def smooth_residual(pred: torch.Tensor, pair_weight: torch.Tensor) -> torch.Tensor:
    """Aynı artık, Chua haritası yerine özdeşlik haritasıyla: dinamik bilgisi içermeyen kontrol."""
    sq = (((pred[:, 1:] - pred[:, :-1]) / DT_EFF) ** 2).sum(dim=-1)
    return (sq * pair_weight).sum(dim=1) / pair_weight.sum()


def arm_span(configs: list, arm: str):
    index = [i for i, c in enumerate(configs) if c["arm"] == arm]
    if not index:
        return None
    if index != list(range(index[0], index[-1] + 1)):
        raise ValueError(f"{arm} ayarları ardışık olmalı.")
    return index[0], index[-1] + 1


def train_label_set(S: torch.Tensor, Y: torch.Tensor, lab: torch.Tensor, configs: list):
    """Bir etiket kümesinin bütün ayarlarını tek Adam koşusunda eğitir.

    S (T, n) ve Y (T, 3) pilotun washout sonrası rezervuar durumları ve temiz hedefleridir; lab,
    etiketli anların S içindeki indisleridir. Veri kaybı yalnızca etiketli anlarda, fizik ve
    duzgunluk artığı bütün anlarda hesaplanır. Ayarların kayıpları toplanır; her ayarın gradyanı
    yalnızca kendi kaybından geldiği ve Adam eleman bazında çalıştığı için sonuç ayrı ayrı
    eğitmekle aynıdır.
    """
    S_lab, Y_lab = S[lab], Y[lab]
    scale = torch.clamp(Y_lab.std(dim=0, unbiased=False), min=1e-12)
    init = {r: esn.ridge_closed_form(S_lab, Y_lab, r) for r in sorted({c["ridge"] for c in configs})}
    W = torch.stack([init[c["ridge"]][0] for c in configs]).clone().requires_grad_(True)
    b = torch.stack([init[c["ridge"]][1] for c in configs]).clone().requires_grad_(True)
    ridge = torch.tensor([c["ridge"] for c in configs], dtype=torch.float32, device=S.device)
    weight = torch.tensor([c["weight"] for c in configs], dtype=torch.float32, device=S.device)
    spans = [(arm_span(configs, "piesn"), map_residual), (arm_span(configs, "duzgunluk"), smooth_residual)]
    pair_weight = esn._pair_mask(S.shape[0] - 1, BETA, channel.MAX_DELAY, WASHOUT, S.device).to(torch.float32)
    optimizer = torch.optim.Adam([W, b], lr=TC["lr"])

    data = extra = None
    for epoch in range(EPOCHS_PRE + EPOCHS_FINE):
        optimizer.zero_grad()
        pred_lab = torch.einsum("tn,cdn->ctd", S_lab, W) + b[:, None, :]
        data = (((pred_lab - Y_lab) / scale) ** 2).mean(dim=(1, 2))
        penalty = (W ** 2).sum(dim=(1, 2)) + (b ** 2).sum(dim=1)
        total = (data + ridge * penalty).sum()
        extra = torch.full((len(configs),), float("nan"), device=S.device)
        if epoch >= EPOCHS_PRE:
            for span, residual in spans:
                if span is None:
                    continue
                lo, hi = span
                pred = torch.einsum("tn,cdn->ctd", S, W[lo:hi]) + b[lo:hi, None, :]
                value = residual(pred, pair_weight)
                total = total + (weight[lo:hi] * value).sum()
                extra[lo:hi] = value.detach()
        total.backward()
        optimizer.step()
    with torch.no_grad():
        pred = torch.einsum("tn,cdn->ctd", S, W) + b[:, None, :]
        data = (((pred[:, lab] - Y_lab) / scale) ** 2).mean(dim=(1, 2))
        for span, residual in spans:
            if span is not None:
                lo, hi = span
                extra[lo:hi] = residual(pred[lo:hi], pair_weight)
    return W.detach(), b.detach(), data.cpu().numpy(), extra.cpu().numpy()


def self_check(reservoir, pilot_states: torch.Tensor, pilot_state: np.ndarray) -> None:
    """Toplu eğitimi, tam etiketli durumda esn.train_readout ile karşılaştırır."""
    probe = torch.as_tensor(np.random.default_rng(0).normal(size=(1, 400, 3)), dtype=torch.float32, device=device)
    pair_weight = esn._pair_mask(399, BETA, channel.MAX_DELAY, WASHOUT, device).to(torch.float32)
    mine = float(map_residual(probe, pair_weight)[0])
    reference = float(esn.physics_residual(probe[0], DT_EFF, params, segment_len=BETA, seam_guard=channel.MAX_DELAY,
                                           offset=WASHOUT, residual_form="map", map_substeps=MAP_SUBSTEPS))
    residual_error = abs(mine - reference) / abs(reference)

    S = pilot_states[WASHOUT:]
    Y = torch.as_tensor(pilot_state[WASHOUT:], dtype=torch.float32, device=device)
    lab = torch.arange(S.shape[0], device=device)
    configs = [{"arm": "esn", "ridge": TC["ridge"], "weight": 0.0},
               {"arm": "piesn", "ridge": TC["ridge"], "weight": 0.1}]
    W, b, _, _ = train_label_set(S, Y, lab, configs)
    train_errors = []
    for i, cfg in enumerate(configs):
        head, _ = esn.train_readout(
            reservoir, None, pilot_state, DT_EFF, params, float(cfg["weight"]),
            ridge=cfg["ridge"], lr=TC["lr"], epochs_pretrain=EPOCHS_PRE, epochs_finetune=EPOCHS_FINE,
            seed=0, washout=WASHOUT, ridge_init=True, normalize_targets=True, states_train=pilot_states,
            phys_target="prediction", phys_segment_len=BETA, phys_seam_guard=channel.MAX_DELAY,
            residual_form="map", map_substeps=MAP_SUBSTEPS,
        )
        with torch.no_grad():
            reference_pred = head(S)
            mine_pred = S @ W[i].T + b[i]
            train_errors.append(float(((reference_pred - mine_pred) ** 2).mean().sqrt()
                                      / (reference_pred ** 2).mean().sqrt()))
    print(f"[denetim] fizik artığı bağıl farkı: {residual_error:.2e} | esn.train_readout'a göre tahmin farkı "
          f"(ESN, PI-ESN): {train_errors[0]:.2e}, {train_errors[1]:.2e}", flush=True)
    if not np.isfinite([residual_error, *train_errors]).all() or residual_error > 1e-3 or max(train_errors) > SELF_CHECK_TOLERANCE:
        raise RuntimeError("Toplu eğitim esn.train_readout ile uyuşmuyor; sonuçlar güvenilmez olur. "
                           "Yukarıdaki [denetim] satırını paylaş.")


# ------------------------------------------------------------ ölçüm
@torch.no_grad()
def score_torch(W, b, ref_S, data_S, truth, sign) -> dict:
    """Bütün ayarlar için hata sayısı, korelatör payı ve durum kestirim ölçütleri.
    truth (T, 3) temiz durum; sign (bit,) bit 0 için +1, bit 1 için -1."""
    n_configs, n_bits = W.shape[0], sign.shape[0]
    est = [ref_S @ W[:, k, :].T + b[:, k] for k in range(3)]
    x_data = data_S @ W[:, 0, :].T + b[:, 0]
    r = est[0].T.reshape(n_configs, n_bits, BETA)
    d = x_data.T.reshape(n_configs, n_bits, BETA)
    corr = (r * d).sum(dim=2)
    decided = torch.where(corr > 0, 1.0, -1.0)
    norm = torch.sqrt((r * r).sum(dim=2) * (d * d).sum(dim=2)).clamp_min(1e-30)
    out = {"errors": (decided != sign).sum(dim=1), "margin": (corr / norm * sign).mean(dim=1)}
    t = truth[WASHOUT:].double()
    for k, name in enumerate("xyz"):
        out[f"est_mse_{name}"] = ((est[k][WASHOUT:].double() - t[:, k:k + 1]) ** 2).mean(dim=0)
    xc = est[0][WASHOUT:].double()
    xc = xc - xc.mean(dim=0)
    tc = t[:, 0] - t[:, 0].mean()
    out["corr_x"] = (xc * tc[:, None]).sum(dim=0) / torch.sqrt((xc ** 2).sum(dim=0) * (tc ** 2).sum()).clamp_min(1e-30)
    return {key: value.cpu().numpy() for key, value in out.items()}


def score_numpy(ref_hat: np.ndarray, data_hat: np.ndarray, truth_x: np.ndarray, bits: np.ndarray) -> dict:
    n_bits = len(bits)
    r = ref_hat[:n_bits * BETA].reshape(n_bits, BETA)
    d = data_hat[:n_bits * BETA].reshape(n_bits, BETA)
    corr = (r * d).sum(axis=1)
    sign = np.where(bits == 0, 1.0, -1.0)
    norm = np.maximum(np.sqrt((r * r).sum(axis=1) * (d * d).sum(axis=1)), 1e-30)
    x_hat, x_true = ref_hat[WASHOUT:], truth_x[WASHOUT:]
    return {
        "errors": int(np.count_nonzero(np.where(corr > 0, 0, 1) != bits)),
        "margin": float(np.mean(corr / norm * sign)),
        "est_mse_x": float(np.mean((x_hat - x_true) ** 2)),
        "est_mse_y": float("nan"), "est_mse_z": float("nan"),
        "corr_x": float(np.corrcoef(x_hat, x_true)[0, 1]),
    }


def label_indices(seed: int, label_set: dict, n_total: int) -> np.ndarray:
    """Etiketli anların pilot akışındaki indisleri (hepsi washout sonrasında)."""
    usable = np.arange(WASHOUT, n_total)
    if label_set["fraction"] >= 1.0:
        return usable
    n_labels = max(8, int(round(label_set["fraction"] * len(usable))))
    if label_set["pattern"] == "blok":
        return usable[:n_labels]
    order = seeding.aux_rng(seed, "sparse.labels").permutation(len(usable))
    return np.sort(usable[order[:n_labels]])


def wiener_fit(noisy: np.ndarray, clean_x: np.ndarray, labelled: np.ndarray, n_taps: int) -> np.ndarray:
    """linear_receivers.wiener_taps ile aynı normal denklemler, yalnızca etiketli anların satırlarıyla."""
    half = n_taps // 2
    padded = np.concatenate([np.zeros(half), np.asarray(noisy, dtype=float), np.zeros(half)])
    X = np.lib.stride_tricks.sliding_window_view(padded, n_taps)[:, ::-1][labelled]
    R = X.T @ X
    R = R + 1e-8 * np.trace(R) / n_taps * np.eye(n_taps)
    return np.linalg.solve(R, X.T @ np.asarray(clean_x, dtype=float)[labelled])



_self_checked = False


def run_seed(seed: int, carriers: np.ndarray):
    global _self_checked
    taps = None
    if CHANNEL == "multipath":
        taps = channel.draw_multipath_taps(N_TAPS, seeding.aux_rng(seed, "sparse.channel"))
    pilot_state = carriers[0, :PILOT_BITS * BETA]
    val_state = carriers[1, :VALIDATION_BITS * BETA]
    test_states = carriers[2:, :TEST_BITS * BETA]
    streams = seeding.repeat_seeds(seeding.family_seed(seed, "sparse.fit"), 0)
    reservoir = esn.ESNCore(
        n_reservoir=N_RESERVOIR, input_scale=TC["input_scale"], seed=streams.reservoir_seed,
        leak=TC["reservoir_leak"], spectral_radius=TC["spectral_radius"],
    )

    def transmit(state, n_bits, rng, snr_db):
        # Çekim sırası bit -> gürültü. Üreteç her SNR için yeniden kurulduğundan bitler ve birim
        # gürültü dizisi SNR'lar arasında ortaktır (ortak rastgele sayılar).
        bits = rng.integers(0, 2, size=n_bits).astype(np.uint8)
        rx = channel.apply_channel(dcsk.modulate(bits, state[:, 0], BETA), CHANNEL, snr_db, rng,
                                   n_taps=N_TAPS, taps=taps)
        ref, data = dcsk.split_reference_and_data(rx, BETA)
        return {"bits": bits, "ref": ref, "data": data, "truth": state}

    links, keys, arrays = {}, [], []
    for snr_db in SNR_DB:
        link = {
            "pilot": transmit(pilot_state, PILOT_BITS, streams.pilot_rng(), snr_db),
            "val": transmit(val_state, VALIDATION_BITS, seeding.aux_rng(seed, "sparse.val"), snr_db),
            "test": [transmit(state, TEST_BITS, seeding.aux_rng(seed, "sparse.test", i), snr_db)
                     for i, state in enumerate(test_states)],
        }
        links[snr_db] = link
        keys.append((snr_db, "pilot", 0, "ref"))
        arrays.append(link["pilot"]["ref"])
        for part, items in (("val", [link["val"]]), ("test", link["test"])):
            for i, item in enumerate(items):
                for half in ("ref", "data"):
                    keys.append((snr_db, part, i, half))
                    arrays.append(item[half])
    res = dict(zip(keys, reservoir_states(reservoir, arrays)))

    if not _self_checked:
        self_check(reservoir, res[(SNR_DB[0], "pilot", 0, "ref")], pilot_state)
        _self_checked = True

    def as_truth(item):
        return torch.as_tensor(item["truth"], dtype=torch.float32, device=device)

    def as_sign(item):
        return torch.as_tensor(np.where(item["bits"] == 0, 1.0, -1.0), dtype=torch.float32, device=device)


    candidates, trials = [], []
    for snr_db, link in links.items():
        def neural_scores(weights, biases, part, i, item):
            return score_torch(weights, biases, res[(snr_db, part, i, "ref")],
                               res[(snr_db, part, i, "data")], as_truth(item), as_sign(item))

        def fir_scores(coeff, item):
            ref, data = item["ref"], item["data"]
            if coeff is not None:
                ref, data = lin.apply_fir(ref, coeff), lin.apply_fir(data, coeff)
            return score_numpy(ref, data, item["truth"][:, 0], item["bits"])

        S = res[(snr_db, "pilot", 0, "ref")][WASHOUT:]
        Y = torch.as_tensor(pilot_state[WASHOUT:], dtype=torch.float32, device=device)
        for label_set in LABEL_SETS:
            labelled = label_indices(seed, label_set, len(pilot_state))
            lab = torch.as_tensor(labelled - WASHOUT, dtype=torch.long, device=device)
            common = dict(train_seed=seed, snr_db=snr_db, label_set=label_set["name"],
                          n_labels=len(labelled))
            grid, filters, weights, biases = [], {}, [], []

            def add_candidate(arm, setting, metrics):
                grid.append(dict(arm=arm, candidate=len(grid), **setting,
                                 val_mse_x=float(metrics["est_mse_x"]),
                                 val_errors=int(metrics["errors"]), val_margin=float(metrics["margin"])))

            filters[0] = None
            add_candidate("klasik", {}, fir_scores(None, link["val"]))
            for taps_count in WIENER_TAPS_GRID:
                coeff = wiener_fit(link["pilot"]["ref"], pilot_state[:, 0], labelled, taps_count)
                filters[len(grid)] = coeff
                add_candidate("wiener", dict(n_taps=taps_count), fir_scores(coeff, link["val"]))
            neural_start = len(grid)
            # Bağımsız adayları gruplamak Colab GPU belleğinin kullanımını sınırlar.
            for start in range(0, len(CONFIGS), 15):
                chunk = CONFIGS[start:start + 15]
                W, b, data_loss, extra_loss = train_label_set(S, Y, lab, chunk)
                weights.append(W)
                biases.append(b)
                scores = neural_scores(W, b, "val", 0, link["val"])
                for j, cfg in enumerate(chunk):
                    add_candidate(cfg["arm"], dict(ridge=cfg["ridge"], weight=cfg["weight"],
                                  final_data_loss=float(data_loss[j]), final_extra_loss=float(extra_loss[j])),
                                  {key: value[j] for key, value in scores.items()})
            W, b = torch.cat(weights), torch.cat(biases)
            grid = pd.DataFrame(grid)
            if not np.isfinite(grid[["val_mse_x", "val_margin"]].to_numpy()).all():
                raise ValueError(f"Sonlu olmayan doğrulama ölçümü: {common}")
            # Buraya kadar hiçbir test ölçütü hesaplanmadı. Aynı doğrulama verisiyle
            # iki ayrı seçim kilitlenir. İzleyen test döngüsünde ağırlıklar sabittir.
            winners = {}
            for rule, keys, asc in [("mse_x", ["val_mse_x", "candidate"], [True, True]),
                                    ("ber", ["val_errors", "val_margin", "candidate"], [True, False, True])]:
                best = grid.sort_values(keys, ascending=asc).drop_duplicates("arm")
                winners[rule] = set(best["candidate"].tolist())
                grid["selected_" + rule] = grid["candidate"].isin(winners[rule])
            candidates.extend(grid.assign(**common).to_dict("records"))
            locked = sorted(winners["mse_x"] | winners["ber"])
            neural_ids = [k for k in locked if k >= neural_start]
            indices = [k - neural_start for k in neural_ids]
            for i, item in enumerate(link["test"]):
                scores = neural_scores(W[indices], b[indices], "test", i, item)
                by_id = {k: {name: values[j].item() for name, values in scores.items()}
                         for j, k in enumerate(neural_ids)}
                for k in locked:
                    if k in filters:
                        by_id[k] = fir_scores(filters[k], item)
                    if not np.isfinite(by_id[k]["est_mse_x"]):
                        raise ValueError(f"Sonlu olmayan test MSE_x: {common}, aday {k}")
                    for rule, ids in winners.items():
                        if k in ids:
                            trials.append(dict(**common, selection=rule, trajectory=i+1,
                                               arm=grid.at[k, "arm"], candidate=k, bits=TEST_BITS,
                                               n_x=TEST_BITS * BETA - WASHOUT, **by_id[k]))
    return pd.DataFrame(candidates), pd.DataFrame(trials)


CELL = ["snr_db", "label_set"]
SEED_CELL = ["train_seed", *CELL]
CANDIDATE_KEY = [*SEED_CELL, "arm", "candidate"]
ARMS = ["esn", "piesn", "duzgunluk", "klasik", "wiener"]
N_CANDIDATES = 1 + len(WIENER_TAPS_GRID) + len(CONFIGS)


def validate_seed(seed, candidates, trials):
    groups = len(SNR_DB) * len(LABEL_SETS)
    if (len(candidates) != groups * N_CANDIDATES
            or len(trials) != groups * 2 * len(ARMS) * TEST_TRAJECTORIES_PER_SEED
            or candidates.duplicated(CANDIDATE_KEY).any()
            or trials.duplicated([*SEED_CELL, "selection", "arm", "trajectory"]).any()
            or set(candidates.train_seed) != {seed} or set(trials.train_seed) != {seed}):
        raise ValueError(f"Eksik veya yinelenen kayıt: tohum {seed}")
    for rule in ("mse_x", "ber"):
        locked = candidates.loc[candidates["selected_" + rule], CANDIDATE_KEY]
        observed = trials.loc[trials.selection == rule, CANDIDATE_KEY].drop_duplicates()
        if len(locked) != groups * len(ARMS) or len(observed.merge(locked, on=CANDIDATE_KEY)) != len(locked):
            raise ValueError(f"Seçim ve test kayıtları uyuşmuyor: {seed}, {rule}")


def signsums(values):
    totals = np.array([0.])
    for v in values:
        totals = np.concatenate([totals + v, totals - v])
    return totals


def paired_p(delta):
    # Tam iki yönlü işaret çevirme. İki yarının Kartezyen toplamı bütün 2^n işareti kapsar.
    left, right = np.array_split(np.asarray(delta, dtype=float), 2)
    values = signsums(left)[:, None] + signsums(right)[None, :]
    threshold = abs(delta.sum()) - 16 * np.finfo(float).eps * np.abs(delta).sum()
    return float(np.mean(np.abs(values) >= threshold))


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return out


def paired_tables(per_seed):
    chosen = per_seed[per_seed.selection == "mse_x"]
    wide = chosen.pivot(index=SEED_CELL, columns="arm", values="est_mse_x").reset_index()
    wide["delta_pi_esn"] = wide.piesn - wide.esn
    primary = []
    for (snr, labels), group in wide.groupby(CELL, sort=True):
        if labels not in PRIMARY_SETS:
            continue
        group = group.sort_values("train_seed")
        d = group.delta_pi_esn.to_numpy()
        if len(d) != len(TRAIN_SEEDS) or not np.isfinite(d).all():
            raise ValueError("Birincil test için eşleştirilmiş tohumlar eksik.")
        rng = np.random.default_rng(7161)
        draw = rng.integers(0, len(d), size=(20000, len(d)))
        lo, hi = np.quantile(d[draw].mean(axis=1), [0.025, 0.975])
        loo = (d.sum() - d) / (len(d) - 1)
        base = group.esn.mean()
        primary.append(dict(snr_db=snr, label_set=labels, n_seeds=len(d), mse_esn=base,
                            mse_piesn=group.piesn.mean(), mean_delta=d.mean(), median_delta=np.median(d),
                            relative_delta_pct=100*d.mean()/base, ci95_low=lo, ci95_high=hi,
                            wins=int((d < 0).sum()), ties=int((d == 0).sum()), losses=int((d > 0).sum()),
                            largest_abs_delta_seed=int(group.iloc[np.abs(d).argmax()].train_seed),
                            leave_one_out_min=loo.min(), leave_one_out_max=loo.max(), p_raw=paired_p(d)))
    primary = pd.DataFrame(primary)
    if len(primary) != 4:
        raise ValueError("Önceden belirlenen dört karşılaştırma tamamlanmadı.")
    primary["p_holm"] = holm(primary.p_raw)
    primary["karar"] = np.select(
        [(primary.p_holm < ALPHA) & (primary.mean_delta < 0),
         (primary.p_holm < ALPHA) & (primary.mean_delta > 0)],
        ["PI-ESN daha düşük MSE_x", "ESN daha düşük MSE_x"], default="Fark gösterilemedi")
    if args.smoke:
        primary["karar"] = "Yalnızca yazılım denetimi"
    return wide, primary


def experiment():
    config = dict(mode="smoke" if args.smoke else "full", seeds=TRAIN_SEEDS, snr_db=SNR_DB,
                  channel=CHANNEL, n_taps=N_TAPS, beta=BETA, dt=demo.DT, decimation=DECIM,
                  effective_dt=DT_EFF, train_config=TC, epochs_pre=EPOCHS_PRE, epochs_fine=EPOCHS_FINE,
                  n_reservoir=N_RESERVOIR, label_sets=LABEL_SETS, pilot_bits=PILOT_BITS,
                  val_bits=VALIDATION_BITS, clean_val_x_used=VALIDATION_BITS * BETA - WASHOUT,
                  test_bits_per_trajectory=TEST_BITS, trajectories_per_seed=TEST_TRAJECTORIES_PER_SEED,
                  ridge_grid=RIDGE_GRID, weight_grid=WEIGHT_GRID, wiener_taps_grid=WIENER_TAPS_GRID,
                  loss_seam_guard=channel.MAX_DELAY, script_sha256_lf=script_hash,
                  embedded_source_sha256=source_hash, python=platform.python_version(),
                  numpy=np.__version__, pandas=pd.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, device=str(device),
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    encoded = json.dumps(config, ensure_ascii=False, sort_keys=True, indent=2)
    tag = sha256(encoded.encode()).hexdigest()[:12]
    work = ROOT / f"{config['mode']}_{tag}"
    work.mkdir(parents=True, exist_ok=True)
    (work / "ayarlar.json").write_text(encoded, encoding="utf-8")
    (work / "protokol.txt").write_text(RULES, encoding="utf-8")
    print(f"{config['mode']} | {device} | {work}", flush=True)
    print(f"{len(TRAIN_SEEDS)} tohum, {N_CANDIDATES} aday/koşul; seçim ölçütü doğrulama MSE_x.", flush=True)
    frames, pending = {}, []
    for seed in TRAIN_SEEDS:
        path = work / f"tohum_{seed}.zip"
        if path.exists():
            try:
                with ZipFile(path) as checkpoint:
                    pair = tuple(pd.read_csv(checkpoint.open(name), float_precision="round_trip")
                                 for name in ["aday.csv", "test.csv"])
                validate_seed(seed, *pair)
                frames[seed] = pair
                continue
            except (ValueError, OSError, KeyError, BadZipFile, EOFError) as err:
                print(f"Tohum {seed} yeniden hesaplanacak ({err}).", flush=True)
        pending.append(seed)
    print(f"Tamamlanan {len(frames)}, hesaplanacak {len(pending)}.", flush=True)
    if pending:
        n_rows = 2 + TEST_TRAJECTORIES_PER_SEED
        probe = simulate_carriers(pending[:1], n_rows, 20)[0]
        expected = chua.simulate_batch(n_steps=20*DECIM, batch=n_rows, dt=demo.DT, p=params,
                     seed=seeding.aux_seq(pending[0], "sparse.carriers"), record_every=DECIM)
        np.testing.assert_allclose(probe, expected, rtol=0, atol=1e-12)
        n_chips = max(PILOT_BITS, VALIDATION_BITS, TEST_BITS) * BETA
        print(f"Chua yörüngeleri üretiliyor ({n_chips * DECIM:,} RK4 adımı).", flush=True)
        carriers = simulate_carriers(pending, n_rows, n_chips)
        for i, seed in enumerate(pending):
            started = perf_counter()
            pair = run_seed(seed, carriers[i])
            validate_seed(seed, *pair)
            path = work / f"tohum_{seed}.zip"
            tmp = path.with_suffix(".tmp")
            with ZipFile(tmp, "w", ZIP_DEFLATED) as checkpoint:
                for name, table in zip(["aday.csv", "test.csv"], pair):
                    checkpoint.writestr(name, table.to_csv(index=False))
            tmp.replace(path)
            frames[seed] = pair
            print(f"{len(frames)}/{len(TRAIN_SEEDS)} | tohum {seed} kaydedildi | "
                  f"{(perf_counter()-started)/60:.1f} dk", flush=True)
        del carriers
    candidates, trials = [pd.concat([frames[s][j] for s in TRAIN_SEEDS], ignore_index=True)
                          for j in (0, 1)]
    keys = [*SEED_CELL, "selection", "arm", "candidate"]
    per_seed = trials.groupby(keys, as_index=False).agg(
        trajectories=("trajectory", "nunique"), n_x=("n_x", "sum"), errors=("errors", "sum"),
        bits=("bits", "sum"), est_mse_x=("est_mse_x", "mean"), corr_x=("corr_x", "mean"),
        est_mse_y=("est_mse_y", "mean"), est_mse_z=("est_mse_z", "mean"))
    per_seed["ber"] = per_seed.errors / per_seed.bits
    per_seed = per_seed.merge(candidates, on=CANDIDATE_KEY, validate="many_to_one")
    wide, primary = paired_tables(per_seed)
    summary = per_seed.groupby([*CELL, "selection", "arm"], as_index=False).agg(
        n_seeds=("train_seed", "nunique"), n_labels=("n_labels", "first"),
        test_mse_x=("est_mse_x", "mean"), sd_mse_x=("est_mse_x", "std"),
        test_corr_x=("corr_x", "mean"), test_mse_y=("est_mse_y", "mean"),
        test_mse_z=("est_mse_z", "mean"), val_mse_x=("val_mse_x", "mean"),
        errors=("errors", "sum"), bits=("bits", "sum"), ber=("ber", "mean"))
    matched = per_seed.pivot(index=[*SEED_CELL, "arm"], columns="selection",
                             values=["candidate", "est_mse_x", "ber"])
    matched.columns = ["_".join(key) for key in matched.columns]
    matched = matched.reset_index()
    matched["delta_test_mse_x"] = matched.est_mse_x_mse_x - matched.est_mse_x_ber
    matched["delta_test_ber"] = matched.ber_mse_x - matched.ber_ber
    settings = candidates.groupby([*CELL, "arm", "candidate", "ridge", "weight", "n_taps"],
                                  as_index=False, dropna=False).agg(
        val_mse_x=("val_mse_x", "mean"), times_chosen_mse=("selected_mse_x", "sum"),
        times_chosen_ber=("selected_ber", "sum"))
    outputs = {"dogrulama_adaylari.csv": candidates, "test_yorungeleri.csv": trials,
               "tohum_sonuclari.csv": per_seed, "ozet.csv": summary, "eslesmis_mse_x.csv": wide,
               "birincil_karar.csv": primary, "secim_olcutu_etkisi.csv": matched,
               "ayar_duyarliligi.csv": settings}
    archive = work / ("DENEME_smoke.zip" if args.smoke else "IP2_MSE_x_sonuclari.zip")
    tmp = archive.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED) as zf:
        for name, frame in outputs.items():
            zf.writestr(name, frame.to_csv(index=False))
        for name in ["ayarlar.json", "protokol.txt"]:
            zf.write(work / name, name)
        zf.write(script_path, "IP2_tasiyici_mse_x.py")
    tmp.replace(archive)
    print(primary.to_string(index=False), flush=True)
    print(f"Sonuç ZIP dosyası: {archive.resolve()}", flush=True)
    return archive


if __name__ == "__main__":
    RESULT_ZIP = experiment()

# === IP2 SOURCE ZIP ===
#UEsDBBQAAAAIAAB4eV1kd3Vo4g8AAPgkAAAHAAAAY2h1YS5webVZf3PbNtL+X58C55leKYeiSEmWbeXUudRxWk8SJ2e76d14UhkS
#IYs1f5UgbSt177PfswuQolxf0r7zXmYiiyCwAHaf3X12tbOzc7Sq5NdaLKJiUUXlRIRRolIdZWmstBZhVs1j1dOLIotj8e7lsXgm
#ltG9Cnu6VLk4ez0SUVqq60KWWeF1OkcyzdJoIeNHcpZZkQjnrSx1lWRl5graVvxVvM6SqshEcHiwR3NEuVKdFHNlHH2SJVY/55lu
#PfGvopFBi8Z2UaSF+qXiBbxVd9LpCPwL7/thKaZCxvlKil3hrEVP3OP/0rnvds2UtZlCo2vc7pMZ/WRGe3NV0sK1kUfLMJoEu/eY
#6nt7u07iY2ESdHedh/tnwQMeHu57wUMXs508Ugt1F2nVi6NUycLcOoyyUHU7nZdqKau4FLksZKJKVeiJOeg02PPGrqCtp4MDVyT+
#tHfQ38eXYNrb6+974n2R3apUpgvldnQpSxWKvFAL7BSvsW4hK62EFD9XxVrcRbCc1Deskl0IIzlCFkq8VmmqwjWs7wSHh4OuyPKe
#THJRqEb9QsdZrrSg/YVMQ0H7u6yL43++OLoQTpWWUSwG/mDcC/yev08mxKYK8ousSkMcDbbqBV4wGoq+6PnefjBycbhA9UYsqFAx
#9rpVUMxyiXW4lVgWWUKSxPvsZXR6KrQqqxw3i7M7PkbzfpEleZaqtGRRpQRaXXG3ihYrcSc19InLhGueVpGaLMiEupcLUn1UdD1x
#+u7imKFHMtKsNFdfAPIRIXgidJYofFTFArpIYS2W8e6Hi+MzoyGo1RPf06WBh0ibw2DKyekpTVHXcIZSACIP4m8i6HpsCoPKqSBz
#w0zlCktkaQXS0SCJpSxlEsGw1lWzu1SUFfwtkjFvpO+UymFExiprZrBHSt8LuqwslvoCl7nOstAV57JSBTzpX1lxo9j01qK5J0YD
#rAF4njP6cLbBgdBRqeHlOgqVoK/bMWGOHcx1ttUKwYziwUHX3M0xGCYAdeli2AWHwcnY0XzPD/iwUcpnufj+5Hzbp+EQa/F6lWlg
#P5KpK/4lr6vFKsKXTK8ihAdZh4c5PEo4J0dvzlgWwLnXFS9y3O+VN3RUV/R6AqAR2ZIPjf860l+L8i6D0QvSfQ5vrHG0iEplLMru
#6wx8HzeogWQDpyfOM37OMwREuh9wxAOFyjOoMCvgaCwlSuG7dC3XWmdzAt7AYB0Swgg+XcYGvbgStE5mNS7xtfZY2o9k3DSz6BRK
#kw9EGgJJBNkL0ZHAQkH53dnJdyenkwbrtF/fhNb+o8A6j5YQaNSfyFxABjAm2actcv8N5LrYuEG7uYZRGOwrr+GLpAagMio0/uY5
#oiCFLYOYkxRZRIZWTdfIGHTmD8dnJ69Ojl+KtEoUnxsqqDV1i5FlZM+FydJsjmsLhz51nz5nsiwLIDErZkaul69d0Xq/wMXxIWkS
#JJpgh0ldo9TvNyrTq6woRVGlZPg6yLkW6BzKbYzsThhT2PdnRTuvrbFNdkToAXwpXxJwhr4vfPynJKrbPuAPhDPGi1JWXXEtb42Z
#nGe+NxrtHwxcip++P/aH+Dbygr394bArAFZawDp6LfNYpj3j200ONm7gBf54sC+c1r0Va4K186RK+vFa5lWa3XoLfWuVc7GxdKHq
#gG0jVaJkKmKZzEM5C/hKo2EwPhyJZ/0e388fj3wTbOyhHQA2DWURClUUWYGIhbgCxjAeiXmdP2qVRgpOqSR8MptrVdyq0GRlaDQw
#CmU1LEuSDZzpiKIuQ0em1/wdQTClWOwCn1F63XjCJlXLVMbrMlqIZZ1svlWpKssoFf84wwXLVRaSDqGtNhhJhyyp1tgsz7JYhaQ4
#V1wgAQczcrfZh9ai2XmVJLJYe3m4tNp9Af8nZy9V23EXssDtC8TipIptZs7pQsND7+Ar5NXh2Bt8ZQOacQnyJkxjv0RgyyrSis1E
#SBZWUgsAexaToADgbEiLF1bU7wM+xzccCQpCKLWkZShgByYtw7GIFcALaAvScmzkGAEm6sH88B1o+S5Kw+xOU5YhR2gI0HAPt8Lf
#wz2eb8jQvhf08DEQfYPoA2/cGwJWLqcYWCjAwMA7rDVhozHOaEI5jn23WvObH98b9tGwr14S6USWmMX5VKxAHxAMFyu1uGlHKBxS
#wfBrI5sDHAsC0zWSvz0+AxP+IUXsnRinQJCIae+XJ2+PT89P3p2+OT4/90A5p+LD7Cjof5u74J78MOCHT3g42z2ZvcETXb9DuJ6K
#su+c7R6BqDkYntroMwfDuTH3vM3iEkEXprsKyysOjxxiEIXIM0wwRoLVapGloX4u7rEv7UZskN6RAN0HAODV2hM/wP0svd4i5Z2a
#ueC4R4Fbc4WznwY4Xf8NMVa+wHeSbZcE5mluzCTs8HdzBmsEElrwgIWoYZzWgBvGDJ1e2WQ7a1ifBnKvOKMWpTZEh5IVSaO8S4NS
#zKsoDjl7IrUCDJ0jOhAiRvoKhciAGdgYD6AsPg2KhwfBA11XvKG3ByL53hVn9NXbP9wXN9kq6ZRFlCA/uXQdFArj4Z53IKpzl+6F
#5+HhvjfiZ7ZVID6wq+BgJmpQfi6REzp1hrDRSOSrtWafr9kPkS9jGV5ujeeJd5RtgAvQTUIFkzWf9uRQXDQ8mEEPxZRVkZoovV2b
#caSQ98QW0jLrSEA+QhFAEYj2g/5wUHqcCLjjSNzQ+745zP7IG9L7PmcxQ8jTZXRdFYjNNmjNQlQmiQlaUzH2hUN5kjehBDGmSzwX
#UN/+lujRaNxI7vCpN2IADpiPGKTYrj8CH2G0w3zeVg5MA5kCum0K2G0QrXRTeBDXgpHOGB5ug/Kgf9RgPOi/oSk6Y2rFtZe4laDi
#gJdmP+JQIe/Ys112afZgODM4IpUO29pHTe1SzFVEd+ZMO5vjbLBAeRUAec5RhrWx5ZBCzlEQEvQ14jPFq0y0fKSzs7PT4cJgNltW
#wIGazUSUkH/gbHXBozt2CAfJwbjg9LlZFcpSLmKpNYHWzGmGOp3O35sHB9M/qXR6UVSocHmIPfg9BVk94TjJWp1QdpWlLX54nBS8
#GUZoNzwh8TeDvQPkhH0zHLSG93i40wnV0tAYDhjO/QQ38IhcFBJhLp+0zoIa4JvW24mtRMlHUAchYu0KW+JT2wAjVObTiy49Y6Gc
#a4dmBJ4PWaIZ6fFIt32aYqUdRsqfPU8dnqcGaJee57nC/+i2H4Ptx8FHQ4kot7RVge1sv4Pe4LC/64jc1/2QJ5ohpOTca3ohLV3h
#yNh9ceNchtgjxHHDTzgRhZNpL6jVUNyMZpSInlJDWFpL/hGN3AT1vRqlNje7GfzuXWNB8OtdLN7MHX5p7mAzd/TUXDNr2Myy+qhf
#O3jfF2MCB5SMYz8TAxZbfxniy82oURDodFjJeAZNoGhZwG0LGTv6j6mKMnHz4HRZczzPKA3ef/b23KTSeiMKoVIcvTl+gRB54QqU
#EZvKxXLA0BIdIhOG29omhTI5A+QgujWtm1LeqJQqnKPj04uzF29AdV69Oj47Pj06PjckaE4lmkwNePCdQjn44gL1guaiu7Jkg6qh
#CFRRlXVZJk64oH4Hnf40QJnle8jI0rAuWzjBsoEHBorFvjdAfTby/LF5ooTTqvw2mkYA3VR8VNQoTSye9BBRsBUx1SHIvdz0sM26
#q6310x1rqZ0rc4tN5+ctafb8Hz+8ODuuuQxHeSR1ZKwS1ow85RlydSvjCq/xCmnTo2DNdBk3o7Ci2foOJYZynaspW9Y6K1kA0xx9
#OZh8hNPqy0lv8LEL6DkDhvIWOHklBS/9S1E6jmOW91rgvgwmPYooOUC0uysGXU9XiRN0PUpAQNZ/wSsSz2ewqqs5F7oTIhgU8scG
#TU/8+5OwPm9rtGnJvDs97p1fHL/vvX3xvjnphFidnv168yz4DVdGJf5T4ujZjWth1E+6NKOPr6B6cBck1ILYDPhWxRinrhZo14/k
#A/WVTHuOdEAIBb00qcxU+nKxqFBNr02B30+IRK0MxtlXLCZyIqa5XAByriEWFEXWBkpLWTRtz/XGeyFg40Pc4S24Lm6Kk4bDmQZC
#4O2p3rDVaYBXsDMnxh5CXgP08FD2G1KkBbbRTtOYNWVhpOt631CFTRuAY0NWEOuke1GtaVs1qXV8djFajfMjwth9/wzoo+VG/X8T
#waTBEvxWK/GBnOmYegnOcqeZmFS43FyJb4jZiWvUOr/W737bMXJN6J6yDwUfvUWWrx3zZkXFFsXzeknTdphRfCioueDU77qbA9US
#t9OfK1aPs8Zjx2RHZH+mBV1G5ecdcsZ1qtml5XrpbON57qYnws/sT6egiJNarVQCUuL6Rvjdz6oVcxqFCt/qMyxrTZKoWW0gn9oC
#m24MBj4rul7IXZtmVct89XZ24m+u+LWZRwcw+qjbG862BhrV2Jbz5xPpozB177dDnHhg5WEJ/XmsXKKwvu8/SWKA9ZO6LbgpcvUa
#B00YVbUOHNPKonQoi5BSktxsQ4UOSTtTprBDSKgvy+ncHBKp59LSyI8GTbZvXDvcNnAaxLTu09j0nn7aaCHG6MQ6LLvrpe8h93JD
#Bh8ft/2q5db3/rZft52N3JtWeHolcyX+guw2dD8PRxyCAbKSCNNmGa2p/XwjrQ1QvKITxTH5XaSXyPmAi3G4P7Yd8GhWtTeqt3gU
#HTba/HJ4IDPY+JBVpdGcSvJy7bQN/ERkpD2jzZ528p/b0e56GX2sy452oMKbRw42m1PP7JGb8dj/h8vV51YqnIgd8qsH0gbuF2aJ
#d47hc/VLRalnR3BoeNILnxZ6789+jko4WPt8IPSFApMLZ5xHG8ryZUe+4ktTMypUucIHFrJjt9vXZBzqOMaxioVza4Y/2T42Mw7m
#ytyG5JYM9RqI5Nxhie3U6Ee/M1CLFan3/bpcZWkPXCRvpK3o1xVoKkrJ8e2PMRwX7qKwXCGZn7ROS1iOqNmcpWFkOk8gpIYBFPKO
#OYvRGIci+1MQTqvrRivYC9MQcwFqD4MSldQZydIyQ4hiYVUKBfOvvvS7NS+0DHm709z8iFO39FdqY18b/a4IGqbVma6pBXwtrjYA
#sax9VqTXV0THVF7q5/aHSupAJ/UPxytZpNSNyU2Tg6VClrfR8kyrXxy66ozeda/c+ji1FVLU2Ubx5i6J1Kbjzr9gKFUfuA2v6c2V
#uOEfb7l7bKjbTY8IpnFM/pkJb+7MD8PRov2bxbKCkuCROYIEk7nLiSsmk5uP4hp8VZtuK0UQkitWWRzWPUZeyUB4Iomw8VwQwCiu
#3RoEpH3s7ibB/J+TiYHIl/ibmfUEeeMXrXDePt4XpW5NfkJ4+329ByBkIvHvoeUwIgzzJ1/4owmRJl8a8gCy94y28Ko0osLS6TXR
#yRWtrxrBYlpbaNj9X6Yau0nP6TUgeAIF/8MsBKtG4qtty06nbfpY5yrAPnp8Otbpf8tg/wFQSwMEFAAAAAgAAHh5XSJl1UmbFAAA
#ZjkAAAoAAABzZWVkaW5nLnB5tVtbc9tGln7Hr+hhHgRkSFgXxzVLj1KjyHTiHUdySXI8U6ks2ASbJCIQYNCAZTmT/77fOadxE0nZ
#yWb1EBNA9+lzv3YGg8FlZtRa29IUyhozV6OvlXlvintV6Gyer5UtC6PXKl+ocmWU+bAxRbI2WRl63lnWeVaJVfjHFIBxl5QrdXkx
#UQleLE0xVNPpTFsT0QnTqedPp+eXFy9fffvjoHk9+Gk6HaocRxfJXM9SI1Cm06LKos6xm3s1GgmcIPQmXVR/qXRWJuV9jSx2Elbz
#Qt9lalFghVZLk5lCl3mh7la5Nd50eg1Y1+aXymSxmU5pg1ZZPjc1FLuh7eACAOZ5CfJ0iW3ZJpRjwy4Av6EnmE7HY89T+NuzgL/9
#ZzRS/uEwUDv+zleVxsH6ZxMD4cRY5TvRmI3R5dAJ6i4BGncCbkrgjoaq2AFQdqnCq1/8p148VIfd9ZskzcsxnZxkSbZUs6S0Q/Vj
#Dja8fHX101AWgEmJNcMW2i4S8MfLRrpakvh0meQZS8TuQuOoi0ZpLGGB/25jwG8Z8i4wx10whbGmeJ8nkLhJlqvSqndRkg3VO+WD
#q/Eq/LZRiVYsDwCe9AHqeV5B4bOkTHSafBSiPh/a06GKi9iPVwHA2pUmk5mleXw7Wug5MRw0kvbFK51lJlXTeDVt4ExbOF91sXoP
#TOaCCQSX2XViLR5arTiWUzO9NsFQhWEou+kZKl19SNJEQ5vE3qFqU7yDov4yDcZsB3Ozzltp7/uzJYxCpzl5FaNtVRgSO4RHIC43
#ZZVpZfV6k8IrfBLYDPYGfPQG+zekcj8nZUnuBGcwwI7jsp+ERhzNs0VSrIVNC70GzWRVU/55L+4p8LxzMH5Jgui5LTqxMIu8MCyZ
#JXaKARKx4iysafgHJ5HD3p+rW2M2BCsp1SL5AF7DDot8XsXYr9PU7VyH6huBfXx4/Gx0dDQ6PgLg9J4+ej0nUBPvNIeUZZGnaX6H
#hx7Cz3mZ2A5BYXtptrd2EUMFxD/Se0Cdj2I4wHntvi3AHh1Gh4eH6q/Oi8CJE5zp9K/qK7wHc+hxnsxhlKVaw42L+044TsznOMyC
#CaE6E98KLzurkrTElgKEgUw+H6iqjS5Xwwd+ufWaQ/HH0a25P6WVcLOhyqo1wsLcLJLMELK8hHCynt5sTMZGRbTFqyQlsubmgypz
#frUBE7PyoNlGkCkSWfoMNBPrgYOjZI5VSaxT2gcJA5KDyfTMaqfMMggZkg/cWrZS7PB88lv2Cf2XqSGWAPN4ZeJbHFUGYFDDLAJK
#JAJfaLmek6bM7j2GzQqVqbyYQ/1haFkTtTLSSfCCyLbQILXK72AnGSw7maXYZ+EHCyNgyPGI1iVwtZp0oiJ3gMgJI1M/59gxU3d5
#cQuYreIsAABSYew8ZoYoJOmR6H+oriVvSIAEOAwt/dfkBSK3ww/7q/WMTJl1XKQEVXlhbLLMwJA8ic0Y9rpegwQX32UL4MVFbq26
#vrhSPiHl/GTgjf4vf95FLhzs8A46kRXRfEYKQSfVBslG93AxmVjtssv7jQnVO5gASSkzTchufEgdvYmKTQ5LI/Fq9c3kSsVV8Z5t
#nrw4LIIOvD77ftLGwkYW/FrCcW3nRV4tV81HTxwyTDrL4fhSCZrwmGJYJJHp1GEd6rslmQ2HZ7y+QGICrVmu9f8cB2TxbCT0rL5U
#H7vKLUJno2lYZGEspt6AxbXPJL/gMXqgHMcDvSEcGNS4SsuErX+LCuI3TOPdtxdMebPSi02aWuJcy2Pxi43rgxOAwqepCLDKyGAk
#nC00wNQSi0BAE8pP1UCc6wAe2ubOzIlv5IdC5b9lMANyJCR+uIaBx2bQYNYLwo6jhI1LYVrWifCeiGyFj56zyeZYZiztfiC8hEhf
#WFO24JhHxBV4NOi0LROEmNZ5OdOp2c+KZ+tMt0W+VgjEwner+3HtCcWHphpEETCxzpFY56i2zve6SDRhB/5VMfEzVDcwjXmyqP3G
#zJR3xsBi7vIHaJAYWf2VD42g7w6V+qsnQg4IGwo1FNFzkqqrOrSqz2GLAGOFZ0+Uy61IFMxP7TW2RsDsGg56JeqVAzJhcif2q2vN
#oo8bnVDUBe2IHInNM8SY1h+R5pHqoFwJ1SuEt9wInrNEk9WSF86WsAsmeaxYaRoWIGNolIRQYuHpDFpL23EqdCRB9mJ6NU2mOnpY
#q9CGnSxhHZIMgXxCzLLOd1BQ4EC2yYuSnT/r4g45EEUXlzde7wxO4HghE5CTVwvVOWVXc9FMqgSRkjpPRVEP6mVLj7Ar+bCryZvJ
#2Q2ZJz1VSKYJHjBKoVySUQsBVlXWdGn0XI6FNFaiySbPUylPiwJqE0MhhIxWF7bUzKtlCsVm9b/nuNg9h7IVSupYFOA6l7mlywsM
#IMfl2Bs4J8+MqGFCbJ0DOUjN8tauODzYAMuJsjp0euIKaoax+tam7hJojrDEqlFjZX2X4PnsdqGmYAtQCNpskba2Ft51d34vzHrO
#kIPnag//mxwXTjB5j8NYD/N+I2HICSJxogJeRYlaEpU5GEeWU3EZLWbjDgkHFP2xe426yq5dQMUR75EJ7I/s3rWkUTj61ogqvbp4
#8/bmukmzkfUgC59OTUZdhWjenoGg1OzywM9ytTZwk+7odQ/CGBCkwAMzOkCwPtLpMufd1r8pKkOh0kftbA2nBbDPfCPOKctVb6dK
#yI7auhh144rDk6aQkSxKEObZJMWC9B7a3t8cVy8uLhgwVaO6KnNUV9gxVDcvT44pMjTCj6tvXp9de5TIIe+jzC3JKPmjRsxb+hS9
#u7z65/Wbs/NJJJ0ZynjuVgl0WvZy1YtIujLsojygOE/ZccaFpL0I5Suxfe4FUVTi1Wwta/BRloNkuBxK5CXKeeQUz9++OOM0M+BY
#oZaVhjKWhncMWHWpIhm6FFPqAPpJxcoduSig49l8UfIDrDW+pU5WG/gos01LO2Cv7GLH+Zu36vRUffvmLRwJ/IYopIdnwpdjDoRB
#Qn/CCMLVUDS35CxzmASZRethkCJTnApRunR0LBIXC1VDnYN03bp8iRAkr+H6OYwcpenJAqYfeoPBwGOriqJFVaKKjiLHOVAK3Flf
#rOe5d7mtf9n75udH5O4CZK5xHoVtU/O/fdXAkCIK7jDbeN71ZPIiuj7/boLci7IhKrCdixlRK2z0/gj2+oW6+W7S6x66TAI6dquX
#nF0yuS7mpbpRj7uCSnmoOWJdCEAPunw72oOSfySUYKSVaXsANi6SDWfJmuItYJFsHVF9sMqnJkZUmg9ltEk2BuWQQf01rFsVESUS
#MUfYeQQfiG8B4UbFV+KSLMrfOX8Q0bX9RGBGPRwwwVWWja7CAyJaIhQClvQuafESrpMbqIh3Cew79F5MXp69fX0TfXN2PYlIAmD9
#02NiMxWPoxQnpnU/FnWVd31zNTn7Prq5OvvvyfnN5dW/sf6wfuvC66k6qt+cvf0XHo8BDvwY1clyW6b54G6BHEM8UitKFNne9dtv
#ojevXl/eyBF4uplcO+h4uJpcT65+uEReSwfIm7MXl29pxQk/n393dnExeU0U8fMPZ69fvTi7eXV5gVdfEY09P8OCrp2N2nI2Q5WE
#yMNdJrFICoRLMlGAgfAQ5RrsixzB0z5nd5RwtDe6SFnPNzB2cu3KF2WRgr5xVoCV1KtNxuUIVSnb7ehaESWDr5LSHFjOS+lFEHp7
#PCzZ1fjp4X89G/9t4OU2NNn7pECyDExdbeIP9mwdDNWeL0jYPexWUVzNddR0KKHOWX7nB+QTZ0iWxtwsY9cGNOAzQqHZhkuDY/nD
#gPqDX0Cnc9LpajPs2JWZj5XrX5Avu7cCa7SAaxDQxf24acgVBh4s44OlSVo74AvKGZh9HFkJ5zCxXbT9QDqo5kNsNqWa8D9wfVvA
#XyLXNB67JITgOvIYqUZ4mkCJXuZ8kCuwmtADaZFTwDEIrbV6AZZb51QTeWWK1FkjK66DXkc7pfzIOBcmdePgHU0ufoAp30RnN9Gr
#799cXpFFEOl7BNSIjzpC7Pg6AwOOaKgamHYkrYmlzpB+0B/zic8Q1iakH1EQUBRj0e1eDoi82jX7gqDDW0pi1A2S1Qkl1v6i9cec
#zYM/Un64Kc8Sp/zaLPlL8dsgaHDNyi4lf1eHD4/5gdz6/nO+huN5eEIN3+lA/wzHSurStG/Hisn9krwa/2am7p7lCIKIxJSRdD+Q
#35kShClpFJt+bzq0b+ATUlTv4LtnhLRb+N3GZ1khbSTB+ZuAndKGVZs8dU02IfOA7E+SWqPV41gNMNUzk0alXvr8a0yRo6+RoO66
#ZFtzCiEdLTYs3oNCqFcBUQzfmjwwKB5SoKC8Oh+dHIvjWWm78gM+ln9zBxRppk5LV+44X/+Qy5QGhXERnxz72CvYB/C2lFD6g6pc
#jP42YLbVnSDQCCNt6HX0s4sSoSATGu9h5BZHqN+djTKzRMYGv/HsZERlXc2gRZ1gtmOjEElgpVNnnVznMyxOPqY0j6EspldEZPJ+
#S79IQfAhdDkK5ElVLA2P5sT+U5BQYc2zp8GPhz+pr1k55IV/1CgSnj9J9ZA7baxk4Nyzk09xoasfNC2AhU8JwlQ6dp3mBhPG7UEG
#BVEWmocgnO2VqN6cA5JES8LLGCgMUXTxsOmJSnFsfC/57VidHLd8ShasWkfq76fiPHB6QA/PTh73TolrZ5BjAvuPwpBOFOeEbzv8
#0h+Uw7OnatSixkKhHPLP+gOwrcnfWDLb0g04dFMuNW2wrbsAalkk8z8ZMYDbNbJERUFJg0wtbTVjz0vWjxBOs4tCUM6oYHENjQxO
#AdBQJFvUg5IWPkyALU0/eMKJf3fPMIecv68gsGKD6nRtuOhxo0zsaoaV9EDTSk4om4llb/YIQDJyDNUFUSINyTnnU7olRbpb8HUL
#bttJagG0Dmw9ZhEbdZParTBHXGKP+bsi3s4wMFRtFTHsBAMnmy+lTGjRKbLlH0Kn8YPj3ZHSpcYMf4tsOaLGpotOLzV4DJ3HXVlr
#0OITP4GBADtl23XIdCbNWwjJt92R9aY/7ZbQKlbQG2q/PPv+1et/u04qN+98JOV25bLydozsbnHYoWrHws1I2HJk6ussX6dxFwqo
#eyA1LqpF7vHXuqrvQDXoNemi3x7sDKZDdSYhjekl91Jxc/uD5klwmsCrd5aPVbxY9lsBp539wktyDtITkLrc1bUyGLf1dDlUJ0du
#UCZjHYbDDQVXx1D56XIYoX4pLey6NbOVXmxpF+Q4cJL8Vf79beAU4eSoVoNGEvc7DPdzctLrTreFHNU0XlU6tAlqX4owM13GSE9j
#6r+KD6eQS8HHXVpgOHJziNv4nXtFVBJwWTICA+YJS1fc2HYGu9tHtB0JovcfTa8Jqph/NNkpd0k9fqWu+Ewix7bpArDuXT97MOIb
#9lWri4EbD4Vy80quh+mY8kKq3RlrGpW/vJpcf9dp3jxpOzZNciI9fYZDfBSVoYmUc88uCeE8AIe3EGTa53PjFRDMnGGsdEGRSEb6
#u2fpw85EsBFKqtezuQ6UpWaxyE3bW6WXOskQPnIJ1NSW6g6jZW49pDsEc5mp+64HO89jMBV7wCTHb/63r4NOysRMeRa7p9o02iBh
#49I1inwy9E7F2K1d6FP44Lpbpxrkz/U0r1cP7sm6nHbuKAg7oCj1alAl06Jv8MdIFT7Pth5qd5+KRsWlvTbcokSO6uDA0uRwxax6
#NNo5cbxhBegOkKUQcNc9OPsEmOY6HMNkJz76uoHTu3AnX5Gm/lP5TeOT7/dFhYkNTKlj25+Mu0wv8bbpCgYdgvlyy++i94YaZ3+A
#3D+IMXUuuwi3N+d+B9qff1zb6ewe2lw7cMuHzRsqCdoc4JO8ay+C7bpCOO1Cde2KpJ65NXD8xy9BoBJ/1Zn+Aax4lz/If9cK7lCM
#PLKLZ1Az6h8o6ZFul/cN25oMpXUx/VTJscXYLJxcX5znBVmwmZ9SfjDuzIMov6mDnhjA0HnaYYek+oacTT4iqRODkfSh7mOQI6dR
#b33lWEbuOxjT6x90uNG0zh8jmi+cfgbJtUnz+i7hghu/PqjrogcXWFtt4GyM7/FwGxW13dKwv3cXTna6iv308SCgbUwxh3ih3cqA
#OwGHadxKDtxhnfd722XkmZ1T/n8om2Uu3ZnIrv/cE5hX2yNrX16BX9TchY1yKkWsmidxWy18T40RlsgBXb9rJtvdiTbn83QHpNqf
#G1y5hGnHRNMPpi6H5uyIKnCdqTRfQmkQpandbk1rCW4ed4ckiO4get2XjKhXd2RqChsF+/NmIzVEnNIC/XEvpJ+kbQ72NIOaoRqM
#j+hHsCtduargXdZNwrIH7umvncMP9iw6+OkvxW/t9aFB77QdfwO6yVAPKnr9weeqytz0Cz6PZtYHjpoDpL0HTM7BoMec/jhGv9dJ
#SjLxg08Na/g7jze25h59ftV6ENIPkiXN/3lC00Crhy/NnMmU+yT7vNakeu1j7Br4W1O8YGsgRHcRhsQvLGIV7Y6SXNPfrkyaDh67
#xe704Z0QO5SxP49xT4+DdgT3+JUSHps5owi6u2YARuk+iSLLwn5T+FT19u3fNkPqu1rr4hZbZIi2zw6/kHsl9H/U9I6aVWVzuVNu
#Oldy4xoxcZHmusQmmcraDiwUJnTRwpVgiD9yU14tKhR/9TabN3cj6F6HXLojtMIG0jZROpTTQk21f1QuAKhL215WfHI9VDByqEVy
#RrRB+pBQzuoPVslyhUy23/vd5ThdJNz1acuTc34nw8TOzX930eVJc/1FLpTIhak2IhGM3lWapqBHBkQcr29hIFbm++6iPPDgHWdN
#vAan9nqLLh9+bVMVMtLIImqvzWCsOjdNWlMa7LOGwbgzRg5B+V67iZz++kHQgcuC7u/pg3zMqLYBNcbzKJBmVReA059W5/aD2KHQ
#26h8DqCejvdBzFJto+Z+WCStL0DqBF++GrAvVnahyfWBsVOMKHL3pqKoj7RulrgFTOtDwrBoNyVuE2wGzopV0cBi+U5B0NMkStQi
#apW2oJipoCfqfPUPH0AaxJtqm64oq9ZRueJrKgPOVB1MAtf51ujdb97/AlBLAwQUAAAACAAAeHldGePOtnYCAACmBAAAEAAAAERD
#U0svX19pbml0X18ucHl1U7Fu2zAQ3fUVB002ajkZOhRBUyC1nTY14hRy2gxFIZykc0yIIg2KTuv8jEfPXjp5k/JfPSqS7aQoAUHH
#4/HxvXek7/vDwXQMc4zJSHpa5wQLo63OtCx3PchQoYRcpyQlGQEPBCirbVJtYYEZWdH3vAtpXUW5cyVnXgBpUmRncDzqM55rsFhp
#xcAciKzGM9VWpdWWfzKvtk9rSOlF6cdR2GfUZI5KkTwCvrj7NHEIsdRZUJR/VLnLJeUkBZQbncFKS7mEEFeSxP38tRaHKYXK4mV6
#T7aFnU5CeB98gFF8MjmFtAZ9WjNwuavJMoSwTLw+u5Z1ApMwqKOGqKXfNha2ODC9ZqNUDfvt9jJ4B7wKmDmt7KNLD8IBp8sNGf4e
#nIDaXabZsCQ0kaGExAMZBv6Mhty6AG0sSswROtcXBypdx3UhpLYBVWsmnHPpnSBFpu2fdL47dMpmL5sFg/kS4WY4gjcHveH4LXzB
#RMcCFViMUTEMjMaXLV7RoBXqFdoomWuYWrQEE7K/tMmgM5pOaooz8cjYsZD3ggl+vQp4YX/B2IpMmNQJcMgLsSDnxAH+O3cxEb39
#hlYzNJoPHsdYrSWujokeudmMW+7ykTsgyg13zRnM8ptqtnhIlhIrtOKbi6ty91ju+p7v+97M6ByiaLa0S0NRBCJf8Ga2UGlWzxsK
#z2tyumijYsXZaHwzjIZXIZzzSn+Bdt5PhVGYU+d/c4wL9+/weULyad1u1xMz2CPxmcDsGb6uP/OcwnbWF6ogYzunvf2GLrOIUErm
#fQ4/6mq/eXF+73nqnnUb86XZh4Vqw9cX9SjfPLM20zaznf+zpX1EPP/p/QVQSwMEFAAAAAgAAHh5XVbf106nDAAA5CAAAA8AAABE
#Q1NLL2NoYW5uZWwucHm9WW1v28gR/s5fsVVQlPRJsp1Dr6gMHeDm7YxenCIxmh4MQ1qRK2lhiuRxSSvKtf3tfWZm+SLLyqUvqD/I
#NrU7OzvzzDMvHAwGL9Y6y0yqNnliUjdRlx/fXCudJUorZzdFatSmTitb6Gqtwvd6lxq7Wo8qXURqoZ1Z0NJYZIyD4E85luWFKXVl
#VJ6pam1UaXQ6etBpbbAyzyqb1Xnt1MsXH/6stvrBLPNyM1Yfrt8r61RiljYzSQARI6f5fO1EjK5srvKlunl/ef3h7dXNzauXUHGV
#6VQV+daUqsqVThKckuXWGf9wNAp06nJVZwn+a+8yVNu1KQ1LluU43MU6xXbIocdFaUZLndhsJaKC8PnZ8+9G52ej8+cXakF6035d
#8erOSiJumacpdiX8JcTgL5ZCB9t4HWS4tU7t524FHZTmzim91Tt2QWqWFayY7njJ1YerCCZ+LSvZX6pnfXVChrafyUzZiXJmo2Hr
#2AWjf/MnuNm7TiMe9jk5WaR5fO+VPTmZQDnxr3p99V6FWi3tJ1zIGai9DFq0bPQqs1WdwFy6wP0qODNL8o2yWWVWcAuuoncuYgCU
#epupgtyJRW5jncN9Arro2qSMIFfhZjBwqWzlYM4cIElqxkc2VqS9+QQBdmOwbK3LzMCoG31vAKRtHvTlOj4p9HccKpeVs2QxxJ0K
#o6tIxSZNASEEQ2HTvDrFXpvh7ntC2DupoYMS7IyNfYBQ3AVwsgsKhQSGGvqoqoyr9u9mKwEf8EQL+Ty6br4lybYk4zoITimosFKL
#81OCQbzObWwmQaDUiZrPBw73NclgPlf8A1GkHJtdLEtmY3TTfVSxRgwrbIH42uF4/3Wgjv0cqE8Wh1LCHyJ2RMyQHJfR2AW7J54i
#OqMZogpvM/4Sz3dfkNXAswKZOMUOkr0hbY5TDS1xoPDNstQbct9RceCXAcuAlVutxCjQDSa/HyAIvbEtOKUw+MgqsjiMLVYl7x3Y
#SRyA2Cg0syM5VWx3XBtv1JXJwKhNbCsdl0QTnjJ6Ue8mX/Bb38ybGspBbWYq3doQ4CkMWRKoOC4pMyTCGdO4fusZOqR8YWOLuCHu
#3Obl/RIceFzSwqz1g83rErR2kytXF0VeVmqREz973IrVLF03riRCamIX2L/lqFnpmQZOAKXkwXxOu2bdAgoAfHmKXboo0l3zAIlB
#ExxT3CjWmRyWZ7GRCMRHQHogExls9ZuQH0jFfe+O1TVbkyQ4jqjLHz9e/vRB9UASLEy1hd3kbtv8ET7CLhmVcCxFevKgoUyiFjtl
#dLxmVaOLgJM0nITVnlKhLdbXmV4uTVzJjib5NrgBLSP5rsbqo63WgVxneg0Kx53Ipzu1rLOYl4L/yjypY+PaVNi4k+xfwAULKxyM
#30HIBiKlxYAlcm00JOvuxQjEOrhEzIOjYN9Vq2pQGnExxRHQxRHkTulz5gE6691mXOzGwWAwCJYlEslstqyrujSzmQIICUTYkFcS
#FYF/lNWbYkflRFYEQfBMvTWbHJcGluiOnNqahI/gnIhlHa55LGHhX4g5G4/fXv5t9vLVj5c/DQVR3q8VOcJXMcTwMKMGfil82h3q
#G3XeBGYCabIccLrtqo0hsl5iRo4QivKINXx2fifRZ8VFP9eU7ivx+ruXryAK1rZJrdPf4WijN2pV6zKR2I9ZifDFu+vXV29uB8V6
#52a0ZsZrBndwHswHGRlHihqp84naWqpu5MFUfStpT5crw2QCgyDvxsYkTj2HZdQ///iH35JxOSIgKuw5tDtrtrTlbMOegEvBrZ1l
#puo7+AkVISqiVRZKrTeB98ZZokvEfJOvJwrA1NWQEMjfi7fGb5g3Aalhx0FA2YwLMb9J/V1RCOAw+hWp0fe9A4RPgbLLJKG6DbT9
#RtcIVzjCk2el5qLEXDI03EgEMW/PmasQV9DAvUjjeOLSlEhMLjWnSsaky0jKl6748h/O+UDs1b4sTARxJRv+Cl6+lYAkKVRrc6Ft
#OdiB4kYxJJyaqqk8dlVJ21BcwZ96WVEalNio8nxMgUd7oL7cEvZjc4Yw3sboxlsoGdXzCIXdsjM8IZZNjtRm/K72y4jFYjngp8JO
#/PfqLOqyGxI0tv6VeopXZZmX4XIACbACMbdsYJgvDG0cqhWE/dIK+8dATiG/IaOjcIP252fjM9I2FG8iVdATWciubu/ZKXXaE9Et
#xBLgcCwFfgghQ0KU+7mEcTpB5A1U/1Ox05hTr5xWGjBZ1rQ234hQHwhPpLVQInJC3PRVEfC4xtCfZhy9LAHK98gsMTE9l0CZgul+
#fyxAXkriPKTRfgaaqLkoO5emoekGEuuQmOJKfP+YYolgWyWH3jwgVk2VMPIK9W6boiYwgfEKEL6Ur/P1nEIsNdkKQdRKYMINPxvU
#UHR2nXHd6zuQccBbX1CTUdaSC8MuU3GuOUiINiMIcMxJkY+UQfATkFU4spOACERuS7hR6HJhk27tIjWRlMSgRQDYIW/5SlqUp0Io
#L2PpUs8k2yQW+aMaSYtOqozy5QjwWaMQowqKCokUPaXUdFDdIRlfqLYrEx3abo28UdpFTcmLKR8sgoYKzkWCaZptrxLgAYH50oI0
#OKWwlhcMXn81SZyhljlAOzOgJi4ZeeppmxJuR+A0FGU55cFPrVp0k+ii62ZIdr+HzllQjRvh7wpqEvJXu4byNJTTK9OWuisq8WGY
#cynW6ex24sCSDjhSzSkLzdmhjtVDHb+g+YSU42hME17rxk1QdH6jhEkkAHeGRA7SthFZQgiAEe7Bs+EGCRbuRlMdm+lrDZBHUU/s
#7dkdxaVSz3BfhwLoK+AA0BP6RQLLeva08zuADBs3kl+Hh2jYR0IgtLJyngmb6jzk+cr0nBixd78IzVQoAsC/PhCb7JI1QrzFbke8
#HR93+0IkhUlpwmefyPb+c/512rExftebkJ/6PAVT9CBE1vIwAuvxF/phxdhhsWvxKnPJIw+2sE7QyRB6PtsilLsNWY9eNlvfJnfq
#G6jXp/91U/q07cqTBdC6/+8xcn6BmsXPaOAfpHLi5n714ZuFxzRKFCqJA2SYxdyUg3bAqF6XqAkv3xNIbCAkV1lDHvQttd5ikJL6
#hFVpE2l2Km3Tpv5e1mlKQfSQp7WEnKPEEKNGNEnUVhzePLilrH0wXhfYYsgN83RAogbR7aSn6J0352HP+KRZ/6859bgcUaJT7CuL
#VYIMzW/X1PX0x6+HUz320eGgrouao71P2E/LYCwmglGPkgUaLOk4+4ZLbUvPptZ1w42OTZuc3DQ7fi5tl5aT6FM5hQPvMIUIBKUy
#aTShWVtifqaBk99FJIWKEAvyysbouMvS4tYkH2VxTUNFn5FRgLg6Xl9Qvo91Qf2nVOlkqdLtNos8lb+b0vS0ETfiek+IHIwLP8kc
#Edbe4NgHqEM3bYaK4asP16d/uRrhV9ROcbxdZCoxoSx9EL9crzw5C6E45pEfB6Igx88O+xUbGpKPa5OpFQ4E8V+/u/nh6vpNN6eV
#AxAg82Hf3zJRob6zXjhYlwaxWTseUfIopj7DOK70ZUZAU7vt2kBKN4RkEG6pwaHxUEpOJ1bl06nv8QpSPAy7yuCxdizKfNJxlfIE
#oJ3eG9WWceHCViNLgwqeFwqlRfvJnBj/eA3OVDHson/aK1s57Kf8ye0Qq7rXCdGTPsUdMD8YLtrLCs1YhIL4eIpoVlW7wkwQI+Xj
#tvn4gI6UOUZ+fY6kccCXxXwFk1U1ovV2j4UfL79rOe5He4/0tGcGpDGkIH7Z4y24/15GwBFXNcCJkryZUIesB8U+TdWi4cFMMNSR
#SvPVwTiNGCFcRDIl5Ds2k0I+id5GAelEZHtzvrbYbeONkpYP5pft+IyXdcrTlAdSR9iYjfwbpqYZkemkBKG8XCJR9qnRHUm+kEja
#EQ0KeSh3b6Fx+6apGbvuYx+g7UNJTadqQCXxoNeXe+R245reK5VsBeOSsSUY06fktRfuCf2KmPu1iPLED+6YHgmrZtWzZgDbm+U8
#GrwoPz7Se2gg7u5J0T5FOWIrXVUmq5nTeU4e56W8zUmiNr9Ig+j2Xr48aweD1I545zaO7b8xpP9fLU6vz5T+RO9iaPaB7L/tSUIX
#W6HY6oZEvVefx95VIrRdZXQSPelgXrjn32E35Jl+YRoEGKw9Bpz54lCnzu6zHES+h5Nf+v/9hqc5T5Di/44K/zsG/M9KuBs/QO5K
#9Gpd5jXa4Hn/DnMVSghCai92IuWx2Iwmx02ghx2jULRHUgNQqQGeoFcxDhQgyRPdwoXM4T0iD2aDDZEJj532Jv2PXjv4N9FtDY/U
#OlSzNhaPpbF9fz1Cmti+bZH5n64R9DjFQcG/AFBLAwQUAAAACAAAeHldhdlwPLsIAADBFAAADAAAAERDU0svZGNzay5wecVYbW/b
#yBH+zl8xVVGUdClactLcna45wHaE9BAkd4iDAEUQSCtyJbEmd3Vc0rIa5L/fM7N8c3wpeiiKCnEk7svsvDzzzCwnk8l1oZzLU1XQ
#i3y71ZU2dY6H672yjm72+bamV/qUmx2FL65vXkVU2qwpVJ1bc57p4SEJgqVK97TJa7Jp2hxy7ag+WtqrYjvlUad3JaQ7sltab3St
#1uRUeSiwLqz3mtyh0irDScFWpbWtogUpSqFHnad0VmlRLtVnnSCq1a02dKerDTQoaVvZkndYWGAa27jiFFSNMax7JyZVVZXrKqat
#LQp71BltTthzlqlajQTvVU051GetVKmDbkLnGKpwBKzLKGSrntMsIltRbqBIPYzOo4SurXE6ber8TrNfHDVOB8aaqcXaQh0OUC1+
#oPBUZXfKpF7lxtyKszo1OiuCulL/1OyiE4WvbNGUG2VI16SKhDhILPKOA2lNhLi8w/7WcLYKSmT0fvn26vLdj68XlIupxtb4q0pV
#5P/SWUwHrJVQVrQr7EYVxSkRQZiQaGqjq92J1VN0ccbhJFjKuiJSttJ0pyqGwBEuoyOP8txY9T0coA28bGmjKXR1dl5qGDJLZk+e
#kRJZbMk23zUVVE73+YEqVes4aK1ZZTrNS4EfPP5sFhMEOFl8Mbt4Np3P8A+RofWwcOWOWh+Sw2n9PUwPjsrhwPlMDpzPEDQ2UhlV
#nAQvTYXYsYQiN7ebJtvpek3ImKaEbQI2VysgY7kJlIHfSjY9Lw+24uHiFHc4eqka5BnMg9WVve/UDl9eRl2MU1tVGtlkq8A29aGp
#E7r8uhdkoo2CTx0sc5xepjjRX54ksz9B8eBq+ZZNW27O38wYlk8pu4oRkLzwEl5e/tkhqNCtzB2bXKu8IBzu1db3yEXyQoJZ8mw+
#J+Sabm269PF+jMKL2ewiJv1LQuH8SRTF5GywFq+63CXAcW5Wd8BaJl5YE6vPgfjuu6fTeTKbPWGdL6bfirIYfvZU4jPHM4KTQZNv
#/BqxB9lcSTDgP2gr4ims9F2ujwiyLumvOh4g8XQhUITFzF3s097xHC2OKVzB+S7gHdwAttMFn4p0oC1n9c2btw4p9jOS4mb58vXy
#zbs+i3x8j7YpMphXIuXlVE4LmYppg3zJRV2zaz068CmbKUPLDW2svb0FapkWRKW8Fo/61FUErfKNFlBYpBQx2h3LwBDzFfiM5RHT
#jst3+7ojhZ77Q2alQqvK6CyCuqmGdRX/kD2kO2oHXXbeYm3Yop6ZhepJ7eB953HLtOpHW4i3kjM6qjumiXIRED6QvGLOBZlSvpUT
#6Af81oXTNA+CK50ifUCiFsZD3h3cdYDukFnZZudjdHP5einONLqIfdr09vUeyV0ApuYYMM9bv8zvQR7AOeac9UfmUeuOwRtlA7OQ
#aU5XEkxkBFIZhFifFg9U2yueF1rbiH6Ik2kPEyLPbCkQlU2VOsbg2UAeMm1s7nxd6pdrJGbJ8IwgUsi1jwFMmk5RuHSw7quxXnVS
#1kkwmUwCqYyr1bapQSGrVctPQARYX2TAKX7INOUBBRH14BAEQaa3HSI1lzW3wHhiMrCvArO1LPxwkCvBgs2NaPrDaMYHGtq8Vgdf
#DDE9lD5ftzbK6Q0Dv4MHgMrb+pMUFXZUzseFUCc7VNx9o+g+rJlypM4pNwXheJCJZn2XQb7LQOFpmxAueV2zEvktbzU8hhLVqcMw
#LrTZIVD4EpdEdEYX+GPpSWejfJuVmPl8WOqHtc6g2PNu3m+VqVykh621Ef2tXex9x59KIaz0XhWNXlaVrcLtpKvstbXk9gjiQnbR
#J7/3c9dkxR6Wn8YnfJ54nZDCUKgd/bDwOz8mgDqKtA69pj62fgMnCptwSKS0h95SpG9MoO+YmMSjR/vnfrOwwnM59EwkyWjvYxEL
#ZKRAnWHkfcDKWHZ9jEnd5+75fJA9nUdEf6T+DN+LCPi2wG1rHoexP6FF9ihfeqIIq/tVT02/D9fXQ0pOGcfZiH4E3D2PgGzbPAcM
#o+Q38TLSI6Lzcwo7jHkXbivFRRhOHNYhbh2iusWPQ/hQjI+7F/ZhEdNCNo2DNMyJA/yc8LOECX1Q6OPI6/vojL3eY6Rj9VhQEiXK
#1SfW7JA0cOu30eOwdDQW3nN1WOGghzHxw3zyfx2r8VUGzMH8sLx5c/7zj1N8TXtWbplYc18uwq5+evf3jvZDqZJ2gw6K64ZU6rV2
#JskNKuQajdnQ5rmDNXLX8f7swZ55CnI1WKr8atWMWl684pIx6FTkvlntC0eYooih0wDnTdsqF7XFhxsIKd8S7L48GoQqb3u/Ab8d
#dFEiu+qZ6kflc2AGpnBfRq9HzQI6NFZn2la/oW/oLBj3Dh5C6tiJ73YNLQWv5K4XLdCxQlVor4u82Pve6J3iu5eI0rjcpnITe3Et
#uoH4G+9hdXCgWlzjcKxpL3JoefB1kp4Hv4yX6GkahYJldbWaS4iGN2CFO+f/V1nqblfsiNXgLdw4oq/UhzI3Ied8j3IUr+GZDY6E
#A/o64dO2Xz5K/N9O+iHh26weJP+Ovf/TrHeHIhdjPCRWQJDo958Sct2gxn0Yzw+/P/Z5f8OnACZ9QmE7buJa8W8h6b4K9Q3bODk7
#73slpwLDNlW7dv1BLrMF41X/X66XwHxJ9uNCGj+i+/FsGylcNML6fvW4HaweD7Zl2Kq6D8EVJxS3Lv4Sy9cLWr5fvv0HN3PGlXnN
#joOgluIuu4YL11NwRLr3PZDr09/yfaE8IM38fYSfSlAZOG+b3y+oS5m2+Mq7He8LnLPVR/+iw/lL0pFvs06ufnJxs3x/OnLP5QBk
#zyR8GZ51ZC5bYVKWZ52Hw61tzPAGYvZNLP05bx1xBL9PWKk0xVomx8f00DaDrasj+kMPFnn+tz1hj+9P4y2fvbZ8Wf40Fv157Prv
#adJLfvSZsO3gW+BASpxEzxPlF9FrG8svjeAWcaR5C0kGSDgxykweQlXGgSZ+LdTJYD90BkXBr1BLAwQUAAAACAAAeHlduOvaCW8Y
#AABzUAAAGgAAAERDU0svZGVtb190ZXh0X3BpcGVsaW5lLnB5tTxrc9u2st/1K3DZDyFTiZXzuql62BknUdpMG8dju+3t+Gg4lARJ
#PKFIlg8/6uP/fncXDwIg5bi952rGMonHYrHYJ7CQ53nnTZKvk6zIOVvzfZHXTZU0aZGzYsOaHWebNstYxf9oed3wNUuq1S5t+Kpp
#Kz4bjRh8LvhNwybfs18u3k9es2Xa1Ph2mqw+8yb9UwCDgre7Nvnm3dvzn8RLkuc8g0cCccZXPL3iFfNXWVLX6SrJ2Ddsfn4C36cf
#JvAQYK83EjaOOBqdtfmMlbfNDuHvGYIOcQpxA9VxmZY8S2FWl5NJnVds8nqBjys58L7NmrRMmh2VFmXT5smkqdIkq9nz6WL0S83Z
#ZJIl++U6mdTXnJesKYAOZVE17M38jAHVWN0kDZ8AYdK9mOaeA4hVzTZFxTjM53ZU7m5rLLnm6XbXsDRnPx9/fPPuOD7/bT4/ZW2+
#hlkjnetkz6F/XSdbTsAVpqsiX6cIvQ4lVja2JzTaCbtKsnQt0JA1JYDeF2uehewTdWH7NE/36Z+8ZsmoRlSb7JaVRQ3wrzjL+E26
#KrZVUu7SFSuW/4JlxnK/rGCC1e3MHANo8B2r90XR7EZNyifLiiefeTVjQI54X/P4BpZswgC1ElilK2XXabPrJtGNsqe5jeqCXZzO
#WZJdJ7c12yWAKpKgSfO2aGsG3XAGAgdAdZ3yvEFa5+x6xwktBuhAw2oEGK128DgNpyxp2A5WgJ2fnIWj0UnRcAYA4I1d1Wy+/OZk
#OgNOFKyS1ux0fjY5P/54+vOc2sCyrd+E7DdE/c384phF7MUUVigt6292SbaZANePoT8BgkroE8OClhlnX7Oj6dOs2B5N/RfToFf3
#Kpw+Q9jQ+UMOC4mMBMQoYO3gKd+yKsm3fKYwy4Fbj16M2eToCL5ew99L+Hu2ABAAwV8VVcXrEjkGugLDCoSw27Mxg6bQA3sevcAe
#QTjyPG+0qYo9i+NNizIdxyzdE5MD9xUN0bkeqaJqWyZVzdV7oWvqW/0I68NH6iVv9+Utg0XMy9Eo/unTu/jdhzMgQlGHKHzhOq1y
#YHz/0HuyrPG/D+ilGSAXBMEo3TANCVDE2cHw1H5G2kS9hWle86rxp2PdIVCIrUAbaeQ5R3oJQpCGUlMBRYL6rF+zXtWf+6VKZGG+
#8jEG+eu343WObeDfcD3orc/Ldr3lDTbLlv0WWrtBfZn16yupUGtsUK2uRiPNtqM3x+fz+Hw+fwevcurhu/n7419+voh13ejdBVSD
#5Bwx9/MVO/vpBVC94VtpKsAylMxvkjYYs5NPF6TPUDhQA6UwwbfHZ2cf5mfxu/nbDx+PLz58OgHYr6YE6zOq1lTCIN1QtXnMb7Dr
#HmQ7fPvp5P2HH0bz9+/nby8+/DqPCTP4esoG4CJItGVEDMIBZ/GKAXKjk/ji+PQ8/ggT/XB6fPEjVD0fWeo4Yj5MGeSDo1zB9wv6
#fk7fz+gbpSecBqPTMxjy7PdY9j/98fdz6I4dR6Ov2EWVgKoFGax5g2IM61CWWQoGNF3DpNDAgeYFASXVTya4WpPBQ9WPhcLshaOL
#s+MPJ7EgAgxwRxzugR1a7eq4rMDgwEjejL2cjq2qDXAHaFgOVc+mqi6r4JWmIt6rFJhMFL2QRddJvSvaBgt1tzQv2yauAWlqHE7N
#7jFMFJtfVC2X5TnqsQzsTNyAyuBNbVcr2QD9nElVDg28epdUfO0p2LxO122SxagUsXqflKoOHuO6XSLLIOijV10fXl0VaRVnYIyg
#Zhq+eCnr6hLsTAXw0Ga0NVV+++14dD8ajdZ8Y5i2WNskf4kGbZMVSTPuLJguyWPoFKOCmKE4iIEGPxoiyjtoc7C9sJYegEeQHjk3
#BFQoMA/dMsc6j6WxZbgMSWWYZzT/0r6D5QyFU/a0g858mF8C/k4wc0w8Gsuv2bJAL2QNrgJoU5QdPdNQzug4v2VHaOOoB6iYqrji
#KJwIOmuSGIZi3wP3g7vWESVg2sVY8gS0qACGzP3xfM4Mp4H5CgdQBKiup+FLG1QAxhfMO/pUiIMChYYenIw0X2UtmTzEL4qExV9V
#RQ1yB+6r9IcMHwB7CZpJUODDQUPkVfA3BKXHrO8iaY8DEO1cGpTZk/mvGq9VkWVJWaMXkoOMJ7C2MDYiVcIDT1pEhZCCQrVcuFQz
#7aGZrtYqqaoUJk7uJtHON5wsMJkckQwV69B/MJI20yFZxBiaTUF5tFUuGM+A+EB/xVIdDJBA0rC4Xvvkxgc58I11A2UZ6LYIvuHV
#Hjq4Y0JvH/QKcKNbEwyjixz3NY3+VMMVTUEfgif5a5K1fF5VReVvvDb/nBfXuTujO/v9v6p7L5DaQJI8vk7zdXFdw5T29VZIObAl
#6Vz5Bg5RsgcFgA5FiDHOKRWMybRGJyBPg2qBRL5pwQu8zMsQ1X+V3ALsweeFVgu+jBBg3DQrYHhktWJFfBKwFag9EKCbMYPufwZM
#Yo/c9vbHD6fs7PhiHhocgiiit4tYdktKpZ1rkLQ3cc3/8LVrMGYehlmhpFHtCbpDCLmFZYOeyAdEME0r0eIa6ohMdQrhF/ByvEya
#1Q7akiaPFIQhwz5m1DYCU7xuoncXQIBIkP4BtSsnE+HXGH2iolrHFJdF/REk9wgmu74ELTSjSSzG8HZEbzQXen9mvEuWQWMbowMT
#i9DGr2E4HndyLKiBmkiyjogCqhjRe8iCuHbmS+bkABhCUJvIGej9IoNu7wEhTuyYpXVzKXgSIAKhQfktOt67gP7aRRHuiXDY+B9g
#p6U+E24rKj5Tg8G/pGM8GTwI9Ss8dp7BhIjtLhdUgkaNYlcyCR64yh7wXZniQ9Dxaguir0LsSHZARSUadiwtKI2BB40ayoI6BIt5
#Lp59wSrGmnSqp27a9W3XewVmC7iXSn2hf2GWkaeUt6fXVsELRhrWV+y3pNpPQJlX2giQPQC7CH81yOMyqYV376M3LTYhIvQ6Qw0F
#nS7sqjxC9REunuk0XmLRwuYJ7fjZDUWp27bvUNq93Hqj/32H78Zcq5k1gpwLIEozpUbeAqY24GObAB2GHobp+IQI1pm002AYjOs+
#9uH0WgwDMn3pPhCr1ma/kOd/tLzlQof4EqDBWKiEOteVWgU2UTKUAKoI63aLujYW1hRZxIh3QNtlxTZClz2wABCDHIIhuIcAvFIB
#0zAYh2N6ANGJ6LHVGEMciF+nY4oVo5dTG6jBPAdnafAXYfjf8E0Bn8bTYVTGQTmi5zayJ3ADK42yd28v8sM8qXsOcuUwTe126Bkf
#4de3wSHIQ4w6CNptSF43BbcvDwJ3mXcQsNlIIvzMorFNS7BaY3ThxmwL1jReL9H3cEyn30PIWMrIeIZRqigDgMSMEX33zaHDWpHz
#PmZPn9KEbTpsUOSQWdFw+uCdpbUoQmc0IKtoFu7RqmIhbmx+TzGJDY8mCeAORZ6SKp31dw0/MavEivhULkCe5F4wwLBxc4Pumef9
#LaaVvcGdZsiL0Z3giSc2iz5ZzMIX23uvB8P6AIy60hAcTnw0COAW4jINyOA8BcQmeVmhaukB3niX3SIs2B35EfeCu6M7weR5u4c1
#uVfW+M5guln4anvP+vhuQK1Cw4owkRx5R/9EiWA7wN5mv/s7Te9hqBDkRne4NRG+2Nx3YWh0B/8ELlhW51UsJSq6kw+z8NlmGCYx
#Y3RH/wDG5n7Ai9xkbb2Luo0c9QlcfsJdWV8ypisWNEIQ9JlMxG3Sw7pAmp9WQI2170F4MpHQDJ9SnrU4Kyw1Em9i0OJVnDRN5aNj
#DJpIB47BI7poquqOKM+P7GiQXneX7w4IGW4QUTqJFfZeHnVwX0t9F0FE6gGL/lUs68iIs1cF+pzCnRagwCWX7f015+WqKG8j8vvH
#YlOhjnxJeDEnIv851oRvP+EpyMV8bGAul1iPYy+mWMizNseTABWCnxRarORelXB9y6pYtytA9TELvBTxpZgTvohJGZGr3GwFy2wZ
#e9zsm6Jax06hiBvvLbC0hRXRY6hXs74k1lnYLVGfD7TsOKZrP6BvHF2jIx9JnRm7U7NwBVULvsC2J/0KOaECpEATmle4GTIk1UMS
#bUQ9ErcwKUuer31YRomlPL1jvtKGCufLJwbZUQcDKgGGQ7I+sKJsNYCMoPcgIn5Sba9mIhSFIHTB/k27E0Bw/CfVRoK7+uowKjyu
#ti1uRp7iWwUMXq+qtKSILI7XxSqOw7rMUjCM/8z/CZbxcroIJJgwWa/jRPb3PTpkA2yb25JHcpNX7p1Gk9dq29v97HhWRl7Jq4k8
#1tMnhsxXB4J4eNed9n2noM4YgsXYmxpGr0V94B1EUO6dA5KrXZGuQHIvveR6S9GxPtOGEEzjbZQeBEr7GLi/W6vJ0zaDAgE+98Gu
#HS8f7o8r9xDpKGUACEZnIRyl01YEgF5e79O6xhdfk45OzBPcAO7wf4By+UR7KoNYHqlZSg4Wm54K0r5tWjyzifnNCoQGXbBtVbSl
#3+vTG1gmEcioY4i38Jjt0XAoGQEAJXLToW7QV25Ahg9t/NjURq2dVLx/8kR7OXV6w+ychZq1lPsAgYH3ZSSt3ASLzqDOk6ukiryT
#x+FJkeESTzxI59CW0hB34N6SwP1EbfTjuf9hRnAzDyxZ0ntoYrPcFKSHt9cE0gZegwc0HfdKaA8wLBLA4tlHr7jABShRAMUwY4fZ
#TjroY9vlHjPDdQYk0zpZZryWJw4rICco74dQBY9VLTZuHQ5ipQmJu+TwdoVHfCyFATfpn+lntkyzbZqlbJcAbWB0zIfBvJMUWgFe
#ab0HpwGTbcLDiOC23aB0d7vXD1Bsn9QNnrPgBni3UuZ5+eDZ9OUT3LCjLcMnC02livwQwJGsFGJZk3HT5ytYEgpmlM4Z7sWjY0UW
#Dx3ngSb/YEeduwXQOTlYruSxfQuu0pLjxiKsODwfSby6cFLY0Dok7SlKFFZGSCrKxRmBiDLRpRlqpSdmDPEP9nwYW8du9PF9rkJY
#dQ7Bc+TJeM3xqAecxXrvdztLwqVT5wvdMYxUz8BsIN9QLVMuyCEWhbIFX+ZTsfcg3PVsGaIXv17GTRHLSjFrKB5TEpD0ZYSPt/EE
#OPDfxMM9Y5oroFB0hed7igiU22WDaHpZAz4pQKBIBZFQl9URAERz43AIKCyEmtT37OhlOO0WYtgtBc7jCyZmHd2puc7AlwRPRrso
#dxKoCCXRx8Ez1Qn6PBXfgljMHLfVs5PGWLFpeM6M3KzvlHJs8cTUyPXqDlgx9S7JP0v9HoSPcmPpsbkhRoybPfqMKqEHZBKzE2tc
#XHz3dQXlDkKpbCCWHAsDJT4Ebl9vAVzGc98YQLUQbqBqZPR4SnzjtKJFH5DFwcZXtOVvCJhsJc5M2iyLSWWLwzfjneBaJeLgECXG
#OerUFLQmMnYxVief4+6IzTwt1PzePy0UZFLDCiLZqF/Oxmy6sBZwzK6TK5TgMgulP9h0izM2wUnptCULGikpxGc86z0kh5oAG08s
#RXRnLHRwb1BG1CBmWCx9cyk78g3KPQOiK173WvXYkmVwuMvdkrOrfOuc0kJJn+7ywFhq/yah83p9LK0UvspcoyQBHTCQDbIPKIZy
#dxbUTabvdFpGjmVkwoXrKrmONfwYW/huVtYYZybDxBunPyZR3cayhOg+tvCXb6SiAQrtl8AYUX8MKsYvw8oY5Kx4yZOGlHftq8JN
#sk9heHzt0dkLgGUF1nh8YOi86AuGXnAeuNwAONnH2xb9cXvaH4//J343//n4d1wvMbT0wUVmMviX9qCBsNTPxNy+YqcV1z4/JQ7Y
#MVWRg3H0+Q04mCKqOjv5geFaAWTMT6YkQ6mblA2SEoPA4o4VQ10g7arQjVLF6cqQsgdBG2CyzzNQIemfPHIUYBCCGwB+HO60t9D+
#tUwigEXXADENMwQKUTaB343V131CpZiqobpRbZENcAvPJbvFbeJonzhWc3iHy2E21HN+HDMSAymYsZoi7V8A6Te84rBWMchljHGP
#302im1jb6faevjc1K7EFRoMt+Pg6QJAbgoInKKW6q9rBclSk9tEJqxmy1Ca9QW/55eRoesM2woEGlvrh9Bel58HOr7vTBVP7yDox
#ol5UtxpUumxiVmIpEAQCmOsxvSA98O0RNDOpJfcyBfMdOAdpYkIFHQhwcEIgwgbo2QIPV76x7dqfqXI3Ibx+CzGb7XLlXVPB+0aB
#7d8YwVn0wHmx3Umb5bAL/khh2aemeJTz8IG4A9aOHKMvHIIP7SsOL7uiFYZYosp3KTpWotGDZfGITeZHwTW4KRj/ve6K/4KhKSs/
#xBEzgT46w+tb3AG7G+AvNlH8R45B7fgtMr7ZMCKM75yFyoPQce/Ic2hPzl540aS33qLU5EhjY5YIVsabppfY0EsSofjEyQPohZlO
#A+sEoidubvBsT0cDp4s79qSsOnMnpJcbZ5GJnGcbCVtUbAYfYPuOaDDjw6M8qEbw83hVQsR7nDpBIg8QwzxqNqqD/jiP00D4eYQW
#QmwOrKiBkN1iCKe/pr4oS/IAsxjDOk2Ch85Hh6ydbrADTYDStSmMZVeOV7IuWidsP7DKhB+ibo5lygfhrvwMO5Z2g0ar1ryFYdcM
#JWPKrZROJTmEUZ5KpB7sanFiLhcWn13VbF+CiAY1jr4isRjsbOSAgNpybGMlB8+q4LBtpVUZ4Gt5kcLBSl2vWAxMlW5SuGLQXbFw
#uvQuWTg9+5cwXEtuMEdkvtjNRG+1Uj2P0uECjGNEj8gD0mMKKYaIA61qvsU9VBDUPEJ3bLCJCogi533sSkF3V6SvR4x7JA4JzIsk
#Tj/rjsmgG4NSeunZ0azIilLxxKhDkM47q9UV6nB129WnaRsyLMVfyDuCj/ArEAphpNxVO9TrrIaxHSuci+Fsa8cHFXO3d5geSsA+
#+kIC9uN2gzpc1caQF7hr+nC29uV0MTTzR+6KmOPLE9VgCJzcJ7cHGIxezTStNZ0/2HGrA1juZtkBrDPwuLek/SjWnf7DOyYWhR1s
#Doew9uwdLfTImFYO2IVs+PLokM2aoTt96VchwH6YKGXmIWfR9ruGoPUdrkdFBcZ8BzyRR4MYCCzwY2T4YSt9cV5mshBB4bHPVKiF
#3qrWli4KbEIHbvzinhiYiSw6Z727wU/pKj3cRN6Km9piXBqK7rrneyPnUW6ayo00XYz5JY89DcAPxkq9/NL/S9jkfP4zUZSAJNZG
#bASJ+K7vOv9/JsL2OjiTc46Vv+htu8fOD4YmxvMX8g37MtuPBQUpQ0sDuPLWT0pccwxldW88fFw1MV63dmS2G/sSFXS/9GhhKwTb
#Ge2FfwcHd0TUdmfkz090oYPw1LpfqIhlkz4fAfTwJt4lpH/7lmdMDbT2/oJzO5jkeFgjIWh5XVDiZ6XTOaVmduXCSJo0bu44LoA+
#sTZdAPsmkDemrero+TMz/02nE/Yud9k+T++mV3/L377u5RpRrfsMN8JqYmd+R4Oa0PHbrc3MaGCD03VqbS6UyoRyB5EE1kV5dW5k
#HUNQUCku0JuVFPgNEfXSwpcueemMwmngif2HNb+hG70y3BY3u7rEQ2OMniHoJYFa+vHgTam/dDvq79yPunfuFRSVmOfYusOCN4zz
#do+/A8J9azG67pL9K3kG3Zne6EErr/QGBq5mnzILxRmK+A0dvwd3jMexWBV15+ICA15DHESL6nu6OQiVFnp9jtsDClJvITIWqZ7d
#PUD8RRB13AxkFL/4IdnIvM2srKXcPhEG8+nTruPQ/qGxc/yfMBqPNhjduKbBMErRYJjb0g/sFQ4bCtM6VIr6hoqXgNFXlPp37FoB
#Q+drUH/XyBhg3dN+PETX1cFCo/YX7Iy2ECBmoEBpuyArahGQI0Ngyo/fqx1bd2YGwOmmeLupqBxwbu0hcMjFn8VNVvwFgWlMP5yC
#SYbGa9ziLo8uWxU1aAzP8QkVYp8tRD4fGljKpc7gFqJ0UChBFA/ogCHJ13Y5kO61iBK8f+aTyUSrBHgeSLXo5BoTIa9IBWh4SCnZ
#3U1a2gD0yzvseb9g6iJMfCWCCvzZpugOIF0+KXmF6efPB667QLAh2uTxqlrFmyTNVLrPk8U9e3v2doJlY6Za0TF5vjUbyaLxAHDV
#C3/QoqH0drNjV4o/sKbaYkqh0zIYIJrUXJpKh2JYRSq5x8ekaNJPXjV03iQjbLw5zpP9zLpEJDnsiS6Td6nYwMUhnHDvspEFwahB
#OJg0dgCOI5sGHKeGFhbxccTP6OHUyB4HSGqTTGU/65/6kHezMQyfFDn9Ggi0ddPc1CxIlA1MDAFXeA939NtcJFzTZZCB7qQfEMZ0
#c38THKKiUBs9BEQx9P4aZeIAIToi4O4b/hRgS5wqs6eIWfH5yaKfPzWi3+WKUTLjmBKC4hgvdMSxTAmi2x3B6H8BUEsDBBQAAAAI
#AAB4eV1uy84BlhQAALwzAAALAAAARENTSy9la2YucHmtWlt320aSfuev6KUfAjgkTUoaP9BRdh1bSiRlZVlSJmePjkM2iSaJEQjA
#aEAiNZn89v2qqnGj6MQ7Z3lsCgS6q6vr8tWl0e12Tza5iQMTqAsdrXWsTsMoN5lKYpWvjLq4/PDrpXq3KrT68P5kzPfWSWCi/kxb
#E/RUnMT9yOgsNkGHbkVhbFRm5iZ8ABWva+4XXX/Q6VwVWZpYo0Khi/82tErPIp2HSdzp/+mnc4spNtdxoLOgf3JzqR6sujrjq3my
#TnUWWjBsDa50bqzqapWutjacW4XNrN2qnTzTYRzGSxUl1qqViVLL3LgNqMDESWhN1lWLLFkTld0nMqk76FyaEDMzpUFdx/bRZELq
#c2Es7UhpzFmYGFsGh+swz41Rj2EUKW3vVWw2+Vh1w4XaJkXnPk4eefJcZ1losm8sCVuZjZ7n0banHldbYQQrbfMVbUDnSkfRf3bV
#7QpihEaKCLK1nXyFJxiSBcTZQJ3lqrBGWGN6ossHM8+TTC1CEwXKm85xb5Bup35PJTPs8sHYThJHW57mlBkoO9eRztRGHau/T96N
#VLJQRs9XaqWjRd/mmdHrHn5Y2ISqJB3oXHegOLo5X+k4NpGi/UYmWJqeoicLYwKrwtySinPwCQGu6SJPmIGbt/99ot6/u7nozJMs
#M7AYsO5Ng7m9HwSG947RE6eiYOpDxC21luZoB+omGXc6Sr1UJxenamZ0/oWRSvW/r0yo4hcyT2DetlgswjlkpPAp4DwZiCSs6TgI
#Sfv2TYss2SgmxjlUBEFAd0HAWnTqfMMsOYOuuSIemx+wtJ+q2I3wE8aLJFuzV/FosqQ0CyGySM/vrfLY0EQTMLTTs2tlVzqFLugB
#i5nILDK9Jp/LinleZMYnKwyhbGzA2aWzWGwbCyr9TIZweoclAXx9GSuPlA1b9r/k7Z0b1r+FgXmbnoLlP/lv1NpoCw7WtNGnyT0e
#bvD9rXqY3PfoS/2hLr1hT10TzECKmQnCOW3foZUBqIHrNEtSvQR98ADX5WeW9rgINyaA/ZpUXV8cqbVOFXkRpCB+YcM1G9jUeVKi
#liY2GRto7bM9ZRPFbj+PaEXxB0YdJYipTJZBUA0BPpksYQ8gOguRFYAsYgije2zQr5yyQMcsFnDcgSI4nCcPgD0dz82Xdvf28u3P
#/3N79k6d63kyw1DyWLe1cqfeNLs/mtDmJzRv8g83dOqPVRBiuQxiD2FNsFZ2dpoIN10aXgeUnDkBYTPCoCVUD2xehdDTGbQU5K9e
#K+98hMsDdX4gfw7x5/yIbQoLqPNJSNgltASa+gJNFedANVk1VAAHJ57dfcmQb4hSGKcFCwqyuTfG4XxDZqXAyE3gtghGORlYJTwy
#G9BpDnNwxEaTZOT1sGh1gl3DtxD2QPpJRsrG1bl6TIooAJkZBb7dZTCZ1SDmYlJBQ2wDU4/VcDAclTLWUbrSuDf62+A181CqRpRP
#iBKbZRQuw1lk4AYv2UIY6YMQtscWEsIvH2FPjlc2WAbdKElhft94G5/GrYfsz79vflffqREtDqbWQPsit2Fg3rQlX1ozcwobYBux
#ZsneSjPLMAJCnvPkPtm9r2ZwkPs0CWPwoGEFej0Ll0VSAKWFmcCkyEwseRVxQ5R6ILPibZ97fetDJOee9ce7yqWFl2SS1iAe444V
#E6m8jBw1ZjMBUJHTOHclPrBJmDxinSiccN1BaZJBwrGORFE2pKVka614CpkkgTh1FcpAoV80fb/vNZ8VUJqC0jRHCIr3jcjLmAFO
#eXc5caUVAWpfuCfXrCGC9ABVccyiJw20V55FDjJNw5SztIEjP0GKJs5fcjRlE/olRew24zLsh3EMAbN5ez9B8HejngLqDj/Bjc8h
#pHTVp8DTVEPBFMDUFSH6meqrC/WTj1/V9W+38JQLda0ufrstIwyceAur3K7XJs/CuULaiJj6QHSsWYd9pFVILXJOJRdRItjEduTg
#hPNLJFizJLlvLTuHwSLzI0olkdggEdQLsgn8cGYCG9RseAv2S0vSuGYf0hYJBi1sNmkUzkPS5KyMhBGAQExxRZHQSuJgnYkgI4ot
#54EBaw/2lSaPlEG6ADA3EQVkG2eTYMbeeQ2xyZhXajT8zcOjV6OhT3bbiA+qkvfUKXqgH5fxVMHQCjC1pWwDTvUWyBlvSWSwVMZE
#h7gNzTaDihgXAMXFd16sv8hgQx6SDBZf/+bymvgR9xmoj8QZrHONdQE9epnQPjmZbsrl3YfL07MfG9VE5Rmg1QiiVWydwaI1rRKS
#8zCAYC1GVxVkMA4mxS4P96DHJXDpe9MKr8s4cSbSyCuwOFweqeUW6QY9D5FZZag3sJgTEiVGnMw2011i+/LDLfGbgEBM6CWwC23/
#gzFhC2HlTl8g5XbkAgAbAjQSpgT7BgKHOYVkxwnrNSpKqLeVEDkomYeQlkL25wsYfRTcAJXIuOzR7Rh4q+efi5AQlu2cIZrWJMh5
#i6wwW+LuR5qTmQVLJ9NI2VzNQ95Fu42X4NgBIca56EPCIPsAqXIhyxmwsinS+nJCJTgJH/A+XUQsliCZF6QCdiuiUsQTOJfJQro7
#EEu5ozJy8nlCFtX9RO54BusLdVQGXC56TIniQJAM5dWmNrxFmNm8qXFklyQ3LPhEk4eSFuscW2ckD5sIpGeEqHUEYOcclk7IyTUl
#ebBYSmlEs7Ms0UHtAlfDgTrZKZaIgCgJm9dSASWPMeOchK1yA4z/zQ331DqkbLJE+Of1C5sQa4XquSQkQ2C51JYk+afUXEn8rJYj
#MV+iundo23IXzVZiON8E5+vQsp14aZV8c7j2WVKa8BZ5VErIp9dpRGAZU9IC1LbOQsrYgxz+2uig3BhKIGAiHk5ewseiYh3bv+gV
#9Du/cEX29tcfLxskpkRjbc1kMwWa8i9CWoIMwO203F7D6MnXONd71IzwW9gqQ+EXSktZFrVCHqZaskieAoAYdxoO6SrkPcWwS8iq
#xCDiXNr1LuqSLUjWBHT9vgNmKuHY6pADaoqUrk6gK4ZEIArwCVwuuX7pZEmxXHEOUlZZAiKViJSmeVZsvgXFzuhj9ceROrnb/Hbw
#qQPYijloLlcNCCPXNvMk4DoVVTsnPVJ71kU8eRklMjPkIwF3CWZJzkZIGycjq/0jCu+R2nJim4ZRkve5xcAq0AElp4gS2w7hcKYt
#/FsaJu1ilxZ7JSKJy6AdzjLBEKTYVpSAJ2HW4XGZedQZUgE4ZANt4F6GOzm1uQzUqTON2gLKrExaVKbhnSDyw8m1VMTOAVId0j4f
#bB9Yh2QE0g8pS9XRFlXDIIUzdchnyFPJHd64dlM4vyfQVGEUFXBcVztCsh61D2iVmYmSR6gRyQuntcBZ0VOGBFtDVDvOgIJ6qIIf
#qJx+l9h83C5PYXBXW6ibUqkkVQnlp1SSiQkebg4Rc4GaGyqdgmIOewaYdyiPGqgbWhccsDT7kcQUQRvL2dmsofGQMMSomc7nK/yk
#3KvjTYspp2XUsVDeDz116zdbEyvXSKsyZzCB7L/sgFVxi22tDEoP7BVLw/08eBWNdFuk3a1gX7QHzgXLMNuBE6IUgLB7XH5x9Mgg
#AYSMcD7odLvdDuPsZLIoqIEymbikQjH0sSHZjrtF8iuv42Kdbsm04rQjJKgLUU6m5OJKZ5BXj+9PspXtdF6o9xJRd+JpmWBRYY4H
#lD/FyzetVIx2mIUU7iW8ghYvuj/wvj85ffvLz7eTj5P3Z29/pKx+ZPpHPVV/+9WYq2E9aIBKQb5Q1vpKqRcuQHLwHCMYExRQ1gg0
#QuqAVBlW+G3/EPWu848qNneuJ6c/f/hAyTEWHB2ovZ8Xruy/wbCryWaDOuNafa+Gz5NZsb9Op4OspBnlJjxmUibEniTtE07Ix1J5
#9Fy27n761KHjqzH30GAEVybru5i3k6xDoVEILc0oEVHIo8fP8nek7UyH21vN5et6AItTSeA73KJEodnsvS4DlvT02LWAVFQCGG41
#lLKkME2o6II92FHeMxn5+AuYYVpbKnUJDAgJ+9TaD0r6ZPs0hNiTXgOpCopXL18qj+XjWPd5IwMuaVDULKSTkQ5CK3x4NQkfuVeT
#4nfHaihSpk9m4GNxuZtO49Zab8olGwKkhWtivXKi76yAPYs7JxPujnibMbFFxw+ZRsBMxw1HZK3XTyvVSxPD9R2q7kvf8V83Z8bU
#cnFGjlKMgEb6J0zIc40YaJiaMK4RUeT1MKQeJxSC4e6bSvZu92CLa2IPF3pmiaHvxBHTwVq+R61Nl/0/j9PCf2PXbylgAQLrFlFw
#+iqo+i/PTx9ghFNebCr7ddA+GAx66pBXcdf00+fuvXzuVF/6Yh41F1nahCxyT8HTPzWGus+oDRL9kbu7Z+iwNXBmcq0aVCsb5+z5
#mCShLUtCJNdTQb5NzbHgAg+lcxN+dsf7GQqhc5lMqbiVqQOWwN24P/qEfXm87z3kzh0ZogQafTDAO3/JcIuZz40YKvR3J49ospvb
#fDRydEFr5zbP6D+/f7Bn+EE5PB2QBJumee7Mbn//eZ/9BXkFu89NMS+AsXfN4fX1p8o6PyChkA42QnnTJOmUxKs7f3Uop36CnAOU
#jE5FhFXGULWM9TPTdyvwamud0ulaLknrbMtE9rbY6/b6TnO9Yfz3I0j11LN+y57PR64jWo87kHHSiT/APJpxfiDjmne9s/LX+agx
#/3Bn/gHPP9yZf9Caf9CYf9SYD2rC7/lRY76765VN88N69tcdI4hUfk2yeyvNI04Zx843W0gSm8dJ+3aPF2lCzKDt4F/n3GcyzGyN
#5/hnDZUpmmfJ9zqVjnawtnpoSTEkluHgb/BkiOMlCHUqTdb0DmqCB88J8lP1XyLUBq1StfZwzzoHnUrj9TqH9TqHz9c5/NI6zgTs
#kVtHVjjsVDZRr3BUr3D0fIWj5gpC2wm41qUs4eHpK/Wa8ktg4L2YCm2rvCBzuT+SybVltaedl9POy2mVlTWwq1qarWcHyOy/j2S9
#yvL3fWwxY/pjRb1uYO3/Afi+dMyndCpp6LSkPnUHbIw/cLvyvvDGvXXqZEuTj0s9Ol7hs2jKAT2RLL4nawWv4qsRCvdf5Sir3gbt
#gFoTZzfqS9z1uJVAKSz+Dpyfr7bKOxgevO6Phvjntzru39BJaNWCKgs2QdEwpSoO8XCg3kpu5Xoak8DMQ3difqxeD+UsEfOGVH0s
#XEMXQulJtSvVZiKhxGUBEk60sltcr10TsHlqx4VzSq13KM8sM+p/SMJDpb59Rd+TzNgwQGk8oZMUlPxIDUVKVtrSYCxGwrxRj0lm
#5SfT4FGvXXekki8VQK5DWYoE8tHzeYFCaov0MafiAype91BvVurFxvg0vE/nwyVH/LKHjcETCknou+yDcYMMtYFN4jZuEkvYqVdy
#U6X4a8pAG5m7pqro79TqPqGOprfoVhtYFzanlsD3x5RfLFEb/LN89q9ug+DxcYui+Oif5RXkgTXmfh3CrzCMoWIts3oOQ760Tk+t
#qiVIWhNK0OE5S+OtVR/OW3OMsadfSanGrlOAIoFPY8u2CUdUuEtB5hVfiT7qunywi0PSAThul/+YPmzfdyX/s+mbYZMD9Tv1lQm2
#6U/vq3GNbLhGtOsirtM3anWxb/LrOXJg2XxvxDXc292j254vnEI7PNllDjTkB/Ai5880fW+/aqcNJc7MCRx7v+vmuyyE+k314VqP
#DkvKjr6VSty9/5TlvgO6a1aqVdVBcY/f7QHgVQ1iaiVXm6Ech16MIm74h5xvwHITqtS5q/Xh5vbk+ozqfUmCNpMVmcFW/jzRH78+
#inKNC2mJMSnIAblq7k4860YubW9K+MB0y4NkAM5EjlAQVejth2LNDVbx3JxfRLCqSOG9o0a+2+o3C6ONw51H7Hle5NylEsiZbobT
#qm487FVSQC7XaG+1zp1E9EJcFLfnhIhKK5+almZvH429+rqnPvbodEc4qYLoWMqMEslSbkW2A1P96o3dfffmDVMbSb/cMe2Xkax8
#C6Fst7RgF3jYQt3/V7At2khZ7EFJ+7kw5ol82yvguaGAc4XV7nHNEZEs7gQHxp/KYW7qfxyrgz9lvhCuV/rBNJy68gLf7aOQkrrc
#Bj2iZeVus/VEueD3UPqfLooxlazIRniJIC+pf24LSZCzLakBoiot7fWdZNJhe5LD1b+YBaY/yx5IUqXlp8P2vT/ZS1eYY+91SzYE
#ekiH4vRaodsYNVzrbtq13+ia0eOPsgUi4n3eVxTxrRdAk/7OYeZfn9Qeqyd6I0o1DvmcADZ8DEv2U+9TSBy3ml9VR7G4G7uXVtxV
#T1UNSDbgZj/GoUj9UKZgCK/B901kG2uXyQSrERfc5Z5r5HZ54jU0vBm2ldsrEWuPT10JzV1SLOl0WE6V2nWepFvPydqUUjDrNN96
#VWBw5dOkPLWFZCX5IyukPHcAuFpM5kkRU/ZQpzB5ncLcNuzqheBZdSDe1i4FNhMtqpcxq5hMQK4jOr3bNkgVFA7zRKWRnhu1ca9V
#urdN5YUi6kw30JSB0ZUxvQYlSdP5dYjtqyeJreVZJMN32+Qk2A0qAjAuBoN6n6zfdqr2rNZzmWWd1Pit6Vdl4ob/UIx91KneGOud
#9lQfqNs/8FFsfqymPDE6wubyukHJvnnc6pI/+U2uCcho0EBHkee32a+V/q2k594fNNQfIDR7fouMkIi3uyRe7HkhjGN366Ww1hQ+
#g2HXYe+hk5j9nxdkym2JXZRzxfNeqRv6QQ7/ac9cddieHRdNHKAt0flSv3Rk8X2ZXQoGqSe/F1FaShI/4+dCvWTxfIGTkp8GxStV
#xHS4szRB25xc74IoxkVFrzXmbHLxE/cq+urCCUIWfanOXOQcUvAsoyhd8/ry5psZ/nb7zAaZ5nMzpNtNS7ymlsjuohclm7TQc/OW
#LpB3helN0lcV3XoKAIqNmzmGIARoOKuZ8JHyXjjCrvKhIBzlwxj0z24s3tjlEsKjwM+3OFF3N3+gm9f4gZTNBT78uJNo9uAzwD0Q
#wH3+1K5fui407h+dkhV1K79yi1W//R1ajd1NiLPG7381SzlK+u9g73XOxIGGROZLHdD5X1BLAwQUAAAACAAAeHldAjUPJQ82AAD3
#oQAACwAAAERDU0svZXNuLnB5tX37dtzG0ef/fIrO6GQFSDPQDCVrYyrMF1qibZ3IklaiI3t15BlwgOEgxABjXEiOZOV19j32ybZu
#fQNAio6/5UksEmg0uqurq35VXVUYjUbHy3Wp3jZxk6qXaXNZVueqSpdpdpFWalWVRTNJi2SsLrNmreJCldsmK4s4V9v1rs6W9SQr
#VmW1SZO94Om6jSevnh1PqrTOkjbOQ9VUcVZkxZnKy7qO9vaOquU6a9Jl01bpgYpVDffyVK2yqzRRVVwk5UblaXy+g26b9KyKm7KC
#4dRpdVFmlUoqGFatmnWVpnt5VqQx3o2Tsm3UGv7FW3GD4y+LuqnaZQMXoPs2zxWOTtU0z+BqDs3Gakf/7H3Ef0Kc7IaaF2VW71S9
#jHPqnmiRqGdP3/5DXcYXKU43Uq+KfEet9fuzeo9mC00DeE2RxFWijt++VNsqXjbZMg2fODO5TLOzdVOr4F1WjNW7UMWVT4a9pIov
#6zFMK09UlqQFdAFUj5cVUJJePHLfMlJBHm9Ok3iO63I4hQ6LRI1eP5/gzT335t/gJtAnyXAha5UV0HSnVyI+zWO8rqoWxlWX9Cbg
#CpVkq1Va7b16+eJnfIQudxb3BY7sUCVxE6sf3h4LlZnIRGN1UauzqmxhZLA4zTpU91WVJWfpvd9+EzL+9tsv+3uKf+4rZ9Tqnurx
#V/8NITz2vihVegWDg8dP07z+sLd3AqMFEsK6An3poQCaZkTHQq3gYsMzreNNqpZ5XNdEbVrzZVlVaY6cuBcky/o8StJNmbRwJZ3r
#TsfqtIT9sY7z1QQYL403tXlhqFp87Smxy15RFhPg8Ar55DSuU+RiGEdZjmE8JRK/ONsbJSVc7O4w6REpnm22VXmRqtOsgatLuAhL
#OVIxcwb0k+4hr8Ww3dSvbVrjksIKfRtn8OIaF/0irrK4aFRAK7kGitZm8cMDlcL239kVrtIVjHMDXMiLD8xONEjVZOJydVyvYRHH
#NIolsEWaTHDsvMpwG34Frq2gxTatJstysy0L6HQPrp2lDey8ahPn2UcaBbTBjbzZtg10wzs3K/4FwgP5E96LI95u8yx1Nki+24Ol
#pMVweBz3ArROL+K8hW4S9c3xt6/eHHv8RfdB5qHoaHNoFO0tGqBc/QD/O0/rYq7JEW13C6A1zLoRiUPScZFuy+W6niOpmrZID6cL
#vX32nMHsMtzSsHITu62F+2EXjUajPZJE8/mqRTE5n+Nql1UDsyjKhkhT78mlJtuk+vei3Wx3yALF1twugQG8P6KioCbFHr9liVJR
#GuD+eh1XwLtjuj5PsjJJ9/b2knSlYHmA2y9AjgWhmvxNeuMrB7RjK5h0VXg3gtGyTeKRylZyGf+MsnoeX8QZ7M4cO4MtCsJsuW1H
#IbyLNh9KtKdlJR0DSb69pYIIgEJKxHAYIS2pB5zAfA5r18znAey51VgVc/PUAbAVcGS9Bdaq4nxexUnW1gdqlZewtIdqGn091jLJ
#/tTbuKqzZue2m41pcO6lx7CvC2DhOeqT1N6ZRdOhTtM0oeHgs2Ml5PVoqn5TL2HTQAP8JzzYs8/mq6iA687U/Js4NriP//g3OlOH
#Np0rfnMZyKGMT8ESuOxhGp9BEx76d2mR0loF3OiQ1zvaxAXI8TlOO8D/hHvmYVCM8HjAz+PKB868xgpIfaY7PTwLQT3sq4ma4S8O
#vW1vN/Xl/THYq+lnE9fn/1lXfzUcE0bEBA6hcHTv4GXYu7kICAHkVW1oCJoizs8iuRy8s49XgOB0q018JYOLT+tAGodhBBImNw/A
#fsRn/qamBx4P6nEEXYZ4gO2dxSE24BWC/0ZNGTiMEXaaYaNeE2rzd5FJ5Rx2ciIEwc0K6EP2aau5/yQt6rJyZA9fsBOA3Q6Ng5Nx
#yBwAbwfVVwB/wiOkPmq67a4RywjdwwmMtI3qdbxN308/2FmQ6tEE/pgCAuO5FHqHHg7Pnt5pHkw322aH77/Ns0xbTeaohpmkH9Ng
#4rAiKFZF6hi48CwNTkJ/LUF58urAerbvmw8Ap2Q5/s4j81rrOQYz4HcjLHAD8J37jgS5JxMC+LkO4DVhv6caX3jYeY8oCG4gagUW
#es4XAkcei/in1S+2EaLcKt6B5LsFK8CCPkMzQcC5gSZkv2hUb1hj0S5AaUj/SFDqiSUzMQIxFKNpreDWaY+NWKw/3BdqcS+qpMai
#HKXp3VrWPeItcHy1RZiEUDtWCGAQgoCdJcCH3/Z616wRN5bldnKK+BntAhx+nZeXof8CtUUF+url02PEWBbC8Z7AeazxP0IdQDqI
#fWuEPiIgFvTIXCDJggZVq4ssVgteKcZBCxAK+sKyzPNyuUBQpifM0GpSX6bpVpUrep81LlKAxLVF3Hbwemh4mfqhYdfa7uFeFeK4
#tCb7pEonwEM0Q3/BcfLSPGP9tQU0hRC1AdoLp9C/7bwxmzSG2dHiBS1s0Ga3TQ/5hiyw2bXmRd7WFRaxN1GQQf+hsDtQKq2WqWZ5
#/meshli/AAocAD/dwOdHy2W6hTV1gXKfNV2WfCCs/gRJmCV6dyLlLrMEdgixITwByH4ZL9F2RpQYi/mH+N9SuM4+YitEpeqUO6qz
#HNqAZbwBxsoEmxdiXAlHGZFbD5Fdk+T30x6UWt2ArMg26k+HoLdhA8LfLM1nH/Cafa6wshJ4GfDnP5GjjqsKRrAafULaf4Y5wAjX
#YPFbSaA+OX18DkHFw9w/Ne0WkKx+Wfh55DFD3RhY+4Yp8D38ExRF9AOZUKFZzxeeR+PAJTWtIfCB77pQbPT+TqA7hCpdHNnC1gnC
#yPTT0ec5qSYYPg/Xxz8PQ9T0npLHMYGuAuMvkSFpZXxLxa7pKC8XFsEt1cMPNH8athBxHqBf6MCl/NiibHopwmizBG/SCTpeXH4F
#ic3eGhJOpxmYT7QpDAVIpK9i4HiebwabNjtt2Yb9EXT2g/rXqglWcQFDA57x/w5VcB5nGxBg87bIyFpGXUVdxahDse1XIYwmaZfk
#KiD7W5EegN5acgjE6unrHy3gVCCOwazkjUddoRSP1LO0SSt4FwwxWyJ2WCAtFmwgF0m6TQu0SbXAPsvLU+oG/QhvXn7HepFVDzS5
#BOYjmxnMbVQ164p8cOjKSkocFWJ65akTC7h+n3EAi8UGAjMj0w56wNVFpojgFas0RoOZhT2Rh+0sUFQMuAFK+JQHkSE9ARRmQ3Qa
#Ten5yw7KNy9iXuCt7kH8QZnlGSY0Jh7ddb0je/3BvrsjXZbb3Ty4xH3ZvSX7NPSfozHwU6feU3TDPLOndxuwVFZWczReAkRzwB5Z
#ro3q9Ay9RnNQC2zXsvWKN+LN/KwFocAt+7awAhZb1WnjSa2emJAOzQZ+t86AV5fwTsAzE622ECrxuJg92xqdD8DAKeM5UKBJxo4l
#9CrxjimLJfB3wZAF2H3hTGYxAYQCUl9PsBY4d0JyQ7/T8wdCD+hbSpcgGUCnkG/xNGt4QHCnyc7aEmwtuM8sLJvw7dEPx7B9qypL
#K+OStYND7EhvoJEj07QglciZw7q9itFnVlY7A65ePTtW2oeKT23SGAHUqjX+5ayJ1Dt0bMFdUO+aHnqI7DlVT78/evny+AU68lnf
#x4Agvn3+BixdlgQpQAj2ByMlCAkYvLHKKlCviyWg0SLNox+Ofpo/O35x9DPg8cehYurWmgZFetV06Apg0/TVxNsasAdI6EY7iZI0
#j3e1arcsBFFZIk6BBsWcmsO+QbwqNOlgaCY30gGGcFkgEYs6Q8noOOD/BTIuUm81X5EjsCnb5VrGBbjezANIXCP8JGwLiyWj0T5e
#gNclY2PhowXz/kKTGoXzlQrE804HGpZnQ00m4XFQSLQBBJMxo87GKovSiLEe+2lVnOM67VRSldstejxdWIx4yjI8DoT8TgirnMt/
#PXSdCKKqsSH3kVxZjMd2qpEQBs7pnX1fNjz8MoNn78gkZAIM4Uu0p7HXP7ujoHt3aBoEX6l/3t24gtzPGIeeZqSqCpR/IDJhQ+W0
#zgVuHZRGaSKdbdHnfYWUjfWrWHTHqFYCHMlfFXpbrCQD1Q5K5TcVBDhCEsx/9onliD1saH/4kfv9Rw6Bvh6c/DcMAGTvm+O3z5/9
#ePRi/u2rNz+8xRGNROiNxmq0ibcjI6E11J/rPT9HlBF4f5GlMYb5bOd1ewoU3NZDCAkdR+5jxMVAPH80N4Jr/3nC2KfAVQUhik9+
#R58FYHvP/KnSADsjkRK4g0Y/2+zG97utzev/dkgORXyXe/+zJSI5xKs12CmMP330OlbbA8d/fr3JtsB+It3Zgk5TsN2YDeFyixqf
#9A2wInQbt02J2BbUzYq3QLAw7r0FCEKU+TBcbMPyiY88yXWPR1cAIWoLuq7AcgCrQbtm3kdRNFbTD2P3z5n/5z47wla4kbfRZgZY
#Axl1Gn2FjkK4MgVOxxuIQhzXI3FzNAVSKPfihC6Kp4/7jPPtOsaHd3AXW6yu5P4O7uOFHfT1kS/h2Cfb6DRt8JFd/+QBhr48D94n
#MNUE5pp8hOmATXiIrjNZy+r8EQqh7XVrmTTip/+dy6r7/dKy8qEbveHxI/y3ZEc9HjSR4wcQQW1OXkF/zdLJY7uI5zOgQY8hYaxM
#tfP9odtmyZIG/nM+s80f3qL5vm3+6Jrm3PChaeh6++B2APcfqMfIELDSMIX7gF2xZ/3LQ/jl/JFZo22cGUiJv9d/FFD+ATBpUZtG
#fTQimMZYnd8HxselgucmuPgTECAWXW1iZtG2vh5t3g5psi4XtHkgILBF8A3sQhbbwsfiC/IQx8hDBqyyZmQ9f0SzwBGI+ucBioaU
#J6x2lFcDthA9KRqShZJFdH2VqEEQGKuXRNA4BxSLL63lnJkGgviJgSYirBQJwwiri4UQ/Uw05iVcBJOnLqYwOhqFC3yCGxCP3VT/
#LWinj3WIUa5FOsYQ7hPNxRpZD0acCcwYQgx4dwAw4K4StGmAAHrvk9tKv0ETTV23IeV8srcv6WBzuCdnh/LxZx+hwHULc4Z76UEY
#dAI8vl50/wDGz6T+FQYILK1DTOwGJvwnG5a9qw9Dx6bScN0b6gJ9VXC/FlVcL2EpJKpBQ3U8uQe2qLKLGAXLAfdjJgfykl1KT1i4
#VNkZHv85Z35zOoes559AAn3GQxv4bTL7HIKUDfZhEVHxruD+eYgn0CwXjBEcmX6ewyhJA+FpRayevjg+eunajLARXoHs/mU/RGtp
#Gk0fPlLBD2+PQyW7FX8Sc/zdFmJan6a7EkwruPNvuPMQdqGNpfCIFW13oRgeiFph8NP9x5PZFP53w2zf/OPRLxucHfLrg02I04Z3
#lTqCQ1vZsv+MR404BLpauGyywO6UAYWyQulVvGzUBdEBpEqaJxGZ91Zf054HwxNMltMd9REvl20VL3cIw3BcbOZx6I+WR/U2XoK1
#fYBa/S9MS9MbPaZpuQ9a37kCv5/FWQEidvaYRLvwirJODmddn5ZAbvVoIxOY0AR0BAzFoeABCZLHgkz04JXt2RpHu7FdvaTAEmN9
#HyhBO2YVkSCgcgD3BADan7B/MmPrmXdWqPeJq9joAMlIB/pTJP3BdbrSeDO7GhPDiTAYyvMRXNAZkbbPA6FXiEKd+IJVFww8ZOMd
#BEycJBgFp6UaaSBy0KRXy7xFrTfB89G0p2zZXwscv7DQZRGpd3js6Ez6kGQjqSTZ4KHoQN2dHI2wCfvA6OiWosxYf8KfFJQG7Mkq
#XoL3yENToIem6/mpW1S7jDXwqI7pdgnas7z0rf5bWYu+oWiMMd+0A8uVdrTVl9AEl9OcsIOq2vcPrXv22ggp5SGqIk3Rx9xgGAvs
#hX2NLkadg3c0LeBl7w8msw/e1u+ZjObuGkNaEKZuvEP2uT1k33QO2fWbeibFWK0NEqaJkc8AxzM7+IDSGhux0LLD/hUbVerePbUf
#RnW7CdBu6QefONi4/tUQ04PGrtodi2KFa7/24gxgSahXwTud1RAI/2uEHsLAe4rkWlnmAT4excUuCMMvrGVPX69GRaldscTneboC
#/e9ul0/OH5/dWeEd/TvcGA10fnL4yWO3zw6LmKm9x/F/cCdobWTmHzaQ9e8z53cxjZMrktDB1ft9Wtsr4Ln9D6KI0YLS1iw320mz
#3TXNPnKzj9Ls43CzK9iEO/j/R2TpK+CqCY5sp3/5yL9Y0/1qExXppT5l1fb61eZWpvyGcaZnyW/IwSVIc46vIDpMPIMeG1FLbdJX
#c7TpiRQTxZ3ssPePG30fCU80uK+smc8bkjYIvgt3CMYOQ2fm14/06567T/yjiT+0V67dJ4N75Iv74+a94e4LrQn+u7bG9dvimi3B
#lgM68ecY5z1oMnD4budqZ0dK/OOAua1DGa+P54GXA4BpFB5eHtBxBSM97V1HvWuCiQ2A06A+RQrzcCgKiE4lTHMwGakBwKiLLOFA
#7QUN9v35h4UYtQHhkTNAlIWGMu/WOz+ImWZIwI7jflRStrCCE0D/oHNBYzWYCIAxRms+nhHvle0AvXkEwPKdmj14/IhacqA2H7ji
#CQBiqobCmf89e/AXunq3Do1JnwNExOh7JlBwNd6NP5KDosLEBTDoUzFLMJFjk33kEKGEMA+YKKe5PgrJyS4R2kCfO8EaRXqWgzFy
#SskCdZljkBLiUmxzhehop9IiwZMX6igFbLrEnmBObcF5GRSeOzbHUfoMxKj44FL8Li2trgV9ZoU1UE12D0haGichOvz40gRlx72d
#DfMXxxr79zWUBtsOwCuMDdgL7btdpJ4hH+Dp9TV8AvyRNQZhcXAVrsgmPofBjmI1m/7ZIdsIuoAXkTUB78Ez824jFujcsI7kDFGy
#ShoMeyCx8+oEKYSMiZY0otUM2AoaUYCUrDSLn0JoCrRsC+iCjg0XXet/YVagk+eAAJe9VgUez50BXWArAbZsMm1iaLgIUxBFidqB
#xIBxp+BQ5QCxIzT5KfzvA2XjdD03LkkfbEFoSEcLYhrBnBMLGJYOhZJoedS9POwv4E7F5cEyCNnufadH568PRjCdZOfrsigvJlV6
#1uawUT8CHQiXikehNgsZ8PmckxekmYfn3uaAGZ+VINlS9FJFan86+1px/o6TOBEeOBHSQMOf1U+/nKjgJ/pHsmnU8/CXCdiPHGZA
#hPwZlfc7/v0nicshWfiTCkABnrALE2/DVDYl5jt1go9YyP6sgoe6Oata9xEhuzmkplgZFBLVaW1eIBo2Um/L/ILCwxikiDc88KP4
#vqviDeyspsquFE8SQ1/iBHaSSamATlbGbqpKMIV2hpnpdJzChVhJoMlwGi/PlR+TdrfWEZzGoYOUXGjLS+VZgwGS+U7n2OilJ28D
#LGuDNlGzXEsgorZSSeZj78CswCGg+CVUJmYdcTLhHW26kXySss1ZosBOZ1FjPBIYvsOCG32+RjE7uVTvMIsKjPGYl+einoAxoUd0
#gTknoKGs1yB8IofCmsnYK02/4nS2JXrRUPofJfFmbCzdlegyjIieUO4L0hdHTMk0IvDI2ZVeNQCGzoU/dSAgk/oNbXtMhSPmwgip
#U/wNo27Nskj8Yo26VaJOF3dNJK0rkX7Sh1s1xq44ATOPH7F0/Bm9tMyp17RgbA3NfmIxhGbYFIb1s/snv2wJV5fYkoAu/EGAlu4V
#1IGOPxT9DJeW0Yn6O/xjtquOp053KW7GXqTP40fGgfyTB0q/sd3BIAZ/7tD+fsjt39mAS0kmqHEPBkdj9U3ot0fr/R3sNhUckYtr
#t9mksAmX0hFGljfRCTup4Q8C+hhZfrVxRfm7DoEf7uPi9i+CeP/uzdGz+bPnR9/N/3H8M59no0tqjilhc2RyPNa2V1CX9a/MAW0M
#+oW5HZ3BmafoL4y5a8wlUMAATW7ogd5Eq+a/vCmbOLeHxSuQPBySiDuzd1RM7vQDkCl1815nZUXkZMfwvA/XA2HuL3yQBNwHUBNf
#BXtDx9kinGaPX6T+N2Yq0C7d6r4tmCKRQWmGlDKFYStevqc+UAZJkF9iJA0FwpqI7TzeuaG82NpmOmh/YmRIoCeNPv0GwwHhznZ9
#eFK1oPVArJaXc/QcpwldCvtwYBk3wfvgDHHFmYspOGjPycyY59l5Gmwp44X2npcz4f8gac5gaAiYPmbbgGahhxp+0MupSTFPsvis
#KDF0sh4MK+VgeECS3RXfDVy8Zkxq0FLyTmXo8FUz0RfPZ2ixbZ6jPdvB/XIOQv8MrqGL9aYR8cz4+estuBt6cEHWgNmH7zdc/n15
#qS6ymkwMOfLTJgIagFp1GwOGLYlLNHGgo8RH5mCL/JenZ2SMvnDha7/9lqgX/PcDlShQo73GlCrqNKa/pbEz3aAtOMQSU9qG+kBJ
#hX1IhsI91e8sIFMBVa4CTdoS+ABgXnsdkhCz7x14yYPOVHtPkwgcmmb3SZ1iPllVaeqNguWmGQX8GWhKPkjejc3k4I8+OVgJMknR
#w2WU4hpEhaVq8DJ+SZgV0bTAs35nJIjN+gSymlrT/vabdPrLvskul6GRL1a/83o+lhQX4LaS6hYU6QRTfVV5+i82c5+of0/ROx3f
#0EfNWbwxnnwTtjKB1ARJaUlrkLk3dDFMDXoAzccccS6K8UvcFHGCfg1ATuZo7X+qACBZWhWUe3yRpZeA2tINhhP/TYF1yDoCpkeG
#8D8ej9UFnlWo2Sw8MK+lwRJdTfSRKQuQJhOeGs3GQEZhFEkaaVIwYEencY7+jcTY5LZf3O4jjrYf6TBUS7xRxOulU7d3xtgy+g42
#kRRa0LH74dioQDy3899FiLqT/rRNC0xJx6MkV9fKsWySsuEhLicJhHf1ZwSCB6wRImRZ5LsDe9wmfqJlW1U6unBNmqQoHfcMHivQ
#JR3ZWsWX2gf1/fGbY8reT+mQSqJME6oJkIBuB6Eo9ka6Y+srLnYNGinkZtCr3GXiIToAkTu76Z6/nxhWaHkm0izgFTpEJd9fHjyZ
#7a9PLfzSsBHibxUrV7jn+6onQvWtQ+pm0pMpfCg7PVALKwTZF7JwpNkChwsmzYzuTGa8zAW5cFKJ5O1wPwLlDU6UwpW1mtIswWoK
#e9AeEt8Nh9GH5KejDZZx6CqbVactvAdM5pcSnCMJbejhBZMxdZ1p714/VE/f/hOxHU2zIuYbGm1XAlCXRkKAJcYS4YBOvyhTELBN
#m+fzi/1oWV+wXpbTSRnx7M/AOXyqOhsDzTATV82+wgyM2aNHyFX4R1Ve8gEeL9wsnTzEBulkHyMVYNTAinAbLnxlBAdc/wvJ1Wk0
#e0IHsDGMHEBBHWm3Fm5gF6KFUZeHtSEtrtAqxbIHkoaIsuCSahk4OmU6v8eMSE6yo5OjCdU/sYfMzJNBvGq08O4UuuiJcL1OyMMT
#YqctAF0cJq81bIlTHh5WZdG4h26FUa+3E4QIPAg8bzf1JBDZskhkImtoD3KiaDenadXXLZyFgC5SOnc4evrm1du3NFRZJ07lxPHH
#wv4lly7pdYX0jlzVfE9ZMuoiOTRq50Tb7ioknkE8mJCU9N7QbiMwpsmbAYY8rsRynS7PYWeTGo1lJlnN0QE8g9o4HGLZ6rC+C13Q
#hIV5pG9YaGTiztihuSInPlu+aQM0KYzNZOSnxOcJ4cijw97hHpaNxfn7ZzxLAHx66gUJkbildjCEqwez6dQ9pcAkjee83dxB03gB
#hPTedYmFP9pNWnGhFCwCIyjbTYLgZTaaBGQI+bS4zgtSYKxFCwZhYEwET1C/StuUos7yrSGplqtZLVsPp0GVk8i5TXGQqxwsAVBf
#TWqoHKBwQaXn4JepBiTTr9X//T8ISnTcs9lWnU1qnGhEU1dki8PRhHsh4r4L7FAvs1zylWMuWqTd/iSz242TjEOoBj2T2aZMsDhW
#Sk50QKD3p9HXGHAymUZ/YR8kTJGyVc4K64alHBfamBTM4ksEFaAA3f8K/vPoa/gPydOvZigzgSH0Sol0ODGMavieCQ48T0BqgL9p
#VFL9yjgHJpRkzfiN1YvuzRxJcJRbaoCMhI7Y0BJePxNRwh1gwBd7HNO4yrOUE16Rx0ZCyAkGOJOAMRtKey+JPwgNSSa/DApT5uGd
#I4D8WTtGq1j9D6BFCyywG6vnT1+8Qeb5KtSqE/m3breaC3csAqz2QNej2QMomXS6vpQQEpHB8/7n0YvnoB2ev3op8+bwJc7MzAgJ
#PP3+1au3uuAQr9SPtU5ap7hveRLaMngzkjuvlDhaXTDALmI57j7X1Q5kPt8cv8HAX7GBJ6jcmLtMGJY16BdEB4rzddO8ObLlNC+X
#58bR60oTXlrm/m5EESWWkgHKftbDu06buwsFewSdzqcMhCQOios2WbcTSPDU1mQjp5ONBfNdvuwLAZ55v2V3Fw6AshYt0gwo23Mb
#VemvbQbbndxz7JWl0ytOJQ2sD4dtyzOGvIeuT88/Cxfvzph3XWjcR6ZrBsJySEZJ6ob2JsyYvFjuAMgklRHI884IBuN4qR06ijwP
#0Vjdu+e4ejrjK/T0OEGWZxuhJR2EuoW8XrfAP70WWJVsQ2WHqK978ogGuYyIenEThdj9+Bwb7foVoyIuJCQByWIfOTOP7EdTeA83
#p2uhcaKTo3AbgQYB8B54XkDLG0yCD+HAaPQ06W9vntzOH6tQDKwQ/ttxtOGQZO3u66GHXofi4Pxkeu96vA+EpuOhFuQBPxBiX9uC
#POLidwswbscdYWgWq/s8e8oPVPClB0EJ8RhpewkLmGRqd0EHX8Hud3jPH+1NPPdmxFLboNQ8PZa14EBh5Fh6BfPurd7guP4PNL8M
#tuGzgAPNK9zms/iSPYNkuOQNl1fpFL7hWHoWp/0Gg47XW3iMhxzDQ121UuFlYFA3uX49p+8hGnSPxoJp5hrjmBD9r6bmni6g594b
#6j+vvM73ncoO16YZSCKIm2VAQQVYNOKAIrbg6rcxcMPYlCNM5yagwGsw1L9bIqfnK/9d1PNq6/yxroRv/qNFdPS4ScGwing4C4Oe
#+UJiyA3P3S5h5D/IDrkpN4SCPrzzHJyiE+txWU62azzfNmcLUlPq2+c/HT9TrBg8iMYBU6s408EJHP1BIR0XtQ7u0FWRBJu9pncc
#qaCzUcDGscYNnd5h991Kl5jRTu4H/cZKIgpiEDNJTWAt3jLyLG0kWr0DmqDV01RgX2II1tXh7vCjPuZGzJRnp1WGRk+szgvMiU9S
#KVCR+iEJQyFdkTO1b8zU9D6XqSkJY/Crvva7Ygjr8KXNtzEOUWvR5RmlAZATydh7HDDP6LmkpMuCS4I1OHnAyw2XzGKYv8pyjf9d
#1jc5OmM2TKdfT/b3LVY4cUfhVR8Vs4EKOzj5DcY6JTrgUY/FPn6symAVIOKHXtQOlUwuNNbWXb189fztz7a28WDFCg5EsylKRDsw
#NQrTk0Hn2rHLwWjaC2Nvx5dgyuHApLBrbevS4M8MI/aoWK7CgM5slYk5QTZgnhgT4bLEsgwJbBnK5cMVR+vcdCRRaruOZ5XicMqc
#dofxNxGbomfggAwgIFytg7HwB3jl+VuZnMR28S4FqmSmAoYk9uogmTHXzzL2EZM7bsgPUpMdybE1fI5p76D3Ao1AzAoT28YxmUZs
#aDmUGKtzrPylDTNTuPd2zIfpLYgGYOdSvhembVGtZIzhMkkjpq9gofX/IsSCfW6aUKd+G5bDkBC3189f2trXlmVYJHI5KEXhJ2Ny
#AvENqZlcIflNrGjt85jlP6kNR3Rklisx/8qjpvWMN1zk2PFsmY44SBVJg5Yz8S0MIJh9RQ5ujCHDpBMwnQ6n0VdfhZH6B/rIsN5I
#7TGyMBqPiMs50yEM+v/KC6dGHa/LKVKxuSaF0K3n4KQLURULru/gZhmyJTaYaaj7RenuJx2igPvm1cn3ZJDXktlkpasXK6qlAW9E
#zf6SljiQimaPcQonjFQKHMqyxsNVkJ9IJmC9LCsn/FcnWFOiHaYEcdFlP5FP/4aOZay/sszx0IsTHD3P5FmFbhrte1uusy067bIy
#idQCC26/H5GCQVHMCW6jDwtOvJI6eyal0OwCzozCSNsVEmVuOqAHJYyGHHH6pFOXl6EXeIqtmyfXQUYLDDbEMwdCA7CMnl7C5Tww
#Y3OClG2ZoN+RQBdLXSmTSCdpclx2jBLk3Oo2UtDnbk0ZCV7AIwvqXskbEDCdZDrYYa9jqbLDtYTwZex5R697LLTySt5HU1t4n4CV
#Lq8OG+UcXa7e3kOeqzAoXU/vTAfGW34cgHSxhm0yglf6cwi2QjqoZzwDlFgJp6ra2JQr75co13G9Yp54clwqJcmtxUBkLga+SA4/
#CS/a1BpOmL4IVlwfdG994IX49HQtV20zfXBOoE68MF0CmrXV+BiKpSQRDjYE8jnP4t+zB375aZ3BgQdeTpklluml6nzkAd28uPUb
#H0AwDHxCQfwiZTdc6RM2bIz5tg0t9BgRBFp2xKgss0wnThptF8aSut5my3OqJ8V7igeKbL5tgXPdGtk5wAKmlLUtzd3n8EdGVqWn
#1uT8ol80n1IsMkfrBYteGPxirPMXyqK/aAplDYodOZvFH7d4oRtX4KEbE7aLu8kM1Dkrwh83Zr0Xrn7A8UsNusN5h9S6oiifWpqi
#D6QqpDjDKtOp8+S5AQbSRhGu/ynW48R69UGKyHYqXoPQ7GT80aZGVjun5FTplkyiGGSx5VaxdbRxJGvXs/7tlOkM7ob8EOJe946b
#KGIX0ugShLr8js6yZUnaMQscJU3awjijudzH5XrnJ5BwlsirH09e/3jyFjTxxEwr0Tkj1lRG3QXKL60W42EhcV3CSFzZIRlt/0Rr
#UnE/kIMc1SjHJIh4bxIJsXeXTx5kPWqmKCqYDsvsLPicisPmQTxr2O/Qud/bpk7nbWE7wZ7P01QrCbBXMC0/0ka08ehgvorrlrH8
#dlMF3p7AprqYC1v7euEI1ncm02ysFq1Ta9mAcBKWFNvRweL9sv8BRbWYXjbA9bB9KOxSbBXvcB+3V73G7nVJExJiXmlpWNXbfRbD
#1JfO7M5xdSsr20JiUJh6sT3c8XxWpgOjbxnYIakf6hLHIrTd8yinUIf6EZkM4zes2ijlyOx6yOepCrecpN4SpjOvaoSTet/TIwIi
#KTVRA8HAlahZRbVe6WReSnNw3ytUJKlX1HIJmi5l5YHnl1QgydGLdqGoZAOW2mAGi8Ecl3g9foULbXVcGpLY9qVFmHyrhWNedF0d
#CYskHCyDQkOz4OgnIoqVMlJbQadpxjQDnR2JAk48U2//iYvZbgoHP69AnIFoce10PFuKXwoUXmFtPwmSUuYzI91UEw6zw0UP2QhA
#+MvePToMJ6MmpzJEY/HZo+00r230oA8Lddly9hxh1hN+nicwH8SxQGA8rFyMc19iLBxoK7Hali9D//jTfI6jWxeb7t5R7zlsYjbZ
#n32AvW8+FNH59Aa7JzDqaIOfXlEZ1/pOMdpET/qOev3m1dPjt28n37149c3RCykNbCrV6ngeWr7XPyqsCArq71/laZ6dKikQLD2x
#oEHGuSxhh2GRecNjMRrjS6pwlScsJIAZdQICjIkaFbpWo+8dEzxDxGYhh7aewHDhbjLDGiq7bCMh79AznF5wqTjkRNDKYGVl3DMA
#9eVZsmKcytMLFrFSYRkj53YU2IL1l6m0qP70Fo9GWPQOaW9kNoOq0adposI8OU8CWaKNdhyW5SYV3kG4e249IJ51ZGwPVCO1LsDI
#yHmdgegRMId3NZlhoQIWcvh5LXpERy27Ulc2OMiaE6Iwb01shWhQOsOPGah1loh7WjKMdlqS0FcMyFR1Pn5gX0fx15qRRJ7gNGHh
#s4J0rAuuV8IJC8ywhR0HEmHhAVnoBGR8DDh+8ohOhyk/RdLwKPOlBd6pSM8kQhkX1mG/kfR0ZLwc5AWiL1bVXol+QQHIPmvc9DbK
#Srag5msqTwm2NqNxdN4A1xgHlgTiMJhgBSaAYs58AfpLREUzxYgadC6CoFvNpXBcoI/43YfwvEWz4sT7upcGL+5UsAyR/h0Hj1Wi
#Oj86EMDDUYNpweaDKYOfSeAnnY8ljOkTeObOYMwAvLe1rxwocdIrOOM0l1gRKYw3NH7Cad3KMziDoe+amLNdN57AI/39Q8VxxrvB
#T1K4x783fyGhU7oCuvM/jIAXTBWeP5mESX3pxgKq7ihMAVUBYqRLTw4/dfr77H0owbycvpRArzpRvTHosWuE8Vew9EoLOP52qE5u
#HKZuSCOsQTDVqx108ddDp0cY6Ykem1zV1TBsIJAZmrXNZI34JkzHuSM756nrQFGMqEEGFqxObXWrDjCMJYfEkUvDMpvd3ZS2x7Ju
#w1jf83Q5xsAdEqigkXRaLlhKrFEiTWjnQE2X9Q28k17/TOKmaiarkduZ5pG7trO7uJReVJisgvOcrfP7H9ekwusS+IRVZeDd/jOH
#N/Rw2KsTFRr3ZadPtypL13vrFWbpeHF1tZlDDROHzqzx5949ZyayZZh4woO2BOXKOz7FyBZkC3c5sC6Xu5CesPSs22EpTbtjea2U
#5kcHxTTfcsRlmpN8vtXbrpOo/LCf4nmdWOV31kPdv3QtXqpecf146LaVnxNHojw86K1hX8UMYCXeJOiCQMn20PpFPSurX+Wq9zPS
#Z4I32Kwjn1oeJ9XLvjBDGOCXuhFW4kDjoO/q7sMAzZ39mBozFpBR5baVMwGsqBIkSbnCb9lqdyygrImmhTz+RExVoJfNreHeaI/J
#YQfXVrATIFi/rUq0swF3TR9MrQ6nSWntSz0HJOsjGBMn/+OBKSYrpckhRQKBXAXYeThLJ7P9IRTid4lpE7pHqQ7QU9w+AGPnm+cL
#6PkZAv5MrBzoACX0GkhXzwcOifwjEbED/EMjjuj1juzvWJeBfPwUm9zloyz2y7BDhjCztfHxaEdSCWxXPA+Jfe8fnOFa49dSU+/g
#LILZyPP+OTlNyoZ59EOT79ZY4MdEeVNCnvSkMbjk9pG3lT5TljWDOvLQD4Syq831MOtqOZZfjbbwAZyjSQZ4xvRin9NyctW90MuH
#d97T6dCMxdEoenb2lW6PFPqfFoG5GzoSD4WVHTOfp/rfZPIFIncyBG6LLfxBQWnOm6wsGqyL4cuxjpcEQ667cdLy+sEoaZc+YYTJ
#b8HQXu6/xQtb9jau1HCi0ELxSgTeZ6O8T0WxZ8F4GqhOaf88SDY0erDg3e4XxZxPk5kK54yf+l/E4lBJW7nTxkBaRzSIuVO0G6+r
#usRh7xL9zvHNv4MThj9T9G4aDrdyP0okbcqt5SPy+kfoXgh6gf+YQnGYV87nyKhUJ6otZ0zQA1WQcD9FSut9Q3YA9cfVdw7VjWkB
#jjMd631jcc9g61T6DG9IXPDqbsKgr0V1g9LI49mhPcGj/ULagA/Z3EE46OFawHTj+4mytpdweHO6+NeOpQvl3BfJR0pZukyj6aBx
#jD96/bwySpg0DEtF0YgShUj3vaciLCVFH7YLPT4i9uoVG6UnWK6M5W3mz8C8QC65a92LTXdZ2cl4ncegEjiZfE7Hq0GnuIblod9l
#IQys87XFYj/pr1/LUImvz5Gv/Qo/n83DRiO5ltXNupYpQrbXMGOQf/JQffp8q44+aQNFcirsVD+7ZPvDJLqjT9vwoz70RFH6jlOp
#ZkeRT56DQOdFdfobRmvoVb6MdyY/ccRu9BhTqycUmsHj6HRGfk6OK0qT/xqpX9u0lmHhGTIFyFAFgfoyrbxnmf5jQ3dnJcewCN2N
#cG1BHbeGji9A+0Lhy6aQUv4pih4Q7e9DTuAA0UKDlh3VKffcC8E2L2UNAlIldN3216aIH/QSw9U2b22Qw8SYLnf6+eDMKAxOkV8B
#/Ta2dBPbXMgJ7mS194gZwKEzh/CKo9lP+XY+bcblTfhQ2FgQbYG1lSyel0zyGxO77egov1sfJDjVefDAnDzYQ1yh/deUs4ouh5ul
#nSwind4dasYbXlMbe+5J9PnFmBX5heDzC3yrhgsmAcqCav0uiS6gMIUD01UvguHA9D7q2Dpwi1/42ZrKDffvmsggMWzBDj6DrPAg
#PI3OIv7CsVdjLzzQR9zapnH6ElOSoGRcc03RGGu31vpwflWSlKXKtGbdz1OnNM2Xgd6XABT+MFG+BKJcUK5/bqnOroVGNEK90P8Z
#NhoaloZJvYHdBi7dPKbfjZeGx9eFTt5Le5mYN/B6h6F/J6/z8ZQ5YR8+psLasvJZ1hvZjV7zhUAfj8m6TCkM55FMOnWjAKgXe8Ft
#1j2BowRX95LbuKNfqHXn2kBzLbrc5vqa29xhP2raT1F1W4ulTS1RmMrfXhtrJlIzqm9ur3lNe34++0Tvlk9nL1gMk7p53DVDSfoa
#Fd20Ob7LbRvgd6exoGIQfnB760X0aHRir4lO+k6XhKCiGFmOIaMDYaCRWzlEe5m0CpWu6BMf11aiGN9QpyV8IjWI7i2kLx2K6SvX
#uF/7hH1xVLMIyw5TEbGZeiDd2MoKnRJGFFmoJaaLNLHMLhXmIvUs3VynpNU3GM7Mx1zD/kM5sEr1OTmtT9Ru8Vgn+LQaMVE/nUf1
#Fkgf3CUq3MUvYb2fffgMAuOCLYkx/JIxhJzSLgUD+XPY7/ILSCGUCZkKVoMoRgVY+sxWTZPiZ73idZrK3Tp0qFExaIkyQCQCg8tZ
#Odzlv7HCkC2d5HIraUcToLc6u9xLhh/Mge+5GT742enuBuI9aTePU+hbSwb3II0aelfcpu6ZmpE2A2d3zvud8zR6gj4H3r0TGhvN
#/RoaGXgU8DjQqz6IM8PoXPfy9NlAoQ6u+/Q8xc4OZnUPlAtt57gb3GxcJxHVye3mFZUz+ZtjvdpBzyq/6PYBAzcGi9gIBzOAqi3w
#HbbihY/2dE16IM2tVLyQm75RwZK9wA9QBfQdM93JjSswx9MdfVh4baHWG1Kqb7EQo9HoaLvFg3SzgbW/tynV6zfHT1/98PrHk+Nn
#AwE0nchf6k/irjnsxA3vQoeU1Mumr0llBekXnfJHkXPmPMU+qmO+TI4nF5kBE598ySiqB9QQdeLCVgquNo6EdVwVKQyJTorwQuAE
#Z03oE/TI6oWwIwdj4WkgTYQi+rAyEg2Zy7FT1B8G0uF1XWCI0xUi9aowE+PA0sZEdvmfBfPTyBoTxX631uFkQkJmRceW2cTNps21
#1qJLvGu8XFGS3+bLGUtUsRyiZQiS8lkifvcOP2qAEbf3TKyF++07hoLYBUdMi4Frlt8UV7JJc/StNwopkwO3dUneHAxT1wvaDXCl
#bcgfKzTsqw8AGMOGkYk0BHRwgZ2T58KykuR7YM4S+6fkq6Mc3RYnEsFPa9sLTpOPb1NXJkJMV27XYZlcVRDDM+/Wzuae1xKMLx+m
#5w1nedvsCHa7sXuKMCFXInSj7zlgkUrzp8kE4/SYnyTcj2MwdSXBnf36Lo2G0BWOqNbOET+qpsa6oELIyyxpiFl0sIpf0JSMbJo1
#sQ/mn1WcgkI96UhpR1hghpAUSsWUlwy0GQXucA7ZNSHA3VMVRzkU7m2wXFZpDMwiBkk9pDh4tX5XpFndCTSr7Rk3XituDBqS/U2h
#EOSMpEcptuxT8Tn0gshqN4bsi1rL10r/vzQSKiDe3+g45aP4OdfN199NctVJU7XN2r/UzmFTf7Gyi/3pVjPpF9P+XwDBHLAp6gAP
#H/mMXkaajpUTvoGtMRkUK5HVmJ4o4oXIqA50tJ+f9n9DVQJ+s2wo/3zP1ht4Iq4AIIp9BYcTLGPM+xcFKkCaclkx4WfZcjjHE4FA
#KBbp+VCZbB7MKt/p1NQJ6KWYipqaNArurasoHCqrVaojtI9A2NjP4Rgnqs6cwJrJmEJoj67BgCK9onMGqRf6nmRNxQVtHPGTTng3
#gwF0F+vMTvLeS3470wv5tynLkPMbgQVh79LnlsYmj6PcbNA9nBZnQFptdayrNJUM+o7yQDWFfpNPlB72GZSJH/uDQIK/ACuByqTX
#imqO4m6e4PcgZlOVl2ezaYANA1qTsboKRTNi51cKjKl1eQmiudip5Bujd64MS1KANJ46VzpbyOcG8xEVXGGaCa4UpzCyUJMqB7Ua
#9YMtN6CxL1IJjM/O0LWlX6xLTushDT/4zfGbkYYXNhXuLpd2tFtHchaZOY1Op9RFEwbqzpg1KMA7TNXCs5huBQN99AfrnMrXMDGf
#mCBhSimO8U6gi17ryxI22naLpasjMIYaSZfTX82JQeTmTYbJGnqPdNaNvtiN1Q1MOQab5o2r/sCUs8SQhrJyy3zw18Gq9JKisdJf
#USBJhQJg/UvCgrVUfkBMRN3cB8E6TB8CVehPOOMaBgI0CKZhcq/HFiLot23TqRjI+sCJOdGeXtR0cNkLMGGZ5DWnS9e1ZxnktRdS
#9tr3vlKBWhpQc4ARNzgmjF6AX+l98jv1FdovDXoBiLPbBEUfmmhnRWk1NRXUlJBDkugr1LiiWbdSvNBItIJdbAQZcFzdGy3coEG6
#N+gO7HymC31IJ9iijg0pDAK4/CqrdcEheHbObdmdYZ5o8Qn+Jic/J3Rg2LeN0oqTNAKuk3s4Ar4EA3yE6o2AmbniOFKIQVFoUVlB
#6IVllx7EAxz2e3whRsrIxcFzeRctOGX9jMwzlfikw3G/zc5rMxts89Frs99r48hi0xL/DnUtuv8HUEsDBBQAAAAIAAB4eV1mk2VJ
#UgkAAOgWAAAYAAAARENTSy9saW5lYXJfcmVjZWl2ZXJzLnB5lVhtb9y4Ef6uXzHdoq22p1XsFCjaRX1oc+egh2tygB20AQxDy5W4
#XtaSqJLUvuRw/73PkJSsddZNYyRORA3nfZ6Z0Ww2+4dqpTBUyVYrq9oH+v672x/JyFKqnTR2SW4rqdStM7q2/qEGfSsrEqax1PTW
#0VoKlyfJh8nLkQGpFreUJev66hjlSFprtw2itqLeLKwzUoCdaCuW0SalNkbWwsmcPmyFg7Byq5wsXW8kgVurHbVyT4sFKccHrFkl
#rXpoqRPOSdOS3iTvbxZeSPqjqCrdN/RbutX9v6VR9Pri8o/zjPZbVW6hrqjVJzmw8ToaElCIGr2DWxIBY8QDq7PXVAenTd1i5EZD
#tS3oyGm4hHRLEpeO9Ob6hrpas5+YJhHtkcpaqIbEWveOZt5pEDKjUrR8tRGVXCYJReEUhRPMJmeEYmKqhBPErqnrDMLgltbJB6jd
#CSMaCRfk9FNLAmye/5RboZ0qIc4YhRtWNF2NqO1lXbNSsEE5S2uEY68qRMpHEH/OMUPsNNQpddNJp5w2mQ+j2nBkGuHKbfSrkXDq
#TisTQvw5pz1HminloUOIGtmCgRQWMbdDjDUnFavLLtAbPjtnYDAs83kyuDcH4b+UbGHw+MMsG/iz6ZvFu9vrIbJvf7ghaZ2C+tpE
#MYiZRHgi6zNCN0Y3npDT50ghpzPaKKRjxenA727/9u6aOsXpwI/Xt+/PcPIxtriS0w9jduuO9akHFYcK4xQIXq5e4jRkS0ZW0+w0
#FFtZd3bGbobA2XlvPlFzpVufDTPv2y2zrqW1KP83XNIbVSPx6M1PH/5+vrKpR/WzCggiA0soc+2LzZdLormansxLV1VpH/NKNrrq
#GRGKWJ/Vau4NAvmRHqXsYpCEtaoUdTJw+B1j0E4YJdrS16Yn24q2lTXeechg7R7gqZzeegN8crX10acXShvlzZeZbFDZ1yXfsSGS
#RuxDSbLZtNd9XbFcaVyEgbVyyR4e4KdnOsjNBtAGZQGJXg8PcfJB+DNgXIAlJoKHD5I5Jw4Jal/x74I9VLAhxZOleXccgmIkYDOk
#35bh2VrI3OjeLFyPuqcUqtmMkF4yo0OBKixgc4Z7mwJmzWmv3DYZX5Ddig46pB8y+sOcQ7CSts2t4+DEqlG6LYBBRpV2RRY+CxjQ
#IHsfAwKehpmhKribDnBx3TfeB4zLS4CwRUDHLoVrjXiU3ASSKY7y5b7Va05WqHf04fo0QLwwMjqCe5el9+I9YuaVcAgEjpJP0mjr
#c0qw5AqvAMgMIY2CdY9IWlX7RNhwwrYDRMg8mc1mia//otj03KSKglTTaUTfc/AesUkSz9jV40PbN92RVWq7JDDJh7sc2CRJEPrY
#CorYCtLDEuR5WwGNxDGjbsnwP6fFt5Pjpa9lqPYdkNTA7GftBLgGcx6QIatulYWKjAciYI5qu55bO/O5rh7gc+GbXFtxu1gD5Lao
#lUdmyuR71VZ6T6mgsm+4WBHahUXbhb8aqtROVRGl1iHWzvQMAj2rPg0GXnMw0MqqCsyHGIaqWqugnWe0UcY6H2kUvqPu1evYzUCi
#98JUgRETwBROpa43SvcW6nSMnQF0mNUErzCf9OzEYz640P97oCt2r7Devekho8odO3m1qbVwc0/SgQSRSLvwiC7Y0V/ocjnCKgAZ
#CPhPUffy2hht0s0suq0bpin69oouM3pA4v3c/TKbcLq6OmEV6vqQl7o7poGshXzEMD2ExzJojEmlRJ62+Jve3V3kF/eZP+4bRAe0
#9/PRA7jQ0atX9Nqf1DoyqFWXsulGtMi+FpnmqTO6AKd4W71E+w2lXbwwn96IBqTl3Vbdg6C8q/X9nF5RCl4LCJ/H5BddVx8LxPp5
#3jvR2enJlyqAG/tmgPiXU55SXVXMPCSnnedfkQL7UxJW8QxVtD0EZ6frnWRm+wxFWsmrGWs2G8zf+6mlYE6pn0JOneDnjWdHRfAM
#UhHa/Dn7rKsbhXJeklcIFJdy8aeXfPduMh+x/5jzAH1c+Suv0irMPyuvzCpixi3bZeNQZHh6kf/pAxbSjXeUGQYj2XTKcOMm0Ts9
#dlnt53g/yjybrMKUiXGkBGrbxfQG96vJyIbhOAtnYX6F1sfggIj1on1cwM+qVDxy3jCAYQDldoueZBvNTVT7eR9tABR+fosFFhqE
#r+oc1nu/r7h3AfNKnvuQSGFKGYYjvCtjOrIJgDjfyphbBQuOA9rxTBN857BznE5TNZo97nMfCgvaMEedAlaw/yQd/dGZfAyuPSH1
#R2dIAUWeS+4HAfrVVbgcHv8n0gV92OogzgOe35k4L+pYihH6JjJ+8Xd+nogZYDE4PIJueBiVjO++BL+R7Az4hjcTBI6kv6HXDMUX
#T2zji29wd4qk8XiEU+5nCNvnmIxnP32kESOj60+PI0r/mozeh07MsU8NtzDMw/MxwTyEha4S5pmP9FeutqsnIPWcPgZNarXG9IaC
#kAVPbI82t7XivlsEHsVOyX0adB+gZX63zGi5XFzee0434PQx/wAxHwO6jc8+iiPNDXpBqLzfs2SsJ6VMbxjyG3GI8cvoch5ey6M8
#iekTZmIJEvVDbj1u3mBUHaAS21YR4ZLxqPClmvrfhXnWPLxqRVzoTl+tpRMePT9HzqefZyD7En6+xR68mkD4aoC8p8ViOnpgKhPD
#XFwFqAmoBZiyGEQtEC47WT1OFtM4V3la/g7CC1fFO4Q8CMazEUttD4zbKWY3rKJ+6uVR+kE6OyxXHn042eKWObbCuB5kVMB6v6RZ
#rOV+RQhmFSjagnei0f/BsU+TClbvlKeVYdPI/OxyEpf5Seg/64RXz6FtvHe3bO9jIV1F/vHIX78aEivkTTF+cRr3y9Qcij2wiYfX
#l7JjWEl87P02tTz1DZvP//uiiybCpl5yF7jJ60LOHanw44g06XyUsvX9O6oxOjJ0E5Z9+n5QJxDA3s56PDojAQOYuwjDOnfZqP+Z
#PTyNamSjwKkBh6gB/Lfp6zod443jOS+QHuVa0U7IGVsu7nk6CHTTDAi7atQ8rqvjqhqDGaunaETBbX9YSuX/FdHJKjUJKM9Bfnta
#DNvT0+p64zWz0z26sGc36UnteGO+kHVBLxSFaNaVoN3y+Ra4g7rz+TOrY418veVnh+lTH8TvZ+PXGT9VdUYu4lcuZpHTLY/Vkw8M
#/kMp0Gc0/6tG5K920tO2AP/s4Z//AlBLAwQUAAAACAAAeHldIiAWYycLAAD3GQAAEgAAAERDU0svbGlua2J1ZGdldC5weZ1Y+2/b
#RhL+nX/FQAfkKEeUJeXRxj4XcBI37aVwc4nRtAhSeUWupI35CndpWT3c/37fzJLUy26BCrAlLvcxj2++mdler/f61Ye3lJr8hmZ1
#stDuhEpdRVZlZarpw+V7+lf0HV3Mji9HA1J5gj+Vrp2J6fzjm0t6efF+GAQfl2tyS2MpK5Iay/Sdsc4G0b2f4DpeqjzX6bBcX1Oi
#5ybXloyzlBfGakr1rU5JWVJ7kgxotTTxknDOaqkcqcCarE6VKyrKlasrlaZrWio7pKulpkYxpyt+p6nSZVHhFIhMaqFMbp3Xi9UK
#8gIK5AvSqdUDsgVBimotk+O6utVeP7fUFl9lBT1jSI3DyBU001SmhXM6oSIPnAh3Z9pXcZGVqlIzaLEybklRRJA4Xur4RgZbYTBe
#1rPU2CX2WRXVDSzLisRFDlmsKXIK36okKepsQO9hCVUlFoOP6I1a5PgxGY2fDEh/hQHGo2g8OaVmOj0KPhT1F10ZnvO8fxIEhI8t
#K60S1nquYrYifyZ0BKGdmr6GiKa07ASaGUdhM8rPS5XOIwz2ZR9+q3NdLda0+VzM6IwuppWe02N8J8opDGztfkQXn+5+n3zG3PAq
#xrux382j4N2H11ubEbzkF1uzyNTvE9r7hNAkpZmyegZv+o3OvtufJWIdy16dEADW1GPMW3tC86rIYPQ6d2wauBzQmetK57EWxenV
#+eWri58+yKsJmbyVrpGN4RPwO4DTmTI1MBjA0JzIMXT58xVNjvzAkN5o15zEyK4K/LRLMwdUBYOBx99sTU8oeemDEAb3aETEATlA
#WAb/66qCEyEPv1CwiAAZD0GsIHyKUGEQYaUt8cRorR0toZpsWhpEZcIHOY3wBfouC8fAB5xF72LOXvXLcweo32OcNkhjVVVGc0wH
#Jp8XVebPDnkFYyHygIlcwThqnqjiWXzC+HjS5zBWHbIsDOkCI7RQFQChW7NA3gZJ7XUb4DzHwyrHZjrWBhY8YTvmWNcOiErBTa5X
#ewpc/Hr+6uqn3xB8dZqAmmKTwDSO/hPar5ULFyrLVL8/oCfD0Ri+EKQEccEWhD1evgPhhNdJbG+mM11NIeNcx27a7X/dh03PW/4E
#tewwZPA9swLHes6qAM7CYAULzFw78OwhQnBoeUpmBTxAagvniTONFfi9UbW1RkHzEha7M60L3pz3W8vFRVVpz6CAQgk0hBvKuEij
#H9SXL6pi0ngG4FW/mtuT8bPRs+Fo8u2zMVPNkMInT/stoTBbntFo+AxxBeXjkD7R02Mv8eMO8X4AMfz59zBiR1Pfh97cVAAzCDtr
#0V3bGnZAXMEckTOZtpGnB9jJVWZWs0anMtVqjCWt7jJrZ4Vs2xC3gLzVXUJvVciStWc2CzIHif7ogkVVrCynR60qJBfxgNdCYkti
#DbLiaOtU3uF41+IqSFW1gBsPCLfIUxaEo40+8t4KpKsKhocPIMaqdyl2gXmjzOQmM3/wHpvdUp0veDHSDi0Mg93TXPihtkuw+M2A
#rpArK577KPilSG+KW3tjOBuMRpx3hPKENWbWVZBtQPM6TWG0OychxSed4v+tQdBYhEWAtC1nv0XKmYwmzyNOOd/0vTPenGMnIJeS
#QjjAgdGKlaeSooRb6mxI56AVs1gGHh9bPhRX3aqcM6EVauKX+g76Wk6DCDlwWWm1ZNjt4ASY+ltlwnMAtY1T2onToFk1oSao2Qp8
#SgtXkcE6AyO0VNbhiu4aSAbbMLQcVC9/vvphB0OfXjHMYi4NOishQ8RFoiMLWqbGjsE/JuApgEx8zmbveLkhdCFlCCPELajrcULo
#DT/76IHNa9uIqe/gQ8o0Bz92uFWV4QzQhj0zm9QT8gI1iOdN1GCBXapS+wJK2PAA2hzjTXQC4zM1M+DltXetwjY4BjZh2yxNZL/W
#yEMUboZ57uTIGx1RkKacGFNgA8j3MxAUkGeGekzCLWjyZqIXldZi5Dl+JEV2KkVjnBZMfJxiWK63RVpnqAEG9FZzOlsP6N/qpkCR
#9BbUALxPGtoaPwFSyiF9Mxk1zPryqqsLjieQuc5QMMVSVALwIGX8bmMgQF2Z0TPdFxg3Ip7R01ELf64SGa0ZKmFEc+tDZVJGmvjn
#GNPOgtHwxYsRHYM1X4xfyPfz8ZhDua1UvsUgRvDvKWMZq2c6BrXrHVcGrSvl5MIaBx6A5PZGrxgvxQrV4obzgY52ZZNmE8OjvNMc
#0cWsJ1HT2kpwtEK5C1BZlNOJT/98mEIdu9Bcggk7NJYZBB3en/ZPm4plhUbhWjoIlNFDUJ3Jp7cARSJEeS00Y2GCb0ZP2AReY7g2
#UJ3Ysgh5dJNn1WqRT/PquoXl5ftIMueCEYvN/2jyXpfZaLsYHgSs4vhF/4QUUq1aMKm9a2uFhHxtyCiFHHonayTmFsCQQ4MHEg7y
#zLshtkN1y1tyMreHSf4UM9BloVACu7t1wBxuaaPhPC2K6ton+xSQcj6QOeJakU/YwpXOittdpgq2hGEXbvc5nOHYaFyOKkRcnUsc
#NUWRr5WsP8qnVTitZVeQEac3vVdBhU3R075nw8OpaHZs8GeV0eCwxmLXA4daKloJhr70TSlYLRB62PAsM0yjQCOuEELfE9ncLIBY
#S0mlVp5YpGJCarFBJ4L1HAiEQ3Ek/AUK4F6vF0gUTKfzmpvI6ZRMxm0kbInZop8NgmYMjFGueYe89MtsbDDQvEXRHBvwYhCg56Wp
#9H9TZg7fWCXwYO76jAO4W7kT31oBOfLYTPKdjZmLrOGMvqNR38/kT6XY17+otNYX3AuE855fRmEL453uDR2KZfbibQa0wJb/9fP/
#1/MHVRpa5zRrhLZ5NU1mU1dM9Swf4WfoRwa0rYKXB7Z7t3uR8Cl5+ZnaywR5AnkmiPfx6CgtFuNRq+OQ7d5qf2ioHdHycqgsErRa
#d7Ikbl3qM7FaH2XneDQcoR7FxOaQfqNNowOr45eGzcgD6mzkZi3KQ+UQT9KpS569PjDW9d/Uq5NqR7HoYcWmEkTtukaBZl+/6AgB
#81cHHMvcds8dtt011J6ZugZnm+Y8I3Pt0PUzTPBMHtsFq1jR9xLXvPX1pnH27IcQgxBs383lxA/nP30fyQ2F1JB7NbYPGNt1H5yx
#41iXIA3UXyjMLbOKGAIR3+iwbbH9PLOrPGqIs/G9RjqYKnbCfPmW+47OZm3KgoFO6F2EDJxsZaP91ANO3U493aXJ/ennwcRHTeLz
#WvscZe7JTn8K211C8lRV9v+al8p7uKdsaWfBB+2CWMalTANwdYVGEckn9GY466Eah4V6A0FX97glAfov7Bk+HXKpteBmVGJnhqeN
#0Ed4g9BAD8FfEfrYbRz4trZh8aG0t9j1wPWSq/diDwbkPLST5DeJ/LCSObmnqTFD7R11eEUgZtnuTrYQ4EuC5CD3y1bhww0Sh8lW
#XvdXDFwcdLCMmCwaA7XTUCbjaD4j9Bczt/zbL9H/tF5nKLNfcahmn637ma7CsPslxp/esFAT8VImWNqrE9CPvUcIzfzt16Yhk/qU
#q9umverxkXy/6vfyBYFIen75Wydnr2s1pYyCeYef21h5CMIPg6kFZwe+A2gdqHsIM2HYOantm53VEh3S/h0m5L3Ji1W+ufNamlR3
#fCLXte1E3wZ3FbFbVkW98IhrrvJPHroik80O0eXrsq4N5WD2fZKts/BOLo2Roh5Hd839cd731lv6BiSnx9HFVMTbaW+bsaPNTSy/
#bkaPu7vjMw9+pJwJp7nwcsQ/zvxVgBftXuTvXSCKnQTwBxiVAxt3pevT/aWkUlu0EL3X5MymEh7+rsq44d8HFgjT+wa6gvZgyv8D
#UEsDBBQAAAAIAAB4eV3zvEu+SxgAAD9FAAAQAAAARENTSy9waXBlbGluZS5web1cbXMbN5L+rl+B5VZdSIekJCeb2qOPqVJs2etz
#Yvss5bIplWsG4oDkrIYzs/MiiUn2v9/T3QAGQ1KWc3t7qS1rOAQaQL8+3WjuYDA4z5NJU0xMnqgyLU2W5mamLs19oybfqh8vX07+
#rK7TpqZPpV7cGHl8vm718YvnF2/w4Wix1nluMnpfmYVJb02lhotM13W60Jk6VucXb/Hv+9cTPIxo2AGKtOT06OhyXRnjydSqXuvK
#qGZtVK03RvGSy4oe66ZqF02LbzX2viiqymS6SYtcJWaR1ng4qtrMPKPJW5WkyyW2VeTZVqW5ulsbvK6YsF0sUWudLSfYGpE2elMr
#WjoxeZHWJjm6NssCn4OFZkdKTdTAn3QwU5W+623FHWSs8kJlRld5mq+mMs/UOWbY/ypTm+q2SCu3YK2ui2Yte7L7Gaum0pBPgmOo
#F2eXZ0dq77+sqGs55TDTm+tER+V6W6u5OhnZZcs0WDjFag1LyW/gGGslRdsc82LYrrpuk5VpwtUPLJzoRsvqXyrN+jF59+J8ArJp
#0oI+bSNd1DIk3NsBWt/SbtVPEJCxErJEMvCyVmmtYpoZNbrCxuKZuoaAzVK3WXOA2nBQViZJFySQwYh4JzT5lF+AW3e5wlPZNgoS
#5i9JAtsDpMo0K5pnEHmRZcWCRTwY47i1KXWlG2gHZAztSvOkuBvTRkHtAJ1FkTdVkUHBNmpYQ+EhkimzN7L7GrEtGBVbDYqexGrZ
#5nwIqIbJijvlLENnq6JKm/UmXagbU8EUoSpGL9bYCFQItnZEZwSz2g3EDS7WzVQR9TZPceQNLKIx1VIvjJpMYE6quP6bWTS0zWW6
#goklaggjw4GWRzAP1uNOG0eqLWGTONKYtpOr2G26Glb30Z2+JcvZeMOPY1olrY/8sHpabmM1fHry9JvJ6enk6enomcoNWVICO18X
#bQbjLPCPVsGcD/YpBqsuDCScr2Yqdly0GwBzk/l0Oh3FqtE3UB6QqGUwCJRGNzS1xupFbo42ugYjFA1g90TihufqjPPY6Y3yNkni
#cxTLLfQLxq6xzlHdgGc6A11i5K3JU5MvzFjRCzB8ejQYDI7At42KomVLniyKVLopi6qBDPKiYf2qj+yrvN2UW6Kcl0cybQEjcxPI
#4N5DBzd+vN2THTt1Axv4WZLCzutkUd/svHJuHUvax2hTJDuDoLg0AH8OfXmz5C9vlvzl0RGMlLQmrzdpM6SdzIiPY7XQVZWaaoaz
#TcGzqtLbMZS80TPiFGtO05aZuQq/754/ztjGwM/GBq7mPqJDjunBKeCU+M1WbKPO3DNjSg9RU0T2K97biAdbSuFgO4jG0+eh/Szj
#aTUMJn5OcegWgcAM/XbsQeVwMqEyEH3e7ZgIWFY52/cRJrSnTzGr+2YWrsGbSozb1mG6bm/9LbDNmyQijxKZukk3dK7HtzPujGfG
#IY80YQoc8BzBdDA+4Bt3/1vD4IKpH8T+/oI/gwcUY5kVuhmrx3TlhQRa9d27y7/04qy4TY85XNjDpo8FwzgnINt38V6ccXNXSBSY
#JMUGE5VjFkRLQOXs+4t3XuZhHGJayzbL1PB+vB3/MvIzVbG0QwFhyIeEu1VNsRIs43cNEGKlfmg8HPgdmXSxQcTDschk4UFpwgfe
#FsJz5ZQxzS2JCFsxEd7cR2vdwL8uSbLLCGuNeGUm4L+kLQO6lUYNcyb1hDRirL4aMRPszAdGjYSvdxz/c2d+mcn74eT4GCGDZ4wQ
#nmDVVZMCI5C4MoItAhNTYWxSFWVpEnbNEErMplCXWcrbtWfE1iLCMfHIMuSn9VaZ+7KoRbZOIDP13fkHiu4abNRVDacOLb1Ngbr+
#3moAql/A15r8NyYsmNLw9DiPoASNHAdGUWQt+fcRIkjB1NdkYQBHOsOLGlpl6hCfVtg6k9LqCdH22ymqJxRQf7g4J352ItArqF/d
#MA3BJdb78NYElpAw6PuLtx8UDVfFrUPFEA/DoECNRIPkPDFBFibk3AEOE21MUwHlgYGML/oaSBxrAaXhHRYaD0wI6igwiUFRmrdF
#W3cbNStGLIGhsPJ2SPSZR1gMQHkZmV2r0lQC59NVDqeQljWf947xBGGborXHd4IVvXN2RHNdLlHLgbw9KLIHEOEkhZG693M2xtQ1
#mXwHsJuiA3PWm8ZT54ucvZJVjPkobB82jjykp4fcds8MEf9YFeYuQE/5AEO/V1bcpDPlYDotQPOZr48ScFu2Mc0Hzd2Q49Kpod/j
#1WysTj6Og1Xdm70Y6d2SnOpL5Xa575QOh69/VcD6X8ao/8tYRKr9u8LR9DPc/ShwxEztQaW3Cm/95mVgr2lorkxl2Fn6aM+7sEGz
#OjElF7TqjgfOOTBndM/K2ZeKR9HqVmdpwsBYgFylKakpqi1wPdTijvg9JKo0RN3yd2qZGjgHzC+SZOSWQAoCNNs3cIaxKTkn3Uiy
#xW6GkPLKTJUIlMIQJ+P74XtPXjQ2dNlk/51P26T38GjixrneYcG5SLX2zjxFolHB8gz+bNmDUU5rR1ttys0KywGmmuUSp6YnWtfL
#juojlUa4rCQc7LqtPgiMieesDGAGMbeAFdkNQW1WLbISpJcQPzzgBjkYn67zi30v23eIPb1knRyrCP+DY/lsYCq2HZi1uKzDjqVb
#aMeBUA7z+7FvggTHolFK1qKSM7RZkK09hoA/eAJ/j5JUr+Y2mZq+OH959uP3l9F/RS9en72C4rfXyF3LmlcGf04fIfzPYecfkJln
#k2tdE6R6++7txIoB2txSLYHAGKGRR1RH6CWfdn7Q+PP7xuQJyL/R2QafX6ZZw9U81qWbvLiTkhRb8rsX5wRPbpZT4tWSh8aAWfuO
#8X4XnIs6iH1jjMz9ov5nYHkfUpBR73q8fxUiB3LVi0acj/hSgtr1Z4hlD5IGaPT8zcv+kdgnfxoNwmWDf8RgcDTrXDkTIkz8BIfP
#2o1DWXthRgRhY4w4bZIf+E31QLgZMeaWaxFUX7nWzWINVtIMWwuzzOYKBWETKomleUo5Q/qLVGt10/FKRuNIUGSga1py0yk9DqOz
#YtUGSuACIZ5oEpVeiBCvRyN+MVUhyJv0lrcU6IvLOD64ULcxum4rQ/B3IuZxq6tUM/QksAyOGioWV1wS9assTJbZXJIwvdhBQCti
#WpGjFY+eBZpOa69AL6dqtY0ZTIosLDPJCow124JBs26m6oIiHiKO2xjpBIV8Gk7hjDckZGZKorCLW2u4qMmpD1eu1o2zPHPpgfpU
#bO4CHmb/p14U19gCRb18HB6IhJrbVTgnY6mWFeDoAmyzFuINniMjxnkTH1LKVh9z4kacLLddviZUGqcBUEinz+JSSG3WbOddMHaB
#Tiqgqs0FLyRT69IcYPA72gcNnwkYOMthMtc48w1GpP68nARjM4BHruLt/LdLNiXJC05PQD4iiBN1Aid2TNXbwrrUQBNIiQtvTBev
#X73lY0ELJM38bf2b+gOClMLyWm3arEknjS7Vy9cfOuloJy/SNpfI50Vj7xcCRDf2iSzckxq2eZZanMEl3IkDoBaTWly7pmJqAd+7
#pc0yB2SpBHk7EJ+VE3POWmWWblKpy/rDkT+gWzMaAkOjbLWwRYN/UXoHcXAcKCgts3CgC3VDxGu4mcXN8GpvxY8jwiQ9MDJWHzy2
#kD+fU5TzcGPuHvYyzy6f4+yxuaKUjv6efvx/yREZyQyJTVcD4YyNmAPiwoMZI02myi5Ve13U7eO7Um9BOomutzAMB7d8cfj92fM3
#55fR+7Ofv3939iL67ufL84sDHG3uI1//Vr/BhnKqGtMfBmZ0XeXB1gd3QemuTWnmOAAV1mYnNVC1rW4LEEM8fUX+nCnFds1YAqhB
#ftRS9egLgh7llvzYHWk/YZHaUCWZHSlV0eQqlApTEhwJDiQ95+Oq+g2necbei8Q7NfPIVFVRRRQF69jX4+EUCwJ3ARedFFw93ku1
#x3xboWdu5NE11SFyzGoeKNazSO1iMpWC1Vz9ytcGg5mlNGBSbmm8tqQHTFtnvW/w5h9Sx1o6mZIjIC9Fwpx5yR+4QQi5MXz4KkKo
#7h59rHonsaeZtmVCyUkewQPBNxp/jnl9NejeDj4SqzZpTSlqf4h9iRGH/EAeLapFtNRp1p/l3grhFmC9ObB89/4B8sg5aST+wEpD
#s8bZuvuj8IKPoHkkyJO/6dtq8K3c2fa/luKym0gp20Hf9/syOlXnVZRcu3EHKboLtWZbGnsHFlyJ+yXonL4Y9eD2TFks1nVUglXd
#QdzbJUJT01JTB7+lW8FPkIJC6y6H/ArOMQXqs/uhrNJMvsZWq96bp4dpCaWO3X03RxdddLXbuMVOKKYhAYpqYNtwyenJYfq8tYgg
#/Az4scgw9iVclKFei2pDqN7YDoF6Z8BBckFHgXjluQobB8YyoAYeiaimkbh9P3B617MQSYHAElxQjURnoLbRZbSXs3/zIC1RAsrX
#bjrWnEy/gUTJokETMSxJ2zr89t8fEDKnALpdRQninl/9ZOQjzndtmiVfsjZx+h1WGy1KmTDKtKG6UmTZgiQvzn4470H9BRKGlCET
#JbpIAGFPLvoYqljx7Q3htGNIPr2uBF+VgGfGXgW1XEnjPF91bSkUDb/sKgC2OubS9KDep7s+jLqFb7kldKFE1jbv6jWUqKHtJlH9
#1hFop8BAKjH4ppQACzqvhJD67qe3B7tKbFOBTSkL7EaQPJfN6LW/TIutwvEVCCSfQ0bkibjgllMuCTmkGamWTpLM5ud/Ax0admcw
#weUkvSyCU2bA5XhHoWPKyUuiYy/LfGWTaQ7dIRmtlxrgg9B6XRKolrWBmxcghJldHtKWfPNhlWH6w9lfoxfn35/9HDOtufrGr4rz
#FzYLu292Ep8xQxPKo6yLQpDtrn5cmcLWB56/e/vy9StEkf75Bh9luZSISq/JyeT0qVxV2VJsvsAqOevlPs8qe0e1kjsqUgZgJu7v
#cNf6d+t0IdIDCGA0teGuk14X0x1ydEX5AacsBKyQ0mTZAU2c9zqNYq4t+EoM8pWM6uDXZq1v06KtxtLZhh0ECmnXpOTPmxw0Nt6L
#jLHt/UlhySVV26COb9+9vjifvPxwft6V16S5yVaSC7FCUqeuZEAM1b1rPdvrRJ658amttbEZuYXKrID9K7hsxyu5PCCnkVuzA8mc
#NaBYLFqkjZaSIQQKYD89eCZsAvl4xl6objfib5gWVXOkgmCL1RkSwZqM9U50GF4jFjF4as6S4WLxRMlSXtAVrxMdaWY8cxmttxGu
#zngTIKcb+QGszTHZiHN+IrlCLE4NuAMyGXh3Ctb4gpX1Ik7/ufvKIfHO5zGLruVNVbSr8D4Ji0urXS7B2efMjk7N5QoOFPa+Vkpn
#/lxhBgK/V8GXBWUG2zU5HARqNRhNu1siDE+4FaBKpADlkpwr2ttH7mahEMNlF3jvMttyaYl8gBRPfF1gLc2KNiHRJROeqtcQEqUr
#JLyzn169dcKy+CMeq7iDEvRpDz7EbPudZjTiVeO9rr1YvXv7/c90YUYltHxiVZyu2nRdAJnRDKRa5rbIblkX7WVxReW8zBe04FMn
#d0V1s6Q2Pyq6aG50pYIN1z8WC1PyMTfPfBpoUylesJaiBZddiaXIGCbY/oQebO0qWICGSQVF27qivfbjOkaWLlIR5g1bBwYtjexH
#ij4wOMxJ3NkyAP5aEdsUNYS2UoS6BNA9p3RHQcOl85ZusnA4BDYin1opUaOhgtpNsmK1oubC2jSNbZoFywOIGKtVYbjOFNvr2Zgc
#MDVrdCzTGYlmy7WetAlcvWCFS25JCZysrdDSBeLj/mAWdDCws8/o1LHUHNiNU7drxN5i8DEm3CO1SSiamUhLMkWYvqu29USuGQYg
#hsVmm2gbU/GdKF0Z6CAVt1U7EkuF1+0ivc6ct4qxLCWvblux66y8FnfraCCzFBFZR61zl+Az7JoIC9QSQr+GqK01vdQp+6CZLXaS
#L5GDkDhEhFxF07DglFTfXQBm27BUGGRB8xM1lB7Kii+8pXUoGPAtBrimcg8y62fWfWY9lk2C6Juu1o1tCK87qARjcp5hByD71lTA
#hdOx+un9V6OZB3TGFxeDQGdbZECBsRs7VLlj4SnUHnPi77TdEXnU2N/Z4u8z9YZ6oSU8leQ9a7xZtpVYUOCga6c17NWtA7fOfomj
#r3vlfLlPsGira4T2yBrymqofCZ+wc9lpJA/htO9N4t4Hpjug+FcV123dcFDqQnslgZfAOhderWhctxfhFmdItDGbcZDlYqvX8Dku
#mgz2MPjaZGUt1aSFJvzLNVycpU3rtb1SUwOdb3vb4Rr5wEmdUuN+F/LswW5hwulun330ybTw9YrvZbpw6uKmLWkPY1EKxD+6m+xf
#IdmxVou67I93OPK1bt9hkacdfRrPr+3oMUFLK/XEeD0h+5Ru5wl3Ozf0s4th0Mc8VWeqzCgBpLwk6GRHxJhkMPIs7GpW3EZOaht0
#PdMdDu21pf3xVcKsf/VHbecrSRtzrkyEDANndvmyc/C9O9LdpiSJzeSO6ZrLf7ga9NEXEgOLAYk4ARvAl5Y9E7erDRkZOfgw2r0c
#JYVDsDquDB0YQaZf9adj9EU4VqGIYFK+mhXZi28WhNS/8sjlR/NeuUo94WTQqjynH/aLudqtiV3NPBWqmstRxY0/MngWDrZhrz9H
#3h2a1Hbje/OldC+yC84zJ1ZNrUrUw5OxegrMBzudh8ceTaG0wBJ0y9Fi8J+7rmtPp9973c0d9xnVuzy4d+9IISIW+zxse59S3NpG
#7g37cho69BWWbgvjXnnP1QPHogqSvs7ljyw3ZxQe3hE5OtHnXBHtHabtzsJs9/ztE5dvXfF6tyjkz/UQtYeCW8eRXa4cXP/TzOpv
#ql/OeoiTLD3hx9y2slt8Zd1I18xoceMwqLPOg+deRXIePEsddb5j1o/em1H1bt4v5u3V7+Y7n+3uzT3eRTeAoivyBL/6SwebxdBt
#6kkntHD41cCO4QKIfXbTgyLqA5O7ETy/+9hpzm619QFKewOZ4N5bObB4cHfLaeXVS7Y6RQsEdlBbD1x6BphmHKi6eKi5e7D17zn/
#O94ttM93PneEdmrv853PVEGfZ5XXoi4YjPuuct771NEPS0TBs69R+5LhXHrfdiph853P45CTXdV63vvUL1nPww/d/CdPQpHL+5GN
#9QcD77xzuL1b3N1QTtPtBdCDjqfzNf1bnp7f6X/l6v3Bu09b8YGLm/51Dzkupgd0nhSb6SuTU4mXfhXWVdsfWWTvFuaxqxR/QYU3
#X598mvjv+DXV5adynJ2EQQ3/mkLTnhOU+zf1g6YK69dyzrPX79VZckuNIbU6/Xp2evonYGz63WSfeNhDZdMKAl3PL95IvsXE6Hqh
#q6FzuiM3w9IbHP7OYdxlRATqpDrHs6A+gvltfrehrIKKiPXhrMmVoPY6cm4t4JfsTHpcPYSV35aOgx9g2HqDxV5NmrkUK8g+iem8
#LfeDCNOjGFPGoPSS27Us5pd8jstoQ66jeWx1oJBGD9aEpOIhb0+n0zdBb5PNIF0zXJeFexBu0zOBA1SnDdqZ6Ae5NIZrvnZCWKmn
#lgNtG/S4wzPZYS2/to1AnRQ5Agu8vhAf56vyXd3eNaHpfk8eWXlvDbsfX9p3laJPl/j5LsRejbiurrHPHXYvX6wgqVZCfYmqbhfU
#T04p/jX9+ESDwPBS2tXFNWa2+rsUPDcOeCO++AtqzkACyY6bUrgb7uXihifKbwuqDexmRgej4ohWQYxYgdVD2eiX6nSExOKyn8Ig
#xsO1yJCR+o8QZ4AOdOe/ddZKdW+4HAilTUs1Z6O+5YvdFZTpV/7iHwOLUQmxEZK56nnnj2NSV9qj5BBk/xGV7CvSq2G3jVGwh/vo
#RqDy5+D1z4Ppj0K5Tznuh8A9bxanvflMYH8Tgnph2lQczZDJdF80/gthXq91Ap49MJBhS70jO++oI06C6wOpaC9m7Ec2bi3AP13o
#GAZJfGeHvexXCWUS8c6vtrvWIFK9mkvMYM5Qph8oyITaIIemQVNfYhmOZNp0NxG3LzsA9uCqQ+ogYMbRQzSiH3pzMX5/JHMDA20u
#29NVthdfDIe5cAnAWYuWagsX2Q8c0xoSffOHyllSJ2UrF3sHwOcmg2E2j1g+8hw8Qup/VFddyeuj2ik3EfSDttEWRtShcBKdnJzA
#T8irWMr1XB82dQNaojVwUoMv1Z8wdDBSd3TFWZlNcUutJ438v3HIRYZcCZFnpC5KJ5MCdDiQuB7i8Gf5mVlK2c3+EsxBlNBR2p/p
#/DHsrz1nb00/FpKtu0JcThcgxcb2UGOOL/jJON5UPQz2Z7kRT4/+B1BLAwQUAAAACAAAeHldzoQewJ4OAAAIMAAAEQAAAERDU0sv
#cmVjZWl2ZXJzLnB5xVpbd9vGEX7nr9gwDwESEpWdtCelI5/YMt34JL6UcpwHHx9wRSxJVCCAYgFLqur/3m9mLwB4kWTHSfkgkXuZ
#nZ355ra7w+HwZa5EmteqWsqFEsuiEuq9qq7Ek5PTn0WlFirFz4nIi1RfiQv5XmHIBjNG4iyttSiaOhoMHlOrEveP7v9tfO/e+P49
#oeRi7aeLtUwEj77IxUJmmdBrWSoxHg/m82Shz6NEbYqkyWSt4kUmtU4xKqgusYiqZTifj8R8nqW5klXsiOrIfos3Mr5I63WsdJ1u
#QMJPHImS5mKRMi0Vzfdz1Pny4KSkxkRZyY0eidlIRFF0iEoGhnKVHKRUKa2q90VajcRayQRksGehi8FQeuEMIVUN+dZCinqd5iv8
#JxlBbIuiyRKxLvBH5onQF7KMxE8KkmYd8ehBS0nkSiUaS+s0URrEVKuwQJcVOCDyUHRdgCNIXGVmowr616MBKVmJ97JKZb5QI7FM
#61ol+JehfyTqSmLzSbsr8Y0gosBAKFKNcZfovVirfEBrF2f/UouaOh7/+uyX1yPegwGX5xjjcqDDMKvBiKgvCqHyGoPKArjUk8FA
#4ONmQLix21Qo7Gf80IBx5xPkZdSAyvcjUQDnJVZcNoDfkvYc9ggDgjXY7dMH4SfcnBZ5QEuMgPylqmJoWsX4dRmvZQ1ILknXy7iS
#F+GAMM2ToO20s7NELVINQqLMGg0xyZr71gQhrYVewIR62hs8ns4mVo1gmtYUxZIbCCAj/ub4/0qLADL+NhS6BgiFQ6OdMQB7AA7U
#igWz5VjX0Bxg8YLkki57pPxcgqUh90C8kC+Ax6zZ5HpAXmJRbErMhYZg2SIplMGwmxqytpmqvBD7F0/rAUGfKDWMs6rYRDD0OKbt
#xTHkV6m6qXItnEgDMsaINEE+QRe8AkFmIfNBTuASSarlqlIKbmnmXAWGQdpsrULCfCywH0+fvpxNicYVNzdaJSTVqmhWa5hhDrUl
#g0WRg+GGjEYE8/lvqcpV5UhHIGXc0/T0hW9kS5nPQ7NuLc+tQss0K+oHvDxZYmpkBhOsnWK9wTpMe9+M/bzGAJmtigruZsMUN1pl
#70EcSroiy8MmeDcX9C0g1zoS235zNHB+bCTgBvFH5+EDmgfjZ+8LgtJQEk2eMjvQTQ7tQqeFtdsNyZ8N/YwAYMFtZqpL+JjsCsMK
#7TG7bHI2JG1ZrGQ5CACyWv+F/nYce3kVRoPhcDggRIg4XjZAgYpjkQJzkJXMITbJtAYD13a2cF/JUMzURNbS7ch2+iY/M282JfQP
#XZQDM22xbqQbf4LvrzgY2M7IU4J0t5ogTiJEwQXedbtT59yp8z2d20qikWjbGuUUR71lNhgMfmy3w39bdzVh7wYh/kYQnM/6bs5b
#FuyNrWnCDrJ1UcpYeIbRTOj+1xTRjOMUgWTMpjLjmJBxVOEeIDqpirJUSQjK3juCvHFOTGvLNQFzSub7fQT8diXIR4GadbBzdold
#350cmmuyDKwcRoQmmkKbRTZTRnkiq0pecWPXp0/EMitkze2e/+4M8V9myDLALPUIcsePJaSgqtrQT9Sy9akxO9QAhrvkAHNWFJlR
#lqFIahHUG/nlnaPgdQdW006jAZAfPXp8EnqNP5bOkF3e5gXFWV3Xxzi2EpYMi4nJfDmB9BiY8kzZUDN36JzbSOAUiLjVZPBVJ6dv
#eDL5TcyvK3Eshj7PGXhZxHGap3UcsxBMrjQhRxe2cmC0HVNjwCmg70Cs4r4fxL12NEtOUvLyRmaNmlZVUQXLIQ/cNLrGFPHwWNwb
#iRXEeE3tH4YtTZa2XZH+WR2SYOUZtgFnhhRpDaN1O7DRyPDfSRm6SOinDy2zpCHy7JwGQPqc8lF614/bFGTJJr3u3BqtkowsTbC8
#Ay/tzx4zrztu3kebye66LiR5W9rG654MikP1oCM2l+Z/OruPshTeD8jrJgqHeOox0xVapcrKCo0Xg5Z3jHA5vK6vSmuqURwTrOP4
#AwPy+NqD5kMIdQyYrNR+tZ1Ecns7lwAb2qTmtu5wqkCw7jE7IoNSoP4S09ON+OK4C/w9oO8Q8ti/N35ioG884vVlxF+cDdj9XmIb
#X6JA+VwfEEP+yLkQYZxC1eelbz3hiasYvUt0X1qfOEMWigS7UhnnDW2uGxysPxHBXhRbVulxRlgg7+ZHDwe3OodDDqEiKBzEjh9W
#H2EYBakIkWUZozgkYw3aAZwvHoubC2oP23YeZFIi891PXYyxcMcyOOCNROwW0mWWcpAyATiGJ4tJ04cWs1jbLqssDyOOcd1iyur4
#efEeGHoEjcmVukHPj4vLhUQRoLiWJQ+KAFuvu3mBHpmyswuHgMLYi9mY4qPVo05XOSAw9bXQJYghpw2uRuI/nOWiJAp3ALGRdwh0
#I3GR5klxsR31dFOSzCM/ry87M8mGRfOjFxht/11Cox26Jzianp3w6Nc2Xz4d7Ubfta2dvapBGXnk4TOdg/bRQdmot+tP+HR2eiti
#d3bwCfFlP6q344tDi22zCuKoY4xj+vPTG0xielmjboN9/yyzDRJtc5xDlkGgP8/pUI6qHPHyyXR0yFqYWM9ibj9SoxJg5s5AmMBG
#SY1KbqPyetw/bHog5tBmrHMkl4mqUipqUVZy+cM1fiVzveGynSmVBUpcf8aA0htCWqeLNa3GhyXd8wzigA/RzorGHLos1qghVbZj
#vdjDncw3qW2dMOJiMTbHhZNOtTgSMzdkF5X/jpNUro5tnRg9mT599Osvr+N/xk+ePfoHAN0g61Sl5sXA1r27uwh4AaoUAl45mIXi
#oTgKb/UGs9YRiCPrB2Y7LoDORflLZ8u2ZQYuzZJJHfZkMhKOlT4xIwI73W2YQlCDojMwveGIPZ3rtQb2I4N+KyG34AkWmf5oRZGn
#l1nMkPKjQSxOzg6q8KM1SE5g2DHUYasUEp4j1LGQmC0kdhZiVdplNnTCNcyGOz4L0gjaM+2eVmAwdg9eE5bn4y15f4qT/1JkRXEO
#n9OUztFwPqKErM0NAKUafIInBZ3+0AGe0OUVjU7rOwSLMrvhLL+nrjtFjtsR3seAlV0fyl6AXUz/KYGkGwF2w0dS299JjV8z+2M2
#ib5bfeiwfd3j2wSYz1wP2INXCwk+Dv1DSoL+Ie2eoPgc3nPTbMbPT6f27E08fTa7Y7oYicdNmhnnQ8Bz26qRw/KJFTfuOSnm4+u5
#iWrSbD9iKrdlmYiOcPbmhMrfKqDpK93eDTCh4IgvYMQZGLThc4XVc+ZtN1u9YBbvFPKIQLdG5+uh/qEZKB5FR3cPVow3otsvhY0Y
#d2pg+iC8+UltPUwiz1Qe+K5QHIOVW8MeL+0in0TgzMdqU9ZXVC8Lu8lO1dyu3Kue/U5aefho2DbdGLyAjO3AxeCIq8u+yE0rKpwq
#5VvZtqu31zw22jLB5+8m+PThOOwdqjxFrmWNcv9dTbEUsj0SYjaEXKGy17XP7uhjznItg5TB8Q1PY6HIZRaD4r05Z6bf09MX7hpR
#rFTdQSl9bq16XeVAojZwjmmtmHkMnBi3ROcuaI2gjs2/G8LnRRftx4fK5N8RMO9WFdn9/R8qIw/yvYL6I0LalgvfjWpWd9d9y+/V
#Re2V3J4Q8OimC20R6FqSbSVEZSRePRsTTovKo52zs7EjQZ3jsbnZStLlkgss+PE0F2uUzcawDGWyCDvNMrMTctz5RbIbe4yXv9tL
#hNAGKhdwHLOlpBcJRdUGsN3bSxuq2pW41V9QhSjYTEuaL4s5U6KHCtpVa/bMD4lRXoCdBXfkuwWXzu8UfbyKJjyHc2XwfFJUamge
#V3Q6ZkbSP+HfcA/yW74nYHBR2xsdsGMOn9rri17HR8a1ztsP/k08gtLWk5CtWOg5I6fnf/SqO3vN5u6D+kGOqVjZYgNBzu8cDkce
#o+rt2PO1rFb6oBzQ//X5BQ2xRU0LnX5QmR/ATkBvMMw1WMw9I9FpWRRZVixateUx+RQ30Lhjg01Gbr2GMObUPH+A7Stz5e7umqku
#bEMJXZ9Xq4aKq/4tBm2GXa2uA95YV+LkX8xufxDf7sspXiNRMSnFcMeM7JucO215a6u0yU6KQSxEiLeqqoNv7cOojtfsoYqfqRSm
#StqSvdWtV+E+bO3iKkMK4HIaM/HtEG1nCaqk9ZUevqPpvRbyfGakUJlmweu3378Le2RJuqD8cDtXY71bD1Gm7CO6XQDVkk8GzAIR
#soZgaKpl2aziBAFHwyscheSvj8Kb6ZPT4Lnba2h146Sd+6Y2W9jRRmvKx/THmNZxxzg/b8rQqY33v1D7c1OGfZ7wd6UQRlImzWML
#0lZq5od5j2W/012Ep3E4Y976lHCVe2ubw3e6r3feeXHUfTWbnrx8/urX19MnnTzDMOfuz+uL1sX30oBgDqBFVZPbbXZ9Xufhl6cb
#0pNKR6nzuAxjELDGC4VScSEXlIw0uTaPNGmryFWQ79NpaqUabY9eO57TvdozCYx7tgFqKEw7opqbBN+eYSWGNHV1vIwWMqHDaF30
#nl2Ic0Xnf5jKecOejKznsDvv7swLiWP3riYyVLexERlDbAESbtEyODH/P5IaTbn1Fs5ldIFn/e0ELurdqLO+a7n7tZnxyB0VhBCY
#kcg3wm2qI6zuhbM1q085berk1ezJrn3e8UX1wcSm7Vzda9R2+N9R/oecNFVqhWheXX3m4yVY8/TZm+ksPvnl0enp9NRkkG+xEsCD
#POCtE8y7dwDBtak12kviye5ltfFDdG842X/LaQfQ1cSke9Vj2+0RzmTrzMvNQqCadAsh226i6r6eNh5u9X6wrxw28ly1+YRPEvsZ
#ZDdDdCTaS1ouSjoPl8+u+Hm4fUc0Pjl9Y94docgwdOb+QSLL8itt76Pal5k+sROBilb0jLTPJwl4JL478pdpfw3n8/aowWU/lFYj
#c9lRc2sEu8dITW4u0fx2rq0lPDC3axNxrYuqhu1vkw3dGRJyB8Blu/st0Xnn+KMxaa+obbmyiZBWNTQkIUTkQ5g7NJlG75VHm6a0
#OeD/AFBLAwQUAAAACAAAeHldU5uz13YKAACcGgAAEAAAAERDU0svdGV4dGJpdHMucHmdWGtv28oR/a5fsVXRmryWZMlBE1eJAji5
#dhE0LzjuIxB0lRW5sjamSJZc2tZN/d97ZnaXD9lJgBpIxH3Ne87Mbr/fv1R3RrwYvhT/uDwfnojVzqiSxyttSlMoueXRupBbFYtc
#RtfKlKNe75wmxDorttKIXBVuaSrmJ0McFTkdXSVKjO9OTxfzyVM7K3dJJmORqPTKbBa9uZ9gvgt39vXFa4gSbVR0XVbbxUh8tGyF
#LJSIsjSSRqX4F5OQw9WODvUgijCFTMutLkudpc9FlopCRUrfqIFQMto4EYUuhU5jlSv8l5pkZzmBWpkJ2St1epUQm6KoclPrLOIM
#hkkz41eE2Shxu8mwd6vKUl6pUa/f7/fWRbYVy+W6MlWhlkuht3lWGCFTnJUGgpU9N5VW23wnJKjmvd7Hi7PTd6/enokZW6z38fT1
#388ulx9PP7/9cPrr8tXny7NPWJs8FeKPzkvZWhjynrdh44VerxertVhGRXQSxNLIqT0SCrhSp2baE/jDKnMbj3lIBlxhVfABnvK7
#fpuJVT1B+5a0D8a+UsFJ2OylP73mI38G4ZNxd6lhGgT0++KFmITiNxLhWcgnzs87B1RSqu+SaCi0ThYKZk9pi7MB67002ZLi+YEt
#0nyUxrIo5G7aPo5pngzmwUq8hMmIx6RrIR7pxg7PBmI4oX/hYiBis8vVDGQqWPsk9LJABBaF+Ac0mrYkYIF4ycqSQknkCe8LxdGR
#OOHprDJYoH1WxDSsvdeSJm15hfaSozse/Pp9D7r9Af9aC/+XooYlmWvxizgRh+LrIqxPQaa5Xjix2oa0mmLZm4AClkzggCSg8VQA
#aAY+jK11psQQBB9LAzZUokszt6hhpUfund2oYtfKcinO3/z77FdhkHmJKPXvSgQbJWPkyWGXHcYAnZAQAGntNGDoKEQkU1EmOlKc
#8Q0s3mqzIWekSsXADHARMsFKvBPXaXbrMA5YSdReb6r0uhTlBokPmmYDol0JAqK+1ikkjWhzyGj3uyqyYS7jWMXPW6JhkyVPakYI
#BA2ggkOJhtNQprGoSkxDLlPorSAqJGcDiyNvOP7loJ6xh0YqjbJYBf3KrIcnfeto5zJsmS8eC7nxgMOVyIR73mwFGOsGGrRtrqd6
#3xOLeqdT0CaBNUm9Zi2y9MTs76ELt65dh45QSMDpzUlGWes7wnxERU3WmW7mCM09KA9E4KQBGJx4wBl4Ee2wlQ+rDEEwE61Ya8Tt
#AOvMYTQdaGtnq6zMqUbxYq3cHPsXYdhOMrfdZZgb1ZDnxtN2xvwE+1olNph3ATQP2e05ud1RBjVds2XIbuHnT7HQA8E+Gv5feBDr
#yDRw8ImTVvpoj1u5uwJXouiiYMjY4ICDW52S8ocJ3chEI1iVbSGyVHWbh5G4YLsR2pAMVJVJDAfi3w6y6wNUnCxLBuLAqXTgShBm
#bAQdsHoYmqJi08fuzD06LSJzCuEKo5H2aHF0QmnMYhI4UU+yUr6JGYgVMCkusjynXeimbrMqicVWXsMWTCzJIKYBGTC90aWmLi2Q
#4snxmLsv1800ZkOH8mTyV7aeRxQLGIpAgpbJKlGigGksFdIfQKoZgwtFvY6lgpoJrvi2shOAMqFa69llUSlGLpBS29zsfBR0ocp6
#iiOSCtWTR+AcResXVzHTZQNdnYLaIuMyoKySHyBcTWgfz7wkdYFsUZ4G2ovTmm1grpC37mTTGjREW6DgGmpGneVG298kw2GQmI+R
#afQ7cb/HjwBpYE9STT+hmm4J7O1bRonc5nDSDDFzR6i+1amDv31Yf4B4xHn6wB2LNuYtizu38Sf7Ipl8DyAzAv2gvmLMgAsOqUOO
#nsDzmdWU3MJYvJh5g+Crq04LgG1H7eRkjbrWafnPBo0H62/97Lo/hYQD0XdkMHRfmLNkMOUt2q+jH5PnEvB5bwUBqDbR+qdOSP2E
#OVPp8F/1+23e4z22lHb3nZriCD+sKdQeBDbz42W3tjD6DqiZw4fFL1iQhWGINlWeqDn3eox2+K8B6wsly1KxO/lSw9cox6d17aTd
#HnC5eRwgvVeyFoWG3O7VqToSr2RNgXoqi10EkKAcWGlnTsrbjQbI3+ok8de8I9uy2daKJSN8vVYqt5hB0zCWsbJKyP+cgc2ZwSLa
#qiUB8Lvc67xYA5gKl91g0tTXPStTQBDW53Py8qIOEsuIw5sJtaKDWIl/yqRSZ0WRFcG6/4233D+43gZlWLd5PvYRNKOvGZIfHH0o
#LX4oXkc0NladYiO73beUuJGTROWsjwKRyEj1O+HX8qzrKrvMwk5gLpnWssT9GjeKu+VjLc9gX9520HJ40lfTO8BArRLoe4IrqdPS
#Xv0vL07ff3r35vISFwzUPx+cn/S2Sviej6aCqmMUZVVqUIunfEyhn6ikgRHpklAi4iRKNIpjqSgnJDf33QuIf3kYiUsQwD2F6qqN
#O7vjABX4lhxiVATKXH23yKeqANtWwXQ2t/HZdAa6RNt2JyN6CmER7S5scN1FqZTTzt6wSFRXwxOEHT2n1ARsK4Bc9mHIzzHoRDjQ
#MwTeFiiAdsqep6vLjb27UAktE7ALqEEZCH7PcRjloZnQnHoI+pbfo0WZ4BoNXyKOLPQdwXiOUpVac2GT4IepkjobxfpxK8V5TjL5
#hIj1eq1gF0YmfxXr/rFhyAKBfcJKGHJWdEuckIrHf3nayjwXVMS61g+LEMoVIRaJtNHUa2qUMeuFj2cXVP+8ZQ8bsxy29EKLA6/k
#/D0Q7+V7Tl3fWDEh/3AlvqTL5uAXvjsnCKK6ecuseyjKViqS6AJde+ftwDHTCcp28Ih3lE1OX7773ipMsLkQqGlDp0kXYqiSNTG5
#LbL0yveUDGo+285dXoLYVhr4LRavPotPbz9c2vu0HiLSu1ncSWJeJzHs00qqQkoyyapx41+r6yMDSqnEXrWt+iU9J9paQK+R5S6N
#NpA3q4Awp//623t2IPECLhidSzA8f3NBkVmq4sY+KrhbiWsJrCFw6kscldejlSq+QIc1pOBLhm1e4HzWeCQ+pEg7abv6y9M3b/nB
#IouiqqjvMNZXnJZ6TU8FLs5wsI6io1a2jXDh8KoaMocqJLhbI6ElTiE6woG7XmmcCrig2EWrrY5j1HILMeVGr40zIcBRFUyJk530
#hAhONgtAHm3X9FSizXMURlRlWYtkidK7i7vRlOo/lUpx2Uur7UrVMlh/21v4wPoBlbq0bT1wBuEJEsfj46fDyXg4fjZwxHD/BRTc
#gTu9xhTqRqvb51x7iScFkot1JxBwy1Qx2XWDsA73i7tPQnf9aApUp8/br3DiZevoj2v6Y8fvvRV9D0VwllGofGvI3jd56OpvuvTx
#MMN3jSs0aCGmf0xkQw5sHlMNgPkRKUa1dWxEh6JavJw9ri0o7c3N9WLe6lIX3UfKRtDDmZjUSypxXdJjxKg32afSQOcDMo+RaPqg
#P8xYb3c7CAIeTBb15YrHx4vwAceWHWue6dIV3VlbsY54nZPtXulbv3EoevlmgCa/JsYL7pvnPWFe8INBR9R+myPva4ZMw8psefLn
#3vlcFa1FIEwrF8hNzYhfjdawrAn6qUz74X3vf1BLAQIUABQAAAAIAAB4eV1kd3Vo4g8AAPgkAAAHAAAAAAAAAAAAAACAAQAAAABj
#aHVhLnB5UEsBAhQAFAAAAAgAAHh5XSJl1UmbFAAAZjkAAAoAAAAAAAAAAAAAAIABBxAAAHNlZWRpbmcucHlQSwECFAAUAAAACAAA
#eHldGePOtnYCAACmBAAAEAAAAAAAAAAAAAAAgAHKJAAARENTSy9fX2luaXRfXy5weVBLAQIUABQAAAAIAAB4eV1W39dOpwwAAOQg
#AAAPAAAAAAAAAAAAAACAAW4nAABEQ1NLL2NoYW5uZWwucHlQSwECFAAUAAAACAAAeHldhdlwPLsIAADBFAAADAAAAAAAAAAAAAAA
#gAFCNAAARENTSy9kY3NrLnB5UEsBAhQAFAAAAAgAAHh5Xbjr2glvGAAAc1AAABoAAAAAAAAAAAAAAIABJz0AAERDU0svZGVtb190
#ZXh0X3BpcGVsaW5lLnB5UEsBAhQAFAAAAAgAAHh5XW7LzgGWFAAAvDMAAAsAAAAAAAAAAAAAAIABzlUAAERDU0svZWtmLnB5UEsB
#AhQAFAAAAAgAAHh5XQI1DyUPNgAA96EAAAsAAAAAAAAAAAAAAIABjWoAAERDU0svZXNuLnB5UEsBAhQAFAAAAAgAAHh5XWaTZUlS
#CQAA6BYAABgAAAAAAAAAAAAAAIABxaAAAERDU0svbGluZWFyX3JlY2VpdmVycy5weVBLAQIUABQAAAAIAAB4eV0iIBZjJwsAAPcZ
#AAASAAAAAAAAAAAAAACAAU2qAABEQ1NLL2xpbmtidWRnZXQucHlQSwECFAAUAAAACAAAeHld87xLvksYAAA/RQAAEAAAAAAAAAAA
#AAAAgAGktQAARENTSy9waXBlbGluZS5weVBLAQIUABQAAAAIAAB4eV3OhB7Ang4AAAgwAAARAAAAAAAAAAAAAACAAR3OAABEQ1NL
#L3JlY2VpdmVycy5weVBLAQIUABQAAAAIAAB4eV1Tm7PXdgoAAJwaAAAQAAAAAAAAAAAAAACAAercAABEQ1NLL3RleHRiaXRzLnB5
#UEsFBgAAAAANAA0AHQMAAI7nAAAAAA==
