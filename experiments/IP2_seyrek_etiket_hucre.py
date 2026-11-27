# @title 7 · Seyrek etiket deneyi: PI-ESN daha az temiz durum etiketiyle ESN'i geçebilir mi?
# Hipotez: Pilot uzunluğu ve alınan işaret sabitken temiz durum etiketlerinin
# yalnızca küçük bir bölümü biliniyorsa, PI-ESN etiketsiz anlarda Chua
# dinamiğinden ek eğitim sinyali alır ve ESN'den daha iyi bir alıcı olur.
#
# Tasarım
# - Her tohum bağımsız bir tekrardır (kendi kanalı, pilotu, rezervuarı, doğrulama
#   ve test yörüngeleri). İstatistik tohumlar üzerinden hesaplanır. Tohumlar
#   101-120'dir; önceki deneylerde kullanılan 42-52 burada yoktur.
# - 150 bitlik pilot ve alınan işaret bütün kollarda aynıdır. Kollar yalnızca
#   hangi anlarda temiz (x, y, z) etiketi gördüklerinde ayrışır: %100, %10, %1.
#   "blok" düzeninde etiketler washout sonrasındaki ilk bitişik parçadır (bilinen
#   kısa bir ön ek); "daginik" düzeninde rastgele anlardır. İki düzende de küçük
#   etiket kümesi büyüğün alt kümesidir.
# - Kollar: klasik (etiket kullanmaz), Wiener, ESN, PI-ESN ve "duzgunluk".
#   duzgunluk, PI-ESN ile aynı kaybı Chua haritası yerine özdeşlik haritasıyla
#   kullanır; etiketsiz anlardan yararlanan ama Chua bilmeyen kontrol koludur.
# - Her kol kendi ayarlarını aynı doğrulama iletiminde seçer: ESN ridge,
#   PI-ESN ridge × lambda, duzgunluk ridge × mu, Wiener katsayı sayısı.
#   Seçim yalnızca bilinen doğrulama bitlerini kullanır (hata sayısı, eşitlikte
#   korelatör payı); temiz durum etiketi kullanmaz. Test verisi seçime girmez.
# - Bir etiket kümesinin bütün ESN ailesi ayarları tek bir toplu Adam koşusunda
#   eğitilir. Kayıp, başlatma ve epok bütçesi esn.train_readout ile aynıdır;
#   hücre ilk tohumda bu eşdeğerliği kütüphaneye karşı denetler.

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
from scipy import stats
import torch
from google.colab import files
from IPython.display import display

SOURCE_DIR = Path("/content/ip2_demo/src")
if not (SOURCE_DIR / "DCSK/demo_text_pipeline.py").is_file():
    raise RuntimeError("Önce notebook'taki '2 · Notebook içindeki İP2 kaynaklarını aç' hücresini çalıştır.")
if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import chua
import seeding
from DCSK import channel, dcsk, demo_text_pipeline as demo, esn, linear_receivers as lin

# ---------------------------------------------------------------- ayarlar
TRAIN_SEEDS = list(range(101, 121))
SNR_DB = [-5.0, -2.0]  # Örnek başına SNR; Eb/N0 = SNR + 16,02 dB.
CHANNEL = "multipath"
PILOT_BITS = 150
VALIDATION_BITS = 1000
TEST_TRAJECTORIES_PER_SEED = 6
TEST_BITS = 1000
N_RESERVOIR = 100

LABEL_FRACTIONS = [1.0, 0.10, 0.01]
LABEL_PATTERNS = ["blok", "daginik"]
PRIMARY_PATTERN = "blok"

RIDGE_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
WEIGHT_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]  # PI-ESN lambda ve duzgunluk mu
WIENER_TAPS_GRID = [5, 9, 17, 33]
ALPHA = 0.05
SELF_CHECK_TOLERANCE = 0.02
RESUME = True  # Aynı ayarlarla daha önce tamamlanan tohumları yeniden hesaplama.

RULES = """ÖNCEDEN YAZILAN KARAR KURALLARI
Birincil ölçüt: test BER'i. Birincil karşılaştırma: doğrulamada seçilmiş PI-ESN ile doğrulamada
seçilmiş ESN, aynı tohumda eşleştirilmiş; 'blok' düzeninde %10 ve %1 etiket, her SNR'da.
Test: tohumlar üzerinden eşleştirilmiş Wilcoxon, birincil aile içinde Benjamini-Hochberg, alfa = 0,05.
K1  PI-ESN'in BER'i ESN'den düşük ve düzeltilmiş p < 0,05 ise 'ESN'e göre kazanç' denir.
K2  Aynı hücrede PI-ESN'in BER'i duzgunluk kontrolünden de düşük ve p < 0,05 ise kazanç fiziğe
    özgüdür; değilse 'düzenleyici etkisi' olarak raporlanır.
K3  Aynı hücrede PI-ESN'in ortalama BER'i klasik ve Wiener alıcıdan da düşükse 'alıcı üstünlüğü'
    denir; değilse kazanç yalnızca ESN'e göredir.
K4  BER farkı gösterilemez ama est_mse_x ve corr_x birlikte iyileşirse (p < 0,05, düzeltilmemiş)
    sonuç 'yalnızca durum kestirimi kazanımı' olarak raporlanır.
İkincil ve betimsel: 'daginik' düzeni, %100 etiket, etiket verimliliği eğrisi (BER - etiket oranı),
bütün ayarların test sonuçları. Bunlardan üstünlük iddiası çıkarılmaz.
"""

TC = demo.TRAIN_CONFIG
BETA = demo.BETA
DECIM = demo.CARRIER_DECIMATION
DT_EFF = demo.EFFECTIVE_DT
WASHOUT = TC["washout"]
N_TAPS = demo.N_TAPS_MULTIPATH
MAP_SUBSTEPS = int(TC["map_substeps"])
EPOCHS_PRE, EPOCHS_FINE = int(TC["epochs_pretrain"]), int(TC["epochs_finetune"])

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

RUN_CONFIG = {
    "snr_db": SNR_DB, "channel": CHANNEL, "pilot_bits": PILOT_BITS, "validation_bits": VALIDATION_BITS,
    "test_trajectories_per_seed": TEST_TRAJECTORIES_PER_SEED, "test_bits": TEST_BITS,
    "n_reservoir": N_RESERVOIR, "label_fractions": LABEL_FRACTIONS, "label_patterns": LABEL_PATTERNS,
    "ridge_grid": RIDGE_GRID, "weight_grid": WEIGHT_GRID, "wiener_taps_grid": WIENER_TAPS_GRID,
    "train_config": TC, "beta": BETA, "dt": demo.DT, "carrier_decimation": DECIM, "n_taps": N_TAPS,
    "phys_seam_guard": channel.MAX_DELAY, "source_archive_sha256": globals().get("SOURCE_ARCHIVE_SHA256"),
}
# Tohum listesi etikete girmez: listeye tohum eklemek eski tohumları geçersiz kılmaz.
CONFIG_TAG = sha256(json.dumps(RUN_CONFIG, sort_keys=True).encode("utf-8")).hexdigest()[:10]
OUT_DIR = SOURCE_DIR.parent / "results" / f"seyrek_etiket_{CONFIG_TAG}"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save(frame_or_text, name: str) -> Path:
    path = OUT_DIR / name
    if isinstance(frame_or_text, pd.DataFrame):
        frame_or_text.to_csv(path, index=False)
    else:
        path.write_text(frame_or_text, encoding="utf-8")
    if "sync_to_drive" in globals():
        sync_to_drive(path)
    return path


seeding.enable_determinism(True)
params = chua.ChuaParams()
device = esn.get_device()
print(f"Aygıt: {device} | ayar etiketi: {CONFIG_TAG} | çıktı: {OUT_DIR}")
print(RULES)
save(RULES, "kurallar.txt")
save(json.dumps({**RUN_CONFIG, "train_seeds": TRAIN_SEEDS, "alpha": ALPHA, "primary_sets": PRIMARY_SETS},
                ensure_ascii=False, indent=2), "ayarlar.json")


# ------------------------------------------------------------ taşıyıcılar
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
    return W.detach(), b.detach(), data.detach().cpu().numpy(), extra.cpu().numpy()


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
    if residual_error > 1e-3 or max(train_errors) > SELF_CHECK_TOLERANCE:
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


def metric_columns(val: dict, tests: list) -> dict:
    return {
        "val_errors": int(val["errors"]), "val_bits": VALIDATION_BITS, "val_margin": float(val["margin"]),
        "test_errors": int(sum(int(t["errors"]) for t in tests)), "test_bits": TEST_BITS * len(tests),
        "test_margin": float(np.mean([t["margin"] for t in tests])),
        **{k: float(np.mean([t[k] for t in tests])) for k in ("est_mse_x", "est_mse_y", "est_mse_z", "corr_x")},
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


# ------------------------------------------------------------ tek tohum
_self_checked = False


def run_seed(seed: int, carriers: np.ndarray) -> pd.DataFrame:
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

    rows = []
    for snr_db in SNR_DB:
        link = links[snr_db]
        evaluation = [("val", 0, link["val"])] + [("test", i, item) for i, item in enumerate(link["test"])]
        S = res[(snr_db, "pilot", 0, "ref")][WASHOUT:]
        Y = torch.as_tensor(pilot_state[WASHOUT:], dtype=torch.float32, device=device)

        classical = [score_numpy(item["ref"], item["data"], item["truth"][:, 0], item["bits"])
                     for _, _, item in evaluation]

        for label_set in LABEL_SETS:
            labelled = label_indices(seed, label_set, len(pilot_state))
            common = {"train_seed": seed, "snr_db": snr_db, "label_set": label_set["name"],
                      "pattern": label_set["pattern"], "fraction": label_set["fraction"], "n_labels": len(labelled)}
            empty = {"ridge": np.nan, "weight": np.nan, "n_taps": np.nan,
                     "final_data_loss": np.nan, "final_extra_loss": np.nan}

            rows.append({**common, "arm": "klasik", **empty, **metric_columns(classical[0], classical[1:])})

            for n_taps in WIENER_TAPS_GRID:
                w = wiener_fit(link["pilot"]["ref"], pilot_state[:, 0], labelled, n_taps)
                scores = [score_numpy(lin.apply_fir(item["ref"], w), lin.apply_fir(item["data"], w),
                                      item["truth"][:, 0], item["bits"]) for _, _, item in evaluation]
                rows.append({**common, "arm": "wiener", **empty, "n_taps": n_taps,
                             **metric_columns(scores[0], scores[1:])})

            lab = torch.as_tensor(labelled - WASHOUT, dtype=torch.long, device=device)
            W, b, data_loss, extra_loss = train_label_set(S, Y, lab, CONFIGS)
            scores = [score_torch(W, b, res[(snr_db, part, i, "ref")], res[(snr_db, part, i, "data")],
                                  as_truth(item), as_sign(item)) for part, i, item in evaluation]
            for c, cfg in enumerate(CONFIGS):
                per_stream = [{k: v[c] for k, v in s.items()} for s in scores]
                rows.append({**common, "arm": cfg["arm"], "ridge": cfg["ridge"], "weight": cfg["weight"],
                             "n_taps": np.nan, "final_data_loss": float(data_loss[c]),
                             "final_extra_loss": float(extra_loss[c]),
                             **metric_columns(per_stream[0], per_stream[1:])})

    frame = pd.DataFrame(rows)
    # Seçim: en az doğrulama hatası; eşitlikte en büyük korelatör payı; sonra ızgara sırası.
    ranked = frame.assign(_margin=frame["val_margin"].fillna(-np.inf)).sort_values(
        ["val_errors", "_margin"], ascending=[True, False], kind="stable")
    frame["secilen"] = False
    frame.loc[ranked.groupby(["snr_db", "label_set", "arm"], sort=False).head(1).index, "secilen"] = True
    del res
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return frame


# ------------------------------------------------------------ bütün tohumlar
drive_dir = globals().get("DRIVE_RESULTS_DIR")
frames, pending = {}, []
for seed in TRAIN_SEEDS:
    seed_path = OUT_DIR / f"tohum_{seed}.csv"
    # Oturum yeniden başladıysa tamamlanan tohumlar Drive'daki kopyadan geri alınır.
    drive_copy = drive_dir / OUT_DIR.name / seed_path.name if drive_dir else None
    if RESUME and not seed_path.is_file() and drive_copy is not None and drive_copy.is_file():
        shutil.copy2(drive_copy, seed_path)
    if RESUME and seed_path.is_file():
        frames[seed] = pd.read_csv(seed_path, float_precision="round_trip")
    else:
        pending.append(seed)
print(f"Kayıtlı tohum: {len(frames)} | hesaplanacak tohum: {len(pending)}", flush=True)

if pending:
    rows_per_seed = 2 + TEST_TRAJECTORIES_PER_SEED
    n_chips = max(PILOT_BITS, VALIDATION_BITS, TEST_BITS) * BETA
    probe = simulate_carriers(pending[:1], rows_per_seed, 20)[0]
    library = chua.simulate_batch(n_steps=20 * DECIM, batch=rows_per_seed, dt=demo.DT, p=params,
                                  seed=seeding.aux_seq(pending[0], "sparse.carriers"), record_every=DECIM)
    if not np.allclose(probe, library, rtol=0.0, atol=1e-12):
        raise RuntimeError("simulate_carriers, chua.simulate_batch ile uyuşmuyor.")
    start = perf_counter()
    print(f"Chua yörüngeleri üretiliyor ({len(pending) * rows_per_seed} yörünge, {n_chips * DECIM} RK4 adımı)...",
          flush=True)
    all_carriers = simulate_carriers(pending, rows_per_seed, n_chips)
    print(f"Yörüngeler hazır: {perf_counter() - start:.0f} sn", flush=True)
    for index, seed in enumerate(pending, start=1):
        start = perf_counter()
        frames[seed] = run_seed(seed, all_carriers[index - 1])
        save(frames[seed], f"tohum_{seed}.csv")
        print(f"Tohum {seed} ({index}/{len(pending)}): {perf_counter() - start:.0f} sn", flush=True)
    del all_carriers

results = pd.concat([frames[seed] for seed in TRAIN_SEEDS], ignore_index=True)
results["ber"] = results["test_errors"] / results["test_bits"]
results["val_ber"] = results["val_errors"] / results["val_bits"]


# ------------------------------------------------------------ analiz
def ordered(frame: pd.DataFrame) -> pd.DataFrame:
    keys = pd.DataFrame({
        "_s": frame["snr_db"],
        "_l": frame["label_set"].map({name: i for i, name in enumerate(LABEL_SET_ORDER)}),
        "_a": frame["arm"].map({name: i for i, name in enumerate(ARM_ORDER)}) if "arm" in frame else 0,
    })
    return frame.loc[keys.sort_values(["_s", "_l", "_a"], kind="stable").index].reset_index(drop=True)


def wilcoxon_p(deltas) -> float:
    d = np.asarray(deltas, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2 or not np.any(d):
        return float("nan")
    try:
        return float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def bh_adjust(p_values) -> np.ndarray:
    """Benjamini-Hochberg. Hesaplanamayan p değerleri aile büyüklüğüne sayılır, anlamlı sayılmaz."""
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan)
    finite = np.where(np.isfinite(p))[0]
    order = finite[np.argsort(p[finite])]
    adjusted = p[order] * len(p) / np.arange(1, len(order) + 1)
    out[order] = np.minimum(np.minimum.accumulate(adjusted[::-1])[::-1], 1.0)
    return out


selected = results[results["secilen"]].copy()

# 1) Kol başına özet: doğrulamada seçilen ayarın test sonucu, tohumlar üzerinden.
summary = ordered(selected.groupby(["snr_db", "label_set", "arm"], as_index=False).agg(
    tohum=("train_seed", "nunique"), etiket=("n_labels", "first"),
    hata=("test_errors", "sum"), bit=("test_bits", "sum"), ber=("ber", "mean"),
    mse_x=("est_mse_x", "mean"), corr_x=("corr_x", "mean"),
    ridge_medyan=("ridge", "median"), agirlik_medyan=("weight", "median"), n_taps_medyan=("n_taps", "median"),
    ridge_alt_sinirda=("ridge", lambda s: int((s == min(RIDGE_GRID)).sum())),
    ridge_ust_sinirda=("ridge", lambda s: int((s == max(RIDGE_GRID)).sum())),
    agirlik_alt_sinirda=("weight", lambda s: int((s == min(WEIGHT_GRID)).sum())),
    agirlik_ust_sinirda=("weight", lambda s: int((s == max(WEIGHT_GRID)).sum())),
))

# 2) Eşleştirilmiş karşılaştırmalar (aynı tohum, SNR ve etiket kümesi).
PAIRS = [("piesn", "esn"), ("piesn", "duzgunluk"), ("piesn", "wiener"), ("piesn", "klasik"),
         ("duzgunluk", "esn"), ("esn", "wiener"), ("esn", "klasik")]
METRICS = ["ber", "est_mse_x", "corr_x"]
HIGHER_IS_BETTER = {"corr_x"}
comparison_rows = []
for metric in METRICS:
    wide = selected.pivot(index=["snr_db", "label_set", "train_seed"], columns="arm", values=metric)
    for (snr_db, label_set), g in wide.groupby(level=["snr_db", "label_set"]):
        for a, b_arm in PAIRS:
            delta = (g[a] - g[b_arm]).to_numpy(dtype=float)
            better = delta > 0 if metric in HIGHER_IS_BETTER else delta < 0
            comparison_rows.append({
                "snr_db": snr_db, "label_set": label_set, "a": a, "b": b_arm, "olcut": metric,
                "tohum": int(np.isfinite(delta).sum()), "ort_a": float(g[a].mean()), "ort_b": float(g[b_arm].mean()),
                "fark": float(np.nanmean(delta)), "iyi": int(better.sum()), "esit": int((delta == 0).sum()),
                "kotu": int((~better & (delta != 0)).sum()), "p": wilcoxon_p(delta),
            })
comparisons = pd.DataFrame(comparison_rows)
is_primary = (comparisons["a"].eq("piesn") & comparisons["b"].eq("esn") & comparisons["olcut"].eq("ber")
              & comparisons["label_set"].isin(PRIMARY_SETS))
comparisons["birincil"] = is_primary
comparisons["p_bh"] = np.nan
comparisons.loc[is_primary, "p_bh"] = bh_adjust(comparisons.loc[is_primary, "p"])
comparisons = ordered(comparisons.assign(arm=comparisons["a"])).drop(columns="arm")


def lookup(snr_db, label_set, a, b_arm, metric):
    hit = comparisons[comparisons["snr_db"].eq(snr_db) & comparisons["label_set"].eq(label_set)
                      & comparisons["a"].eq(a) & comparisons["b"].eq(b_arm) & comparisons["olcut"].eq(metric)]
    return hit.iloc[0]


def significant(row, column="p") -> bool:
    return bool(np.isfinite(row[column]) and row[column] < ALPHA)


# 3) Önceden yazılan kuralların uygulanması.
verdict_rows = []
for _, row in comparisons[comparisons["birincil"]].iterrows():
    snr_db, label_set = row["snr_db"], row["label_set"]
    if significant(row, "p_bh") and row["fark"] < 0:
        control = lookup(snr_db, label_set, "piesn", "duzgunluk", "ber")
        physics_specific = significant(control) and control["fark"] < 0
        beats_baselines = all(lookup(snr_db, label_set, "piesn", other, "ber")["fark"] < 0
                              for other in ("klasik", "wiener"))
        if not physics_specific:
            verdict = "K1 sağlandı, K2 sağlanmadı: ESN'e göre kazanç var ama duzgunluk kontrolünden ayrışmıyor"
        elif not beats_baselines:
            verdict = "K1 ve K2 sağlandı, K3 sağlanmadı: kazanç fiziğe özgü ama klasik veya Wiener geçilemedi"
        else:
            verdict = "K1, K2 ve K3 sağlandı: alıcı üstünlüğü"
    elif significant(row, "p_bh") and row["fark"] > 0:
        verdict = "PI-ESN'in BER'i ESN'den yüksek"
    else:
        mse = lookup(snr_db, label_set, "piesn", "esn", "est_mse_x")
        corr = lookup(snr_db, label_set, "piesn", "esn", "corr_x")
        if significant(mse) and mse["fark"] < 0 and significant(corr) and corr["fark"] > 0:
            verdict = "K4: BER farkı gösterilemedi, yalnızca durum kestirimi kazanımı"
        else:
            verdict = "BER farkı gösterilemedi"
    verdict_rows.append({"snr_db": snr_db, "label_set": label_set, "fark_ber": row["fark"],
                         "iyi": row["iyi"], "esit": row["esit"], "kotu": row["kotu"],
                         "p": row["p"], "p_bh": row["p_bh"], "karar": verdict})
verdicts = pd.DataFrame(verdict_rows)

# 4) Bütün ayarların tohum ortalaması (duyarlılık eğrileri) ve teste bakılarak bulunan en iyi sabit
#    ayar. İkincisi iyimser bir üst sınırdır; iddia için kullanılmaz.
sensitivity = results[results["arm"].ne("klasik")].groupby(
    ["snr_db", "label_set", "arm", "ridge", "weight", "n_taps"], dropna=False, as_index=False
).agg(tohum=("train_seed", "nunique"), val_ber=("val_ber", "mean"), ber=("ber", "mean"),
      mse_x=("est_mse_x", "mean"), corr_x=("corr_x", "mean"), secilme=("secilen", "sum"))
oracle = ordered(sensitivity.loc[sensitivity.groupby(["snr_db", "label_set", "arm"])["ber"].idxmin()])

pd.set_option("display.max_rows", 200, "display.max_columns", 40, "display.width", 250)
n_seeds = results["train_seed"].nunique()
print(f"\n{n_seeds} tohum | tohum başına {TEST_TRAJECTORIES_PER_SEED * TEST_BITS} test biti | "
      f"{PILOT_BITS} pilot biti | {VALIDATION_BITS} doğrulama biti")
print("\nKARAR (birincil karşılaştırma: PI-ESN - ESN, test BER'i; negatif fark PI-ESN lehine)")
display(verdicts)
print("\nÖZET: doğrulamada seçilen ayarın test sonucu. *_sinirda sütunları, seçilen ayarın kaç tohumda "
      "ızgaranın ucuna denk geldiğini verir.")
display(summary)
print("\nPI-ESN'in eşleştirilmiş karşılaştırmaları (fark = a - b; ber ve est_mse_x için negatif, "
      "corr_x için pozitif fark a lehine; birincil satırlar dışında p düzeltilmemiştir)")
display(comparisons[comparisons["a"].eq("piesn") & (comparisons["olcut"].eq("ber") | comparisons["b"].eq("esn"))])
print("\nTeste bakılarak bulunan en iyi sabit ayar (iyimser üst sınır; iddia için kullanılmaz)")
display(oracle)

# ------------------------------------------------------------ kayıt
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
outputs = [
    save(results, "butun_ayarlar.csv"),
    save(ordered(selected), "secilen_ayarlar.csv"),
    save(summary, "ozet.csv"),
    save(comparisons, "karsilastirmalar.csv"),
    save(verdicts, "karar.csv"),
    save(sensitivity, "duyarlilik.csv"),
    save(oracle, "en_iyi_sabit_ayar.csv"),
    OUT_DIR / "kurallar.txt",
    OUT_DIR / "ayarlar.json",
]
archive = OUT_DIR.parent / f"IP2_seyrek_etiket_{stamp}.zip"
with ZipFile(archive, "w", ZIP_DEFLATED) as zf:
    for path in outputs:
        zf.write(path, path.name)
if "sync_to_drive" in globals():
    sync_to_drive(archive)
files.download(str(archive))
