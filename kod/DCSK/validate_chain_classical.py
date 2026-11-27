"""Classical-receiver chain validation on the harness's own test windows.

    python validate_chain_classical.py            # CONFIG's grid, 15 repeats
    python validate_chain_classical.py --out chain_classical.csv

Runs ONLY the non-learned classical correlator through the experiment
harness -- `run_experiment.CellCache`, i.e. the same trajectories, windows,
seeds, channel draws and BER bookkeeping the full grid uses -- over CONFIG's
channels x snr_db_grid x n_repeats, and prints `analysis.chain_validation`
(simulated vs analytic constant-Eb DCSK BER, AWGN cells) plus the multipath
classical BER. No learned receiver is trained, and nothing is selected on
the test window: the classical correlator has no tunable.

This is the WP2 closure check of the chain (modulator, channel, SNR / Eb/N0
definition, correlator) on the data the thesis will report on, so it can be
run before the hours-long grid exists.
"""
from __future__ import annotations
import argparse
import os
import sys

import numpy as np
import pandas as pd

_KOD_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _KOD_DIR not in sys.path:
    sys.path.insert(0, _KOD_DIR)

import analysis
from DCSK import dcsk
import provenance as pv
import run_experiment as rx


def classical_rows(cfg: dict, cache_dir: str | None = rx.TRAJECTORY_CACHE_DIR) -> pd.DataFrame:
    trajs = rx.build_repeat_trajectories(cfg, cache_dir=cache_dir)
    rows = []
    for channel_type in cfg["channels"]:
        for snr_db in cfg["snr_db_grid"]:
            for repeat in range(cfg["n_repeats"]):
                cache = rx.CellCache(trajs[repeat], cfg, channel_type, snr_db, repeat)
                bits = cache.test_transmission()["bits"]
                rx_bits = cache.baseline("classical")["rx_bits"]
                rows.append({"channel": channel_type, "snr_db": snr_db, "repeat": repeat,
                             "receiver": "classical", "n_bits": len(bits),
                             "n_errors": int(np.sum(bits != rx_bits)),
                             "ber": dcsk.ber(bits, rx_bits)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-repeats", type=int, default=rx.CONFIG["n_repeats"])
    ap.add_argument("--out", default=None, help="write the per-repeat rows to this CSV")
    ap.add_argument("--seed", type=int, default=rx.CONFIG["base_seed"], help="master seed")
    ap.add_argument("--no-trajectory-cache", action="store_true",
                    help="integrate the Chua trajectories without reading or writing a cache")
    args = ap.parse_args(argv)
    if args.n_repeats < 1:
        ap.error("--n-repeats must be >= 1")
    if args.out:   # [2026-10-17, step 18 (D3)] an existing output is refused before any work
        args.out = pv.results_path(args.out, __file__)
        pv.refuse_existing_output(args.out, script="validate_chain_classical")

    cfg = dict(rx.CONFIG, n_repeats=args.n_repeats, base_seed=args.seed)
    repro = rx.reproducibility_setup(cfg)
    print(f"[chain] base_seed={cfg['base_seed']} channels={cfg['channels']} snr_db={cfg['snr_db_grid']} repeats={cfg['n_repeats']} "
          f"x {cfg['n_test_bits']} test bits, carrier_decimation={cfg['carrier_decimation']}, "
          f"params={rx.CHUA_PARAMS}")
    cache_dir = None if args.no_trajectory_cache else rx.TRAJECTORY_CACHE_DIR
    df = classical_rows(cfg, cache_dir=cache_dir)
    if args.out:
        df.to_csv(args.out, index=False)
        pv.write_manifest(args.out, "validate_chain_classical.py", argv,
                          params=pv.params_dict(rx.CHUA_PARAMS), config=cfg,
                          trajectories=rx.TRAJECTORY_RECIPE, reproducibility=repro)

    cv = analysis.chain_validation(df, beta=rx.BETA)
    errs = df[df.channel == "awgn"].groupby("snr_db")["n_errors"].sum()
    cv["n_errors"] = cv["snr_db"].map(errs)
    with pd.option_context("display.width", 140):
        print("\n--- AWGN: simulated classical vs analytic constant-Eb DCSK ---")
        print(cv.to_string(index=False))
        mp = (df[df.channel == "multipath"].groupby("snr_db")
              .agg(ber_mean=("ber", "mean"), ber_std=("ber", "std"), n_errors=("n_errors", "sum"),
                   n_bits=("n_bits", "sum")).reset_index())
        if len(mp):
            print("\n--- multipath: classical BER (no closed form; the AWGN curve is the no-fading reference) ---")
            print(mp.to_string(index=False))
    ok = bool(len(cv)) and bool(cv["within_tolerance"].all())
    print(f"\n[chain] {'every AWGN cell within' if ok else 'NOT every AWGN cell within'} "
          f"|sim/analytic - 1| <= {analysis.CHAIN_TOLERANCE}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
