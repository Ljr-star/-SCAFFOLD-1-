"""Entry point of the simulator.

Examples
--------
python run_experiments.py --accounting            # Table 15 accounting only (no training)
python run_experiments.py --smoke                 # quick end-to-end check (NumPy engine)
python run_experiments.py --engine numpy --seeds 10 --rounds 80 --methods ours fedavg scaffold no_grouping
python run_experiments.py --engine torch --seeds 10   # CIFAR-10 / ResNet-18 (needs torch + torchvision)
"""
from __future__ import annotations

import argparse
import json
import os
from typing import List

import numpy as np

from accounting import (aggregate_runs, format_main_table, format_table,
                        table15_reference)
from config import Config
from federated import METHODS, run_simulation
from stats import summarise

DEFAULT_METHODS = ["fedavg", "fedprox", "scaffold", "scaffold_topk", "no_grouping", "ours", "ours_w5", "fedbuff"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resource-aware SCAFFOLD federated learning simulator")
    p.add_argument("--engine", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--rounds", type=int, default=80)
    p.add_argument("--clients", type=int, default=100)
    p.add_argument("--per-round", type=int, default=30, dest="per_round")
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--scheme", default="W4", help="aggregation weighting of the proposed method")
    p.add_argument("--out", default="results")
    p.add_argument("--accounting", action="store_true", help="print the Table 15 accounting and exit")
    p.add_argument("--smoke", action="store_true", help="tiny run: 2 seeds, 8 rounds")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> None:
    a = parse_args()
    cfg = Config(rounds=a.rounds, n_clients=a.clients, clients_per_round=a.per_round,
                 dropout_p=a.dropout, scheme=a.scheme, engine=a.engine)
    if a.smoke:
        cfg.rounds = min(cfg.rounds, 8)
        a.seeds = min(a.seeds, 2)
        cfg.synthetic_samples = 2000
        cfg.synthetic_dim = 32
        cfg.synthetic_hidden = 16
    os.makedirs(a.out, exist_ok=True)

    # ---------------- Table 15: stream-by-stream accounting ---------------- #
    print("=" * 78)
    print(f"Table 15 style accounting ({cfg.rounds} rounds, {cfg.clients_per_round} sampled clients per round)")
    ref = table15_reference(cfg)
    print(format_table(ref))
    with open(os.path.join(a.out, "table15_accounting.md"), "w", encoding="utf-8") as f:
        f.write(format_table(ref) + "\n")
    if a.accounting:
        return

    # ---------------- main comparison over seeds --------------------------- #
    results = []
    for method in a.methods:
        if method not in METHODS:
            print(f"[skip] unknown method {method}")
            continue
        for seed in range(a.seeds):
            print(f"running {method} seed {seed} ...", flush=True)
            results.append(run_simulation(cfg, method, seed, verbose=a.verbose))

    agg = aggregate_runs(results)
    print("=" * 78)
    print(f"Main comparison (mean over {a.seeds} seeds, {cfg.rounds}-round evaluation point)")
    print(format_main_table(agg))
    with open(os.path.join(a.out, "main_table.md"), "w", encoding="utf-8") as f:
        f.write(format_main_table(agg) + "\n")
    with open(os.path.join(a.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    # ---------------- Table 3 style statistics ------------------------------ #
    if "ours" in agg and a.seeds > 1:
        diffs = {}
        ours = np.array(agg["ours"]["per_seed_accuracy"])
        for other in ("fedavg", "fedprox", "fedbuff", "scaffold", "no_grouping"):
            if other in agg:
                diffs[f"Ours vs {other} (accuracy)"] = (ours, np.array(agg[other]["per_seed_accuracy"]))
        print("=" * 78)
        print("Paired two-sided t-tests with Holm-Bonferroni correction (Table 3 style)")
        txt = summarise(diffs)
        print(txt)
        with open(os.path.join(a.out, "statistics.md"), "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
