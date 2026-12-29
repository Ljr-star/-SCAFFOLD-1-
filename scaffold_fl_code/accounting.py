"""Traffic and energy accounting, and assembly of the paper-style tables.

Implements the unified scope of Table 15 (Section 5.10.2): 80 rounds, 30 sampled
clients per round, uplink = model update (quantized values, scaling factors,
sparse indices, metadata) + control-variable increment, downlink = broadcast of
the global model, and end-to-end total.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from compression import (control_payload_bytes, downlink_payload_bytes,
                         model_payload_bytes, retention_ratio)
from config import Config
from resource_traces import DevicePopulation


def account_per_client(cfg: Config, k: float, compressed: bool, carry_control: bool,
                       broadcast_bits: int = 8) -> Dict[str, float]:
    """Per-client per-round payloads in MB (decimal megabytes)."""
    d = cfg.model_params
    model_mb = (model_payload_bytes(k, d, cfg.value_bits, cfg.index_bits,
                                    cfg.scale_block, cfg.header_bytes) if compressed
                else d * 4.0 + cfg.header_bytes) / 1e6
    ctrl_mb = (control_payload_bytes(cfg.kc, d, cfg.control_bits, cfg.scale_block,
                                     cfg.header_bytes) if (carry_control and compressed)
               else (d * 4.0 + cfg.header_bytes) if carry_control else 0.0) / 1e6
    if compressed:
        # 8-bit quantised global model only (Table 15, Ours row)
        down_mb = downlink_payload_bytes(d, broadcast_bits) / 1e6
    else:
        # full-precision broadcast of the model and, when carried, the control variate
        streams = 2 if carry_control else 1
        down_mb = downlink_payload_bytes(d, 32) * streams / 1e6
    return {"model_mb": model_mb, "control_mb": ctrl_mb, "downlink_mb": down_mb}


def table15_reference(cfg: Config, seed: int = 0) -> Dict[str, Dict[str, float]]:
    """Analytical Table 15 for the paper configuration (no training required)."""
    pop = DevicePopulation(cfg, seed)
    k = retention_ratio(pop.feat[:, 2], cfg.k_base, cfg.lam, cfg.k_min, cfg.k_max)
    n_rounds, n_per = cfg.rounds, cfg.clients_per_round
    d = cfg.model_params

    def total(kk: float, compressed: bool, ctrl: bool, bits: int) -> Dict[str, float]:
        p = account_per_client(cfg, kk, compressed, ctrl, bits)
        up = (p["model_mb"] + p["control_mb"]) * n_per * n_rounds
        down = p["downlink_mb"] * n_per * n_rounds
        return {"model_mb": p["model_mb"] * n_per * n_rounds,
                "control_mb": p["control_mb"] * n_per * n_rounds,
                "uplink_mb": up, "downlink_mb": down, "e2e_mb": up + down}

    k_mean = float(k.mean())
    rows = {
        "FedAvg / FedProx / FedDyn / HeteroSync": total(1.0, False, False, 32),
        "SCAFFOLD (full-precision)": total(1.0, False, True, 32),
        "Ours (full framework)": total(k_mean, True, True, 8),
        "SCAFFOLD + Top-k + Q + Semi-sync (no grouping)": total(0.05, True, True, 8),
    }
    ref = rows["SCAFFOLD (full-precision)"]["e2e_mb"]
    for name in rows:
        rows[name]["ratio_vs_scaffold"] = ref / rows[name]["e2e_mb"]
    return rows


def format_table(rows: Dict[str, Dict[str, float]]) -> str:
    hdr = ("| Method | Model stream (MB) | Control stream (MB) | Uplink (MB) | Downlink (MB) | "
           "End-to-end (MB) | Ratio vs full SCAFFOLD |")
    sep = "|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for name, r in rows.items():
        ratios = f"{r['ratio_vs_scaffold']:.1f}x" if r.get("ratio_vs_scaffold") else "-"
        lines.append(f"| {name} | {r['model_mb']:,.0f} | {r['control_mb']:,.0f} | {r['uplink_mb']:,.0f} | "
                     f"{r['downlink_mb']:,.0f} | {r['e2e_mb']:,.0f} | {ratios} |")
    return "\n".join(lines)


def aggregate_runs(results: List) -> Dict[str, Dict[str, float]]:
    """Aggregate per-seed results into the mean +/- std figures of Table 2."""
    by_method: Dict[str, List] = {}
    for r in results:
        by_method.setdefault(r.method, []).append(r)
    out = {}
    for method, runs in by_method.items():
        acc = np.array([x.final_accuracy for x in runs]) * 100
        part = np.array([x.participation for x in runs])
        up = np.array([x.uplink_mb for x in runs])
        down = np.array([x.downlink_mb for x in runs])
        r85 = [x.rounds_to(0.85) for x in runs]
        out[method] = {
            "accuracy_mean": float(acc.mean()), "accuracy_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
            "rounds_to_85": float(np.mean([v for v in r85 if v is not None])) if any(r85) else float("nan"),
            "participation": float(part.mean()), "participation_std": float(part.std(ddof=1)) if len(part) > 1 else 0.0,
            "uplink_mb": float(up.mean()), "downlink_mb": float(down.mean()),
            "e2e_mb": float(up.mean() + down.mean()),
            "energy_kj_per_round": float(np.mean([x.energy_kj for x in runs])),
            "blockage": float(np.mean([x.blockage for x in runs])),
            "waiting_s": float(np.mean([x.waiting for x in runs])),
            "per_seed_accuracy": acc.tolist(),
        }
    return out


def format_main_table(agg: Dict[str, Dict[str, float]]) -> str:
    hdr = ("| Method | Test accuracy (%) | Rounds to 85% | Effective participation | Uplink (MB, whole run) | "
           "Downlink (MB) | End-to-end (MB, whole run) | Energy per round (kJ) |")
    sep = "|---|---|---|---|---|---|---|---|"
    lines = [hdr, sep]
    for name, r in agg.items():
        lines.append(
            f"| {name} | {r['accuracy_mean']:.1f} +/- {r['accuracy_std']:.1f} | {r['rounds_to_85']:.0f} | "
            f"{r['participation']:.2f} +/- {r['participation_std']:.2f} | {r['uplink_mb']:,.0f} | "
            f"{r['downlink_mb']:,.0f} | {r['e2e_mb']:,.0f} | {r['energy_kj_per_round']:.1f} |")
    return "\n".join(lines)
