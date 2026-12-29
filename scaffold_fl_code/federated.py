"""Federated simulation: round loop, time-window admission, aggregation
weights (Formula (7)), global control-variate update (Formula (8)) and the
traffic / energy accounting of Section 5.10.2.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import Config
from compression import (ControlErrorFeedback, ErrorFeedback, control_payload_bytes,
                         downlink_payload_bytes, model_payload_bytes, retention_ratio)
from engines import (NumpyMLP, evaluate_torch, local_update_numpy, local_update_torch,
                     make_synthetic_federated, _build_torch)
from resource_traces import DevicePopulation, RoundTrace, GROUPS, energy_per_round


# --------------------------------------------------------------------------- #
# Method registry (Table 2 and Table 9 of the manuscript)
# --------------------------------------------------------------------------- #
METHODS: Dict[str, Dict] = {
    "fedavg": dict(cv=False, comp=False, window=False, diff=False, scheme="W1", mu=0.0, buffered=False),
    "fedprox": dict(cv=False, comp=False, window=False, diff=False, scheme="W1", mu=None, buffered=False),
    "scaffold": dict(cv=True, comp=False, window=False, diff=False, scheme="W1", mu=0.0, buffered=False),
    "scaffold_topk": dict(cv=True, comp=True, window=False, diff=False, scheme="W1", mu=0.0,
                          buffered=False, fixed_k=0.05),
    "no_grouping": dict(cv=True, comp=True, window=True, diff=False, scheme="W1", mu=0.0,
                        buffered=False, fixed_k=0.05),
    "ours": dict(cv=True, comp=True, window=True, diff=True, scheme="W4", mu=0.0, buffered=False),
    "ours_w5": dict(cv=True, comp=True, window=True, diff=True, scheme="W5", mu=0.0, buffered=False),
    "fedbuff": dict(cv=False, comp=False, window=False, diff=False, scheme="W1", mu=0.0,
                    buffered=True, staleness_bound=4, decay=0.5),
}


@dataclass
class RoundRecord:
    round: int
    accuracy: float
    n_sampled: int
    n_admitted: int
    waiting: float
    uplink_mb: float
    downlink_mb: float
    energy_kj: float
    cache_norm: float = 0.0


@dataclass
class Result:
    method: str
    seed: int
    history: List[RoundRecord] = field(default_factory=list)

    # -- derived metrics ----------------------------------------------------- #
    @property
    def final_accuracy(self) -> float:
        return self.history[-1].accuracy if self.history else 0.0

    def rounds_to(self, target: float) -> Optional[int]:
        for r in self.history:
            if r.accuracy >= target:
                return r.round
        return None

    @property
    def participation(self) -> float:
        return float(np.mean([h.n_admitted / h.n_sampled for h in self.history]))

    @property
    def blockage(self) -> float:
        return float(np.mean([h.n_admitted < 0.5 * h.n_sampled for h in self.history]))

    @property
    def uplink_mb(self) -> float:
        return float(sum(h.uplink_mb for h in self.history))

    @property
    def downlink_mb(self) -> float:
        return float(sum(h.downlink_mb for h in self.history))

    @property
    def e2e_mb(self) -> float:
        return self.uplink_mb + self.downlink_mb

    @property
    def energy_kj(self) -> float:
        return float(np.mean([h.energy_kj for h in self.history])) if self.history else 0.0

    @property
    def waiting(self) -> float:
        return float(np.mean([h.waiting for h in self.history])) if self.history else 0.0


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #
def run_simulation(cfg: Config, method: str, seed: int, verbose: bool = False) -> Result:
    spec = METHODS[method]
    rng = np.random.default_rng(seed)

    pop = DevicePopulation(cfg, seed)
    trace = RoundTrace(cfg, seed)
    n = cfg.n_clients
    d = cfg.model_params

    # ---------------- engine set-up ----------------------------------------- #
    if cfg.engine == "torch":
        model, clients, test_set, n_by_client = _build_torch(cfg, seed)
        dim = sum(p.numel() for p in model.parameters())
        w = np.concatenate([p.detach().numpy().ravel() for p in model.parameters()])
    else:
        data, test_set, n_by_client = make_synthetic_federated(cfg, seed)
        model = NumpyMLP(cfg.synthetic_dim, cfg.synthetic_hidden, cfg.n_classes, seed=seed)
        dim = model.dim
        w = model.flat().copy()

    n_bar = float(np.mean(n_by_client))
    # uniform local configuration for the non-differentiated baselines
    uni_epochs = int(round(np.mean(list(cfg.epochs_by_group.values()))))
    uni_batch = int(round(np.mean(list(cfg.batch_by_group.values()))))

    c_global = np.zeros(dim)                 # global control variate
    c_local = np.zeros((n, dim))             # per-client control variates
    ef_model = {i: ErrorFeedback(dim, spec.get("fixed_k", cfg.k_base), cfg.value_bits, cfg.scale_block)
                for i in range(n)}
    ef_ctrl = {i: ControlErrorFeedback(dim, cfg.kc, cfg.control_bits, cfg.scale_block)
               for i in range(n)}
    cached_inc = np.zeros((n, dim))          # last normalised control increment (W5 cache)
    cached_inc_valid = np.zeros(n, dtype=bool)
    w_hist = [w.copy()]                      # recent global models (staleness snapshots)

    result = Result(method=method, seed=seed)

    for t in range(cfg.rounds):
        lr_t = cfg.lr * (cfg.lr_decay ** t)
        sampled = rng.choice(n, size=cfg.clients_per_round, replace=False)
        groups = pop.group_names()[sampled]
        b_norm = pop.feat[sampled, 2]
        bw = pop.bw_mbps[sampled]

        # ---- bandwidth-adaptive retention (Formula (5)) -------------------- #
        if spec["comp"]:
            if spec.get("fixed_k") is not None:
                k_vec = np.full(len(sampled), spec["fixed_k"])
            else:
                k_vec = retention_ratio(b_norm, cfg.k_base, cfg.lam, cfg.k_min, cfg.k_max)
        else:
            k_vec = np.ones(len(sampled))

        # ---- payloads (MB) -------------------------------------------------- #
        model_mb = np.array([
            (model_payload_bytes(k, d, cfg.value_bits, cfg.index_bits, cfg.scale_block, cfg.header_bytes)
             if spec["comp"] else d * 4.0 + cfg.header_bytes) for k in k_vec]) / 1e6
        ctrl_mb = np.array([
            (control_payload_bytes(cfg.kc, d, cfg.control_bits, cfg.scale_block, cfg.header_bytes)
             if (spec["cv"] and spec["comp"])
             else (d * 4.0 + cfg.header_bytes) if spec["cv"] else 0.0) for _ in sampled]) / 1e6
        uplink_mb = model_mb + ctrl_mb
        if spec["comp"]:
            down_mb = downlink_payload_bytes(d, 8) / 1e6              # 8-bit global model
        else:
            down_mb = downlink_payload_bytes(d, 32) * (2 if spec["cv"] else 1) / 1e6

        # ---- latency, dropout and admission -------------------------------- #
        tr = trace.draw_round(sampled, groups, uplink_mb, bw)
        if cfg.synthetic_train_time > 0:
            train_time = np.full(len(sampled), cfg.synthetic_train_time)
        else:
            train_time = np.array([cfg.train_time_by_group[g] for g in groups])
        arrival = train_time + tr["upload_time"]
        trace.update_upload_history(groups, tr["upload_time"])

        if spec["buffered"]:
            admitted = ~tr["dropped"]                            # buffer never waits
            staleness = rng.integers(0, 4, size=len(sampled))
            decay_w = spec["decay"] ** staleness
        elif spec["window"]:
            deadlines = trace.deadlines(groups)
            slow = tr["upload_time"] > np.mean(tr["upload_time"])
            deadlines = deadlines * np.where(slow, 1.0 + cfg.deadline_extension, 1.0)
            admitted = (~tr["dropped"]) & (arrival <= deadlines)
            decay_w = np.ones(len(sampled))
        else:                                                    # synchronous
            admitted = ~tr["dropped"]
            decay_w = np.ones(len(sampled))

        if admitted.sum() == 0:                                   # never close a round empty
            order = np.argsort(arrival)
            admitted[order[0]] = True

        # ---- local training (Algorithm S1, lines 10-16) --------------------- #
        w_new = w.copy()
        updates: List[Tuple[int, np.ndarray, float, float, np.ndarray]] = []
        for j, ci in enumerate(sampled):
            if not admitted[j]:
                continue
            g = groups[j]
            if spec["diff"]:
                epochs, batch = cfg.epochs_by_group[g], cfg.batch_by_group[g]
            else:
                epochs, batch = uni_epochs, uni_batch
            c_i = c_local[ci] if spec["cv"] else np.zeros(dim)
            c_g = c_global if spec["cv"] else np.zeros(dim)
            mu = cfg.mu_prox if spec["mu"] is None else spec["mu"]
            # buffered asynchronous aggregation: the client may train on a stale
            # snapshot of the global model up to S versions old
            if spec["buffered"]:
                lag = int(staleness[j])
                w_base = w_hist[-1 - min(lag, len(w_hist) - 1)]
            else:
                w_base = w
            if cfg.engine == "torch":
                w_end, steps = local_update_torch(model, clients[ci], w_base, c_g, c_i, epochs, batch,
                                                  lr_t, cfg.weight_decay, mu, seed * 1000 + t * 64 + j)
            else:
                w_end, steps = local_update_numpy(model, data[ci], w_base, c_g, c_i, epochs, batch,
                                                  lr_t, cfg.weight_decay, mu, seed * 1000 + t * 64 + j)
            delta = w_end - w_base
            # model-update stream: Top-k + 8 bit + error feedback (Formula (6))
            if spec["comp"]:
                rec, _, _, _ = ef_model[ci].compress(delta)
            else:
                rec = delta
            # control-variate increment of the client (Section 2.2)
            if spec["cv"] and steps > 0:
                c_i_new = c_i - c_g + (w - w_end) / (steps * lr_t)
                dc = c_i_new - c_i
                if spec["comp"]:
                    dc_rec, _, _, _ = ef_ctrl[ci].compress(dc)
                else:
                    dc_rec = dc
                c_local[ci] = c_i_new
                cached_inc[ci] = dc_rec * (n_by_client[ci] / n_bar)   # normalised increment (Formula (8))
                cached_inc_valid[ci] = True
            else:
                dc_rec = np.zeros(dim)
            updates.append((ci, rec, n_by_client[ci], decay_w[j], dc_rec, steps))

        # ---- aggregation weights (Formula (7)) ------------------------------ #
        P = len(updates)
        lam = np.zeros(P)
        for idx, (ci, rec, ni, dw, dc, steps) in enumerate(updates):
            base = ni / n_bar
            if spec["scheme"] in ("W1", "W5"):
                lam[idx] = base * dw
            elif spec["scheme"] == "W2":
                lam[idx] = base * dw * 1.0                     # completion ratio = 1 (full epochs)
            elif spec["scheme"] == "W3":
                lam[idx] = base * (pop.score[ci] / pop.score.mean())
            else:                                               # W4
                lam[idx] = base * (pop.score[ci] / pop.score.mean()) * dw
        lam = lam / lam.sum()

        for idx, (ci, rec, ni, dw, dc, steps) in enumerate(updates):
            w_new = w_new + lam[idx] * rec

        # ---- global control variate (Formula (8)) --------------------------- #
        if spec["cv"]:
            incr = np.zeros(dim)
            for idx, (ci, rec, ni, dw, dc, steps) in enumerate(updates):
                incr += lam[idx] * dc * (ni / n_bar)
            if spec["scheme"] == "W5":
                # bias correction: cached increments of dropped clients enter with weight p / (1 - p)
                dropped = [ci for j, ci in enumerate(sampled) if not admitted[j] and cached_inc_valid[ci]]
                admit_rate = P / float(len(sampled))
                if dropped:
                    cache_term = np.mean([cached_inc[ci] for ci in dropped], axis=0)
                    # (1/|S|)[sum_P dc_i + p/(1-p) sum_D cache_i] = p*mean_P + (1-p)*mean_D
                    incr = admit_rate * incr + (1.0 - admit_rate) * cache_term
            c_global = c_global + incr          # weights already normalised (sum to 1)

        w = w_new
        w_hist.append(w.copy())
        if len(w_hist) > 6:
            w_hist.pop(0)

        # ---- evaluation ------------------------------------------------------ #
        if cfg.engine == "torch":
            import torch
            from torch.nn.utils import vector_to_parameters
            vector_to_parameters(torch.as_tensor(w, dtype=torch.float32), list(model.parameters()))
            acc = evaluate_torch(model, test_set)
        else:
            model.load(w)
            acc = model.accuracy(*test_set)

        admitted_idx = np.where(admitted)[0]
        waiting = float(np.max(arrival[admitted_idx])) if admitted_idx.size else float(cfg.window_tw)
        up_total = float(uplink_mb[admitted].sum())
        down_total = float(down_mb * admitted.sum())
        energy = energy_per_round(cfg, groups[admitted], train_time[admitted],
                                  tr["upload_time"][admitted], np.ones(admitted.sum(), dtype=bool))
        result.history.append(RoundRecord(round=t + 1, accuracy=acc, n_sampled=len(sampled),
                                          n_admitted=int(admitted.sum()), waiting=waiting,
                                          uplink_mb=up_total, downlink_mb=down_total,
                                          energy_kj=energy))
        if verbose and (t + 1) % 10 == 0:
            print(f"  [{method} seed {seed}] round {t+1}: acc={acc:.4f} admitted={admitted.sum()}/{len(sampled)}")
    return result
