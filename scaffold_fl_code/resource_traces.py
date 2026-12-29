"""Device resource generation, K-Means grouping and per-round system traces.

Implements Section 2.1 (resource awareness, Formula (1) and Formula (2)),
Section 4.1 (distributions of CPU / memory / bandwidth) and the latency,
dropout and energy model of Section 4.2 and Section 5.9.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from config import Config

GROUPS = ("high", "medium", "low")


# --------------------------------------------------------------------------- #
# Device population (Section 4.1, Paragraph 2)
# --------------------------------------------------------------------------- #
def _truncated_normal(rng: np.random.Generator, mean: float, std: float,
                      lo: float, hi: float, size: int) -> np.ndarray:
    """Normal samples truncated to [lo, hi] by rejection (no clipping)."""
    out = np.empty(size)
    filled = 0
    while filled < size:
        draw = rng.normal(mean, std, size=(size - filled) * 2 + 16)
        keep = draw[(draw >= lo) & (draw <= hi)]
        take = min(len(keep), size - filled)
        out[filled:filled + take] = keep[:take]
        filled += take
    return out


def _truncated_lognormal(rng: np.random.Generator, mu: float, sigma: float,
                         lo: float, hi: float, size: int) -> np.ndarray:
    """Log-normal samples on [lo, hi] by rejection sampling (Section 4.1)."""
    out = np.empty(size)
    filled = 0
    while filled < size:
        draw = np.exp(rng.normal(mu, sigma, size=(size - filled) * 2 + 16))
        keep = draw[(draw >= lo) & (draw <= hi)]
        take = min(len(keep), size - filled)
        out[filled:filled + take] = keep[:take]
        filled += take
    return out


class DevicePopulation:
    """Resource profile of the N virtual clients.

    Attributes
    ----------
    cpu_ghz, mem_gb, bw_mbps : raw resource measurements
    feat : normalised feature matrix X_i = (C_i, M_i, B_i) of Formula (1)
    score : composite resource score R_i of Formula (2)
    groups : integer group index per client (0 high, 1 medium, 2 low)
    """

    def __init__(self, cfg: Config, seed: int):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        n = cfg.n_clients
        self.cpu_ghz = _truncated_normal(rng, cfg.cpu_mean_ghz, cfg.cpu_std_ghz,
                                         *cfg.cpu_range_ghz, size=n)
        self.mem_gb = rng.uniform(*cfg.mem_range_gb, size=n)
        self.bw_mbps = _truncated_lognormal(rng, cfg.bw_lognormal_mu, cfg.bw_lognormal_sigma,
                                            *cfg.bw_range_mbps, size=n)
        self.feat = self._normalise()
        self.score = (cfg.score_w_cpu * self.feat[:, 0]
                      + cfg.score_w_mem * self.feat[:, 1]
                      + cfg.score_w_bw * self.feat[:, 2])
        self.centres = self._quantile_init()
        self.groups = self._nearest_centroid(self.feat, self.centres)
        self._relabel_by_score()

    # -- Formula (1): min-max normalisation to [0, 1] ------------------------ #
    def _normalise(self) -> np.ndarray:
        cpu_lo, cpu_hi = self.cfg.cpu_range_ghz
        bw_lo, bw_hi = self.cfg.bw_range_mbps
        mem_lo, mem_hi = self.cfg.mem_range_gb
        c = (self.cpu_ghz - cpu_lo) / (cpu_hi - cpu_lo)
        m = (self.mem_gb - mem_lo) / (mem_hi - mem_lo)
        b = (self.bw_mbps - bw_lo) / (bw_hi - bw_lo)
        return np.stack([c, m, b], axis=1)

    # -- quantile initialisation of the three centres (Section 4.1) ---------- #
    def _quantile_init(self) -> np.ndarray:
        q33, q67 = np.percentile(self.score, [33.3, 66.7])
        hi = self.feat[self.score >= q67]
        lo = self.feat[self.score <= q33]
        mid = self.feat[(self.score > q33) & (self.score < q67)]
        return np.stack([hi.mean(0), mid.mean(0), lo.mean(0)], axis=0)

    @staticmethod
    def _nearest_centroid(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
        d = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(-1)
        return d.argmin(1)

    def _relabel_by_score(self) -> None:
        order = np.argsort([self.feat[self.groups == g].mean() if np.any(self.groups == g) else 0
                            for g in range(3)])[::-1]
        mapping = {old: new for new, old in enumerate(order)}
        self.groups = np.array([mapping[g] for g in self.groups])
        self.centres = self.centres[order]

    # -- re-clustering trigger of Section 2.1 -------------------------------- #
    def maybe_recluster(self, new_feat: np.ndarray, threshold: float = 0.15) -> bool:
        if np.max(np.abs(new_feat - self.feat)) <= threshold:
            return False
        idx = np.linalg.norm(new_feat - self.feat, axis=1) > threshold
        self.feat = new_feat
        self.groups[idx] = self._nearest_centroid(new_feat[idx], self.centres)
        return True

    # -- helpers -------------------------------------------------------------- #
    def group_names(self) -> np.ndarray:
        return np.array([GROUPS[g] for g in self.groups])

    def group_masks(self) -> Dict[str, np.ndarray]:
        return {g: self.groups == i for i, g in enumerate(GROUPS)}

    def group_statistics(self) -> Dict[str, Dict[str, float]]:
        stats = {}
        for i, g in enumerate(GROUPS):
            m = self.groups == i
            stats[g] = dict(n=int(m.sum()), cpu_ghz=float(self.cpu_ghz[m].mean()),
                            mem_gb=float(self.mem_gb[m].mean()),
                            bw_mbps=float(self.bw_mbps[m].mean()),
                            feat_mean=float(self.feat[m].mean()))
        return stats


# --------------------------------------------------------------------------- #
# Latency, dropout and energy traces (Section 4.2 Paragraph 5, Section 5.9)
# --------------------------------------------------------------------------- #
class RoundTrace:
    """Per-round system trace shared by every method (same seeds)."""

    def __init__(self, cfg: Config, seed: int):
        self.rng = np.random.default_rng(1000 + seed)
        self.cfg = cfg
        # group-wise upload-latency history for the scheduling rule (Section 2.1 / Algorithm 1, line 4)
        self._upload_ema: Dict[str, float] = {g: 1.0 for g in GROUPS}
        self._hist: Dict[str, list] = {g: [] for g in GROUPS}

    def draw_round(self, sampled: np.ndarray, groups: np.ndarray,
                   payload_mb: np.ndarray, bw_mbps: np.ndarray) -> Dict[str, np.ndarray]:
        """Return dropout flags, RTT and the per-client upload time."""
        n = len(sampled)
        dropped = self.rng.random(n) < self.cfg.dropout_p
        rtt = self.rng.uniform(*self.cfg.rtt_range, size=n)
        # upload time = payload x 8 / bandwidth + RTT (Section 4.2, timing model)
        up = np.asarray(payload_mb) * 8.0 / np.maximum(np.asarray(bw_mbps), 1e-6) + rtt
        # packet loss / retransmission overhead under the Bernoulli process
        retrans = np.where(self.rng.random(n) < 0.05, up * 0.2, 0.0)
        return {"dropped": dropped, "rtt": rtt, "upload_time": up + retrans}

    def update_upload_history(self, groups: np.ndarray, upload_time: np.ndarray) -> None:
        for i, g in enumerate(GROUPS):
            sel = groups == GROUPS[i]
            if np.any(sel):
                vals = upload_time[sel]
                self._hist[g].extend(vals.tolist())
                self._hist[g] = self._hist[g][-30:]
                mean_g = float(np.mean(vals))
                self._upload_ema[g] = (self.cfg.window_ema_alpha * mean_g
                                       + (1 - self.cfg.window_ema_alpha) * self._upload_ema[g])

    def group_window(self, group: str) -> float:
        """Adaptive window W_g: 85th percentile of the observed upload latency
        of the group (Algorithm 1, line 4), with the priority offset of Section 2.1."""
        hist = self._hist[group]
        base = float(np.percentile(hist, 85)) if len(hist) >= 3 else max(self._upload_ema[group], 1.0)
        offset = self.cfg.window_priority_offset if group == "high" else 0.0
        return float(base * (1.0 + offset))

    def deadlines(self, groups: np.ndarray) -> np.ndarray:
        """Per-client upload deadline (seconds) inside the round window: the
        group window is shared by the members of the group (Algorithm S1, line 2)."""
        return np.array([self.group_window(g) for g in groups])


def energy_per_round(cfg: Config, groups: np.ndarray, train_time: np.ndarray,
                     upload_time: np.ndarray, admitted: np.ndarray) -> float:
    """Energy (kJ) of one round: training plus transmission of every admitted client."""
    total = 0.0
    for i, g in enumerate(groups):
        if not admitted[i]:
            continue
        total += cfg.power_train_w[g] * train_time[i] + cfg.power_tx_w[g] * upload_time[i]
    return total / 1000.0


def upload_latency_summary(cfg: Config, groups: np.ndarray, upload_time: np.ndarray) -> Dict[str, float]:
    out = {}
    for g in GROUPS:
        sel = groups == g
        if np.any(sel):
            out[g] = float(np.mean(upload_time[sel]))
    return out
