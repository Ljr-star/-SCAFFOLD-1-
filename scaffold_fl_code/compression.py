"""Bandwidth-adaptive compression: Formula (5), Top-k, 8-bit quantisation and
error feedback for the model-update and control-variable streams.

Section 2.3 of the manuscript; Sections 3.1 and 3.2 for the payload accounting.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Formula (5) and its derivation helpers (Section 2.3, Equation (5a))
# --------------------------------------------------------------------------- #
def retention_ratio(b_norm: np.ndarray | float, k_base: float = 0.10, lam: float = 2.0,
                    k_min: float = 0.035, k_max: float = 0.10) -> np.ndarray:
    """k_i = clip(k_base / (1 + lambda * B_i), k_min, k_max)."""
    b = np.asarray(b_norm, dtype=float)
    return np.clip(k_base / (1.0 + lam * b), k_min, k_max)


def forward_retention(b_norm: np.ndarray | float, lam_f: float = 2.0, k_min: float = 0.035,
                      k_max: float = 0.10) -> np.ndarray:
    """Mirror-image mapping used as the control in Table 7."""
    b = np.asarray(b_norm, dtype=float)
    return np.clip(k_min + lam_f * (k_max - k_min) * b, k_min, k_max)


def energy_share(k: np.ndarray | float, rho: float = 10.0) -> np.ndarray:
    """S_i(k) = rho k / (1 + rho k): share of the update energy kept by top-k."""
    k = np.asarray(k, dtype=float)
    return rho * k / (1.0 + rho * k)


def energy_floor_retention(gamma: np.ndarray | float, rho: float = 10.0) -> np.ndarray:
    """Closed-form inverse S_i^{-1}(gamma) = gamma / (rho (1 - gamma))."""
    g = np.asarray(gamma, dtype=float)
    return g / (rho * (1.0 - g))


def floor_gamma(b_norm: np.ndarray | float, gamma0: float = 0.5, lam: float = 2.0) -> np.ndarray:
    """Energy floor gamma_i = gamma_0 / (1 + lambda B_i) of Equation (5a)."""
    b = np.asarray(b_norm, dtype=float)
    return gamma0 / (1.0 + lam * b)


# --------------------------------------------------------------------------- #
# Payload accounting (Section 3.1, Section 5.10.2)
# --------------------------------------------------------------------------- #
def model_payload_bytes(k: float, d: int, value_bits: int = 8, index_bits: int = 24,
                        block: int = 512, header: int = 32) -> float:
    """Bytes of one compressed model update: values + sparse indices + scales."""
    n = int(np.ceil(k * d))
    values = n * value_bits / 8.0
    indices = n * index_bits / 8.0
    scales = np.ceil(n / block) * 4.0
    return values + indices + scales + header


def control_payload_bytes(kc: float, d: int, bits: int = 8, block: int = 512,
                          header: int = 32) -> float:
    """Bytes of one compressed control-variable increment (kc = 0.8, 8 bit)."""
    n = int(np.ceil(kc * d))
    return n * bits / 8.0 + np.ceil(n / block) * 4.0 + header


def downlink_payload_bytes(d: int, bits: int = 8) -> float:
    """Bytes broadcast by the server: full model at the given precision."""
    return d * bits / 8.0


# --------------------------------------------------------------------------- #
# Top-k + uniform quantisation operators (Section 2.3, composite operator C_i)
# --------------------------------------------------------------------------- #
def topk_mask(x: np.ndarray, k: float) -> np.ndarray:
    """Indices of the largest-magnitude k * d entries."""
    d = x.size
    m = max(1, int(np.ceil(k * d)))
    m = min(m, d)
    idx = np.argpartition(np.abs(x), -m)[-m:]
    return np.sort(idx)


def quantize_8bit(vals: np.ndarray, bits: int = 8, block: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Per-block symmetric quantisation to `bits`; returns (codes, scales)."""
    qmax = 2 ** (bits - 1) - 1
    blocks = max(1, int(np.ceil(vals.size / block)))
    codes = np.empty(vals.size, dtype=np.int16)
    scales = np.empty(blocks, dtype=np.float32)
    for b in range(blocks):
        seg = vals[b * block:(b + 1) * block]
        if seg.size == 0:
            scales[b] = 1.0
            continue
        scale = float(np.max(np.abs(seg))) / qmax
        scale = scale if scale > 0 else 1e-12
        scales[b] = scale
        codes[b * block:(b + 1) * block] = np.clip(np.round(seg / scale), -qmax - 1, qmax).astype(np.int16)
    return codes, scales


def dequantize(codes: np.ndarray, scales: np.ndarray, block: int = 512) -> np.ndarray:
    out = np.empty(codes.size, dtype=np.float64)
    for b in range(scales.size):
        out[b * block:(b + 1) * block] = codes[b * block:(b + 1) * block] * float(scales[b])
    return out


def compress_vector(x: np.ndarray, k: float, value_bits: int = 8,
                    block: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k selection followed by quantisation; returns (indices, codes, scales)."""
    idx = topk_mask(x, k)
    codes, scales = quantize_8bit(x[idx], bits=value_bits, block=block)
    return idx, codes, scales


def decompress_vector(idx: np.ndarray, codes: np.ndarray, scales: np.ndarray,
                      d: int, block: int = 512) -> np.ndarray:
    out = np.zeros(d, dtype=np.float64)
    out[idx] = dequantize(codes, scales, block=block)
    return out


# --------------------------------------------------------------------------- #
# Error-feedback buffers (Section 2.3, Formula (6))
# --------------------------------------------------------------------------- #
class ErrorFeedback:
    """Error cache for the model-update stream (Equation (6))."""

    def __init__(self, dim: int, k: float, value_bits: int = 8, block: int = 512):
        self.dim = dim
        self.k = k
        self.value_bits = value_bits
        self.block = block
        self.buffer = np.zeros(dim, dtype=np.float64)

    def compress(self, delta: np.ndarray):
        """Compress (delta + buffer) and return the reconstructed vector."""
        x = delta + self.buffer
        idx, codes, scales = compress_vector(x, self.k, self.value_bits, self.block)
        rec = decompress_vector(idx, codes, scales, self.dim, self.block)
        self.buffer = x - rec
        return rec, idx, codes, scales

    def reset(self) -> None:
        self.buffer[:] = 0.0

    def norm_ratio(self, delta: np.ndarray) -> float:
        """||E_i|| / ||Delta w_i|| -- the diagnostic plotted in Section 5.1.3."""
        denom = np.linalg.norm(delta)
        return float(np.linalg.norm(self.buffer) / denom) if denom > 0 else 0.0


class ControlErrorFeedback(ErrorFeedback):
    """Independent cache for the control-variable stream (kc = 0.8, 8 bit)."""

    def __init__(self, dim: int, kc: float = 0.8, bits: int = 8, block: int = 512):
        super().__init__(dim, kc, bits, block)


# --------------------------------------------------------------------------- #
# Group-level table (Section 5.5, Table 6)
# --------------------------------------------------------------------------- #
def table6_style_rows(d: int, band_mbps: np.ndarray, b_norm: np.ndarray, k: np.ndarray,
                      cfg) -> Dict[str, Dict[str, float]]:
    """Per-client payloads of Table 6 for a given bandwidth vector."""
    rows = {}
    for g in ("high", "medium", "low"):
        sel = np.array([True] * len(k))
        kk = float(k[sel].mean()) if len(k) else 0.0
        rows[g] = {
            "retention": kk,
            "model_mb": model_payload_bytes(kk, d, cfg.value_bits, cfg.index_bits,
                                            cfg.scale_block, cfg.header_bytes) / 1e6,
            "control_mb": control_payload_bytes(cfg.kc, d, cfg.control_bits,
                                                cfg.scale_block, cfg.header_bytes) / 1e6,
        }
    return rows
