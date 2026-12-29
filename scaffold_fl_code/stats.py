"""Reference statistical analysis: paired t-tests, Holm-Bonferroni correction,
Cliff's delta and bootstrap confidence intervals (Table 3 and Table S1).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def paired_ttest(ours: Sequence[float], other: Sequence[float]) -> Tuple[float, float]:
    """Two-sided paired t-test (scipy.stats.ttest_rel); returns (t, p)."""
    from scipy import stats
    t, p = stats.ttest_rel(np.asarray(ours, float), np.asarray(other, float))
    return float(t), float(p)


def cliffs_delta(ours: Sequence[float], other: Sequence[float]) -> float:
    a = np.asarray(ours, float)[:, None]
    b = np.asarray(other, float)[None, :]
    gt = float((a > b).sum())
    lt = float((a < b).sum())
    return (gt - lt) / (a.size * b.size)


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> List[Tuple[float, bool]]:
    """Step-down Holm thresholds; returns [(threshold, significant), ...] in input order."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    m = len(p)
    out = [(0.0, False)] * m
    for rank, idx in enumerate(order):
        thr = alpha / (m - rank)
        out[idx] = (thr, bool(p[idx] <= thr))
    return out


def bootstrap_ci(ours: Sequence[float], other: Sequence[float], n_boot: int = 5000,
                 seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(ours, float) - np.asarray(other, float)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarise(diffs: Dict[str, np.ndarray]) -> str:
    """Markdown table of the confirmatory comparisons."""
    keys = list(diffs.keys())
    pvals = []
    for k in keys:
        _, p = paired_ttest(diffs[k][0], diffs[k][1])
        pvals.append(p)
    holm = holm_bonferroni(pvals)
    lines = ["| Comparison | Mean difference | 95% CI | p (paired t) | Cliff delta | Holm alpha | Significant |",
             "|---|---|---|---|---|---|---|"]
    for k, (pv, (thr, sig)) in zip(keys, zip(pvals, holm)):
        a, b = diffs[k]
        lo, hi = bootstrap_ci(a, b)
        lines.append(f"| {k} | {np.mean(a) - np.mean(b):+.3g} | [{lo:+.3g}, {hi:+.3g}] | {pv:.3g} | "
                     f"{cliffs_delta(a, b):.2f} | {thr:.4f} | {'Yes' if sig else 'No'} |")
    return "\n".join(lines)
