"""
Paired document-level bootstrap (workbook section 4).

Idea: every system is scored once into an array ``counts`` of shape (docs, labels, 3) = (tp, fp, fn).
A bootstrap replicate draws document indices WITH replacement; the metric is recomputed by summing the
resampled rows. The SAME index matrix is used for every system, which is what makes comparisons PAIRED:
document difficulty cancels out of the difference.

For trained systems with several training seeds, pass one counts array per seed: the metric of a replicate
is the mean over seeds (so the CI reflects document sampling, while ``seed_std`` reflects training luck).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .config import BOOTSTRAP_SEED, N_BOOTSTRAP


def bootstrap_indices(n_docs: int, B: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """(B, n_docs) matrix of document indices; fix the seed so every table in the project is reproducible."""
    return np.random.default_rng(seed).integers(0, n_docs, size=(B, n_docs))


def _f1(tp, fp, fn):
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


def micro_f1_stat(sums: np.ndarray) -> np.ndarray:
    """sums: (B, labels, 3) -> (B,) micro-F1."""
    t = sums.sum(axis=1).astype(float)
    return _f1(t[:, 0], t[:, 1], t[:, 2])


def role_macro_stat(sums: np.ndarray) -> np.ndarray:
    """mean over roles with any support of per-role F1 -> (B,)"""
    s = sums.astype(float)
    f = _f1(s[..., 0], s[..., 1], s[..., 2])                       # (B, labels)
    support = s.sum(axis=2) > 0
    return np.where(support.any(axis=1), (f * support).sum(axis=1) / np.maximum(1, support.sum(axis=1)), 0.0)


def label_f1_stat(label_idx: int) -> Callable[[np.ndarray], np.ndarray]:
    def stat(sums):
        s = sums[:, label_idx, :].astype(float)
        return _f1(s[:, 0], s[:, 1], s[:, 2])
    return stat


STATS = {"micro_f1": micro_f1_stat, "role_macro": role_macro_stat}


def replicate_metric(counts_per_seed: Sequence[np.ndarray] | np.ndarray, idx: np.ndarray,
                     stat: Callable | str = "micro_f1", block: int = 100) -> np.ndarray:
    """Bootstrap distribution (B,) of ``stat``; mean over seeds when several count arrays are given."""
    fn = STATS[stat] if isinstance(stat, str) else stat
    arrs = [counts_per_seed] if isinstance(counts_per_seed, np.ndarray) else list(counts_per_seed)
    out = np.zeros(idx.shape[0])
    for a in arrs:
        vals = []
        for s in range(0, idx.shape[0], block):
            sums = a[idx[s:s + block]].sum(axis=1)                 # (block, labels, 3)
            vals.append(fn(sums))
        out += np.concatenate(vals)
    return out / len(arrs)


@dataclass
class CI:
    mean: float          # mean of the bootstrap distribution
    lo: float            # 2.5th percentile
    hi: float            # 97.5th percentile
    point: float         # statistic on the original (un-resampled) documents

    def fmt(self, pct: bool = True, digits: int = 1) -> str:
        k = 100 if pct else 1
        return f"{self.point * k:.{digits}f} [{self.lo * k:.{digits}f}, {self.hi * k:.{digits}f}]"


def _point(counts_per_seed, stat):
    fn = STATS[stat] if isinstance(stat, str) else stat
    arrs = [counts_per_seed] if isinstance(counts_per_seed, np.ndarray) else list(counts_per_seed)
    return float(np.mean([fn(a.sum(axis=0, keepdims=True))[0] for a in arrs]))


def ci(counts_per_seed, idx: np.ndarray, stat: Callable | str = "micro_f1", alpha: float = 0.05) -> CI:
    d = replicate_metric(counts_per_seed, idx, stat)
    return CI(float(d.mean()), float(np.quantile(d, alpha / 2)), float(np.quantile(d, 1 - alpha / 2)),
              _point(counts_per_seed, stat))


@dataclass
class PairedDiff:
    point: float         # metric(A) - metric(B) on the original documents
    mean: float
    lo: float
    hi: float
    p_a_better: float    # share of replicates where A > B  (NOT a p-value; a bootstrap probability)

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0

    def fmt(self, pct: bool = True, digits: int = 1) -> str:
        k = 100 if pct else 1
        return f"{self.point * k:+.{digits}f} [{self.lo * k:+.{digits}f}, {self.hi * k:+.{digits}f}]"


def paired_diff(a, b, idx: np.ndarray, stat: Callable | str = "micro_f1", alpha: float = 0.05) -> PairedDiff:
    """Paired bootstrap difference metric(A) - metric(B); both must be scored on the SAME document list."""
    da, db = replicate_metric(a, idx, stat), replicate_metric(b, idx, stat)
    d = da - db
    return PairedDiff(_point(a, stat) - _point(b, stat), float(d.mean()), float(np.quantile(d, alpha / 2)),
                      float(np.quantile(d, 1 - alpha / 2)), float((d > 0).mean()))


def seed_summary(values: Sequence[float]) -> tuple[float, float]:
    """mean and sample standard deviation across training seeds (ddof=1 when >1 seed)."""
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def noninferiority(diff: PairedDiff, margin: float) -> str:
    """Three-way verdict for 'A matches or beats B' with an equivalence margin (same units as the metric, e.g. 0.03 = 3 F1 points).

        'non-inferior'  the CI lower bound of A-B is above -margin   (A is at most ``margin`` worse, with 95% confidence)
        'inferior'      the CI upper bound of A-B is below -margin   (A is worse by more than ``margin``)
        'undecided'     the CI straddles -margin: the data cannot tell (typical on 100 documents for a rare role)
    The margin must be fixed in the pre-registration, and a CI half-width above the margin means 'undecided' is the expected outcome."""
    if diff.lo > -margin:
        return "non-inferior"
    if diff.hi < -margin:
        return "inferior"
    return "undecided"
