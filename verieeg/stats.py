from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import BOOTSTRAP_B, PERMUTATION_B, SEED

NAN3 = (float("nan"), float("nan"), float("nan"))


@dataclass
class Paired:
    mean: float
    ci_lo: float
    ci_hi: float
    p: float
    helped: int
    hurt: int
    n: int

    @property
    def tied(self) -> int:
        return self.n - self.helped - self.hurt

    def __str__(self) -> str:
        p = "<1e-3" if self.p < 1e-3 else f"{self.p:.4f}"
        return (f"mean reduction {self.mean:.3f} [{self.ci_lo:.3f},{self.ci_hi:.3f}]  "
                f"helped/hurt {self.helped}/{self.hurt} of {self.n}  perm p {p}")


def boot_mean(vals, b: int = BOOTSTRAP_B, seed: int = SEED) -> tuple[float, float, float]:
    v = np.asarray(list(vals), dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return NAN3
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(b, v.size))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def boot_ratio(num, den, b: int = BOOTSTRAP_B,
               seed: int = SEED) -> tuple[float, float, float]:
    num = np.asarray(list(num), dtype=float)
    den = np.asarray(list(den), dtype=float)
    if num.size == 0 or den.sum() == 0:
        return NAN3
    point = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(b, num.size))
    d = den[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = np.where(d > 0, num[idx].sum(axis=1) / d, np.nan)
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_signflip(a, b_vals, boot_b: int = BOOTSTRAP_B, perm_b: int = PERMUTATION_B,
                    seed: int = SEED) -> Paired:
    d = np.asarray(list(a), dtype=float) - np.asarray(list(b_vals), dtype=float)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return Paired(*NAN3, float("nan"), 0, 0, 0)

    mean, lo, hi = boot_mean(d, boot_b, seed)
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    signs = rng.choice(np.array([-1.0, 1.0]), size=(perm_b, d.size))
    null = (d * signs).mean(axis=1)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return Paired(mean, lo, hi, p,
                  helped=int((d > 1e-9).sum()), hurt=int((d < -1e-9).sum()), n=int(d.size))


def fmt_ci(t: tuple[float, float, float]) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"


__all__ = ["Paired", "boot_mean", "boot_ratio", "paired_signflip", "fmt_ci"]
