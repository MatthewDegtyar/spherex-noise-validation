"""
Null test: does the measurement pipeline return the right answer on data whose
answer is known in advance?

WHY THIS EXISTS

The natural way to test a published error bar is to measure the scatter of
z = (IMAGE - ZODI)/sqrt(VARIANCE) and see whether it is 1. Measured widths on real
SPHEREx data run 0.9159 to 0.9991, which invites the conclusion that the pipeline
over-estimates its uncertainties by up to 8%.

That conclusion is wrong, and this module is why. Feed the SAME pipeline synthetic
noise of KNOWN unit width and it does not return 1. It returns about 0.982 on ideal
input, and as low as 0.80 when the input is spatially correlated. The deviation
that looked like a pipeline error is within the range the measurement tool produces
on its own.

Two causes, one analytic and one not:

1. Subtracting each block's median costs a degree of freedom. Using the influence
   function of the median, IF(x) = sigma*sqrt(pi/2)*sign(x - mu), gives
   Var(median) = pi*sigma^2/(2n) and Cov(x_i, median) = sigma^2/n, hence

       Var(x_i - m) = sigma^2 * [1 - (2 - pi/2)/n]

   At n = 64 that is a standard-deviation ratio of 0.99664. Monte Carlo agrees to
   five decimals. `analytic_median_centring_bias()` below checks this.

2. A further, MAD-specific term. Forcing each block's median to exactly zero
   compresses a median-based scale statistic more than it compresses the variance,
   because the statistic and the centring share the same order statistic. Not
   available in closed form; calibrated by Monte Carlo, which is standard practice
   for finite-sample scale estimators (Akinshin 2022; Croux & Rousseeuw 1992).

The correlated case has a separate mechanism: when neighbouring pixels are
correlated, the block median is a BETTER estimate of the local common mode, so
subtracting it removes genuine variance rather than noise.

NOTE ON THE CORRELATION MODEL. Gaussian-smoothed white noise is a convenient
correlation model, not a measured SPHEREx correlation kernel. These runs establish
the direction and rough scale of the bias, not its exact value for this instrument.

This module needs NO downloaded data. It is fully self-contained and is the
cheapest way to reproduce the central result of claim 2.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats as sps

from .stats import robust_width, CLIP


def measure(field: np.ndarray, size: int = 8, clip: float | None = CLIP) -> float:
    """Run a 2-D field through the exact measurement path used on real data.

    Tile into size x size blocks, subtract each block's median, pool, winsorize,
    take 1.4826 x MAD. Identical to extract.blocks_from_frame + stats.describe,
    minus the flag masking (which is irrelevant for synthetic input).
    """
    ny = nx = field.shape[0] // size
    b = (field[:ny * size, :nx * size]
         .reshape(ny, size, nx, size).transpose(0, 2, 1, 3).reshape(-1, size, size))
    b = b - np.median(b.reshape(len(b), -1), axis=1)[:, None, None]
    v = b.reshape(-1)
    if clip:
        v = v[np.abs(v) < clip]
    return robust_width(v)


def gaussian_field(n: int, rng) -> np.ndarray:
    """White Gaussian field of unit variance."""
    return rng.standard_normal((n, n))


def correlated_field(n: int, corr_px: float, rng) -> np.ndarray:
    """Gaussian field smoothed to a correlation length, renormalised to unit variance."""
    f = ndimage.gaussian_filter(rng.standard_normal((n, n)), corr_px)
    return f / np.std(f)


def run(corr_lengths=(0.0, 0.5, 1.0, 1.5), n_trials: int = 5, field: int = 2040,
        size: int = 8, clip: float | None = CLIP, seed: int = 0) -> list[dict]:
    """Recover the width of synthetic fields whose true width is exactly 1.

    Any departure from 1.0 is bias in the measurement tool, not a property of any
    instrument.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for c in corr_lengths:
        vals = [measure(gaussian_field(field, rng) if c == 0
                        else correlated_field(field, c, rng), size, clip)
                for _ in range(n_trials)]
        rows.append(dict(corr_px=c, true_width=1.0,
                         recovered=float(np.mean(vals)),
                         sd=float(np.std(vals)),
                         bias_pct=float(100 * (1 - np.mean(vals))),
                         n_trials=n_trials))
    return rows


# ---------------------------------------------------------------------------
# analytic cross-check of cause (1)
# ---------------------------------------------------------------------------

def analytic_median_centring_bias(n: int = 64) -> dict:
    """Var(x_i - m) = sigma^2 [1 - (2 - pi/2)/n]; compare against Monte Carlo.

    This isolates the variance cost of median centring from the extra MAD-specific
    term, showing that the closed form accounts for part of the bias but not all
    of it.
    """
    rng = np.random.default_rng(1)
    B = rng.standard_normal((200_000, n))
    med = B - np.median(B, axis=1, keepdims=True)
    mean = B - B.mean(axis=1, keepdims=True)
    return dict(
        n=n,
        analytic_sd_ratio_median=float(np.sqrt(1 - (2 - np.pi / 2) / n)),
        mc_sd_ratio_median=float(med.std()),
        analytic_sd_ratio_mean=float(np.sqrt(1 - 1 / n)),
        mc_sd_ratio_mean=float(mean.std()),
        mc_mad_ratio_median=float(robust_width(med.reshape(-1))),
        note="sd matches analytic; the MAD shortfall beyond it is the extra term",
    )


def constant_check(n: int = 4_000_000) -> float:
    """1.4826 x MAD on uncentred N(0,1). Confirms the constant itself is unbiased,
    locating the entire bias in the centring step."""
    rng = np.random.default_rng(2)
    return robust_width(rng.standard_normal(n))
