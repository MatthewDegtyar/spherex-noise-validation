"""
Statistics for the z-distribution.

Design notes, each responding to a specific failure mode:

1. Scale is measured by 1.4826 x MAD, not the standard deviation, because the
   sample contains rare extreme pixels that dominate any moment-based estimate.

2. Kurtosis is reported ONLY winsorized, and the clip level is a reported
   parameter. Unwinsorized kurtosis on these samples is set by a handful of
   pixels -- for one detector, 34 of 2,354,752 pixels give a kurtosis of 354,789.
   Clipping at |z|<20 removes 0.03% of pixels and brings it to 13.1, while the
   width moves 0.3%. Width is robust; raw kurtosis is not.

3. The outlier rate is its own statistic, never folded into a moment. It is a real
   property of the data and deserves a number rather than being smuggled into a
   kurtosis.

4. Bootstrap resamples WHOLE BLOCKS, not pixels. Pixels within a block are
   spatially correlated, so a pixel bootstrap would report intervals that are far
   too tight.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sps

CLIP = 20.0


def robust_width(v: np.ndarray) -> float:
    """1.4826 x MAD. The constant makes this consistent with sigma under normality."""
    v = np.asarray(v).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def describe(blocks: np.ndarray, clip: float | None = CLIP) -> dict:
    """Full statistics for a set of blocks.

    Under a correct pipeline noise model these would be:
        width 1.0, kurtosis 0.0, >3sig 0.270%, >5sig 0.0000573%
    """
    v = np.asarray(blocks).reshape(-1)
    v = v[np.isfinite(v)]
    if len(v) < 100:
        return {}
    outlier_rate = float(np.mean(np.abs(v) > clip)) if clip else 0.0
    w = v[np.abs(v) < clip] if clip else v
    return dict(
        n_blocks=int(len(blocks)),
        n_pix=int(len(v)),
        clip=clip,
        width=robust_width(w),
        kurtosis=float(sps.kurtosis(w, fisher=True, bias=True)),
        skew=float(sps.skew(w)),
        median=float(np.median(w)),
        frac_gt3=float(np.mean(np.abs(w) > 3)),
        frac_gt5=float(np.mean(np.abs(w) > 5)),
        outlier_rate=outlier_rate,
        outlier_scale=float(np.percentile(np.abs(v[np.abs(v) > clip]), 90))
        if clip and np.any(np.abs(v) > clip) else float("nan"),
    )


def bootstrap(blocks: np.ndarray, stat: str = "width", n_boot: int = 400,
              clip: float | None = CLIP, seed: int = 0) -> tuple[float, float, float]:
    """Percentile CI, resampling whole blocks.

    Returns (point estimate, lo, hi) at 95%.
    """
    rng = np.random.default_rng(seed)
    n = len(blocks)
    flat = blocks.reshape(n, -1)
    point = describe(blocks, clip).get(stat, float("nan"))
    vals = []
    for _ in range(n_boot):
        d = describe(flat[rng.integers(0, n, n)], clip)
        if d:
            vals.append(d[stat])
    if not vals:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def tail_sign_balance(blocks: np.ndarray, thresh: float = 5.0,
                      clip: float | None = CLIP) -> dict:
    """Sign of the extreme-value population.

    Faint undetected astrophysical sources ADD flux, so they predict a positive
    skew. A symmetric or negative tail is not explained by them. This is the
    diagnostic that keeps the claim about the DATA rather than about the detector.
    """
    v = np.asarray(blocks).reshape(-1)
    v = v[np.isfinite(v)]
    if clip:
        v = v[np.abs(v) < clip]
    m = np.abs(v) > thresh
    pos, neg = int((v[m] > 0).sum()), int((v[m] < 0).sum())
    return dict(threshold=thresh, n=int(m.sum()), positive=pos, negative=neg,
                frac_positive=float(pos / max(m.sum(), 1)))
