"""
Sim-to-real: what a wrong noise model costs a detection threshold.

THE EXPERIMENT

A detection pipeline cannot calibrate its threshold on truth it does not have, so
it calibrates on simulation and adopts that threshold. If the simulated noise is
wrong, the adopted threshold is wrong, and nothing in the procedure reveals it.

    1. train a CNN to detect a point source in an 8x8 patch, using simulated noise
    2. set the threshold so the false-alarm rate on THAT SIMULATOR is exactly 1%
    3. apply the unchanged threshold to REAL SPHEREx blank sky
    4. measure the realised false-alarm rate

The only thing that differs between steps 2 and 3 is where the noise came from.

TWO SIMULATORS

  naive_gaussian  N(0,1). Not a strawman: since z = (IMAGE-ZODI)/sqrt(VARIANCE),
                  this is exactly what the mission's published error bars claim
                  the noise is.

  calibrated      Student-t bulk matched to the measured kurtosis, rescaled to the
                  measured width, plus outliers at the measured rate.

KNOWN LIMITATION OF THE CALIBRATED SIMULATOR
It matches width and outlier rate well, but undershoots kurtosis (~6 achieved vs
~13 measured) and overshoots the >5-sigma fraction (~0.27% vs ~0.14%). The cause is
the nu clamp: the measured kurtosis implies nu = 4.456, but Student-t kurtosis is
infinite for nu <= 4, so the code floors nu at 4.5. The improvement it delivers is
real; it is not a faithful noise model. `simulator_fidelity()` reports this rather
than hiding it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .stats import describe

SIZE = 8
SEED = 0


# ---------------------------------------------------------------------------
# simulators
# ---------------------------------------------------------------------------

def sim_naive(n, rng):
    """Unit Gaussian: the pipeline's own claim about its noise."""
    return rng.standard_normal((n, SIZE, SIZE))


def sim_calibrated(n, rng, width, kurt, outlier_rate, outlier_scale):
    """Heavy-tailed bulk + measured outlier population.

    nu inverts the standard identity that Student-t excess kurtosis is 6/(nu-4)
    for nu > 4. The floor at 4.5 is required because the kurtosis diverges at
    nu = 4; it binds for the measured SPHEREx kurtosis, which is why the achieved
    tail is lighter than the target.
    """
    nu = max(4.5, 6.0 / max(kurt, 0.1) + 4.0)
    x = rng.standard_t(nu, size=(n, SIZE, SIZE))
    x = x / (1.4826 * np.median(np.abs(x - np.median(x))))
    x = x * width
    n_out = rng.binomial(n * SIZE * SIZE, outlier_rate)
    if n_out:
        flat = x.reshape(-1)
        idx = rng.choice(flat.size, n_out, replace=False)
        flat[idx] += rng.choice([-1, 1], n_out) * rng.uniform(20, outlier_scale, n_out)
        x = flat.reshape(n, SIZE, SIZE)
    return x


def simulator_fidelity(rng, width, kurt, outlier_rate, outlier_scale, n=20000):
    """What each simulator actually achieves, against the target. Reported, not hidden."""
    return dict(
        target=dict(width=width, kurtosis=kurt, outlier_rate=outlier_rate),
        calibrated=describe(sim_calibrated(n, rng, width, kurt, outlier_rate,
                                           outlier_scale)),
        naive_gaussian=describe(sim_naive(n, rng)),
        nu_requested=float(6.0 / max(kurt, 0.1) + 4.0),
        nu_used=float(max(4.5, 6.0 / max(kurt, 0.1) + 4.0)),
    )


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------

def psf_kernel():
    """Compact PSF at SPHEREx sampling (6.16 arcsec pixels, ~6.2 arcsec PSF).

    NOTE: an analytic Gaussian, not the mission PSF cube from the L2 file. It is
    applied identically to both simulators and to the real evaluation set, so it
    does not bias the comparison, but absolute completeness is not mission-accurate.
    """
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    c = (SIZE - 1) / 2.0
    s = 1.0 / 2.355                      # FWHM 1 px
    k = np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / (2 * s ** 2))
    return k / k.sum()


def make_set(n, noise_fn, amp, rng):
    """Half the patches get a source of amplitude `amp`; half get none."""
    X = noise_fn(n, rng)
    y = np.zeros(n, dtype=np.float32)
    half = n // 2
    K = psf_kernel()
    jitter = rng.integers(-1, 2, size=(half, 2))
    for i in range(half):
        k = np.roll(np.roll(K, jitter[i, 0], axis=0), jitter[i, 1], axis=1)
        X[i] += amp * k
        y[i] = 1.0
    p = rng.permutation(n)
    return X[p].astype(np.float32), y[p]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

class Net(nn.Module):
    """~5.9k parameters. Global average pooling gives approximate translation
    invariance, which suits 'is a source present anywhere in this patch'."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.f(x).squeeze(-1)


def train(X, y, epochs=8, bs=256, lr=2e-3, seed=SEED):
    torch.manual_seed(seed)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), lr)
    lossf = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(X).unsqueeze(1), torch.tensor(y)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            lossf(m(Xt[j]), yt[j]).backward()
            opt.step()
    return m


@torch.no_grad()
def score(m, X):
    return m(torch.tensor(X).unsqueeze(1)).numpy()


# ---------------------------------------------------------------------------
# the experiment
# ---------------------------------------------------------------------------

def run(real_blocks, noise_params, amplitudes=(3.0, 5.0, 8.0), target_fpr=0.01,
        n_train=40000, n_cal=20000, n_real=12000, seed=SEED):
    """Returns one row per (amplitude, simulator)."""
    rng = np.random.default_rng(seed)
    w = noise_params["width"]
    k = noise_params["kurtosis"]
    orate = noise_params["outlier_rate"]
    oscale = noise_params["outlier_scale"]

    sims = {
        "naive_gaussian": lambda n, r: sim_naive(n, r),
        "calibrated": lambda n, r: sim_calibrated(n, r, w, k, orate, oscale),
    }

    K = psf_kernel()
    rows = []
    for amp in amplitudes:
        # real evaluation set: real blank sky, same injected sources
        nr = min(len(real_blocks), n_real)
        Xr = real_blocks[rng.choice(len(real_blocks), nr, replace=False)].copy()
        yr = np.zeros(nr, dtype=np.float32)
        for i in range(nr // 2):
            Xr[i] += amp * K
            yr[i] = 1.0
        p = rng.permutation(nr)
        Xr, yr = Xr[p], yr[p]

        for name, fn in sims.items():
            Xtr, ytr = make_set(n_train, fn, amp, rng)
            m = train(Xtr, ytr)

            # threshold calibrated on the SIMULATOR to hit the target FPR
            Xv, yv = make_set(n_cal, fn, amp, rng)
            sv = score(m, Xv)
            thr = float(np.quantile(sv[yv == 0], 1 - target_fpr))

            sr = score(m, Xr)
            sim_fpr = float(np.mean(sv[yv == 0] > thr))
            real_fpr = float(np.mean(sr[yr == 0] > thr))
            rows.append(dict(
                amplitude=amp, simulator=name, threshold=thr,
                sim_fpr=sim_fpr, real_fpr=real_fpr,
                fpr_ratio=real_fpr / max(sim_fpr, 1e-12),
                sim_tpr=float(np.mean(sv[yv == 1] > thr)),
                real_tpr=float(np.mean(sr[yr == 1] > thr)),
                n_real=nr,
            ))
    return rows
