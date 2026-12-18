#!/usr/bin/env python3
"""Were the simulated and real patches preprocessed identically?

No. Real cutouts have their own median subtracted during extraction, because the
zodiacal foreground is a model whose error appears as a per-patch offset. The
simulated training patches were generated straight from a distribution and never
centred.

That is a train/test mismatch introduced by the analysis, separate from the
noise-model question the experiment is about. Measured: the per-patch median of a
real cutout is exactly 0 by construction, while for simulated patches it scatters
with a standard deviation of 0.155.

The concern is concrete. The network ends in a global average pool, so the mean
level of a patch is available to it. If that level behaves differently in training
than at evaluation, the network could be reacting to the preprocessing rather than
to the noise.

This script reruns the whole experiment with the identical centring applied to the
simulated patches, and compares.

    python scripts/13_centring_check.py --epochs 50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise import simtoreal

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=50)
a = ap.parse_args()

root = Path(__file__).resolve().parent.parent
B = np.load(root / "data/D1_blocks.npz")["blocks"]
npars = json.load(open(root / "results/noise_params.json"))


def centred(fn):
    """Wrap a simulator so its output gets the same per-patch median subtraction
    that the real cutouts received."""
    def inner(n, rng):
        x = fn(n, rng)
        return x - np.median(x.reshape(len(x), -1), axis=1)[:, None, None]
    return inner


_naive, _cal = simtoreal.sim_naive, simtoreal.sim_calibrated
_train = simtoreal.train
simtoreal.train = lambda X, y, epochs=a.epochs, **kw: _train(X, y, epochs=epochs, **kw)

out = {}
for tag in ("as published", "simulators also centred"):
    if tag == "simulators also centred":
        simtoreal.sim_naive = centred(_naive)
        simtoreal.sim_calibrated = centred(_cal)
    rows = simtoreal.run(B, npars)
    df = pd.DataFrame(rows)
    g = df.groupby("simulator").fpr_ratio.mean()
    out[tag] = dict(naive=g["naive_gaussian"], calibrated=g["calibrated"],
                    improvement=g["naive_gaussian"] / g["calibrated"])
    print(f"  {tag:<26} naive {out[tag]['naive']:.3f}x   "
          f"calibrated {out[tag]['calibrated']:.3f}x   "
          f"improvement {out[tag]['improvement']:.2f}x")

simtoreal.sim_naive, simtoreal.sim_calibrated = _naive, _cal
simtoreal.train = _train

df = pd.DataFrame(out).T.reset_index().rename(columns={"index": "preprocessing"})
df.to_csv(root / "results/centring_check.csv", index=False)

print("\n" + "=" * 76)
print(f"EFFECT OF THE PREPROCESSING MISMATCH  ({a.epochs} epochs)")
print("=" * 76)
print(f"  {'preprocessing':<28}{'naive':>10}{'calibrated':>13}{'improvement':>14}")
for _, r in df.iterrows():
    print(f"  {r['preprocessing']:<28}{r['naive']:>9.3f}x{r['calibrated']:>12.3f}x"
          f"{r['improvement']:>13.2f}x")
d0, d1 = df.iloc[0], df.iloc[1]
print(f"\n  change when the simulators are centred too:")
print(f"    naive       {d0['naive']:.3f}x -> {d1['naive']:.3f}x "
      f"({100*(d1['naive']/d0['naive']-1):+.1f}%)")
print(f"    calibrated  {d0['calibrated']:.3f}x -> {d1['calibrated']:.3f}x "
      f"({100*(d1['calibrated']/d0['calibrated']-1):+.1f}%)")
print(f"\nwrote results/centring_check.csv")
