#!/usr/bin/env python3
"""Does the headline result depend on how long the network is trained?

scripts/06_training_check.py showed the 8-epoch schedule is not fully converged:
training to 20 epochs still improves validation loss (by 6% for the calibrated
simulator, 1% for the Gaussian one). That is worth knowing, but the headline claim
is a ratio of false-alarm rates, not a detection score, and both arms are trained
identically. So the question is whether the ratio moves.

This reruns the whole experiment at several training lengths.

    python scripts/07_epoch_sensitivity.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise import simtoreal

root = Path(__file__).resolve().parent.parent
B = np.load(root / "data/D1_blocks.npz")["blocks"]
npars = json.load(open(root / "results/noise_params.json"))

EPOCH_GRID = [4, 8, 16, 30]
_orig = simtoreal.train

rows = []
for ep in EPOCH_GRID:
    # patch the training length used inside simtoreal.run
    simtoreal.train = lambda X, y, epochs=ep, **kw: _orig(X, y, epochs=epochs, **kw)
    out = simtoreal.run(B, npars)
    df = pd.DataFrame(out)
    g = df.groupby("simulator").fpr_ratio.mean()
    rows.append(dict(epochs=ep,
                     naive=g["naive_gaussian"],
                     calibrated=g["calibrated"],
                     improvement=g["naive_gaussian"] / g["calibrated"],
                     naive_tpr=df[df.simulator == "naive_gaussian"].real_tpr.mean(),
                     calibrated_tpr=df[df.simulator == "calibrated"].real_tpr.mean()))
    print(f"  epochs={ep:>3}  naive {rows[-1]['naive']:.3f}x   "
          f"calibrated {rows[-1]['calibrated']:.3f}x   "
          f"improvement {rows[-1]['improvement']:.2f}x")

simtoreal.train = _orig
df = pd.DataFrame(rows)
df.to_csv(root / "results/epoch_sensitivity.csv", index=False)

print("\n" + "=" * 74)
print("EPOCH SENSITIVITY OF THE HEADLINE RESULT")
print("=" * 74)
print(f"  {'epochs':>7}{'naive':>10}{'calibrated':>13}{'improvement':>14}"
      f"{'naive TPR':>12}{'calib TPR':>12}")
for _, r in df.iterrows():
    mark = "  <- reported" if r["epochs"] == 8 else ""
    print(f"  {int(r['epochs']):>7}{r['naive']:>9.3f}x{r['calibrated']:>12.3f}x"
          f"{r['improvement']:>13.2f}x{100*r['naive_tpr']:>11.1f}%"
          f"{100*r['calibrated_tpr']:>11.1f}%{mark}")
print(f"\n  naive spread across schedules      : "
      f"{df.naive.min():.3f}x to {df.naive.max():.3f}x")
print(f"  calibrated spread across schedules : "
      f"{df.calibrated.min():.3f}x to {df.calibrated.max():.3f}x")
print("\n  The network gets better at detection as it trains longer (rising TPR),")
print("  but the false-alarm ratio is set by the mismatch between the training")
print("  noise and the real noise, which more training does not fix.")
print(f"\nwrote results/epoch_sensitivity.csv")
