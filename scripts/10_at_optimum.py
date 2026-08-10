#!/usr/bin/env python3
"""Rerun the headline experiment at the validated optimal training length.

scripts/08 found the validation-loss minimum at epoch 50 (Gaussian arm) and 51
(calibrated arm). This reruns the full experiment there, so the reported number
comes from a training length that was chosen by measurement rather than by guess.

    python scripts/10_at_optimum.py --epochs 50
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

_orig = simtoreal.train
simtoreal.train = lambda X, y, epochs=a.epochs, **kw: _orig(X, y, epochs=epochs, **kw)
rows = simtoreal.run(B, npars)
simtoreal.train = _orig

df = pd.DataFrame(rows)
df.to_csv(root / f"results/simtoreal_fpr_{a.epochs}ep.csv", index=False)

print("=" * 76)
print(f"HEADLINE EXPERIMENT AT THE OPTIMAL TRAINING LENGTH ({a.epochs} epochs)")
print("=" * 76)
print(f"  {'amp':>4}{'simulator':>17}{'sim FPR':>10}{'REAL FPR':>10}"
      f"{'ratio':>9}{'real TPR':>10}")
for _, r in df.iterrows():
    print(f"  {r['amplitude']:>4.0f}{r['simulator']:>17}{100*r['sim_fpr']:>9.2f}%"
          f"{100*r['real_fpr']:>9.2f}%{r['fpr_ratio']:>8.2f}x{100*r['real_tpr']:>9.1f}%")

g = df.groupby("simulator").fpr_ratio.mean()
print(f"\n  naive mean      {g['naive_gaussian']:.4f}x")
print(f"  calibrated mean {g['calibrated']:.4f}x")
print(f"  improvement     {g['naive_gaussian'] / g['calibrated']:.4f}x")

old = pd.read_csv(root / "results/simtoreal_fpr.csv").groupby("simulator").fpr_ratio.mean()
print(f"\n  at 8 epochs (the original, undertrained schedule):")
print(f"    naive {old['naive_gaussian']:.4f}x, calibrated {old['calibrated']:.4f}x, "
      f"improvement {old['naive_gaussian']/old['calibrated']:.4f}x")
print(f"\nwrote results/simtoreal_fpr_{a.epochs}ep.csv")
