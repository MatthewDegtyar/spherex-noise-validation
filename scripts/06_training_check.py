#!/usr/bin/env python3
"""Is the network trained enough, and is it overfitting?

The training schedule (8 epochs, 40,000 cutouts, ~5.9k parameters) was chosen
before it was checked. This script checks it: it trains while holding out a
validation set drawn from the same simulator, and records loss and detection
performance on both, epoch by epoch.

Two things it answers:
  1. has the loss stopped improving by epoch 8 (is 8 enough)
  2. does validation loss diverge from training loss (is it overfitting)

    python scripts/06_training_check.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.simtoreal import Net, make_set, sim_calibrated, sim_naive, score

root = Path(__file__).resolve().parent.parent
npars = json.load(open(root / "results/noise_params.json"))
rng = np.random.default_rng(0)

AMP = 5.0
EPOCHS = 20          # deliberately past the 8 used, to see what 8 leaves on the table
N_TRAIN = 40000
N_VAL = 20000
BS = 256


def auc(s, y):
    """Area under the ROC curve, by rank."""
    order = np.argsort(s)
    r = np.empty(len(s), float)
    r[order] = np.arange(1, len(s) + 1)
    npos, nneg = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


rows = []
for name, fn in [("naive_gaussian", lambda n, r: sim_naive(n, r)),
                 ("calibrated", lambda n, r: sim_calibrated(
                     n, r, npars["width"], npars["kurtosis"],
                     npars["outlier_rate"], npars["outlier_scale"]))]:
    Xtr, ytr = make_set(N_TRAIN, fn, AMP, rng)
    Xv, yv = make_set(N_VAL, fn, AMP, rng)
    torch.manual_seed(0)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr).unsqueeze(1), torch.tensor(ytr)
    Xvt, yvt = torch.tensor(Xv).unsqueeze(1), torch.tensor(yv)

    for ep in range(1, EPOCHS + 1):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BS):
            j = perm[i:i + BS]
            opt.zero_grad()
            lossf(m(Xt[j]), yt[j]).backward()
            opt.step()
        with torch.no_grad():
            tr_loss = float(lossf(m(Xt), yt))
            va_loss = float(lossf(m(Xvt), yvt))
        rows.append(dict(simulator=name, epoch=ep, train_loss=tr_loss,
                         val_loss=va_loss, val_auc=auc(score(m, Xv), yv)))

df = pd.DataFrame(rows)
df.to_csv(root / "results/training_curve.csv", index=False)

print("=" * 74)
print(f"TRAINING CHECK  (source amplitude {AMP:.0f} sigma, {N_TRAIN:,} training cutouts)")
print("  held-out validation set of 20,000 cutouts from the same simulator")
print("=" * 74)
for name, g in df.groupby("simulator"):
    print(f"\n{name}")
    print(f"  {'epoch':>6}{'train loss':>13}{'val loss':>11}{'val AUC':>10}")
    for _, r in g.iterrows():
        mark = "   <- schedule used" if r["epoch"] == 8 else ""
        if r["epoch"] in (1, 2, 4, 6, 8, 10, 12, 16, 20):
            print(f"  {int(r['epoch']):>6}{r['train_loss']:>13.4f}"
                  f"{r['val_loss']:>11.4f}{r['val_auc']:>10.4f}{mark}")
    e8 = g[g.epoch == 8].iloc[0]
    e20 = g[g.epoch == 20].iloc[0]
    print(f"  epoch 8 -> 20: val loss {e8['val_loss']:.4f} -> {e20['val_loss']:.4f}"
          f"  ({100*(e20['val_loss']-e8['val_loss'])/e8['val_loss']:+.1f}%),"
          f"  val AUC {e8['val_auc']:.4f} -> {e20['val_auc']:.4f}")
    gap8 = e8["val_loss"] - e8["train_loss"]
    print(f"  overfitting gap at epoch 8 (val minus train loss): {gap8:+.4f}")

print(f"\nwrote results/training_curve.csv")
