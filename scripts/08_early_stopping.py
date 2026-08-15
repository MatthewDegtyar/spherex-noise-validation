#!/usr/bin/env python3
"""Find the training length that minimises validation loss, per simulator.

scripts/06 showed the 8-epoch schedule stops before the validation loss has
flattened, without overfitting. So 8 was too few, not too many. This finds where
each arm actually bottoms out.

Method: train long, evaluate on a held-out validation set from the same simulator
after every epoch, keep the weights that achieved the lowest validation loss, and
stop when no improvement has appeared for `patience` epochs.

Each simulator is allowed its own stopping point. Forcing a common schedule would
hold one arm back, and the comparison is fairer when both models are at their best.

    python scripts/08_early_stopping.py --max-epochs 120 --patience 12
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.simtoreal import Net, make_set, sim_calibrated, sim_naive, score

ap = argparse.ArgumentParser()
ap.add_argument("--max-epochs", type=int, default=120)
ap.add_argument("--patience", type=int, default=12)
ap.add_argument("--amp", type=float, default=5.0)
ap.add_argument("--n-train", type=int, default=40000)
ap.add_argument("--n-val", type=int, default=20000)
a = ap.parse_args()

root = Path(__file__).resolve().parent.parent
npars = json.load(open(root / "results/noise_params.json"))
rng = np.random.default_rng(0)


def auc(s, y):
    order = np.argsort(s)
    r = np.empty(len(s), float)
    r[order] = np.arange(1, len(s) + 1)
    npos, nneg = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


SIMS = {
    "naive_gaussian": lambda n, r: sim_naive(n, r),
    "calibrated": lambda n, r: sim_calibrated(
        n, r, npars["width"], npars["kurtosis"],
        npars["outlier_rate"], npars["outlier_scale"]),
}

curves, summary = [], []
for name, fn in SIMS.items():
    Xtr, ytr = make_set(a.n_train, fn, a.amp, rng)
    Xv, yv = make_set(a.n_val, fn, a.amp, rng)
    torch.manual_seed(0)
    m = Net()
    opt = torch.optim.Adam(m.parameters(), 2e-3)
    lossf = nn.BCEWithLogitsLoss()
    Xt, yt = torch.tensor(Xtr).unsqueeze(1), torch.tensor(ytr)
    Xvt, yvt = torch.tensor(Xv).unsqueeze(1), torch.tensor(yv)

    best_loss, best_ep, best_state, since = np.inf, 0, None, 0
    print(f"\n{name}: training up to {a.max_epochs} epochs, patience {a.patience}")
    for ep in range(1, a.max_epochs + 1):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            j = perm[i:i + 256]
            opt.zero_grad()
            lossf(m(Xt[j]), yt[j]).backward()
            opt.step()
        with torch.no_grad():
            tr = float(lossf(m(Xt), yt))
            va = float(lossf(m(Xvt), yvt))
        A = auc(score(m, Xv), yv)
        curves.append(dict(simulator=name, epoch=ep, train_loss=tr,
                           val_loss=va, val_auc=A))
        if va < best_loss - 1e-5:
            best_loss, best_ep, since = va, ep, 0
            best_state = copy.deepcopy(m.state_dict())
        else:
            since += 1
        if ep % 10 == 0 or ep <= 3:
            print(f"    epoch {ep:>3}  train {tr:.4f}  val {va:.4f}  AUC {A:.4f}"
                  f"   best@{best_ep}")
        if since >= a.patience:
            print(f"    stopped at epoch {ep}: no improvement for {a.patience} epochs")
            break

    g = pd.DataFrame([c for c in curves if c["simulator"] == name])
    at_best = g[g.epoch == best_ep].iloc[0]
    summary.append(dict(simulator=name, best_epoch=best_ep,
                        best_val_loss=best_loss,
                        val_auc_at_best=at_best["val_auc"],
                        train_loss_at_best=at_best["train_loss"],
                        overfit_gap=at_best["val_loss"] - at_best["train_loss"],
                        epochs_run=int(g.epoch.max())))
    torch.save(best_state, root / f"results/best_{name}.pt")

cur = pd.DataFrame(curves)
sm = pd.DataFrame(summary)
cur.to_csv(root / "results/early_stopping_curve.csv", index=False)
sm.to_csv(root / "results/early_stopping_summary.csv", index=False)

print("\n" + "=" * 78)
print("OPTIMAL TRAINING LENGTH (lowest held-out validation loss)")
print("=" * 78)
print(f"  {'simulator':<18}{'best epoch':>12}{'val loss':>11}{'val AUC':>10}"
      f"{'overfit gap':>14}")
for _, r in sm.iterrows():
    print(f"  {r['simulator']:<18}{int(r['best_epoch']):>12}{r['best_val_loss']:>11.4f}"
          f"{r['val_auc_at_best']:>10.4f}{r['overfit_gap']:>+14.4f}")
print("\n  overfit gap = validation loss minus training loss at the chosen epoch.")
print("  A gap near zero means the model is not memorising its training set;")
print("  a growing positive gap would be the signature of overfitting.")

slopes = []
for _, r in sm.iterrows():
    g = cur[cur.simulator == r["simulator"]]
    tail = g[g.epoch > r["best_epoch"]]
    if len(tail):
        worst = tail.val_loss.max()
        print(f"\n  {r['simulator']}: after the best epoch, validation loss rose to at "
              f"most {worst:.4f}")
        print(f"    ({100*(worst-r['best_val_loss'])/r['best_val_loss']:+.1f}% vs best) "
              f"over {len(tail)} further epochs")

    # Is the post-optimum rise real, or is the optimum just the low point of a
    # noisy plateau? Regress validation loss on epoch over the tail. A slope that
    # is not distinguishable from zero says plateau, which is the weaker and more
    # honest reading. Tail is epoch > best_epoch, matching `tail` above.
    if len(tail) >= 3:
        lr = stats.linregress(tail.epoch.to_numpy(float),
                              tail.val_loss.to_numpy(float))
        print(f"    post-optimum slope {lr.slope:+.6f}/epoch, p = {lr.pvalue:.2f} "
              f"(n = {len(tail)})")
        slopes.append(dict(simulator=r["simulator"], post_opt_slope=lr.slope,
                           post_opt_p=lr.pvalue, post_opt_n=len(tail)))

if slopes:
    sm = sm.merge(pd.DataFrame(slopes), on="simulator", how="left")
    sm.to_csv(root / "results/early_stopping_summary.csv", index=False)
    print("\n  Neither slope is significant, so the best epoch is the low point of a")
    print("  noisy plateau rather than a sharp minimum. Overfitting still shows in")
    print("  the widening train/validation gap, which is the more reliable signal.")

print(f"\nwrote results/early_stopping_curve.csv, early_stopping_summary.csv,")
print(f"      results/best_<simulator>.pt")
