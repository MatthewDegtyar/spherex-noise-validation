#!/usr/bin/env python3
"""Figures for the training-length study.

Plots whatever result files exist, so it can be run before every job has finished.

    python scripts/09_training_figures.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
fig_dir = root / "docs/figures"
fig_dir.mkdir(parents=True, exist_ok=True)

COL = {"naive_gaussian": "C3", "calibrated": "C2"}
LBL = {"naive_gaussian": "trained on Gaussian noise",
       "calibrated": "trained on measured noise"}


def have(name):
    p = root / "results" / name
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------
# Figure 4: training curves, where the optimum sits, and overfitting
# ------------------------------------------------------------------
cur = have("early_stopping_curve.csv")
summ = have("early_stopping_summary.csv")
if cur is not None:
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for sim, g in cur.groupby("simulator"):
        g = g.sort_values("epoch")
        c = COL[sim]
        ax[0].plot(g.epoch, g.train_loss, color=c, lw=1.3, ls="--", alpha=0.65)
        ax[0].plot(g.epoch, g.val_loss, color=c, lw=1.9, label=LBL[sim])
        if summ is not None:
            b = summ[summ.simulator == sim].iloc[0]
            ax[0].plot(b.best_epoch, b.best_val_loss, "o", color=c, ms=8,
                       mec="k", mew=0.8, zorder=5)
            ax[0].annotate(f"best: epoch {int(b.best_epoch)}",
                           (b.best_epoch, b.best_val_loss),
                           textcoords="offset points", xytext=(6, -14),
                           fontsize=8.5, color=c)
        ax[1].plot(g.epoch, g.val_auc, color=c, lw=1.9, label=LBL[sim])
        if summ is not None:
            b = summ[summ.simulator == sim].iloc[0]
            ax[1].plot(b.best_epoch, b.val_auc_at_best, "o", color=c, ms=8,
                       mec="k", mew=0.8, zorder=5)

    ax[0].axvline(8, color="k", lw=1.0, ls=":", alpha=0.7)
    ax[0].text(8.8, ax[0].get_ylim()[1] * 0.985, "the 8 epochs\noriginally used",
               fontsize=8.2, va="top")
    ax[0].set_xlabel("training epoch")
    ax[0].set_ylabel("loss")
    ax[0].set_title("Solid: held-out validation.  Dashed: training")
    ax[0].legend(fontsize=8.5, frameon=False)

    ax[1].axvline(8, color="k", lw=1.0, ls=":", alpha=0.7)
    ax[1].set_xlabel("training epoch")
    ax[1].set_ylabel("validation AUC (higher is better)")
    ax[1].set_title("Detection performance keeps improving to ~epoch 50")
    ax[1].legend(fontsize=8.5, frameon=False, loc="lower right")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_training_curves.png", dpi=150)
    plt.close()
    print("wrote fig4_training_curves.png")

# ------------------------------------------------------------------
# Figure 5: is the headline result sensitive to training length?
# ------------------------------------------------------------------
sens = have("epoch_sensitivity.csv")
rows = []
if sens is not None:
    for _, r in sens.iterrows():
        rows.append((int(r.epochs), r.naive, r.calibrated))
for fn, ep in [("simtoreal_fpr.csv", 8), ("simtoreal_fpr_50ep.csv", 50)]:
    d = have(fn)
    if d is not None and not any(e == ep for e, _, _ in rows):
        g = d.groupby("simulator").fpr_ratio.mean()
        rows.append((ep, g["naive_gaussian"], g["calibrated"]))
rows.sort()

if len(rows) >= 2:
    ep = [r[0] for r in rows]
    nv = [r[1] for r in rows]
    cb = [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.plot(ep, nv, "o-", color=COL["naive_gaussian"], lw=2, ms=8,
            label=LBL["naive_gaussian"])
    ax.plot(ep, cb, "o-", color=COL["calibrated"], lw=2, ms=8,
            label=LBL["calibrated"])
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.text(max(ep) * 0.60, 1.10, "1.0 = the intended false-alarm rate", fontsize=8.5)
    for x, y in zip(ep, nv):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    for x, y in zip(ep, cb):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, -15), ha="center", fontsize=8)
    ax.set_xlabel("training epochs")
    ax.set_ylabel("realised false-alarm rate / intended rate")
    ax.set_title("The gap holds at every training length, but its size drifts")
    ax.annotate("", xy=(max(ep), nv[-1]), xytext=(min(ep), nv[0]),
                arrowprops=dict(arrowstyle="->", color="C3", alpha=0.35, lw=1.2,
                                connectionstyle="arc3,rad=0.12"))
    ax.set_ylim(0, max(nv) * 1.28)
    ax.legend(fontsize=9, frameon=False, loc="center right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_epoch_sensitivity.png", dpi=150)
    plt.close()
    print(f"wrote fig5_epoch_sensitivity.png  (training lengths: {ep})")
    print(f"  naive      {min(nv):.2f}x to {max(nv):.2f}x")
    print(f"  calibrated {min(cb):.2f}x to {max(cb):.2f}x")
else:
    print("fig5 skipped: need at least two training lengths, "
          f"have {len(rows)}")
