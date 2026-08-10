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
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent.parent
fig_dir = root / "docs/figures"
fig_dir.mkdir(parents=True, exist_ok=True)

COL = {"naive_gaussian": "C3", "calibrated": "C2"}
LBL = {"naive_gaussian": "trained on Gaussian noise",
       "calibrated": "trained on measured noise"}

# The three-panel figure is reduced to roughly 40% when placed at text width, so
# its source fonts are set large enough to survive that reduction.
BIG = {"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17,
       "xtick.labelsize": 15, "ytick.labelsize": 15, "legend.fontsize": 14}


def have(name):
    p = root / "results" / name
    return pd.read_csv(p) if p.exists() else None


# ------------------------------------------------------------------
# Figure: training curves, the optimum, and where overfitting shows
# ------------------------------------------------------------------
cur = have("early_stopping_curve.csv")
summ = have("early_stopping_summary.csv")

if cur is not None:
    with plt.rc_context(BIG):
        fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.0))

        for sim, g in cur.groupby("simulator"):
            g = g.sort_values("epoch")
            c = COL[sim]
            ax[0].plot(g.epoch, g.train_loss, color=c, lw=1.6, ls="--", alpha=0.6)
            ax[0].plot(g.epoch, g.val_loss, color=c, lw=2.4, label=LBL[sim])
            ax[1].plot(g.epoch, g.val_loss - g.train_loss, color=c, lw=2.4,
                       label=LBL[sim])
            ax[2].plot(g.epoch, g.val_auc, color=c, lw=2.4, label=LBL[sim])
            if summ is not None:
                b = summ[summ.simulator == sim].iloc[0]
                for a_, yv in ((ax[0], b.best_val_loss),
                               (ax[1], b.overfit_gap),
                               (ax[2], b.val_auc_at_best)):
                    a_.plot(b.best_epoch, yv, "o", color=c, ms=13,
                            mec="k", mew=1.1, zorder=5)

        for a_ in ax:
            a_.axvspan(30, cur.epoch.max(), color="k", alpha=0.055, lw=0)
            a_.axvline(8, color="k", lw=1.4, ls=":", alpha=0.75)

        ax[0].set_xlabel("training epoch")
        ax[0].set_ylabel("loss")
        ax[0].set_title("Loss. Solid: validation, dashed: training")
        # widen the y-range downward so the legend has clear space under the data
        d0, d1 = ax[0].get_ylim()
        ax[0].set_ylim(d0 - 0.42 * (d1 - d0), d1)
        marker_key = Line2D([], [], marker="o", color="none", mfc="0.55",
                            mec="k", mew=1.1, ms=11,
                            label="lowest validation loss\n(where early stopping selected)")
        h, l = ax[0].get_legend_handles_labels()
        ax[0].legend(h + [marker_key], l + [marker_key.get_label()],
                     frameon=False, loc="lower left")
        y0, y1 = ax[0].get_ylim()
        ax[0].text(46, y1 - 0.02 * (y1 - y0), "plateau",
                   fontsize=15, va="top", ha="center", alpha=0.55)
        ax[0].text(9.5, y1 - 0.02 * (y1 - y0), "8 epochs\n(first version)",
                   fontsize=14, va="top")

        ax[1].set_xlabel("training epoch")
        ax[1].set_ylabel("validation minus training loss")
        ax[1].set_title("Where the overfitting shows")
        ax[1].axhline(0, color="k", lw=1.0, alpha=0.5)
        ax[1].legend(frameon=False, loc="upper left")

        ax[2].set_xlabel("training epoch")
        ax[2].set_ylabel("validation AUC")
        ax[2].set_title("Detection flattens by ~epoch 30")
        ax[2].legend(frameon=False, loc="lower right")

        plt.tight_layout()
        plt.savefig(fig_dir / "fig4_training_curves.png", dpi=150)
        plt.close()
    print("wrote fig4_training_curves.png")

# ------------------------------------------------------------------
# Figure: is the headline result sensitive to training length?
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
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    ax.plot(ep, nv, "o-", color=COL["naive_gaussian"], lw=2, ms=8,
            label=LBL["naive_gaussian"])
    ax.plot(ep, cb, "o-", color=COL["calibrated"], lw=2, ms=8,
            label=LBL["calibrated"])
    ax.axhline(1.0, color="k", ls="--", lw=1.2)
    ax.text(max(ep) * 0.42, 0.68, "1.0 = the intended false-alarm rate", fontsize=8.5)
    for x, y in zip(ep, nv):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5)
    for x, y in zip(ep, cb):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, -16), ha="center", fontsize=8.5)
    ax.set_xlabel("training epochs")
    ax.set_ylabel("realised false-alarm rate / intended rate")
    ax.set_title("The gap holds at every training length, but its size drifts")
    ax.set_ylim(0.3, max(nv) * 1.22)
    ax.legend(fontsize=9, frameon=False, loc="center right")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_epoch_sensitivity.png", dpi=150)
    plt.close()
    print(f"wrote fig5_epoch_sensitivity.png  (training lengths: {ep})")
    print(f"  naive      {min(nv):.2f}x to {max(nv):.2f}x")
    print(f"  calibrated {min(cb):.2f}x to {max(cb):.2f}x")
else:
    print(f"fig5 skipped: need at least two training lengths, have {len(rows)}")
