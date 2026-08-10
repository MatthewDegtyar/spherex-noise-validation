#!/usr/bin/env python3
"""Figures for the writeup.

    python scripts/05_figures.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.stats import robust_width

root = Path(__file__).resolve().parent.parent
fig_dir = root / "docs/figures"
fig_dir.mkdir(parents=True, exist_ok=True)

B = np.load(root / "data/D1_blocks.npz")["blocks"]
v = B.reshape(-1)
v = v[np.isfinite(v)]
vc = v[np.abs(v) < 20]

# ---- Figure 1: the distribution that breaks the threshold ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
bins = np.linspace(-8, 8, 241)
g = np.random.default_rng(0).standard_normal(len(vc)) * robust_width(vc)
for a, logy in zip(ax, (False, True)):
    a.hist(vc, bins=bins, histtype="step", lw=1.6, color="C3", density=True,
           label="real SPHEREx blank sky")
    a.hist(g, bins=bins, histtype="step", lw=1.4, color="C0", density=True, ls="--",
           label="Gaussian, same width")
    a.set_xlabel("z  =  (measured - background) / published error bar")
    a.set_ylabel("density")
    if logy:
        a.set_yscale("log")
        a.set_ylim(1e-7, 1)
        a.set_title("same, log scale - the tails are the story")
        for s in (-5, 5):
            a.axvline(s, color="k", lw=0.7, ls=":")
        a.text(5.2, 3e-2, "5 sigma", fontsize=9)
    else:
        a.set_title("cores agree")
    a.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig(fig_dir / "fig1_distribution.png", dpi=150)
plt.close()

# ---- Figure 2: the neural-network result ----
df = pd.read_csv(root / "results/simtoreal_fpr.csv")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
amps = sorted(df.amplitude.unique())
x = np.arange(len(amps))
w = 0.36
for i, (nm, lbl, c) in enumerate([
        ("naive_gaussian", "trained on Gaussian noise", "C3"),
        ("calibrated", "trained on measured noise", "C2")]):
    s = df[df.simulator == nm].sort_values("amplitude")
    ax[0].bar(x + (i - 0.5) * w, 100 * s.real_fpr, w, label=lbl, color=c)
ax[0].axhline(1.0, color="k", ls="--", lw=1.2)
ax[0].text(len(amps) - 0.62, 1.18, "1% = the design target", fontsize=8.5)
ax[0].set_xticks(x)
ax[0].set_xticklabels([f"{a:.0f} sigma" for a in amps])
ax[0].set_xlabel("injected source brightness")
ax[0].set_ylabel("false-alarm rate on REAL data (%)")
ax[0].set_title("What the threshold actually delivered")
ax[0].legend(fontsize=8.5, frameon=False)

g2 = df.groupby("simulator").fpr_ratio.mean()
ax[1].bar(["trained on\nGaussian noise", "trained on\nmeasured noise"],
          [g2["naive_gaussian"], g2["calibrated"]],
          color=["C3", "C2"], width=0.55)
ax[1].axhline(1.0, color="k", ls="--", lw=1.2)
for i, val in enumerate([g2["naive_gaussian"], g2["calibrated"]]):
    ax[1].text(i, val + 0.09, f"{val:.2f}x", ha="center", fontweight="bold")
ax[1].set_ylabel("x the intended false-alarm rate")
ax[1].set_ylim(0, 4.3)
ax[1].set_title("Mean over all source brightnesses")
plt.tight_layout()
plt.savefig(fig_dir / "fig2_results.png", dpi=150)
plt.close()

# ---- Figure 3: the data-selection funnel ----
fig, ax = plt.subplots(figsize=(7.6, 3.4))
stages = ["all pixels\nin 4 exposures",
          "pass quality +\nsource flags",
          "inside a fully\nclean 8x8 block"]
vals = [4 * 2040 * 2040, int(4 * 2040 * 2040 * 0.697), 19304 * 64]
bars = ax.barh(range(3), vals, color=["#c9c9c9", "#8fb8de", "#2b6ca3"], height=0.55)
for i, (b, val) in enumerate(zip(bars, vals)):
    ax.text(val * 1.02, i, f"{val:,}   ({100*val/vals[0]:.0f}%)", va="center", fontsize=9)
ax.set_yticks(range(3))
ax.set_yticklabels(stages, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, vals[0] * 1.42)
ax.set_xlabel("pixels")
ax.set_title("Selecting genuinely blank sky", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(fig_dir / "fig3_funnel.png", dpi=150)
plt.close()

print("wrote 3 figures to docs/figures/")
print(f"  real z:  width {robust_width(vc):.4f}   >5sig {100*np.mean(np.abs(vc)>5):.3f}%")
print(f"  gaussian, same width: >5sig {100*np.mean(np.abs(g)>5):.5f}%")
