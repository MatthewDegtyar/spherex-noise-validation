#!/usr/bin/env python3
"""What did the Gaussian-trained network learn, and what fooled it?

The network is a compact-positive-source detector: its learned filters and its
input sensitivity both resemble the point-spread function it was trained to find.
On real sky its false alarms split into two clearly different populations.

  Type A: genuinely source-like. A compact positive blob peaking at 5 to 19 sigma
          with several neighbouring pixels also elevated. The network is arguably
          doing its job; these may be faint real objects that the mission's source
          mask did not catch.

  Type B: pathological. The brightest pixel is an unremarkable 2 sigma, but the
          patch contains a catastrophically NEGATIVE pixel, down to -147 sigma. The
          network reports "source present" with high confidence.

Type B is the sim-to-real failure in its purest form. Trained only on Gaussian
noise, the network never saw a value beyond about 5 sigma in either direction, so
its response to -147 sigma is pure extrapolation, and the function it learned
happens to extrapolate to a strong positive detection. No amount of training on
Gaussian noise could fix this, because the input simply does not occur there.

    python scripts/11_what_it_learned.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.simtoreal import Net, make_set, sim_naive, score, psf_kernel

root = Path(__file__).resolve().parent.parent
fig_dir = root / "docs/figures"
fig_dir.mkdir(parents=True, exist_ok=True)

AMP = 5.0
rng = np.random.default_rng(0)

m = Net()
m.load_state_dict(torch.load(root / "results/best_naive_gaussian.pt"))
m.eval()

# threshold calibrated on the simulator, exactly as in the main experiment
Xs, ys = make_set(20000, lambda n, r: sim_naive(n, r), AMP, rng)
s_sim = score(m, Xs)
thr = float(np.quantile(s_sim[ys == 0], 0.99))

real = np.load(root / "data/D1_blocks.npz")["blocks"]
s_real = score(m, real)                      # real blank sky, no source injected
above = s_real > thr

print(f"threshold for 1% false alarms on the simulator : {thr:+.3f}")
print(f"realised on real blank sky                     : {100*above.mean():.2f}%"
      f"  ({above.sum()} of {len(real)} cutouts)")

# classify the false alarms
fa = np.flatnonzero(above)
pmax = real[fa].reshape(len(fa), -1).max(axis=1)
pmin = real[fa].reshape(len(fa), -1).min(axis=1)
typeB = pmin < -10                            # dominated by an extreme negative pixel
typeA = ~typeB

print(f"\nfalse alarms split into two populations:")
print(f"  Type A, compact positive blob : {typeA.sum():>4}  ({100*typeA.mean():.0f}%)"
      f"   median peak {np.median(pmax[typeA]):+.1f} sigma")
print(f"  Type B, extreme negative pixel: {typeB.sum():>4}  ({100*typeB.mean():.0f}%)"
      f"   median trough {np.median(pmin[typeB]):+.1f} sigma,"
      f" median peak only {np.median(pmax[typeB]):+.1f} sigma")
print(f"\n  training data never contained |z| beyond "
      f"{np.abs(Xs[ys==0]).max():.1f} sigma, so Type B is pure extrapolation")

# input sensitivity, averaged over Type A false alarms
sel = fa[typeA][np.argsort(s_real[fa[typeA]])[::-1][:24]]
xt = torch.tensor(real[sel]).unsqueeze(1).requires_grad_(True)
m(xt).sum().backward()
sal = xt.grad.detach().numpy().squeeze(1).mean(axis=0)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(14, 9.2))
gs = fig.add_gridspec(4, 6, height_ratios=[1, 1.35, 1, 1],
                      hspace=0.55, wspace=0.30)

# row 0: learned first-layer filters
w = m.f[0].weight.detach().numpy().squeeze(1)
vm = np.abs(w).max()
for i in range(6):
    a = fig.add_subplot(gs[0, i])
    a.imshow(w[i], cmap="RdBu_r", vmin=-vm, vmax=vm)
    a.set_xticks([]); a.set_yticks([])
    if i == 0:
        a.set_ylabel("learned\nfilters", fontsize=9)
    if i == 2:
        a.set_title("first-layer filters: centre-positive, surround-negative",
                    fontsize=10, loc="left")

# row 1: sensitivity, the PSF it was trained on, and the score distributions
a = fig.add_subplot(gs[1, 0])
a.imshow(sal, cmap="RdBu_r", vmin=-np.abs(sal).max(), vmax=np.abs(sal).max())
a.set_title("what raises\nits score", fontsize=9.5); a.set_xticks([]); a.set_yticks([])
a = fig.add_subplot(gs[1, 1])
a.imshow(psf_kernel(), cmap="magma")
a.set_title("the source it\nwas trained on", fontsize=9.5)
a.set_xticks([]); a.set_yticks([])

a = fig.add_subplot(gs[1, 2:])
bins = np.linspace(-40, 40, 200)
a.hist(np.clip(s_sim[ys == 0], -40, 40), bins=bins, density=True, histtype="step",
       lw=1.8, color="C0", label="simulated Gaussian, no source")
a.hist(np.clip(s_real, -40, 40), bins=bins, density=True, histtype="step",
       lw=1.8, color="C3", label="real blank sky, no source")
a.axvline(thr, color="k", ls="--", lw=1.4)
a.set_yscale("log")
a.set_xlabel("network output score", fontsize=9)
a.set_ylabel("density", fontsize=9)
a.tick_params(labelsize=8)
a.legend(fontsize=8, frameon=False, loc="upper left")
a.set_title("Real sky produces scores the simulator never does "
            "(dashed line: threshold)", fontsize=10)

# rows 2 and 3: the two kinds of false alarm
for row, idx, lbl in [
        (2, fa[typeA][np.argsort(s_real[fa[typeA]])[::-1][:6]],
         "Type A\ncompact bright blob"),
        (3, fa[typeB][np.argsort(s_real[fa[typeB]])[::-1][:6]],
         "Type B\nextreme negative pixel")]:
    for i, k in enumerate(idx):
        a = fig.add_subplot(gs[row, i])
        p = real[k]
        a.imshow(p, cmap="gray", vmin=-5, vmax=8)
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"peak {p.max():+.0f}, trough {p.min():+.0f}", fontsize=7.8)
        if i == 0:
            a.set_ylabel(lbl, fontsize=9)

fig.suptitle("What the Gaussian-trained network learned, and what fooled it "
             "on real sky", fontsize=13, y=0.955)
plt.savefig(fig_dir / "fig6_what_it_learned.png", dpi=150, bbox_inches="tight")
plt.close()

pd.DataFrame(dict(score=s_real,
                  peak=real.reshape(len(real), -1).max(axis=1),
                  trough=real.reshape(len(real), -1).min(axis=1),
                  above_threshold=above)).to_csv(root / "results/real_scores.csv",
                                                 index=False)
print(f"\nwrote docs/figures/fig6_what_it_learned.png, results/real_scores.csv")
