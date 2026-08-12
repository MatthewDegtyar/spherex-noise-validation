#!/usr/bin/env python3
"""Measure all six SPHEREx cameras, not just D1.

The CNN experiment uses camera D1 only. The noise measurement itself covers all six
detector arrays, and this script is what reproduces that: 110,767 source-free
cutouts, and the per-camera table quoted in the README.

It also reproduces the two per-camera results that get referenced elsewhere:

  - the width comparison against the estimator null of 0.9824, which is what shows
    the apparent 8% discrepancy is not separable from the tool's own bias
  - the sign balance of the extreme tail, which is why the tails are described as a
    property of the data rather than of the sensor

    python scripts/12_all_detectors.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.stats import describe, bootstrap, tail_sign_balance

root = Path(__file__).resolve().parent.parent
NULL = 0.9824      # what the estimator returns on ideal noise; see scripts/03

blobs = np.load(root / "data/all_detectors_blocks.npz")
rows = []
for det in sorted(blobs.files):
    B = blobs[det]
    d = describe(B)
    w, wlo, whi = bootstrap(B, "width")
    k, klo, khi = bootstrap(B, "kurtosis")
    t = tail_sign_balance(B)
    rows.append(dict(detector=det, n_blocks=len(B), n_pix=d["n_pix"],
                     width=w, width_lo=wlo, width_hi=whi,
                     kurtosis=k, kurt_lo=klo, kurt_hi=khi,
                     frac_gt5=d["frac_gt5"], outlier_rate=d["outlier_rate"],
                     tail_n=t["n"], tail_frac_positive=t["frac_positive"]))

df = pd.DataFrame(rows)
df.to_csv(root / "results/all_detectors.csv", index=False)

print("=" * 84)
print("ALL SIX SPHEREx CAMERAS")
print(f"  {int(df.n_blocks.sum()):,} source-free cutouts, "
      f"{int(df.n_pix.sum()):,} pixels, 4 exposures per camera")
print("=" * 84)
print(f"  {'cam':<5}{'cutouts':>9}{'width':<24}{'kurtosis':<22}{'>5sig':>9}")
for _, r in df.iterrows():
    w = f"{r['width']:.4f} [{r['width_lo']:.4f},{r['width_hi']:.4f}]"
    k = f"{r['kurtosis']:+.2f} [{r['kurt_lo']:+.2f},{r['kurt_hi']:+.2f}]"
    print(f"  {r['detector']:<5}{int(r['n_blocks']):>9}{w:<24}{k:<22}"
          f"{100*r['frac_gt5']:>8.3f}%")

print(f"\n  width range across cameras: {df.width.min():.4f} to {df.width.max():.4f}")
print(f"\nAGAINST THE ESTIMATOR NULL ({NULL:.4f}; see scripts/03_nulltest.py)")
print("  The tool returns this on synthetic noise whose true width is exactly 1.")
for _, r in df.iterrows():
    v = "at or ABOVE null" if r["width"] >= NULL else "below"
    print(f"  {r['detector']}: {r['width']:.4f}   {v}")
n_above = int((df.width >= NULL).sum())
print(f"\n  {n_above} of 6 cameras sit at or above the null, so the deviation from 1")
print("  is not separable from the measurement tool's own bias. No claim of pipeline")
print("  over-estimation is made.")

print("\nSIGN OF THE EXTREME TAIL (fraction of |z|>5 pixels that are positive)")
print("  Faint undetected sources add flux, so they predict a POSITIVE skew.")
for _, r in df.iterrows():
    note = "  <- runs the other way" if r["tail_frac_positive"] < 0.5 else ""
    print(f"  {r['detector']}: {100*r['tail_frac_positive']:>5.1f}% positive "
          f"({int(r['tail_n'])} pixels){note}")
print("\n  The split is not uniform, so the origin of the tail is unresolved. This is")
print("  why the tails are described as a property of the data rather than of the")
print("  sensor. D1, the camera used for the network experiment, is the outlier.")
print(f"\nwrote results/all_detectors.csv")
