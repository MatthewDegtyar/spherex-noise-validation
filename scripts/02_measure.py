#!/usr/bin/env python3
"""Measure the real noise and compare against the pipeline's published error bars.

    python scripts/02_measure.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.stats import describe, bootstrap, tail_sign_balance

root = Path(__file__).resolve().parent.parent
B = np.load(root / "data/D1_blocks.npz")["blocks"]
d = describe(B)
w, wlo, whi = bootstrap(B, "width")
k, klo, khi = bootstrap(B, "kurtosis")
tail = tail_sign_balance(B)

print("=" * 72)
print("REAL SPHEREx BLANK-SKY NOISE  (D1)")
print("  null if the published VARIANCE is correct: width 1, kurtosis 0,")
print("  >3sig 0.270%, >5sig 0.0000573%")
print("=" * 72)
print(f"  blocks            {d['n_blocks']:,}  ({d['n_pix']:,} pixels)")
print(f"  robust width      {w:.4f}  [{wlo:.4f}, {whi:.4f}]")
print(f"  excess kurtosis   {k:.2f}  [{klo:.2f}, {khi:.2f}]   (winsorized |z|<{d['clip']:g})")
print(f"  >3 sigma          {100*d['frac_gt3']:.3f}%")
print(f"  >5 sigma          {100*d['frac_gt5']:.3f}%")
print(f"  outlier rate      {100*d['outlier_rate']:.4f}%  (|z|>{d['clip']:g})")
print(f"\n  tail sign balance at |z|>5: {tail['positive']} positive / {tail['negative']} negative"
      f"  ({100*tail['frac_positive']:.1f}% positive)")
print("  faint sources add flux, so they predict POSITIVE skew; this detector runs")
print("  the other way, so the tail's origin is not established.")
print("\n  NOTE: width < 1 does NOT establish that the pipeline over-estimates.")
print("        Run scripts/03_nulltest.py before drawing that conclusion.")

json.dump(dict(detector="D1", **{k2: v for k2, v in d.items()},
               width_ci=[wlo, whi], kurtosis_ci=[klo, khi], tail=tail),
          open(root / "results/noise_params.json", "w"), indent=2)
print(f"\nwrote results/noise_params.json")
