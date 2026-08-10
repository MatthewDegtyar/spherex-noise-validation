#!/usr/bin/env python3
"""Sim-to-real: cost of a wrong noise model to a detection threshold.

    python scripts/04_simtoreal.py
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise import simtoreal

root = Path(__file__).resolve().parent.parent
B = np.load(root / "data/D1_blocks.npz")["blocks"]
npars = json.load(open(root / "results/noise_params.json"))
rng = np.random.default_rng(0)

print("=" * 78)
print("SIMULATOR FIDELITY -- what each simulator achieves vs the measured target")
print("=" * 78)
fid = simtoreal.simulator_fidelity(rng, npars["width"], npars["kurtosis"],
                                   npars["outlier_rate"], npars["outlier_scale"])
t = fid["target"]
print(f"  {'':<18}{'width':>9}{'kurtosis':>11}{'>5sig':>10}{'outlier':>10}")
print(f"  {'real D1 (target)':<18}{t['width']:>9.4f}{t['kurtosis']:>11.2f}"
      f"{'--':>10}{100*t['outlier_rate']:>9.4f}%")
for nm in ("calibrated", "naive_gaussian"):
    s = fid[nm]
    print(f"  {nm:<18}{s['width']:>9.4f}{s['kurtosis']:>11.2f}"
          f"{100*s['frac_gt5']:>9.4f}%{100*s['outlier_rate']:>9.4f}%")
print(f"\n  nu requested {fid['nu_requested']:.4f} -> used {fid['nu_used']:.4f}"
      f"  (floored at 4.5; Student-t kurtosis diverges at nu=4)")
print("  the calibrated simulator matches width and outlier rate, and undershoots")
print("  kurtosis by about a factor of two. Reported, not hidden.")

print("\n" + "=" * 78)
print("SIM-TO-REAL: threshold calibrated to 1% false alarms on each simulator,")
print("             then applied unchanged to real SPHEREx blank sky")
print("=" * 78)
rows = simtoreal.run(B, npars)
df = pd.DataFrame(rows)
print(f"  {'amp':>4}{'simulator':>17}{'thresh':>9}{'sim FPR':>10}{'REAL FPR':>10}"
      f"{'ratio':>9}{'real TPR':>10}")
for _, r in df.iterrows():
    print(f"  {r['amplitude']:>4.0f}{r['simulator']:>17}{r['threshold']:>9.3f}"
          f"{100*r['sim_fpr']:>9.2f}%{100*r['real_fpr']:>9.2f}%"
          f"{r['fpr_ratio']:>8.2f}x{100*r['real_tpr']:>9.1f}%")

g = df.groupby("simulator").fpr_ratio.mean()
print(f"\n  naive_gaussian mean : {g['naive_gaussian']:.4f}x the design false-alarm rate")
print(f"  calibrated mean     : {g['calibrated']:.4f}x")
print(f"  improvement         : {g['naive_gaussian']/g['calibrated']:.4f}x closer to target")
print("\n  Quote false-alarm rate WITH completeness. The naive model shows higher")
print("  real TPR only because its threshold ended up looser -- a different point")
print("  on the ROC curve, not better detection.")

df.to_csv(root / "results/simtoreal_fpr.csv", index=False)
json.dump(fid, open(root / "results/simulator_fidelity.json", "w"), indent=2, default=float)
print(f"\nwrote results/simtoreal_fpr.csv, results/simulator_fidelity.json")
