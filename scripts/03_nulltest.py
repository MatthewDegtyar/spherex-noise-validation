#!/usr/bin/env python3
"""Null test: run synthetic noise of KNOWN width through the same measurement path.

This is the check that retracted the "pipeline over-estimates by 8%" claim.
It needs no downloaded data.

    python scripts/03_nulltest.py
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise import nulltest

root = Path(__file__).resolve().parent.parent
print("=" * 72)
print("NULL TEST -- measurement path applied to input whose true width is 1.0000")
print("=" * 72)
rows = nulltest.run()
print(f"  {'input':<26}{'true':>7}{'recovered':>12}{'bias':>10}")
for r in rows:
    lbl = "pure N(0,1)" if r["corr_px"] == 0 else f"correlated, {r['corr_px']:.1f} px"
    print(f"  {lbl:<26}{r['true_width']:>7.4f}{r['recovered']:>12.4f}"
          f"{r['bias_pct']:>9.1f}% low")
pd.DataFrame(rows).to_csv(root / "results/nulltest.csv", index=False)

print("\n  ANALYTIC CROSS-CHECK of the median-centring term")
a = nulltest.analytic_median_centring_bias()
print(f"    Var(x-m) = sigma^2[1-(2-pi/2)/n],  n={a['n']}")
print(f"      analytic sd ratio (median-centred) {a['analytic_sd_ratio_median']:.5f}")
print(f"      Monte Carlo                        {a['mc_sd_ratio_median']:.5f}")
print(f"      analytic sd ratio (mean-centred)   {a['analytic_sd_ratio_mean']:.5f}")
print(f"      Monte Carlo                        {a['mc_sd_ratio_mean']:.5f}")
print(f"      1.4826*MAD on the same data        {a['mc_mad_ratio_median']:.5f}"
      f"   <- extra MAD-specific shortfall")
print(f"\n  CONSTANT CHECK: 1.4826*MAD on uncentred N(0,1) = "
      f"{nulltest.constant_check():.5f}")
print("    -> the constant is unbiased; the bias is entirely in the centring step.")

print("\n  CONCLUSION")
print("    Measured SPHEREx widths (0.9159-0.9991) sit at or near what this tool")
print("    returns on noise that is correct by construction. The deviation from 1")
print("    is not separable from the tool's own bias, so no pipeline")
print("    over-estimation is claimed.")
print(f"\nwrote results/nulltest.csv")
