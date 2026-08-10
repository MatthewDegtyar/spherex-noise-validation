#!/usr/bin/env python3
"""Fetch SPHEREx L2 exposures and extract blank-sky z-blocks.

Optional: data/D1_blocks.npz ships with the repo, so scripts 02-04 run without
this step. Run this only to regenerate from the archive.

    python scripts/01_extract.py --detector 1 --epochs 4
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spherex_noise.extract import query_epochs, download, extract

ap = argparse.ArgumentParser()
ap.add_argument("--detector", type=int, default=1)
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--cache", default="data/fits")
ap.add_argument("--out", default="data")
a = ap.parse_args()

eps = query_epochs(a.detector, a.epochs)
if not eps:
    raise SystemExit(f"no epochs found for D{a.detector}")
print(f"D{a.detector}: {len(eps)} epochs selected")
for e in eps:
    print(f"  {e['file']}  MJD={e['t_min']:.4f}")

paths = download(eps, Path(a.cache))
B, info = extract(paths)
print(f"\nextracted {len(B)} blank-sky 8x8 blocks")
for i in info:
    print(f"  {i['file']}: {i['n_blocks']:>6} blocks, usable {100*i['frac_usable']:.1f}%, "
          f"SOURCE {100*i['frac_source']:.1f}%, undocumented bits {i['undocumented_bits']}")

out = Path(a.out)
np.savez_compressed(out / f"D{a.detector}_blocks.npz", blocks=B.astype(np.float32))
# close the reproducibility gap: record exactly which files were used
with open(out / f"D{a.detector}_manifest.json", "w") as f:
    json.dump(dict(detector=a.detector, epochs=eps, frames=info), f, indent=2)
print(f"\nwrote {out}/D{a.detector}_blocks.npz and D{a.detector}_manifest.json")
