"""
Read SPHEREx Level-2 files and extract blank-sky z-blocks.

THE TEST STATISTIC

    z = (IMAGE - ZODI) / sqrt(VARIANCE)

On blank sky the true source flux is zero, so the numerator is (noise + ZODI-model
error) and the denominator is the pipeline's own claimed standard deviation.
Therefore:

    if the published VARIANCE is correct, z ~ N(0,1) exactly.

That is the whole basis of this repository. The Gaussian comparison used later is
not a strawman -- it is the instrument's own claim about its noise, written as a
distribution.

L2 structure (SPHEREx Explanatory Supplement SSDC-DP-017 v1.0, sections 3.1, 3.2):
    IMAGE     2040x2040 float32  MJy/sr      -- ZODI is NOT pre-subtracted
    VARIANCE  2040x2040 float32  (MJy/sr)^2  -- combined Poisson + electronic
    FLAGS     2040x2040 int32                -- bitmask, see flags.py
    ZODI      2040x2040 float32  MJy/sr      -- MODEL (Kelsall+1998, Tsumura+2013),
                                                not derived from SPHEREx data
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from astropy.io import fits

from .flags import usable, census

NEP_RA, NEP_DEC = 270.0, 66.56
BLOCK = 8


# ---------------------------------------------------------------------------
# acquisition
# ---------------------------------------------------------------------------

def query_epochs(detector: int = 1, n: int = 4, radius_deg: float = 0.02):
    """List L2 epochs covering the NEP for one detector, via IRSA SIA.

    Returns a list of dicts with obs_id, t_min and the S3 key. Selection is
    deterministic given a fixed SIA response: n epochs evenly spaced across the
    available time baseline. Note that the archive grows over time, so a later run
    draws from a larger pool and will not select the same files.
    """
    from astroquery.ipac.irsa import Irsa
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    pos = SkyCoord(NEP_RA, NEP_DEC, unit="deg")
    t = Irsa.query_sia(pos=(pos, radius_deg * u.deg), collection="spherex_qr2_deep")
    t = t[t["dataproduct_subtype"] == "science"]

    rows = []
    for r in t:
        url = str(r["access_url"])
        name = url.rsplit("/", 1)[-1]
        # detector number is the trailing digit of the token before "_spx_"
        try:
            det = int(name.split("_spx_")[0][-1])
        except (ValueError, IndexError):
            continue
        if det == detector:
            rows.append(dict(obs_id=str(r["obs_id"]), t_min=float(r["t_min"]),
                             key=url.split("/ibe/data/spherex/")[-1], file=name))
    rows.sort(key=lambda d: d["t_min"])
    if not rows:
        return []
    idx = np.unique(np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int))
    return [rows[i] for i in idx]


def download(epochs, dest: Path) -> list[Path]:
    """Fetch L2 files from the public S3 bucket. No credentials required."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    paths = []
    for e in epochs:
        p = dest / e["file"]
        if not p.exists():
            subprocess.run(["aws", "s3", "cp", f"s3://nasa-irsa-spherex/{e['key']}",
                            str(p), "--no-sign-request", "--quiet"], check=True)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# z and blocks
# ---------------------------------------------------------------------------

def read_z(path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (z, flags, metadata) for one L2 exposure."""
    with fits.open(path, memmap=False) as h:
        img = h["IMAGE"].data.astype(np.float64)
        var = h["VARIANCE"].data.astype(np.float64)
        zod = h["ZODI"].data.astype(np.float64)
        flg = h["FLAGS"].data.astype(np.int32)
        hdr = h["IMAGE"].header
        meta = dict(mjd=float(hdr.get("MJD-AVG", np.nan)),
                    exptime=float(hdr.get("XPOSURE", np.nan)),
                    image_median=float(np.nanmedian(img)),
                    zodi_median=float(np.nanmedian(zod)))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (img - zod) / np.sqrt(var)
    return z, flg, meta


def center(A: np.ndarray) -> np.ndarray:
    """Subtract each block's own median.

    REQUIRED. ZODI is a model, and its error is a spatially varying additive
    offset: measured median z before centring runs +1.6 to +4.1 sigma across the
    six detectors, i.e. the model under-predicts the sky. Left in, any classifier
    would learn to detect ZODI-model error rather than noise.

    The cost is a degree of freedom, which biases the measured width low. That bias
    is exactly what nulltest.py quantifies -- it is not assumed to be negligible.
    """
    n = len(A)
    med = np.median(A.reshape(n, -1), axis=1)
    return A - med.reshape((-1,) + (1,) * (A.ndim - 1))


def blocks_from_frame(z, flg, size: int = BLOCK,
                      exclude_artifacts: bool = False) -> np.ndarray:
    """Non-overlapping size x size blocks in which EVERY pixel passes the policy.

    Requiring a fully clean contiguous tile is doing real work beyond flag
    filtering: it selects genuinely blank sky. It is also why the block is 8x8 --
    at ~30% SOURCE coverage, fully clean 32x32 tiles do not exist (measured: 0 of
    3,969 per frame).
    """
    ok = usable(flg, exclude_artifacts) & np.isfinite(z)
    ny = nx = z.shape[0] // size
    zc = z[:ny * size, :nx * size].reshape(ny, size, nx, size).transpose(0, 2, 1, 3)
    oc = ok[:ny * size, :nx * size].reshape(ny, size, nx, size).transpose(0, 2, 1, 3)
    keep = oc.all(axis=(2, 3))
    B = zc[keep]
    return center(B) if len(B) else B


def extract(paths, size: int = BLOCK, exclude_artifacts: bool = False):
    """Blocks from several exposures, concatenated. Returns (blocks, per-frame info)."""
    out, info = [], []
    for p in paths:
        z, flg, meta = read_z(p)
        B = blocks_from_frame(z, flg, size, exclude_artifacts)
        if len(B):
            out.append(B)
        c = census(flg)
        meta.update(file=Path(p).name, n_blocks=int(len(B)),
                    frac_usable=c["_frac_usable"],
                    frac_source=c["21_SOURCE"]["frac"],
                    undocumented_bits=c["_undocumented_bits_in_use"])
        info.append(meta)
    B = np.concatenate(out) if out else np.empty((0, size, size))
    return B, info
