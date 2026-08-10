"""
SPHEREx Level-2 FLAGS semantics.

Every bit is transcribed from Table 9 of the SPHEREx Explanatory Supplement
(SSDC-DP-017 v1.0, 2025-07-02, section 3.2.4, pp. 26-27). Not inferred from data.
See docs/SOURCES.md.

Two bits drive the policy:

  bit 21 SOURCE  - "Pixel mapped to a known source." This is NOT a data-quality
                   flag, and it covers ~30% of pixels. Including these pixels puts
                   real galaxies and stars into a noise measurement.

  bit 19 OUTLIER - set by the Detect Outlier Pixels module, which per section 3.2.9
                   flags "any pixel whose signal exceeds n-sigma times the standard
                   deviation, as defined by the variance map." Excluding these
                   removes exactly the pixels that disagreed with VARIANCE from a
                   test of VARIANCE. Circular. Never excluded here.
"""

from __future__ import annotations

import numpy as np

# bit -> (symbolic name, class)
FLAG_BITS: dict[int, tuple[str, str]] = {
    0:  ("TRANSIENT",    "artifact"),
    1:  ("OVERFLOW",     "artifact"),
    2:  ("SUR_ERROR",    "artifact"),
    6:  ("NONFUNC",      "unusable"),
    7:  ("DICHROIC",     "unusable"),
    9:  ("MISSING_DATA", "unusable"),
    10: ("HOT",          "unusable"),
    11: ("COLD",         "unusable"),
    12: ("FULLSAMPLE",   "unusable"),
    14: ("PHANMISS",     "unusable"),
    15: ("NONLINEAR",    "unusable"),
    17: ("PERSIST",      "artifact"),
    19: ("OUTLIER",      "circular"),
    21: ("SOURCE",       "astrophysical"),
}

ALWAYS_EXCLUDE = [b for b, (_, c) in FLAG_BITS.items()
                  if c in ("unusable", "astrophysical")]
ARTIFACT_BITS = [b for b, (_, c) in FLAG_BITS.items() if c == "artifact"]
CIRCULAR_BITS = [b for b, (_, c) in FLAG_BITS.items() if c == "circular"]


def mask_from_bits(flags: np.ndarray, bits) -> np.ndarray:
    """True where any of `bits` is set."""
    out = np.zeros(flags.shape, dtype=bool)
    for b in bits:
        out |= ((flags >> b) & 1).astype(bool)
    return out


def usable(flags: np.ndarray, exclude_artifacts: bool = False) -> np.ndarray:
    """Boolean mask of pixels admissible for a blank-sky noise measurement.

    Args:
        flags: FLAGS extension
        exclude_artifacts: also drop TRANSIENT/OVERFLOW/SUR_ERROR/PERSIST. The two
            settings bracket the artifact contribution; report both.

    OUTLIER (bit 19) is never excluded, by design.
    """
    bad = mask_from_bits(flags, ALWAYS_EXCLUDE)
    if exclude_artifacts:
        bad |= mask_from_bits(flags, ARTIFACT_BITS)
    return ~bad


def census(flags: np.ndarray) -> dict:
    """Fraction of pixels carrying each bit, plus any undocumented bits in use."""
    out = {}
    for b, (name, cls) in sorted(FLAG_BITS.items()):
        out[f"{b:02d}_{name}"] = {"class": cls,
                                  "frac": float(((flags >> b) & 1).mean())}
    known = set(FLAG_BITS)
    out["_undocumented_bits_in_use"] = [
        b for b in range(32) if b not in known and ((flags >> b) & 1).any()]
    out["_frac_any_flag"] = float((flags != 0).mean())
    out["_frac_usable"] = float(usable(flags).mean())
    return out
