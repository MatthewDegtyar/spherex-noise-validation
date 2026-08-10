# Sources

Every external fact used in this repository, with how it was verified.

| level | meaning |
|---|---|
| **DIRECT** | read from the primary source myself and confirmed it states the claim |
| **DERIVED** | not cited to anyone; derived here and verified numerically |
| **MINE** | a design decision, not attributable to any source and not standard practice |

## Primary references

| key | source |
|---|---|
| **EXPSUPP** | SPHEREx Explanatory Supplement, SSDC-DP-017 v1.0, 2025-07-02, Caltech/IPAC. https://irsa.ipac.caltech.edu/data/SPHEREx/docs/SPHEREx_Expsupp_QR_v1.0.pdf |
| **CRILL24** | Crill, B. P. et al. (2024), *SPHEREx: NASA's Near-Infrared Spectrophotometric All-Sky Survey*, arXiv:2404.11017 |
| **AKINSHIN22** | Akinshin, A. (2022), *Finite-sample bias-correction factors for the median absolute deviation…*, arXiv:2207.12005 |
| **CROUX92** | Croux, C. & Rousseeuw, P. J. (1992), *Time-Efficient Algorithms for Two Highly Robust Estimators of Scale*, in Dodge, Y. & Whittaker, J. (eds), *Computational Statistics*, Physica-Verlag, Heidelberg, vol. 1, pp. 411–428. doi:10.1007/978-3-662-26811-7_58 |
| **HAMPEL86** | Hampel, F. R., Ronchetti, E. M., Rousseeuw, P. J. & Stahel, W. A. (1986), *Robust Statistics: The Approach Based on Influence Functions*, Wiley |

## Instrument and data-product facts

| claim | source | level |
|---|---|---|
| SPHEREx uses two 1×3 mosaics of H2RG HgCdTe arrays behind a dichroic | CRILL24 | DIRECT |
| 3 arrays at 2.6 µm cutoff / <80 K; 3 at 5.3 µm / <55 K | CRILL24, focal-plane table | DIRECT |
| Read mode is sample-up-the-ramp | CRILL24 | DIRECT |
| `VARIANCE` = "maximum likelihood estimate of combined Poisson and electronic noise per pixel" | EXPSUPP §3.2 | DIRECT |
| The electronic term covers CDS and excess readout noise, "characterized through pre-flight laboratory measurements" | EXPSUPP §3.2 | DIRECT |
| "shot noise due to dark current is excluded from this estimate" | EXPSUPP §3.2 | DIRECT |
| Delivered `VARIANCE` is 2040×2040 in (MJy/sr)² | EXPSUPP §3.2 | DIRECT |
| `ZODI` is an empirical model "not derived from the SPHEREx data itself" (Kelsall+1998 spatial, Tsumura+2013 spectral) | EXPSUPP §3.2.10 | DIRECT |
| All 14 `FLAGS` bit definitions | EXPSUPP §3.2.4, Table 9 | DIRECT |
| bit 21 = SOURCE, "pixel mapped to a known source" | EXPSUPP Table 9 | DIRECT |
| bit 19 = OUTLIER, flagging pixels exceeding nσ "as defined by the variance map" | EXPSUPP §3.2.9 | DIRECT |

The pre-flight provenance of the electronic noise term is what makes this testable:
it is a prediction made on the ground, not a measurement made in flight.

## Statistical methods

| method | attribution | level |
|---|---|---|
| MAD scale estimator, 1.4826 consistency constant | standard; verified here at 0.99962 on 4×10⁶ draws | DIRECT + DERIVED |
| The constant is biased for small n; correction depends on n and the median estimator | AKINSHIN22 | DIRECT |
| Robust scale estimators, finite-sample behaviour | CROUX92 | — |
| Influence function of the median, `IF(z) = sign(z−m)/2f(m)` | HAMPEL86 | — |
| Asymptotic variance of the sample median = πσ²/(2n) | follows from the above with f(m) = 1/(σ√(2π)) | DERIVED |
| `Var(xᵢ − m) = σ²[1 − (2 − π/2)/n]` | derived here; analytic 0.99664 vs Monte Carlo 0.99619 | DERIVED |
| Extra MAD-specific bias beyond the variance term | no closed form; Monte Carlo calibrated, standard for finite-sample scale estimators | MINE |
| Student-t excess kurtosis = 6/(ν−4) for ν > 4 | standard property | — |
| Percentile bootstrap | Efron (1979) | — |
| Resampling unit = whole block, not pixel | pixels within a block are correlated, so a pixel bootstrap gives intervals that are too tight | MINE |
| Winsorization at \|z\| < 20 | chosen to remove the pathological handful while preserving the 3σ/5σ tail fractions | MINE |
| Excess kurtosis, Fisher definition, biased estimator | `scipy.stats.kurtosis(fisher=True, bias=True)` | MINE |

## Design decisions

Each of these is mine, and none should be read as standard practice.

| decision | rationale |
|---|---|
| `z = (IMAGE − ZODI)/√VARIANCE` as the test statistic | makes the null fully specified: z ~ N(0,1) iff the published VARIANCE is correct |
| Per-block median centring | removes the ZODI-model offset, which runs +1.6 to +4.1σ across detectors |
| Requiring every pixel in a block to pass the flag policy | selects genuinely blank sky, doing real work beyond flag filtering |
| Excluding SOURCE (bit 21) | it marks astrophysical signal, not bad data, and covers ~30% of pixels |
| **Keeping** OUTLIER (bit 19) | it is defined against `VARIANCE`; excluding it would bias a test *of* `VARIANCE` toward agreement |
| 8×8 blocks | fully clean 32×32 tiles do not exist at ~30% SOURCE coverage (measured: 0 of 3,969 per frame) |
| Analytic Gaussian PSF for injection | simplification; applied identically to both arms so it does not bias the comparison |
| CNN architecture and training schedule | no architecture search, no hyperparameter tuning, single seed |
| Threshold calibrated on the simulator, applied unchanged to real data | mirrors how a survey must actually set a threshold |

## Corrections made during development

Kept on the record so the reasoning is auditable.

| claim | outcome |
|---|---|
| "Published uncertainties run 0–11% too large" | **withdrawn.** First found to mix sample geometries; then the null test showed the deviation is not separable from the tool's own bias |
| "5σ pixels occur 2,300–10,000× more often than Gaussian" | **withdrawn.** Range mixed geometries; the tail's origin is unresolved; and the mission publishes a variance, not a claim of Gaussianity |
| "The sensor produces heavier tails" | **narrowed** to "real sky data carries heavier tails". The tail sign balance is inconsistent across detectors, so the origin is not established |
| "Within 10% of target" for the calibrated simulator | **narrowed** to "1.1×", the mean stated as a mean. The worst single point is 1.33× |
