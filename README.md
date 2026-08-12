# Validating a space telescope's published error bars

NASA's [SPHEREx](https://www.jpl.nasa.gov/missions/spherex/) publishes a per-pixel
uncertainty estimate alongside every image it releases. This repository tests
whether that estimate is right, and measures what it costs a machine-learning
detection pipeline when it isn't.

Two results, both reproducible from the scripts here:

**1. A detection threshold tuned on Gaussian noise misfires on real sky data.**
A small CNN was trained to find point sources in image cutouts, with its detection
threshold calibrated to allow a 1% false-alarm rate on simulated Gaussian noise.
Run against real SPHEREx blank sky it fired **about 3× more false detections than
allowed**, because real sky data carries heavier tails than a Gaussian. Rebuilding
the training data from noise statistics measured off the telescope **roughly halved
the error**, to 1.4×.

Both figures are quoted at the training length a held-out validation set identified
as optimal (50 epochs). Across 4 to 50 epochs the Gaussian arm ranges 2.97–3.89×
and the measured arm 0.91–1.39×; `scripts/07` and `scripts/09` produce that curve.

**2. An apparent 8% discrepancy with the published uncertainties was not real.**
Measured across 110,767 source-free cutouts, the noise appeared narrower than the
published error bars implied. Before reporting that, the measurement tool was run
against synthetic data of known width — and **the tool itself reads 1.8% low on
ideal input, and up to 20% low on spatially correlated input**. The apparent
discrepancy is within the tool's own bias, so no pipeline error is claimed.

A short write-up of the whole thing, aimed at a reader with no astronomy
background, is in **[docs/writeup.pdf](docs/writeup.pdf)**.

![real noise vs Gaussian](docs/figures/fig1_distribution.png)

*Real SPHEREx blank sky (red) against a Gaussian of the same width (blue). The
cores are indistinguishable. On a log scale the tails separate by a factor of
roughly a thousand past 5 sigma, and a detection threshold is a statement about
exactly that part of the distribution.*

---

## The idea in one equation

For each pixel, form

```
z = (IMAGE − ZODI) / sqrt(VARIANCE)
```

where `IMAGE` is the measured brightness, `ZODI` the modelled zodiacal foreground,
and `VARIANCE` the pipeline's own published uncertainty. On blank sky the true
source flux is zero, so:

> **If the published VARIANCE is correct, then z ~ N(0,1) exactly.**

This makes the null hypothesis fully specified and testable. The "Gaussian
simulator" used in result 1 is therefore not a strawman — it is the instrument's
own claim about its noise, written as a distribution.

---

## Quick start

```bash
pip install -r requirements.txt

python scripts/02_measure.py     # measure the real noise
python scripts/03_nulltest.py    # validate the measurement tool  (no data needed)
python scripts/04_simtoreal.py   # the CNN experiment
```

Real SPHEREx data ships with the repository, so everything runs out of the box:
`data/D1_blocks.npz` (19,304 cutouts, camera D1) for the network experiment, and
`data/all_detectors_blocks.npz` (110,767 cutouts, all six cameras) for the noise
measurement. Run `python scripts/12_all_detectors.py` for the per-camera table. `scripts/03_nulltest.py` is
entirely synthetic and needs no data at all.

To regenerate from the archive:

```bash
python scripts/01_extract.py --detector 1 --epochs 4   # needs awscli
```

---

## How the data is prepared

![blank sky selection](docs/figures/fig3_funnel.png)

About 7% of pixels survive into the sample. 70% pass the flag tests, but only a
tenth of those sit inside an 8x8 cutout where all 64 pixels are clean. Requiring a
fully clean contiguous cutout does real work beyond flag filtering: it selects sky
that is genuinely blank. `SOURCE` (30% of pixels) is excluded as astrophysical
signal; `OUTLIER` is kept, because it is defined against `VARIANCE` and dropping it
would bias a test *of* `VARIANCE` toward agreement.

---

## Results

### Real noise

All measurements below use **camera D1**, one of SPHEREx's six detector arrays,
covering roughly 0.75 to 1.11 µm at 6.2 arcsec per pixel. Four exposures of the
North Ecliptic Pole deep field. The other five cameras were measured for the width
comparison but were not run through the network experiment.

| quantity | measured | value under a correct noise model |
|---|---|---|
| robust width | 0.9159 [0.9137, 0.9184] | 1.0 |
| excess kurtosis | 13.16 [11.76, 14.51] | 0 |
| fraction beyond 5σ | 0.137% | 0.0000573% |
| outlier rate (\|z\|>20) | 0.0163% | ~0 |

### Null test — the measurement tool on input of known width

| input | true width | recovered | bias |
|---|---|---|---|
| pure N(0,1) | 1.0000 | 0.9824 | 1.8% low |
| correlated, 0.5 px | 1.0000 | 0.9727 | 2.7% low |
| correlated, 1.0 px | 1.0000 | 0.8980 | 10.2% low |
| correlated, 1.5 px | 1.0000 | 0.8028 | 19.7% low |

Measured SPHEREx widths across all six cameras run 0.9159–0.9991, i.e. at or near
what the tool returns on noise that is correct by construction. Two of six sit at or
above the 0.9824 null (D3 0.9991, D4 0.9854) and a third, D2 at 0.9814, is within
0.001 of it with a confidence interval that spans it. Reproduce with
`scripts/12_all_detectors.py`.

| camera | width | vs null | tail % positive |
|---|---|---|---|
| D1 | 0.9159 [0.9137, 0.9184] | below | 29.3% |
| D2 | 0.9814 [0.9790, 0.9835] | CI spans null | 77.6% |
| D3 | 0.9991 [0.9962, 1.0019] | **above** | 84.3% |
| D4 | 0.9854 [0.9820, 0.9889] | **above** | 65.7% |
| D5 | 0.9277 [0.9254, 0.9301] | below | 64.8% |
| D6 | 0.9394 [0.9379, 0.9408] | below | 74.8% |

Part of this is derivable. Centring each block on its own median costs a degree of
freedom; using the influence function of the median gives

```
Var(xᵢ − m) = σ²·[1 − (2 − π/2)/n]
```

which at n = 64 predicts a standard-deviation ratio of 0.99664, against 0.99619
from Monte Carlo. A further MAD-specific term is calibrated numerically. The
1.4826 consistency constant itself is unbiased (0.99962 on 4×10⁶ draws), locating
the entire bias in the centring step.

### Sim-to-real

![false alarm rates](docs/figures/fig2_results.png)

At the validated optimum (50 epochs):

| amplitude | simulator | target FPR | realised on real data | ratio |
|---|---|---|---|---|
| 3σ | naive Gaussian | 1% | 2.35% | 2.35× |
| 3σ | calibrated | 1% | 1.27% | 1.27× |
| 5σ | naive Gaussian | 1% | 3.62% | 3.62× |
| 5σ | calibrated | 1% | 1.47% | 1.47× |
| 8σ | naive Gaussian | 1% | 2.95% | 2.95× |
| 8σ | calibrated | 1% | 1.43% | 1.43× |

Means: **naive 2.97×, calibrated 1.39×**, so correcting the noise model roughly
halves the calibration error.

### Choosing the training length

![training curves](docs/figures/fig4_training_curves.png)

Circles mark each arm's lowest validation loss, the point early stopping selected.
The first version of this experiment used 8 epochs, chosen by guess; the curves show
that was well short of where they flatten. Validation loss does not significantly
rise past the optimum (post-optimum slopes give p = 0.21 and p = 0.83), so the best
epoch is the low point of a noisy plateau rather than a sharp minimum. Overfitting
is real but shows in the middle panel: the gap between validation and training loss
widens four to fivefold and does so monotonically.

### Sensitivity to training length

![epoch sensitivity](docs/figures/fig5_epoch_sensitivity.png)

| epochs | Gaussian | measured | gap |
|---|---|---|---|
| 4 | 3.89× | 0.91× | 4.30× |
| 8 | 3.57× | 1.07× | 3.34× |
| 16 | 3.18× | 1.29× | 2.47× |
| 30 | 2.98× | 1.28× | 2.32× |
| **50** (optimum) | **2.97×** | **1.39×** | **2.14×** |

Both curves flatten by epoch 30. The Gaussian arm never approaches its target and
the gap never closes, but the size of the effect does drift, so the qualitative
result is robust and the precise figure is not. An earlier version of this README
quoted 3.6× and 1.1×, measured at 8 epochs, which a validation curve later showed
was about six times shorter than optimal.

---

## What is deliberately not claimed

- **That the sensor produces these tails.** The cutouts passed source masking, but
  whether the residual tail is detector physics or faint undetected astrophysical
  signal is unresolved. Faint sources add flux and so predict a positive skew;
  five of six detectors show that, but D1 — the one used here — runs the other way
  at 29.3% positive. `scripts/02_measure.py` prints this. The false-alarm
  consequence holds regardless of origin, so the claim is about the data.
- **That the pipeline over-estimates its uncertainties.** See the null test.
- **That the calibrated simulator is a faithful noise model.** It matches width and
  outlier rate but undershoots kurtosis by about 2× — the Student-t `ν` floor binds
  at 4.5 because the kurtosis diverges at ν = 4. `scripts/04_simtoreal.py` prints
  the fidelity table rather than hiding it.

## Known limitations

1. One camera (D1, 0.75–1.11 µm), one sky field (North Ecliptic Pole), four
   exposures. D1 is not guaranteed to be representative of the other five.
2. One CNN architecture, one seed, no hyperparameter search. Training length was
   validated (scripts 06 and 08); nothing else was.
3. Three source amplitudes; the quoted 3.6× and 1.1× are means and the spread is
   real (2.85–4.12 and 0.92–1.33).
4. Neither simulator reproduces spatial correlation, for which there is independent
   evidence in this data.
5. Sources are injected with an analytic Gaussian PSF rather than the mission PSF
   cube. Applied identically to both arms, so it does not bias the comparison, but
   absolute completeness is not mission-accurate.
6. The correlated-noise null uses Gaussian-smoothed white noise — a convenient
   correlation model, not a measured SPHEREx kernel. It establishes the direction
   and rough scale of the bias, not its exact value.

## Layout

```
spherex_noise/
  flags.py       FLAGS bit semantics, transcribed from the Explanatory Supplement
  extract.py     L2 reading, the z statistic, blank-sky block extraction
  stats.py       robust width, winsorized kurtosis, block bootstrap
  nulltest.py    validation of the measurement tool against known input
  simtoreal.py   simulators, CNN, threshold calibration
scripts/         01 extract, 02 measure, 03 null test, 04 sim-to-real, 05 figures
data/            D1_blocks.npz, all_detectors_blocks.npz (both ship)
results/         CSV and JSON outputs
docs/            writeup.pdf (the full write-up), SOURCES.md, figures/
```

## Data

All inputs are public and require no credentials. SPHEREx Level-2 images come from
`s3://nasa-irsa-spherex/` (IRSA). See `docs/SOURCES.md` for the full citation list,
including which facts were read directly from primary sources and which were not.

## License

MIT
