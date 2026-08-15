# Validating a space telescope's published error bars

NASA's [SPHEREx](https://www.jpl.nasa.gov/missions/spherex/) is mapping the entire
sky in infrared light. Alongside every image it releases, the mission publishes its
own estimate of how noisy each pixel is — an error bar. This repository tests
whether those error bars are right, and measures what it costs an automated
detection system when they aren't.

Everything here runs on public data and reproduces from the scripts in this repo.

---

## Why error bars decide what counts as a discovery

Every measurement a telescope makes comes with a second number attached: how far
off that measurement might be. If a pixel reads 100 with an error bar of 5, the
telescope is saying the true value is probably within a few units of 100.

Those error bars are not decoration — they decide what gets called a real object.
A survey searching its images for galaxies cannot simply flag every bright pixel,
because random noise produces bright pixels too. Instead it sets a threshold: call
something an object only if it stands out by more than a few times the error bar.
Set the threshold well and you catch real objects while rarely being fooled. Set it
badly and your catalogue fills with things that are not there.

Here is the difficulty. **The threshold has to be chosen in advance, from a
simulation**, because on real sky nobody knows which faint smudges are genuine. So
the procedure is: simulate pure noise, find the level that noise alone almost never
exceeds, and adopt that level as the threshold.

That procedure inherits every flaw in the simulation. If the simulated noise is
tamer than the real thing, the threshold lands too low and the survey reports more
false objects than it believes it is reporting. **Nothing in the procedure warns
you.** The false-alarm rate is predicted, never measured — measuring it would
require the very truth you don't have.

That is the gap this project measures.

---

## The two findings

### 1. A detector tuned on textbook noise cries wolf on real sky

A small neural network was trained to spot point sources in image cutouts. Its
detection threshold was calibrated to raise a false alarm on **1% of empty images** —
the usual way this is done, using simulated textbook ("Gaussian") noise.

Run against **real** SPHEREx blank sky, it raised false alarms on about **3% of
them — roughly 3× more than allowed.** The cause is that real sky throws far more
freak-bright pixels than the textbook model predicts, and a threshold is a statement
about exactly those rare pixels.

Rebuilding the training noise from statistics measured off the actual telescope
**roughly halved the error**, to 1.4× the allowance.

> Both figures are quoted at the training length that a held-out check identified as
> best (50 passes over the data). Across 4 to 50 passes the textbook version ranges
> 2.97–3.89× and the measured version 0.91–1.39×. `scripts/07` sweeps the shorter
> lengths, `scripts/10` reruns at the optimum, and `scripts/09` draws the figures.

### 2. An apparent 8% discrepancy turned out not to be real

Measured across 110,767 source-free cutouts, the real noise looked about **8%
smaller** than the published error bars implied — which would mean SPHEREx was
overstating its own uncertainty.

Before reporting that, the measuring tool was tested on synthetic data whose answer
was known in advance. **The tool itself reads 1.8% low on ideal input, and up to 20%
low when neighbouring pixels flicker together** — which they do in real images. The
apparent 8% sits inside the tool's own error, so **no pipeline error is claimed.**

Checking your ruler before reporting the measurement is the whole point of this
section.

![real noise vs Gaussian](docs/figures/fig1_distribution.png)

*Real SPHEREx blank sky (red) against textbook noise of the same width (blue). The
middles are indistinguishable — which is why the problem is easy to miss. Out in the
tails, the region a detection threshold actually cares about, they separate by a
factor of roughly a thousand.*

---

## The idea in one equation

For each pixel, form

```
z = (IMAGE − ZODI) / sqrt(VARIANCE)
```

In words: take the pixel's measured brightness, subtract the known foreground glow
of dust in our own solar system, and **divide by the error bar the telescope
published for that pixel.** You are now measuring the leftover in units of the
telescope's own claimed uncertainty.

On blank sky there is no real object, so the leftover should be pure noise. Which
gives a claim precise enough to test:

> **If the published error bar is correct, then `z` is a textbook bell curve —
> average 0, width exactly 1.**

Two consequences worth noticing:

- Any deviation from width 1 is a direct readout of how far off the error bars are.
- The "textbook simulator" used in finding 1 is therefore **not a strawman**. It is
  the instrument's own claim about its noise, written out as a distribution.

---

## Quick start

```bash
pip install -r requirements.txt

python scripts/02_measure.py     # measure the real noise
python scripts/03_nulltest.py    # check the measuring tool  (needs no data)
python scripts/04_simtoreal.py   # the neural network experiment
```

Real SPHEREx data ships with the repository, so everything runs out of the box:
`data/D1_blocks.npz` (19,304 cutouts, camera D1) for the network experiment, and
`data/all_detectors_blocks.npz` (110,767 cutouts, all six cameras) for the noise
measurement. Run `python scripts/12_all_detectors.py` for the per-camera table.

To regenerate from the archive instead:

```bash
python scripts/01_extract.py --detector 1 --epochs 4   # needs awscli
```

---

## How the data is prepared

![blank sky selection](docs/figures/fig3_funnel.png)

To test noise you need sky with nothing in it. About **7% of pixels survive** the
filtering. 70% pass the mission's own quality flags, but only a tenth of those sit
inside an 8×8 cutout where all 64 pixels are clean.

Demanding a fully clean square does real work beyond flag-filtering: it selects sky
that is genuinely blank, not just sky whose bad pixels happen to be scattered.
Pixels flagged `SOURCE` (30% of the total) are thrown out as real astronomical
signal. Pixels flagged `OUTLIER` are **kept on purpose** — that flag is defined by
reference to the error bars, so dropping those pixels would quietly rig a test *of*
the error bars in their favour.

---

## Results

### What the real noise looks like

The noise itself was measured on **all six** of SPHEREx's detector arrays — 110,767
source-free cutouts, four exposures each of the North Ecliptic Pole deep field. The
network experiment that follows uses **camera D1 only** (0.75–1.11 µm, 6.2 arcsec per
pixel, 19,304 cutouts), so the table immediately below is D1's numbers; the per-camera
table further down covers all six.

| what was measured | on real sky (D1) | if the error bars were right | plain reading |
|---|---|---|---|
| typical spread of the noise | 0.9159 [0.9137, 0.9184] | 1.0 | noise looks ~8% smaller than advertised |
| how heavy the tails are | 13.16 [11.76, 14.51] | 0 | far more freak pixels than a bell curve allows |
| pixels beyond 5 error bars | 0.137% | 0.0000573% | ~2,400× more "rare" events than predicted |
| wild outliers (beyond 20) | 0.0163% | essentially none | they exist; the textbook model says they can't |

*Bracketed ranges are confidence intervals — the band of values consistent with the
data. Tail heaviness is 0 for a perfect bell curve; 13 is a lot.*

### Checking the ruler before trusting it

The measuring tool was fed synthetic noise whose true width was 1.0 by construction,
so any answer other than 1.0 is the tool's own bias, not a finding about SPHEREx.

| input | true width | what the tool read | bias |
|---|---|---|---|
| ideal textbook noise | 1.0000 | 0.9824 | 1.8% low |
| neighbouring pixels linked, 0.5 px | 1.0000 | 0.9727 | 2.7% low |
| neighbouring pixels linked, 1.0 px | 1.0000 | 0.8980 | 10.2% low |
| neighbouring pixels linked, 1.5 px | 1.0000 | 0.8028 | 19.7% low |

This is why finding 2 withdraws its own claim. Measured SPHEREx widths across all
six cameras run 0.9159–0.9991 — at or near what the tool returns on noise that is
correct by construction. Two of six sit **at or above** the 0.9824 mark (D3 0.9991,
D4 0.9854), and a third, D2 at 0.9814, is within 0.001 of it with a confidence
interval that spans it. Reproduce with `scripts/12_all_detectors.py`.

| camera | width | vs. the tool's own reading | share of tail on the bright side |
|---|---|---|---|
| D1 | 0.9159 [0.9137, 0.9184] | below | 29.3% |
| D2 | 0.9814 [0.9790, 0.9835] | interval spans it | 77.6% |
| D3 | 0.9991 [0.9962, 1.0019] | **above** | 84.3% |
| D4 | 0.9854 [0.9820, 0.9889] | **above** | 65.7% |
| D5 | 0.9277 [0.9254, 0.9301] | below | 64.8% |
| D6 | 0.9394 [0.9379, 0.9408] | below | 74.8% |

### Where the tool's 1.8% bias comes from

Part of it is derivable rather than empirical. Centring each block on its own median
costs a degree of freedom; the influence function of the median gives

```
Var(xᵢ − m) = σ²·[1 − (2 − π/2)/n]
```

which at n = 64 predicts a standard-deviation ratio of 0.99664, against 0.99619 from
Monte Carlo. A further MAD-specific term is calibrated numerically. The 1.4826
consistency constant itself is unbiased (0.99962 on 4×10⁶ draws), which locates the
entire bias in the centring step.

### What the wrong noise model costs

![false alarm rates](docs/figures/fig2_results.png)

Each row is a network trained on simulated noise, then tested on real blank sky.
Every one was tuned to false-alarm 1% of the time. The last column is how far past
that budget it actually went.

| source brightness | noise it was trained on | allowed false alarms | actual, on real sky | overshoot |
|---|---|---|---|---|
| 3 error bars | textbook | 1% | 2.35% | 2.35× |
| 3 error bars | measured from data | 1% | 1.27% | 1.27× |
| 5 error bars | textbook | 1% | 3.62% | 3.62× |
| 5 error bars | measured from data | 1% | 1.47% | 1.47× |
| 8 error bars | textbook | 1% | 2.95% | 2.95× |
| 8 error bars | measured from data | 1% | 1.43% | 1.43× |

Averages: **textbook 2.97×, measured 1.39×.** Fixing the noise model roughly halves
the calibration error — it does not eliminate it.

### How long to train

![training curves](docs/figures/fig4_training_curves.png)

Circles mark each version's best score on data it never trained on — the point at
which training was stopped.

The first version of this experiment trained for 8 passes, chosen by guess; the
curves show that was well short of where performance flattens. Performance does not
significantly *degrade* past the best point either — fitting a line to everything
after it gives p = 0.83 for the textbook arm and p = 0.21 for the calibrated one,
neither distinguishable from flat. So the optimum is the low point of a noisy
plateau rather than a sharp peak. The network does memorise its training data — that
shows in the middle panel, where the gap between training and held-out performance
grows about fourfold for the textbook arm (0.005 to 0.020) and from roughly zero to
0.035 for the calibrated one. The trend is upward throughout but not monotonic; it
falls back on about a third of individual passes. `scripts/08_early_stopping.py`
prints both slopes.

### Does the answer depend on that choice?

![epoch sensitivity](docs/figures/fig5_epoch_sensitivity.png)

| training passes | textbook | measured | gap |
|---|---|---|---|
| 4 | 3.89× | 0.91× | 4.30× |
| 8 | 3.57× | 1.07× | 3.34× |
| 16 | 3.18× | 1.29× | 2.47× |
| 30 | 2.98× | 1.28× | 2.32× |
| **50** (best) | **2.97×** | **1.39×** | **2.14×** |

The first four rows come from `scripts/07_epoch_sensitivity.py`
(`results/epoch_sensitivity.csv`); the 50-pass row is a separate rerun at the
validated optimum, `scripts/10_at_optimum.py` (`results/simtoreal_fpr_50ep.csv`).

Both curves flatten by pass 30. The textbook version never gets near its target and
the gap never closes — so **the qualitative result is robust, and the precise number
is not.** An earlier version of this README quoted 3.6× and 1.1×, measured at 8
passes, which the validation curve later showed was about six times shorter than
optimal. Those numbers are corrected above.

---

## What is deliberately **not** claimed

- **That the sensor itself produces these heavy tails.** The cutouts passed source
  masking, but whether the leftover tail is detector physics or faint undetected
  galaxies is unresolved. Faint galaxies add light, so they predict a tail skewed
  bright; five of six cameras show that, but D1 — the one the network experiment
  runs on — goes the other way at 29.3%. `scripts/02_measure.py` prints this. The
  false-alarm consequence
  holds either way, so the claim is about the data, not its cause.
- **That the mission overstates its uncertainties.** See the ruler check above.
- **That the calibrated simulator is a faithful noise model.** It matches width and
  outlier rate but produces tails about half as heavy as the real thing — a limit of
  the distribution family used. `scripts/04_simtoreal.py` prints that fidelity table
  rather than hiding it.

## Known limitations

1. The noise measurement covers all six cameras, but only one patch of sky (North
   Ecliptic Pole) and four exposures each — so it does not speak to how the noise
   varies across the sky or over the mission. The network experiment is narrower
   still: camera D1 alone, which is not guaranteed to represent the other five.
2. One network architecture, one random seed, no hyperparameter search. Training
   length was validated (scripts 06 and 08); nothing else was.
3. Three source brightnesses. The quoted 2.97× and 1.39× are averages, and the
   spread behind them is real (2.35–3.62 and 1.27–1.47).
4. Neither simulator reproduces neighbouring pixels flickering together, for which
   there is independent evidence in this data.
5. Injected sources use a simple mathematical blur rather than SPHEREx's real optical
   blur pattern. Applied identically to both versions, so the comparison is fair, but
   absolute detection rates are not mission-accurate.
6. The correlated-noise check uses smoothed random noise — a convenient stand-in, not
   a measured SPHEREx kernel. It establishes the direction and rough size of the
   bias, not its exact value.

---

## Glossary

| term | what it means here |
|---|---|
| error bar / σ ("sigma") | the telescope's own estimate of how much a pixel could be off |
| `VARIANCE` | the error bar as published, squared — the mission's data product |
| textbook / Gaussian noise | the idealised bell curve; what noise is usually assumed to be |
| tails | the rare, far-from-average values — where detection thresholds live |
| false alarm rate | how often the detector calls empty sky an object |
| confidence interval | the range of values consistent with the data, shown in brackets |
| `ZODI` | modelled glow from dust in our own solar system, subtracted off |
| cutout / block | a small 8×8 pixel square of sky pulled out for analysis |
| pass / epoch | one full sweep of the training data through the network |

## Layout

```
spherex_noise/
  flags.py       pixel quality flags, transcribed from the Explanatory Supplement
  extract.py     image reading, the z statistic, blank-sky cutout extraction
  stats.py       width, tail heaviness, confidence intervals
  nulltest.py    the ruler check — the tool against input of known answer
  simtoreal.py   simulators, the network, threshold calibration
scripts/         01 extract, 02 measure, 03 ruler check, 04 network, 05 figures
data/            D1_blocks.npz, all_detectors_blocks.npz (both ship)
results/         CSV and JSON outputs
docs/            SOURCES.md, figures/
```

## Data

All inputs are public and require no credentials. SPHEREx Level-2 images come from
`s3://nasa-irsa-spherex/` (IRSA). See `docs/SOURCES.md` for the full citation list,
including which facts were read directly from primary sources and which were not.

## License

MIT
