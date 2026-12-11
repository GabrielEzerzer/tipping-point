# Tipping Point

Tipping Point tests whether warnings read from a self-supervised world model, a JEPA
(joint-embedding predictive architecture), come earlier or more reliably than classical
early-warning statistics. It runs the comparison twice: on the simulated 2D Ising model, whose
critical point and exponents are known exactly, and on a held-back test on 30 Binance USDT
perpetual futures, where the event is a long liquidation cascade. Each test was written down
before its confirmatory data were opened: the Ising tests as pre-registrations frozen at git tags,
the market test as a plan that pins its code, models and decision rule, each version of which
[docs/market.md](docs/market.md#coin-panel) records.

## What happened

I started with the Ising model because its answers are exact: a signal that claims to track the
transition has to change with lattice size the way finite-size scaling predicts. On slow cooling
ramps at L = 16, 32 and 64, the classical indicators of the magnetisation |m| passed all five
pre-registered hypotheses. The exponent of L² Var(|m|) at the critical temperature came out at
1.766 against the exact 7/4, and the position of the variance peak scaled with 1/ν = 1.007 against
1. At this ramp rate they are a saturated positive control: the variance and the lag-1
autocorrelation of |m| reach an AUC of 1.000 at every size.

Then I read the same statistics from a JEPA's latent instead of |m|. Every trained model keeps its
untrained twin, the same network at step 0, so learning can be told apart from what a random encoder
already inherits. Through the twins, the pipeline recovered the exact scaling: the exponent of L²
Var of the latent's first principal component was 1.741 to 1.777 on all 11 twins. The trained
encoders lost it (-0.07 to +0.40 on the five primary models), and the variance of their first
component had its AUC interval above 0.5 before the transition in only 17 of 45 cells. They did beat
their twins on an energy probe, but by little: the twins already read the energy with R² = 0.99506
at L = 16, and training adds 0.00249 as the mean over L.

The market has no exact answer to check against, so the opponent has to be fair instead. The
inputs come as a ladder of groups (volatility, the price path, taker flow and leverage), and the
classical opponent, the window comparator, is a logistic regression on plain statistics of the same
336-hour windows of all of them: it sees what the JEPA sees. Everything was developed on 2022 and
2023. On the 33 held-back months from January 2024 to September 2026, the frozen JEPA ranked the
hours before long cascades worse than the comparator, by 0.103 in long AUC at 24 hours, and was
ahead in 1 of 11 quarters. It also trailed its own untrained twin, and its difference from the
classic early-warning indicators, +0.029, has an interval that spans zero.

## Results

| Test | Comparison | Estimate | 95% interval | Pre-registered outcome |
|---|---|---|---|---|
| Ising, classical (ising-ews-v1) | Exponent of L² Var(\|m\|) at Tc, exact 7/4 | 1.766 | 1.739 to 1.792 | pass; all five hypotheses pass |
| Ising, classical (ising-ews-v1) | 1/ν from where Var(\|m\|) peaks, exact 1 | 1.007 | 0.930 to 1.143 | pass |
| Ising, JEPA (ising-latent-v1) | AUC of the first component's variance before Tc, trained minus twin | -0.592 | -0.730 to -0.453 | the judged rise fails (17 of 45 cells); this margin has no verdict |
| Ising, JEPA (ising-latent-v1) | Energy probe R², trained minus twin | +0.00249 | +0.00222 to +0.00274 | pass |
| Market, held-back test | Long AUC at 24 h, JEPA minus window comparator | -0.103 | -0.161 to -0.053 | not supported |
| Market, held-back test | JEPA minus classic early-warning indicators | +0.029 | -0.023 to +0.079 | no verdict |
| Market, held-back test | JEPA minus its untrained twin | -0.094 | -0.145 to -0.042 | no verdict |

The Ising intervals are percentile bootstraps over simulation seeds and then replicas within each
seed, and for a trained-minus-twin margin also over the five model seeds; they cover neither another
ramp rate nor other lattice sizes. The market intervals redraw 14-day blocks within each quarter
with the fitted models held fixed, so they cover neither refitting nor a new quarter. Mean quarterly
long AUC at 24 hours: window comparator 0.697, supervised model 0.694, untrained twin 0.687, JEPA
0.593, classic indicators 0.564. [Full results](docs/results.md): every hypothesis, the descriptive
rows and the ablations.

![The static scaling of L^2 Var at Tc for the first principal component of the latent and for the JEPA's surprise, trained and twin, against |m| and the slope 7/4](paper/figures/ising-latent-v1-scaling.png)

ising-latent-v1. Static scaling at Tc, relative to L = 16: the untrained twins' first principal
component follows |m| and the exact slope 7/4; the trained models' does not.

![The five judged exponents against their exact values, and the eps_L at which the rolling variance of |m| peaks at each L](paper/figures/ising-ews-v1.png)

ising-ews-v1. Left: each judged exponent minus its exact value, with its 95% interval and
tolerance. Right: where the rolling variance of |m| peaks at each L; a flat line in L means
finite-size scaling.

## How it works

- **Ising simulator.** Checkerboard Metropolis on the GPU in PyTorch at L = 16, 32 and 64: slow
  cooling ramps through Tc, fixed-temperature null runs above it and quasi-static staircases, timed
  in units of the autocorrelation time at Tc that a pilot run measures, with temperature as the
  scaled distance eps_L = L (T - Tc) / Tc. [docs/ising.md](docs/ising.md)
- **Ising JEPA.** A convolutional encoder on lattice frames and a predictor of the latent of hidden
  blocks of the same or a later frame, as a slowly updated copy of the encoder computes it, with
  variance and covariance terms against collapse. [docs/ising.md](docs/ising.md#jepa-on-ising)
- **Indicators and scoring.** Rolling variance, lag-1 autocorrelation and skewness, and their
  trends, on |m| or on the JEPA's surprise and leading principal components. A warning is the AUC
  of a trend before the transition against null runs, with bootstrap intervals and surrogate tests;
  scaling is judged on exponents at Tc and on where the peaks fall. Every evaluated cell counts
  against the trial budget the pre-registration fixes. [docs/preregistration.md](docs/preregistration.md)
- **Market labels.** Binance's public USD-M archive, each file checked against its published
  checksum. A long cascade is a 30-minute window in which open interest and price both fall by
  multiples of their 90-day spread, taker flow leans the same way and volume reaches three times
  its 28-day median. A coin-hour is positive when one begins in the next 1, 6 or 24 hours.
  [docs/market.md](docs/market.md#cascade-proxy)
- **Market inputs and models.** One row of inputs per coin per hour, none reading past the hour.
  The JEPA reads the last 336 hours in 4-hour patches and predicts the target encoder's tokens of
  the next 24 hours; a logistic probe reads its latent. The window comparator reads the last row
  and the means and spreads over 24, 72 and 336 hours. The untrained twin and a supervised model
  with the same encoder go through the same test. The classic arm is a logistic on the trends of
  rolling variance and lag-1 autocorrelation of returns, with the volatility inputs.
  [docs/market.md](docs/market.md#coin-panel)
- **Held-back test.** A written plan, [`panel/test.toml`](python/tipping_point/src/tipping_point/panel/test.toml),
  pins the code, the development runs, every arm's models by sha256, their configurations and the
  decision rule. The AUC is read in each of the eleven calendar quarters and averaged; the outcome
  is `supported` only when the lower 5% bootstrap point of JEPA minus window comparator, long AUC
  at 24 hours, is above zero. [docs/market.md](docs/market.md#coin-panel)
- **Engine.** A Rust engine (`engine/`) that stores runs and archive data and serves them over a
  local HTTP API. [docs/engine.md](docs/engine.md)

Every command, with its inputs, outputs and test, is in [`features.json`](features.json).

## Pre-registration

Each test is written down in a file in [`paper/prereg/`](paper/prereg/): its hypotheses, the
numbers that would confirm or refute them, its data, its parameters and its trial budget. The file
is frozen at a git tag before its confirmatory data are read, and the scorer refuses a file that
differs from the tagged one, runs not made from the tag's commit, or a scoring past the budget.
Each file states what was seen before its freeze (`[disclosure]`) and logs any change after it
(`[deviations]`); a change after the freeze is a new version. Choices made after an exploratory
look are disclosed as such: ising-latent-v1's rules were rewritten after exploratory reads of two
models, and market-labels-v1's null-stretch rule was chosen after the pilot, outside the ranges
declared beforehand.

| file | tag | what it fixes |
|---|---|---|
| [ising-ews-v1.toml](paper/prereg/ising-ews-v1.toml) | `prereg/ising-ews-v1` | the classic Ising baseline: five hypotheses on \|m\| |
| [ising-latent-v1.toml](paper/prereg/ising-latent-v1.toml) | `prereg/ising-latent-v1` | the Ising latent experiment: the pinned checkpoints and their twins |
| [market-labels-v1.toml](paper/prereg/market-labels-v1.toml) | `prereg/market-labels-v1` | the market regime, event, control and cascade labels |
| [market-ews-v1.toml](paper/prereg/market-ews-v1.toml) | `prereg/market-ews-v1` | the classic market test: two hypotheses on 1-minute returns |
| [market-latent-v1.toml](paper/prereg/market-latent-v1.toml) | `prereg/market-latent-v1` | the market latent test: the pinned checkpoints, their twins and four latent pairs |

The first market design (market-ews-v1 and market-latent-v1) was run, failed and was replaced by
the coin panel's held-back test. That test is fixed by its written plan,
[`panel/test.toml`](python/tipping_point/src/tipping_point/panel/test.toml);
[docs/market.md](docs/market.md#coin-panel) records each version of the plan and what was seen
before it.

Some frozen files point to a README section by name, such as "README: Which stream a run draws".
Those sections now live in [`docs/`](docs/): that one is in
[docs/ising.md](docs/ising.md#which-stream-a-run-draws).

## Reproduce

With [uv](https://docs.astral.sh/uv/) installed, from the repository root:

```sh
uv sync --extra cpu                             # the Python environment (--extra cu126 on a CUDA machine)
uv run python harness/gate.py                   # every Rust and Python check; needs cargo on PATH
uv run python -m tipping_point.ising validate   # a small simulator run, checked against exact results
```

The scorer accepts only runs made from the freeze tag's commit, from a clean tree, so check out
that commit to regenerate data. GPU jobs run as Kaggle kernels from plans in `notebooks/plans/`
(`uv run python notebooks/kaggle_ising_runs.py --write-kernel <plan> <dir>`, then
`kaggle kernels push -p <dir>`).

**ising-ews-v1.** The 75 confirmatory runs come from `notebooks/plans/v1-confirmatory.json`. Then:

```sh
uv run python -m tipping_point.ews score --prereg paper/prereg/ising-ews-v1.toml
uv run --with matplotlib==3.10.3 python harness/ews_v1_figure.py <result folder> paper/figures/ising-ews-v1.png
```

**ising-latent-v1.** The trainings come from `notebooks/plans/primary-28.json` and
`notebooks/plans/ablations-28.json`, and the latents from `extract-s6.json` to `extract-s10.json`.
Then:

```sh
uv run python harness/latent_data_dir.py --prereg paper/prereg/ising-latent-v1.toml --into <new data dir> --from <kaggle out> ...
uv run python harness/ising_experiment.py --prereg paper/prereg/ising-latent-v1.toml --data-dir <new data dir>
```

**Held-back test.** The labels and inputs need Binance's raw archive, which each reader downloads.
The sequence models train as Kaggle CPU kernels (`notebooks/kaggle_panel_sequence.py`). `panel test`
reads only the runs and models its plan pins by sha256, which are not committed; its data step
fetches the held-back days itself. `uv run python -m tipping_point.panel --help` lists every step.

```sh
uv run python -m tipping_point.panel fetch
uv run python -m tipping_point.panel labels
uv run python -m tipping_point.panel inputs --labels <labels run id>
uv run python -m tipping_point.panel test data
uv run python -m tipping_point.panel test run
```

## Limits

- The Ising results are at one ramp rate, at which the classical indicators are saturated, so
  there the exponents separate the methods and the AUCs do not.
- The market JEPA was trained by settings whose encoders did not beat their untrained copies on a
  label-free check on the development folds, and was scored anyway under a recorded decision
  ([issue 233](https://github.com/GabrielEzerzer/tipping-point/issues/233)). `not supported` is a
  statement about this model and these inputs, not about JEPAs in general.
- The primary reads the long side. The plan as first tested read both sides and was
  `inconclusive` from the labels alone, before any model was scored, because short cascades were
  too sparse; the long side was then chosen knowing that support table.
- The cascade labels are a proxy built from bars and open interest, not from an exchange's
  liquidation records.
- The market models are fitted once on 2022 and 2023 and used for 33 months without refitting. The
  30 coins were chosen on 2023 volume, and the AUC is pooled across coins within a quarter, so part
  of what it ranks is which coins cascade more.

## Data and licences

The raw Binance and Bybit data are not redistributed. The repository publishes the code, the frozen
pre-registrations, the result figures and numbers, and small test fixtures. Simulator runs, trained
models and latents are not committed; the commands above regenerate them.

Binance's archives are licensed CC BY-NC-SA 4.0: anything derived from them and published carries
that licence and the attribution "Binance Vision". Bybit's order-book archive is used
under Bybit's terms.

## Citation and licence

To cite this work, use [CITATION.cff](CITATION.cff). Tipping Point is released under the MIT licence;
see [LICENSE](LICENSE).
