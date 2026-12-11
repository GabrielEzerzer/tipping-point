# Tipping Point

Can a self-supervised world model warn of a tipping point earlier and more reliably than classical
statistics? Tipping Point trains JEPAs (joint-embedding predictive architectures) and tests warnings
read from their latents against classical early-warning statistics: on the 2D Ising model, and on a
held-back test on 30 crypto perpetual futures, where the event is a liquidation cascade.

The Ising model's critical temperature and exponents are known exactly, so a signal that claims to
track its transition must change with lattice size as finite-size scaling predicts. A market has no
such ground truth; there the JEPA is compared with a logistic on plain statistics of the same
inputs, on days that were held back until its plan was written.

## Results

| experiment | what it tests | outcome | full numbers |
|---|---|---|---|
| ising-ews-v1 | Classic indicators of the magnetisation \|m\| on a slow cooling ramp: do they warn of the transition and obey finite-size scaling? | All five hypotheses pass. | [results](docs/results.md#ising-ews-v1-the-classic-baseline) |
| ising-latent-v1 | The same indicators read from a JEPA's latents, and whether the trained model beats its untrained twin. | Four of five judged rows pass. The one that fails: the variance of the trained models' leading latent component mostly does not rise before the transition. | [results](docs/results.md#ising-latent-v1-the-latent-experiment) |
| coin panel held-back test | A frozen JEPA, read through a logistic probe, against a logistic on plain statistics of the same hourly inputs: which ranks the hours before long liquidation cascades on 30 Binance USDT perpetuals better, from 2024-01-01 to 2026-09-30? | Not supported. JEPA minus comparator, long AUC at 24 hours: -0.103, 95% interval -0.161 to -0.053; the comparator ranked long cascades better. | [results](docs/results.md#coin-panel-held-back-test) |

The first market design (market-ews-v1 and market-latent-v1) was run, failed and was replaced by
the coin panel's held-back test, whose result is in the table.

![The five judged exponents against their exact values, and the eps_L at which the rolling variance of |m| peaks at each L](paper/figures/ising-ews-v1.png)

ising-ews-v1. Left: each judged exponent minus its exact value, with its 95% CI and tolerance.
Right: where the rolling variance of |m| peaks at each L; a flat line in L means finite-size scaling.

![The static scaling of L^2 Var at Tc for the first principal component of the latent and for the JEPA's surprise, trained and twin, against |m| and the slope 7/4](paper/figures/ising-latent-v1-scaling.png)

ising-latent-v1. Static scaling at Tc, relative to L = 16: the untrained twins' first principal
component follows |m| and the exact slope 7/4; the trained models' does not.

## Method

**Data.** The Ising data come from a GPU simulator of the 2D Ising model (checkerboard Metropolis)
at lattice sizes L = 16, 32 and 64: slow cooling ramps through the critical temperature Tc,
fixed-temperature null runs above it, and quasi-static staircases. The market data are Binance's
public USD-M archive for 30 USDT perpetuals: 5-minute klines, the metrics files' open interest and
long/short account ratio, and funding rates, reduced to one row of inputs per coin per hour (price,
volatility, taker flow and leverage). 2022 and 2023 are the development span; every day from
2024-01-01 is held back for the test. See [docs/ising.md](docs/ising.md),
[docs/market.md](docs/market.md#coin-panel) and [docs/engine.md](docs/engine.md).

**Model.** A JEPA has an encoder that maps an input to a latent vector and a predictor that
predicts the latent of a hidden part of the input, as a slowly updated copy of the encoder (the
target encoder) computes it. The loss lives in latent space, with variance and covariance terms
against collapse. On Ising the input is a lattice frame. On the market it is the last 336 hourly
rows of a coin's inputs, cut into 4-hour patches, and the JEPA predicts the target encoder's tokens
of the next 24 hours. Every trained model keeps its untrained twin (the same network at step 0),
which goes through every test: a random local encoder already inherits some of the physics, so
learning is claimed only as a margin over the twin.

**Labels.** On Ising the event is the transition itself, at the known Tc, and temperature is
measured as the scaled distance eps_L = L (T - Tc) / Tc. No free source holds the market's
liquidations, so a long cascade is inferred from a 30-minute window of 5-minute bars: open interest
falls and the price falls, each by a multiple of the standard deviation of its 30-minute changes
over the 90 days before that day, taker flow leans the same way, and volume reaches three times its
28-day median. A row, one coin at one hour, is positive when a long cascade begins in the next 1, 6
or 24 hours.

**Warning indicators.** The classic indicators are the rolling variance, lag-1 autocorrelation and
skewness of a series, and the trend of each over a window. On Ising the series is |m|, and the
latent indicators apply the same statistics to the JEPA's surprise (its prediction error) and to the
leading principal components of its latent. On the market a logistic probe reads the JEPA's latent.
Its comparator, the window comparator, is the same logistic on plain statistics (the last row, and
means and standard deviations over the last 24, 72 and 336 hours) of the same window of the same
inputs. A logistic on the trends of the rolling variance and lag-1 autocorrelation of returns, with
the volatility inputs, stands for the classic indicators.

**Scoring.** A warning is scored by the AUC of an indicator's trend before events against the same
trend on null or control segments, with bootstrap confidence intervals and surrogate tests. On
Ising the indicators must also obey finite-size scaling: static exponents at Tc against the exact
ones, and a peak position that scales as 1/nu = 1. The scorer logs every evaluated cell and counts
it against the trial budget the pre-registration fixes. See
[docs/preregistration.md](docs/preregistration.md). The market test reads the AUC in each of the
eleven calendar quarters of the held-back span and averages them, with a bootstrap of 14-day blocks
within quarters. Its outcome is `supported` only when the lower 5% bootstrap point of the JEPA minus
the window comparator, long AUC at 24 hours, is above zero.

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

The templates the files start from sit beside them. The first market design was run, failed and
was replaced by the coin panel's held-back test, whose result is under [Results](#results). That
test is fixed by its written plan,
[`panel/test.toml`](python/tipping_point/src/tipping_point/panel/test.toml), which pins the code,
the development runs, every arm's configuration and models, and the decision rule;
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
`kaggle kernels push -p <dir>`); the runner's `--help` is its manual.

**ising-ews-v1.** The 75 confirmatory runs come from `notebooks/plans/v1-confirmatory.json`: 2.62 h
of wall time on Kaggle's two T4 GPUs. Then:

```sh
uv run python -m tipping_point.ews score --prereg paper/prereg/ising-ews-v1.toml
uv run --with matplotlib==3.10.3 python harness/ews_v1_figure.py <result folder> paper/figures/ising-ews-v1.png
```

**ising-latent-v1.** The trainings come from `notebooks/plans/primary-28.json` (5.67 GPU-hours on
Kaggle T4s) and `notebooks/plans/ablations-28.json` (6.62 GPU-hours), and the latents from
`extract-s6.json` to `extract-s10.json` (129.3 GPU-hours). The scoring took about 39 hours on a
4-core laptop CPU (i7-1185G7):

```sh
uv run python harness/latent_data_dir.py --prereg paper/prereg/ising-latent-v1.toml --into <new data dir> --from <kaggle out> ...
uv run python harness/ising_experiment.py --prereg paper/prereg/ising-latent-v1.toml --data-dir <new data dir>
```

**Coin panel.** The labels and inputs need Binance's raw archive, which each reader downloads with
the commands below. The sequence models train as Kaggle CPU kernels
(`notebooks/kaggle_panel_sequence.py`). `panel test` reads only the runs and models its plan pins by
sha256, which are not committed; its data step fetches the held-back days itself.

```sh
uv run python -m tipping_point.panel fetch
uv run python -m tipping_point.panel labels
uv run python -m tipping_point.panel inputs --labels <labels run id>
uv run python -m tipping_point.panel test data
uv run python -m tipping_point.panel test run
```

## Feature map

In pipeline order. Paths are relative to `python/tipping_point/src/tipping_point/` unless they start
with `harness/` or `notebooks/`.

| step | feature | command | code |
|---|---|---|---|
| get the data | Ising pilot and tau_c fit | `uv run python -m tipping_point.ising pilot --L 16` then `ising tauc <run dir> ...` | `ising/` |
| get the data | Ising runs: staircase, ramp, null | `uv run python -m tipping_point.ising ramp --L 16 --x 0.02 --pilot <pilot.json>` | `ising/` |
| get the data | Run a plan on Kaggle GPUs | `uv run python notebooks/kaggle_ising_runs.py --write-kernel <plan> <dir>` | `notebooks/` |
| get the data | Fetch the coin panel's archive | `uv run python -m tipping_point.panel fetch` | `panel/fetch.py` |
| label events | Cascade labels | `uv run python -m tipping_point.panel labels` | `panel/labels.py` |
| build inputs | Hourly inputs | `uv run python -m tipping_point.panel inputs --labels <run id>` | `panel/inputs.py` |
| train a model | Train an Ising JEPA | `uv run python -m tipping_point.jepa train --L 16 32 --train-seeds 101 102 --val-seed 103 --seed 1 --pilot <pilot.json>` | `jepa/` |
| train a model | Panel JEPA, twin and supervised model | `uv run python -m tipping_point.panel sequence --inputs <run id>` | `panel/sequence.py`, `panel/encoder.py` |
| train a model | Panel models as Kaggle kernels | `uv run python notebooks/kaggle_panel_sequence.py write --commit <40 hex> --out <dir>` | `notebooks/kaggle_panel_sequence.py` |
| extract latents | Extract latents | `uv run python -m tipping_point.jepa extract <checkpoint> <run dir>` | `jepa/extract.py` |
| extract latents | Probe a training | `uv run python -m tipping_point.jepa probe <training dir> --fit <run dir>` | `jepa/probes.py` |
| score a test | Freeze a pre-registration | `uv run python -m tipping_point.ews prereg freeze <id>` | `ews/prereg.py` |
| score a test | Score a classic pre-registration | `uv run python -m tipping_point.ews score --prereg <file>` | `ews/` |
| score a test | Score a latent experiment | `uv run python harness/ising_experiment.py --prereg <file>` | `harness/ising_experiment.py` |
| score a test | Classical comparators | `uv run python -m tipping_point.panel classical --inputs <run id>` | `panel/classical.py` |
| score a test | Held-back test | `uv run python -m tipping_point.panel test data`, then `test run` | `panel/frozen.py`, `panel/heldback.py` |
| make figures | ising-ews-v1 figure | `uv run --with matplotlib==3.10.3 python harness/ews_v1_figure.py <result dir> <png>` | `harness/ews_v1_figure.py` |
| make figures | Latent experiment figures | `uv run python harness/ising_experiment.py --figures-only <result dir>` | `harness/ising_figures.py` |

[`features.json`](features.json) lists every command with its inputs, outputs and test, the first
market design's included (order-book features, the minute-level market JEPA, regime labels and
their scoring).

## Data and licences

The raw Binance and Bybit data are not redistributed. The repository publishes the code, the frozen
pre-registrations, the result figures and numbers, and small test fixtures, one of which holds
book samples imported from a tiny synthetic archive in Bybit's format (`engine/tests/fixtures/archives/`). Simulator runs, trained models and
latents are not committed; the commands above regenerate them.

`tipping_point.panel fetch` and `tipping_point.market fetch` download Binance's USD-M archives from
Binance Vision and check each file against its published checksum; `tipping_point.market book`, of
the first market design, downloads Bybit's order-book archive a day at a time and keeps only the
features. Binance's archives are licensed CC BY-NC-SA 4.0: anything derived from them and published
carries that licence and the attribution "Binance Vision". Bybit's archive is used under Bybit's
terms.

## Status

As of 11 December 2026, both Ising experiments and the coin panel's held-back test are scored; the
results are above.

The target is a workshop paper in early 2027. Design discussions are on the
[issue tracker](https://github.com/GabrielEzerzer/tipping-point/issues).

## Citation and licence

To cite this work, use [CITATION.cff](CITATION.cff). Tipping Point is released under the MIT licence;
see [LICENSE](LICENSE).
