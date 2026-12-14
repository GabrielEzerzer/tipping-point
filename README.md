# Tipping Point

Before a system tips, simple statistics such as its variance and autocorrelation rise. I asked
whether a model that has learned to predict the system, a JEPA (joint-embedding predictive
architecture), sees a tipping point coming better than those statistics. I tested it twice: on the
2D Ising model, where the critical point is known exactly, and on 30 Binance perpetual futures,
where the event is a long liquidation cascade.

In neither setting did the JEPA beat the classical statistics.

Paper: [doi:10.5281/zenodo.25092018](https://doi.org/10.5281/zenodo.25092018)

## Results

| Test | Comparison | Estimate | 95% interval | Pre-registered outcome |
|---|---|---|---|---|
| Ising, classical | Exponent of L² Var(\|m\|) at Tc, exact 7/4 | 1.766 | 1.739 to 1.792 | pass; all five hypotheses pass |
| Ising, classical | 1/ν from where Var(\|m\|) peaks, exact 1 | 1.007 | 0.930 to 1.143 | pass |
| Ising, JEPA | AUC of the first component's variance before Tc, trained minus twin | -0.592 | -0.730 to -0.453 | the judged rise fails (17 of 45 cells); this margin has no verdict |
| Ising, JEPA | Energy probe R², trained minus twin | +0.00249 | +0.00222 to +0.00274 | pass |
| Market, held-back | Long AUC at 24 h, JEPA minus window comparator | -0.103 | -0.161 to -0.053 | not supported |
| Market, held-back | JEPA minus classic early-warning indicators, which read fewer inputs | +0.029 | -0.023 to +0.079 | no verdict |
| Market, held-back | JEPA minus its untrained twin | -0.094 | -0.145 to -0.042 | no verdict |

The classical indicators recover the exact Ising scaling. Through an untrained encoder, the JEPA's
leading component does too; after training it loses it. On the market, the JEPA ranked long
cascades below a logistic regression on plain statistics of the same window and was ahead in 1 of
11 quarters. [Every hypothesis, ablation and interval](docs/results.md).

![The static scaling of L^2 Var at Tc for the first principal component of the latent and for the JEPA's surprise, trained and twin, against |m| and the slope 7/4](paper/figures/ising-latent-v1-scaling.png)

Static scaling at Tc, relative to L = 16: the untrained twins' first principal component follows
|m| and the exact slope 7/4; the trained models' does not.

## How it works

On the Ising model, a GPU simulator runs slow cooling ramps through the critical point at L = 16,
32 and 64. A real warning signal has to change with lattice size the way theory predicts, so the
test judges exponents, not only AUCs. Every trained JEPA keeps its untrained twin, the same network
at step 0, so learning can be told apart from what a random encoder already does. On the market,
the JEPA reads 336 hours of hourly inputs per coin (volatility, the price path, taker flow and
leverage), and its opponent is a logistic regression on plain statistics of the same window. The
models were developed on 2022 and 2023 and tested once on 33 held-back months, January 2024 to
September 2026. The Ising tests were frozen at git tags before their confirmatory data were read
([pre-registration](docs/preregistration.md)). The market test's plan was written before any
held-back day was opened; its side was then chosen from the first test's label counts
([versions](docs/market.md#coin-panel)).

More: [overview and how the work went](docs/overview.md) · [Ising](docs/ising.md) ·
[market](docs/market.md) · [engine](docs/engine.md) · every command in [`features.json`](features.json).

## Reproduce

With [uv](https://docs.astral.sh/uv/) installed, from the repository root:

```sh
uv sync --extra cpu                             # --extra cu126 on a CUDA machine
uv run python harness/gate.py                   # every Rust and Python check; needs cargo on PATH
uv run python -m tipping_point.ising validate   # a small simulator run, checked against exact results
```

Simulator runs, trained models and the Binance archive are not committed. The steps that rebuild
each result are in [docs/overview.md](docs/overview.md#reproducing-each-result).

## Limits

- The Ising results are at one ramp rate, where the classical indicators are saturated, so the
  exponents are the informative comparison.
- The market JEPA's encoders did not beat their untrained copies on a label-free check during
  development, and it was scored anyway. "Not supported" is about this model and these inputs, not
  about JEPAs in general.
- The long side was chosen after the labels showed short cascades were too sparse.
- The cascade labels are a proxy built from bars and open interest, not exchange liquidation records.
- The market models were fitted once and used for 33 months without refitting.

[The limits in full](docs/overview.md#limits).

## Citation and licence

Cite the paper, [doi:10.5281/zenodo.25092018](https://doi.org/10.5281/zenodo.25092018), or use
[CITATION.cff](CITATION.cff). The code is MIT ([LICENSE](LICENSE)). Binance's archives are CC BY-NC-SA
4.0 (attribution "Binance Vision") and are not redistributed here.
