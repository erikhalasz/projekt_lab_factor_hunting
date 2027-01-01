# Factor Explorer: Work completed and evaluation

## Purpose

The Factor Explorer is a local research interface for the project's central
question:

> As AI compute expands, are AI-exposed equities linked to power, grid,
> data-center, and other infrastructure risks in ways that broad market and
> macro factors miss, and can an orthogonal factor model measure and attribute
> those relationships over time?

The app is intended to help inspect model fit, exposures, stability, and
attribution. It is not a trading system and does not establish that AI
investment causes equity returns.

## Work completed

### From a single-target explorer to scenario comparison

The initial app introduced a Streamlit interface over the project's cached
pipeline outputs and reused the regression routines in
[`src/factor_lens/linear_model.py`](../src/factor_lens/linear_model.py). It
provided target selection, factor selection/order, model fit and beta views,
rolling analysis, and a cache-reproduction check.

The comparison workflow was then expanded so users can name and compare up to
four scenarios. Each scenario can have its own target and factor set, selected
in a checkbox matrix. This supports nested comparisons such as M0 through M3
without repeatedly editing the main model setup.

### A more focused interface

The app was reorganized around four workspaces:

- **Overview** — actual versus fitted returns, headline metrics, and
  on-demand monthly attribution.
- **Drivers** — factor betas, Newey–West t-statistics, one-standard-deviation
  effects, variance shares, and a factor ladder.
- **Stability & diagnostics** — factor correlation, VIF, condition number,
  estimation-residual checks, on-demand rolling stability, and a notebook
  consistency check.
- **Compare** — named scenario comparisons with compact model metrics.

The setup distinguishes AI-basket portfolios, their constituent stocks,
non-AI controls, other stocks, and ETFs. Basket filters separate dynamic
layers, fixed-history cohorts, aggregates, overlap-adjusted yardsticks, and
validation portfolios. Target descriptions explain construction and intended
use. Model presets use readable labels for the M0 market baseline, M1 broad
risk, M2 infrastructure, M3 full AI lens, and the exploratory notebook-03
ladder. An unrestricted all-factors preset was removed because it can
encourage unnecessarily large and collinear specifications.

### Engine and validation improvements

The app engine now loads cached inputs into a validated prepared-data object,
checks model specifications and estimation/holdout separation, handles weekly
aggregation and degenerate targets more safely, and provides a named-scenario
comparison API plus residual diagnostics. Static fits are cached; rolling
analysis and scenario comparisons are run on request. The app does not
download data or rerun the research pipeline.

A target-name collision between the `ALL` basket and the `ALL` stock ticker
was resolved by exposing the stock as `ALL (stock)` while retaining its
underlying ticker for data lookup.

## Evaluation of the submitted comparison runs

The supplied CSV exports contain one M0–M3 comparison for the aggregate and
for five layers, each tested as a dynamic basket and, where available, a
fixed-history cohort. They also contain a direct M3 comparison between
dynamic `ALL` and fixed-history `ALL_core`.

The table below reports holdout OOS R². The four values are M0, M1, M2, and M3,
respectively; `M3 − M0` is the total change in percentage points for that
target. The step deltas are descriptive and are not estimates of causal
effects.

| Target | M0 | M1 | M2 | M3 | M3 − M0 |
|---|---:|---:|---:|---:|---:|
| ALL · dynamic aggregate | 57.24% | 68.19% | 78.44% | 81.28% | +24.04 pp |
| ALL_core · fixed-history aggregate | 62.74% | 73.26% | 82.28% | 86.92% | +24.18 pp |
| Compute chips · dynamic | 50.01% | 67.47% | 69.30% | 89.59% | +39.58 pp |
| Compute chips · fixed-history | 50.47% | 67.96% | 69.79% | 90.88% | +40.41 pp |
| Semiconductors · dynamic | 44.71% | 57.40% | 61.70% | 87.15% | +42.44 pp |
| Semiconductors · fixed-history | 44.71% | 57.40% | 61.70% | 87.15% | +42.44 pp |
| Power generation · dynamic | 22.05% | 7.40% | 19.89% | 16.62% | −5.43 pp |
| Power generation · fixed-history | 20.94% | 8.03% | 18.59% | 15.49% | −5.45 pp |
| Grid/electrical · dynamic | 40.96% | 42.49% | 63.00% | 62.96% | +22.00 pp |
| Grid/electrical · fixed-history | 37.78% | 39.52% | 57.67% | 58.10% | +20.33 pp |
| Networking/servers · dynamic | 37.18% | 47.30% | 52.19% | 55.51% | +18.33 pp |
| Networking/servers · fixed-history | 37.35% | 46.55% | 51.24% | 54.63% | +17.28 pp |

### What the runs suggest

1. **The AI-wide aggregates improve progressively.** M1 and M2 both add
   substantial holdout fit over M0, while M3 adds a smaller further
   improvement. This is consistent with broad macro/style and infrastructure
   factors carrying information for the aggregate beyond the market factor.
2. **Compute and semiconductor baskets show especially large M3 gains.**
   Their OOS R² rises sharply from M2 to M3. These results merit further
   investigation, but are also especially vulnerable to direct holdings
   overlap: `SEMI` and `ROBO` relate to securities represented in those
   baskets. Since M3 adds a block of factors together, these runs do not
   identify which added factor accounts for the gain.
3. **The infrastructure layers do not respond uniformly.** M2 is the main
   improvement for grid/electrical equipment, with little or no additional
   gain from M3. Power generation is the counterexample: broad risk reduces
   OOS R² versus M0, and M2/M3 do not recover the market-only result.
4. **Dynamic and fixed-history versions are close for most layers.** This
   reduces concern that the observed patterns are solely an artifact of
   changing constituent availability, though it does not remove survivorship
   or point-in-time membership limitations. The semiconductor exports are
   identical on the displayed metrics.
5. **ALL_core scores higher than ALL under M3, but its baseline is also
   higher.** The +5.64 pp M3 difference between these targets reflects a
   difference between target constructions. It is not an estimate of a
   fixed-membership benefit or a model improvement.

Taken together, the exports support the usefulness of the factor lens as an
explanatory model for several AI-related baskets, especially compute,
semiconductors, and grid/electrical equipment. They do not support a uniform
claim across all AI infrastructure: power generation is a clear exception.
The results are exploratory and should be described as model-fit evidence,
not causal evidence.

## Important interpretation limits

- The CSV exports do not record frequency, estimation/holdout dates, or all
  specification settings. The interpretation assumes the app's default
  daily estimation and holdout windows; preserve the run setup when exporting
  future results.
- Holdout OOS R² uses estimation coefficients and is the predictive-fit
  metric. `R² · holdout refit` uses coefficients estimated on holdout data and
  is not an out-of-sample score.
- The factor comparison adds groups of variables. It cannot attribute an
  observed improvement to one particular factor. Orthogonal coefficients and
  attribution also depend on factor order, even when model fit is unchanged.
- The exports contain no confidence intervals for differences. Small changes
  should not be treated as reliable effects.
- Repeatedly choosing models after inspecting the same holdout makes it less
  independent as a final test. Fixed-history cohorts are not point-in-time
  portfolios, and overlap-adjusted yardsticks only approximate ETF holdings
  overlap.
- High OOS R² can partly reflect shared market or security exposures. It does
  not by itself demonstrate a new economic linkage caused by AI compute
  demand.

## Assessment and next work

The app now makes the intended research comparisons possible and provides a
clearer route from target selection to model diagnostics. Its strongest
current use is **exploratory model comparison and attribution**. The
development checks include a focused unit suite and a regression check that
reproduces all 86 cached default-target results within numerical tolerance.

The main remaining gap is that key research context is not fully embedded in
the exported comparison table. A useful next improvement would be to include
frequency, date windows, neutral/raw setting, and a reproducible specification
identifier in exports. Other high-value follow-ups are:

1. Compare M0–M3 on the M3 overlap-adjusted yardstick to assess how much of
   the compute/semiconductor improvement survives approximate holdings
   overlap removal.
2. Compare the AI-close and non-AI validation portfolios using the same
   factor sets, and compare each portfolio's change versus its own M0.
3. Add uncertainty intervals or a suitable block-bootstrap test for
   incremental holdout performance before making stronger claims.
4. Examine pre-declared holdout subperiods and rolling performance without
   repeatedly tuning the model to the same holdout.
5. Surface target coverage and constituent counts alongside target selection
   and comparison results.

These additions would improve reproducibility and evaluation discipline
without changing the core purpose of the Explorer.
