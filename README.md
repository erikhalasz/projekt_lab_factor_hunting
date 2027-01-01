# Project Lab: AI Equity Factor Lens

A reproducible research workflow for testing how market, macro, adjacent
infrastructure, and AI-close factor blocks explain returns in an AI equity
basket.

## Structure

```text
Notebooks/
  01_data_download.ipynb       # download and quality-assure raw market data
  02_data_cleaning.ipynb       # clean prices and construct excess returns
  03_factor_correlation.ipynb  # construct, screen, and assess factor blocks
  03b_factor_selection.ipynb   # select and orthogonalize factors per stock
  04_linear_model.ipynb        # rolling factor model, attribution, placebo test
  04b_stock_specific_model.ipynb # regress each stock on its selected factors
src/factor_lens/               # reusable Python implementation
app/                           # interactive factor explorer (Streamlit)
```

The notebooks are intentionally short entry points. Reusable functions and
configuration live in `src/factor_lens/`: `data_download.py`, `cleaning.py`,
`factor_correlation.py`, `factor_selection.py`, `linear_model.py`, and
`stock_specific_model.py`.

## Running the project

1. Open the repository root in Jupyter or Google Colab. Run
   `Notebooks/01`, `Notebooks/02`, `Notebooks/03`, and `Notebooks/03b` in order.
   Then use either `Notebooks/04` for the predefined rolling models or
   `Notebooks/04b` for stock-specific selected-factor regressions.
2. For local use, optionally install the package with `pip install -e .`.
3. In Colab, the notebooks add the local `src/` directory automatically.

Each module keeps its run configuration near the top. Change dates, cache
versions, factor sets, and model settings there rather than changing internal
functions.

## AI basket design and validation

The canonical candidate lists, labels, and per-layer minimum constituent
counts live in `src/factor_lens/universe.py`. Notebook 01 adds those candidates
to the next data download; it does not download anything unless that notebook
is run. The lists separate compute chips, semiconductor supply chain,
networking/servers, hyperscalers, AI software, data-center real estate,
neocloud hosting, power generation, grid/electrical equipment, cooling,
nuclear supply chain, and advanced nuclear developers.

Notebook 03 produces dynamic equal-weight baskets from currently observed
returns and `_fixed` variants restricted to names with at least 98% return
coverage in the estimation window. A layer return is missing unless its
declared minimum number of constituents has returns that day. `ALL` uses a
dynamic aggregate; `ALL_core` is its fixed-history counterpart. The
`basket_quality` and `basket_members` outputs disclose the counts, coverage,
and fixed-history inclusion decisions. These fixed-history variants are
estimation-window robustness cohorts, not point-in-time historical portfolios.

Notebook 04's rolling-model holdout results are also split into calendar-year
rows (`holdout_2024`, etc.). Each daily rolling prediction uses the preceding
252 trading days; the year slices are diagnostics within the same holdout, not
independent tests or separate model-selection periods.

After changing universe or basket definitions, rerun notebooks 01–04 in order
to download missing candidates and regenerate dependent outputs. Until then,
the committed cached outputs remain from the previous basket definitions.

Notebook `03b` uses notebook `03`'s accepted `C_all` factor shortlist as its
candidate pool. It chooses an ordered factor set separately for each stock by
forward BIC selection, with `MKT` fixed first, then fits orthogonalization
projections using only the shared 2017-01-03–2023-12-29 estimation window.
It saves those projections and the resulting orthogonalized factor returns for
use in regression; the 2024+ holdout is not used in selection or transformation
fitting.

Notebook `04b` reads the stock-specific factor sets from `03b`, fits static
OLS regressions on the same estimation window, and evaluates them on the
untouched holdout against a market-only benchmark. It complements rather than
replaces notebook `04`.

The final notebook includes an AI-specificity placebo check. It compares the
incremental holdout fit of the AI-close extension for pre-declared AI-exposed
stocks versus non-AI control companies. It is evidence about specificity, not
causal proof.

## Interactive factor explorer

`app/factor_explorer.py` is a Streamlit app for exploring any stock, ETF, or
basket with catalog factors. Target groups distinguish AI baskets, their
individual constituents, non-AI controls, and any other available target types.
Basket filters separate dynamic layer portfolios, fixed-history robustness
cohorts, AI-wide aggregates, overlap-adjusted yardsticks, and validation
portfolios. Each selected target shows how it is constructed and what it is
intended to test.

Readable model presets progress from the market-only benchmark through broad
macro/style and AI-adjacent infrastructure to the full project AI lens. A
notebook-03 research ladder is available as an explicitly exploratory option;
there is no one-click all-factors preset because that can create a highly
collinear model. The selected preset explains its purpose and cautions in the
app.

Its four workspaces separate the main fit and
attribution overview, factor drivers, stability/diagnostics, and scenario
comparison. Factors are selected in a searchable checklist with their
orthogonalization order; target groups and basket types help narrow the target
list. Rolling analysis and scenario comparisons run only when requested, while
cached static results are reused as settings change.

The comparison workspace supports up to four named target/factor scenarios
using the same estimation and holdout dates. Stability diagnostics include
factor collinearity, residual tests, rolling exposures, and a consistency check
against the cached notebook model. Engine inputs are validated before fitting,
and estimation and holdout windows cannot overlap or touch. Daily and weekly
frequency options are available.

The app only reads cached outputs in `factor_lens_local/` (run notebooks 01–04
first) and reuses regression routines from
`src/factor_lens/linear_model.py`. It does not download data or rerun the
pipeline.

For an overview and evaluation of the app's development and recent comparison
results, see [Factor Explorer: Work completed and evaluation](docs/factor-explorer-review.md).

```bash
pip install -r requirements.txt     # or: pip install -e ".[app]"
streamlit run app/factor_explorer.py
python app/check_defaults.py        # default setup must reproduce factor_lens_local/models/
```
