import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "app"))

import engine


def prepared_data(target_values=None):
    rng = np.random.default_rng(42)
    index = pd.bdate_range("2020-01-01", periods=130)
    factors = pd.DataFrame(
        rng.normal(size=(len(index), 2)),
        index=index,
        columns=["MKT", "AI"],
    )
    if target_values is None:
        target_values = 0.4 * factors["MKT"] + 0.8 * factors["AI"] + rng.normal(
            scale=0.25, size=len(index)
        )
    returns = pd.DataFrame({"T": target_values}, index=index)
    return engine.PreparedData(
        F_raw=factors,
        F_neu=factors[["AI"]].copy(),
        rx=returns,
        baskets=pd.DataFrame(index=index),
        rf=pd.Series(0.0, index=index, name="rf"),
        members=pd.DataFrame(columns=["ticker", "layer"]),
        catalog=pd.DataFrame({"name": ["MKT", "AI"]}),
        universe=pd.DataFrame(),
        targets=pd.DataFrame({"target": ["T"]}),
        factor_table=pd.DataFrame(),
        ladder=("MKT", "AI"),
        factor_root=Path("."),
        model_root=Path("."),
    )


def model_spec(data, factors=("MKT", "AI"), freq="D"):
    index = data.F_raw.index
    return engine.Spec(
        target="T",
        factors=factors,
        freq=freq,
        est=(index[0].strftime("%Y-%m-%d"), index[69].strftime("%Y-%m-%d")),
        hold=(index[70].strftime("%Y-%m-%d"), index[-1].strftime("%Y-%m-%d")),
        window=40,
        nw_lags=3,
    )


class SpecValidationTests(unittest.TestCase):
    def test_rejects_overlapping_or_touching_estimation_and_holdout(self):
        with self.assertRaisesRegex(ValueError, "overlap or touch"):
            engine.Spec(
                target="T",
                factors=("MKT",),
                est=("2020-01-01", "2020-02-01"),
                hold=("2020-02-01", "2020-03-01"),
            )

    def test_rejects_duplicate_factors(self):
        with self.assertRaisesRegex(ValueError, "only be selected once"):
            engine.Spec(target="T", factors=("MKT", "MKT"))


class PreparedDataTests(unittest.TestCase):
    def test_rejects_unsorted_panel_indexes(self):
        data = prepared_data()
        unsorted = data.F_raw.iloc[::-1]
        with self.assertRaisesRegex(ValueError, "sorted and unique"):
            engine.PreparedData(
                **{
                    **data.__dict__,
                    "F_raw": unsorted,
                }
            )

    def test_presets_are_the_four_named_research_models_and_not_all_factors(self):
        presets = engine.presets(prepared_data())

        self.assertEqual(
            list(presets),
            [
                "M0_market_only",
                "M1_non_AI",
                "M2_plus_adjacent",
                "M3_plus_AI_close",
                "Notebook 03 ladder",
            ],
        )
        self.assertNotIn("All available factors", presets)


class EngineBehaviorTests(unittest.TestCase):
    def test_target_resolution_distinguishes_basket_from_ticker_with_same_symbol(self):
        data = prepared_data()
        stock = pd.Series(0.01, index=data.F_raw.index)
        basket = pd.Series(0.02, index=data.F_raw.index)
        targets = pd.DataFrame(
            {
                "target": ["ALL", "ALL (stock)"],
                "data_target": ["ALL", "ALL"],
                "kind": ["basket", "stock"],
            }
        )
        data = replace(
            data,
            rx=data.rx.assign(ALL=stock),
            baskets=data.baskets.assign(ALL=basket),
            targets=targets,
        )

        _, basket_target, _ = engine._series(data, replace(model_spec(data), target="ALL"))
        _, stock_target, _ = engine._series(
            data,
            replace(model_spec(data), target="ALL (stock)"),
        )

        self.assertTrue((basket_target == basket).all())
        self.assertTrue((stock_target == stock).all())

    def test_weekly_series_aggregates_daily_returns_and_requires_three_observations(self):
        data = prepared_data()
        spec = model_spec(data, freq="W")

        factors, target, _ = engine._series(data, spec)

        first_friday = pd.Timestamp("2020-01-03")
        self.assertAlmostEqual(
            factors.loc[first_friday, "AI"],
            data.F_raw.loc[:"2020-01-03", "AI"].sum(),
        )
        self.assertAlmostEqual(
            target.loc[first_friday],
            data.rx.loc[:"2020-01-03", "T"].sum(),
        )

    def test_static_fit_returns_none_for_constant_target(self):
        base = prepared_data()
        constant = pd.Series(0.01, index=base.F_raw.index)
        data = prepared_data(constant)

        self.assertIsNone(engine.static_fit(data, model_spec(data)))

    def test_comparison_returns_metrics_and_delta_from_first_scenario(self):
        data = prepared_data()
        scenarios = (
            ("Market", model_spec(data, factors=("MKT",))),
            ("Full", model_spec(data)),
        )

        result = engine.compare_scenarios(data, scenarios)

        self.assertEqual(result["scenario"].tolist(), ["Market", "Full"])
        self.assertTrue((result["status"] == "fit").all())
        self.assertAlmostEqual(result.loc[0, "delta_oos_vs_first"], 0.0)
        self.assertAlmostEqual(
            result.loc[1, "delta_oos_vs_first"],
            result.loc[1, "r2_oos_hold"] - result.loc[0, "r2_oos_hold"],
        )

    def test_comparison_rejects_duplicate_names_after_trimming(self):
        data = prepared_data()
        with self.assertRaisesRegex(ValueError, "unique"):
            engine.compare_scenarios(
                data,
                (
                    ("same", model_spec(data, factors=("MKT",))),
                    (" same ", model_spec(data)),
                ),
            )

    def test_comparison_keeps_metric_columns_when_scenarios_cannot_be_fit(self):
        base = prepared_data()
        data = prepared_data(pd.Series(0.01, index=base.F_raw.index))

        result = engine.compare_scenarios(
            data,
            (("Constant target", model_spec(data)),),
        )

        self.assertEqual(result.loc[0, "status"], "insufficient observations")
        self.assertIn("r2_oos_hold", result.columns)
        self.assertIn("delta_oos_vs_first", result.columns)

    def test_collinearity_reports_constant_factor_without_failing(self):
        data = prepared_data()
        factors = data.F_raw.copy()
        factors["AI"] = 0.0
        data = replace(data, F_raw=factors)

        result = engine.collinearity(data, model_spec(data))

        vif = result["vif"].set_index("factor")["VIF"]
        self.assertTrue(np.isinf(vif["AI"]))
        self.assertTrue(np.isinf(result["cond"]))

    def test_arch_diagnostic_skips_constant_squared_residuals(self):
        residuals = np.tile([-1.0, 1.0], 40)
        result = {
            "path": pd.DataFrame(
                {"sample": "estimation", "resid": residuals}
            )
        }

        diagnostics = engine.residual_diagnostics(result)

        self.assertNotIn("ARCH LM (lag 10)", diagnostics["diagnostic"].tolist())
        self.assertIn("Jarque-Bera", diagnostics["diagnostic"].tolist())


if __name__ == "__main__":
    unittest.main()
