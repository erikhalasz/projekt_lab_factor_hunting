import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from factor_lens import data_download, factor_correlation, linear_model
from factor_lens.universe import BASKET_TICKERS
from app.engine import target_table


class BasketConstructionTests(unittest.TestCase):
    def test_dynamic_basket_keeps_late_entry_out_of_fixed_history_variant(self):
        dates = pd.DatetimeIndex([
            "2017-01-03",
            "2017-01-04",
            "2017-01-05",
            "2017-01-06",
            "2024-01-02",
        ])
        returns = pd.DataFrame(
            {
                "NVDA": [0.01, 0.02, 0.03, 0.04, 0.05],
                "AMD": [0.02, 0.03, 0.04, 0.05, 0.06],
                "AVGO": [0.03, 0.04, 0.05, 0.06, np.nan],
                "MRVL": [0.04, 0.05, 0.06, 0.07, np.nan],
                "ARM": [np.nan, np.nan, np.nan, np.nan, 0.10],
            },
            index=dates,
        )

        baskets, counts, members, quality, _ = factor_correlation.build_baskets(returns)

        self.assertIn("compute_chips_fixed", baskets.columns)
        self.assertFalse(bool(members.set_index("ticker").at["ARM", "fixed_member"]))
        self.assertTrue(pd.notna(baskets.at[dates[-1], "compute_chips"]))
        self.assertTrue(pd.isna(baskets.at[dates[-1], "compute_chips_fixed"]))
        self.assertEqual(int(counts.at[dates[-1], "compute_chips"]), 3)
        self.assertEqual(
            int(quality.set_index("basket").at["compute_chips", "fixed_history_members"]),
            4,
        )

    def test_app_groups_fixed_history_targets_separately(self):
        dates = pd.DatetimeIndex(["2017-01-03", "2017-01-04", "2017-01-05"])
        returns = pd.DataFrame(
            {
                ticker: [0.01, 0.02, 0.03]
                for ticker in ("NVDA", "AMD", "AVGO", "MRVL")
            },
            index=dates,
        )
        baskets, _, members, _, _ = factor_correlation.build_baskets(returns)
        universe = pd.DataFrame(
            {
                "sector": "",
                "wiki_sector": "",
                "quoteType": "EQUITY",
                "longName": "",
            },
            index=returns.columns,
        )

        targets = target_table(baskets, members, universe, returns).set_index("target")

        self.assertEqual(
            targets.at["compute_chips_fixed", "group"],
            "AI baskets",
        )
        self.assertEqual(targets.at["compute_chips_fixed", "layer"], "compute_chips")
        self.assertEqual(targets.at["compute_chips_fixed", "basket_type"], "Fixed-history layer")
        self.assertIn("98% return coverage", targets.at["compute_chips_fixed", "description"])
        self.assertEqual(targets.at["compute_chips", "basket_type"], "Dynamic layer")
        self.assertIn("Membership may change", targets.at["compute_chips", "description"])

    def test_target_table_describes_aggregate_yardstick_and_validation_types(self):
        dates = pd.DatetimeIndex(["2017-01-03", "2017-01-04", "2017-01-05"])
        baskets = pd.DataFrame(
            {
                "ALL": [0.01, 0.02, 0.03],
                "ALL_core": [0.02, 0.01, 0.04],
                "ALL_core_ex_M3_overlap": [0.01, 0.01, 0.02],
                "AI_close_test": [0.02, 0.02, 0.03],
                "non_AI_control_test": [0.01, 0.00, 0.02],
            },
            index=dates,
        )
        members = pd.DataFrame(
            {
                "ticker": ["NVDA", "AMD"],
                "layer": ["compute_chips", "compute_chips"],
                "in_data": [True, True],
            }
        )

        targets = target_table(
            baskets,
            members,
            pd.DataFrame(),
            pd.DataFrame(index=dates),
        ).set_index("target")

        self.assertEqual(targets.at["ALL", "basket_type"], "Aggregate basket")
        self.assertIn("dynamic", targets.at["ALL", "description"].casefold())
        self.assertIn("98%", targets.at["ALL_core", "description"])
        self.assertEqual(
            targets.at["ALL_core_ex_M3_overlap", "basket_type"],
            "Overlap-adjusted yardstick",
        )
        self.assertIn("approximate", targets.at["ALL_core_ex_M3_overlap", "description"])
        self.assertEqual(targets.at["AI_close_test", "basket_type"], "Validation portfolio")
        self.assertIn("validation sample", targets.at["AI_close_test", "description"])

    def test_target_table_disambiguates_basket_name_that_matches_a_ticker(self):
        dates = pd.DatetimeIndex(["2017-01-03", "2017-01-04", "2017-01-05"])
        returns = pd.DataFrame({"ALL": [0.01, 0.02, 0.03]}, index=dates)
        baskets = pd.DataFrame({"ALL": [0.02, 0.01, 0.04]}, index=dates)
        universe = pd.DataFrame(
            {
                "sector": "Financial Services",
                "wiki_sector": "",
                "quoteType": "EQUITY",
                "longName": "The Allstate Corporation",
            },
            index=["ALL"],
        )

        targets = target_table(
            baskets,
            pd.DataFrame(columns=["ticker", "layer"]),
            universe,
            returns,
        ).set_index("target")

        self.assertEqual(targets.at["ALL", "kind"], "basket")
        self.assertEqual(targets.at["ALL (stock)", "kind"], "stock")
        self.assertEqual(targets.at["ALL (stock)", "data_target"], "ALL")

    def test_linear_model_treats_fixed_target_as_its_underlying_layer(self):
        dates = pd.DatetimeIndex(["2017-01-03", "2017-01-04", "2017-01-05"])
        returns = pd.DataFrame(
            {
                ticker: [0.01, 0.02, 0.03]
                for ticker in ("NVDA", "AMD", "AVGO", "MRVL")
            },
            index=dates,
        )
        baskets, _, members, _, _ = factor_correlation.build_baskets(returns)

        _, kinds, layers = linear_model.build_targets(
            {"B": baskets, "rx": returns, "members": members}
        )

        self.assertEqual(kinds["compute_chips_fixed"], "basket")
        self.assertEqual(layers["compute_chips_fixed"], "compute_chips")


class DownloadUniverseTests(unittest.TestCase):
    def test_basket_candidates_are_added_to_universe_without_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe_dir = root / "universe"
            universe_dir.mkdir()
            pd.DataFrame(
                columns=["Symbol", "Security", "GICS Sector", "Date added"]
            ).to_csv(universe_dir / "sp500_constituents.csv", index=False)
            pd.DataFrame(
                columns=["Effective Date", "Added Ticker", "Removed Ticker"]
            ).to_csv(universe_dir / "sp500_changes.csv", index=False)
            paths = {"universe": universe_dir}

            universe = data_download.build_universe(paths)

        self.assertTrue(set(BASKET_TICKERS).issubset(universe.index))
        self.assertIn(
            "ai_basket_candidate",
            universe.at["SNOW", "groups"].split(";"),
        )


class WalkForwardPeriodTests(unittest.TestCase):
    def test_holdout_is_partitioned_by_calendar_year_and_clipped_to_configured_end(self):
        dates = pd.date_range("2023-12-29", "2026-10-01", freq="D")

        result = linear_model.periods(dates)

        self.assertEqual(
            result["holdout_2024"],
            (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-12-31")),
        )
        self.assertEqual(
            result["holdout_2026"],
            (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01")),
        )


if __name__ == "__main__":
    unittest.main()
