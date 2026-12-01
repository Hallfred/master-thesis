import unittest

import pandas as pd

from pv_battery_model import Case
from run_revision_study import (
    alternative_load_profiles,
    evaluate_grid,
    non_dominated,
    refine_local_grid,
    reliability_outputs,
    threshold_rankings,
)


class RevisionAnalysisTests(unittest.TestCase):
    def test_partial_shortfall_intervals_are_grouped_as_events(self):
        index = pd.date_range("2021-01-01", periods=5, freq="h", tz="UTC")
        trace = pd.DataFrame({
            "load_kw": [1.0] * 5,
            "pv_kw": [0.0, 0.5, 0.5, 0.0, 0.0],
            "unserved_kwh": [0.0, 0.2, 0.3, 0.0, 0.0],
            "curtailed_kwh": [0.0] * 5,
        }, index=index)

        metrics, annual, monthly, events = reliability_outputs(trace)

        self.assertAlmostEqual(metrics["service_fraction_pct"], 90.0)
        self.assertEqual(metrics["unserved_hourly_intervals"], 2)
        self.assertEqual(metrics["shortfall_events"], 1)
        self.assertEqual(metrics["longest_shortfall_event_hours"], 2)
        self.assertEqual(events.iloc[0]["duration_hours"], 2)
        self.assertAlmostEqual(events.iloc[0]["unserved_kwh"], 0.5)
        self.assertEqual(annual.iloc[0]["unserved_intervals"], 2)
        self.assertEqual(monthly.iloc[0]["unserved_intervals"], 2)
        self.assertAlmostEqual(annual.iloc[0]["pv_generation_kwh"], 1.0)
        self.assertAlmostEqual(monthly.iloc[0]["demand_delivered_kwh"], 4.5)

    def test_cost_service_frontier_removes_dominated_candidates(self):
        table = pd.DataFrame({
            "cost_eur": [10.0, 20.0, 25.0, 30.0],
            "served_pct": [90.0, 95.0, 94.0, 95.0],
        })

        frontier = non_dominated(table)

        self.assertEqual(frontier["cost_eur"].tolist(), [10.0, 20.0])
        self.assertEqual(frontier["served_pct"].tolist(), [90.0, 95.0])

    def test_threshold_rankings_use_retention_and_every_year_criteria(self):
        table = pd.DataFrame({
            "feasible": [True, True, False],
            "cost_eur": [10.0, 12.0, 8.0],
            "served_pct": [99.6, 99.9, 100.0],
            "desired_capacity_ah": [90.0, 90.0, 70.0],
            "initial_capacity_ah": [100.0, 100.0, 100.0],
            "pv_kwp": [5.0, 6.0, 4.0],
            "battery_nominal_kwh": [10.0, 12.0, 8.0],
            "requested_pack_ah": [200.0, 250.0, 150.0],
            "end_soh_pct": [90.0, 90.0, 70.0],
            "served_2019_pct": [99.3, 99.6, 100.0],
        })

        rankings = threshold_rankings(table, Case(min_soh=0.8)).set_index("criterion")

        self.assertEqual(rankings.loc["aggregate service >= 99.5%", "selected_pv_kwp"], 5.0)
        self.assertEqual(rankings.loc["aggregate service >= 99.9%", "selected_pv_kwp"], 6.0)
        self.assertEqual(
            rankings.loc["annual service >= 99.5% in every study year", "status"],
            "feasible",
        )
        self.assertEqual(
            rankings.loc["annual service >= 99.5% in every study year", "selected_pv_kwp"],
            6.0,
        )

    def test_alternative_demand_shapes_preserve_each_utc_year_total(self):
        case = Case(
            city="Madrid", country_code="ES", latitude_deg=40.4165,
            longitude_deg=-3.70256, local_timezone="Europe/Madrid", years=1,
        )
        index = pd.date_range("2021-01-01", periods=8760, freq="h", tz="UTC")
        local_hour = index.tz_convert(case.local_timezone).hour
        load = 0.4 + (local_hour >= 17) * 0.7 + (local_hour <= 7) * 0.2
        profiles = pd.DataFrame({
            "pv_kw_per_kwp": 0.0,
            "load_kw": load.astype(float),
            "ambient_c": 20.0,
        }, index=index)

        variants = alternative_load_profiles(profiles, case)

        self.assertEqual(len(variants), 5)
        for variant in variants.values():
            self.assertAlmostEqual(float(variant.sum()), case.annual_household_kwh, places=8)
            self.assertTrue((variant >= 0).all())
        flat = variants["flat within local day"]
        local_dates = pd.Series(index.tz_convert(case.local_timezone).date, index=index)
        per_day = flat.groupby(local_dates)
        self.assertTrue(all(group.max() - group.min() < 1e-12 for _, group in per_day))
        self.assertFalse(variants["daytime weighted"].equals(variants["reference morning/evening"]))

    def test_local_grid_refinement_adds_points_without_duplicate_candidates(self):
        case = Case(
            city="Madrid", country_code="ES", latitude_deg=40.4165,
            longitude_deg=-3.70256, local_timezone="Europe/Madrid", years=1,
        )
        index = pd.date_range("2021-01-01", periods=4, freq="h", tz="UTC")
        profiles = pd.DataFrame({
            "pv_kw_per_kwp": [0.0, 0.5, 0.5, 0.0],
            "load_kw": [0.5, 0.5, 0.5, 0.5],
            "ambient_c": 20.0,
        }, index=index)
        coarse = evaluate_grid(case, profiles, [3.0, 4.0, 5.0], [25.0, 50.0])

        refined, coarse_selected, coarse_count = refine_local_grid(
            coarse, case, profiles, pv_floor=3.0, pv_ceiling=5.0,
            battery_floor=25.0, battery_ceiling=50.0,
        )

        self.assertEqual(coarse_count, len(coarse))
        self.assertGreater(len(refined), len(coarse))
        self.assertEqual(
            refined[["pv_kwp", "requested_pack_ah"]].drop_duplicates().shape[0],
            len(refined),
        )
        self.assertIn(coarse_selected.pv_kwp, refined["pv_kwp"].tolist())


if __name__ == "__main__":
    unittest.main()