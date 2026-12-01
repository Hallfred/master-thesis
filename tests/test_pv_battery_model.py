import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from pv_battery_model import Case, expected_hours, simulate, synthetic_load, validate_profiles


def make_case(**changes):
    base = Case(
        city="Madrid",
        country_code="ES",
        latitude_deg=40.4165,
        longitude_deg=-3.70256,
        local_timezone="Europe/Madrid",
        years=1,
    )
    return replace(base, **changes)


def make_profiles(pv, load, ambient=25.0, start="2021-01-01", periods=None):
    if periods is None:
        periods = len(pv)
    index = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    return pd.DataFrame(
        {"pv_kw_per_kwp": pv, "load_kw": load, "ambient_c": ambient},
        index=index,
    )


class SimulationVerificationTests(unittest.TestCase):
    def test_zero_pv_and_zero_demand_is_valid(self):
        case = make_case(calendar_fade=0.0, cycle_fade_per_efc=0.0)
        profiles = make_profiles([0.0], [0.0])

        summary, trace = simulate(case, profiles, 0.0, 100.0, keep_trace=True)

        self.assertEqual(summary["served_pct"], 100.0)
        self.assertEqual(summary["unserved_kwh"], 0.0)
        self.assertEqual(summary["charge_throughput_kwh"], 0.0)
        self.assertEqual(summary["discharge_throughput_kwh"], 0.0)
        self.assertEqual(trace["curtailed_kwh"].sum(), 0.0)

    def test_pv_exactly_matching_demand_serves_load_directly(self):
        case = make_case(calendar_fade=0.0, cycle_fade_per_efc=0.0)
        profiles = make_profiles([1.25], [1.25])

        summary, trace = simulate(case, profiles, 1.0, 100.0, keep_trace=True)

        self.assertAlmostEqual(summary["served_pct"], 100.0)
        self.assertAlmostEqual(summary["unserved_kwh"], 0.0)
        self.assertAlmostEqual(trace["direct_pv_to_load_kwh"].iloc[0], 1.25)
        self.assertAlmostEqual(trace["charge_dc_kwh"].iloc[0], 0.0)
        self.assertAlmostEqual(trace["discharge_dc_kwh"].iloc[0], 0.0)

    def test_soc_bounds_and_partial_flows_respect_power_and_energy_limits(self):
        no_age = make_case(calendar_fade=0.0, cycle_fade_per_efc=0.0)
        top_case = replace(no_age, initial_soc=no_age.soc_max)
        top_summary, top = simulate(
            top_case, make_profiles([1.0], [0.0]), 1.0, 100.0, keep_trace=True
        )
        self.assertAlmostEqual(top["charge_dc_kwh"].iloc[0], 0.0)
        self.assertAlmostEqual(top["curtailed_kwh"].iloc[0], 1.0)

        bottom_case = replace(no_age, initial_soc=no_age.soc_min)
        bottom_summary, bottom = simulate(
            bottom_case, make_profiles([0.0], [1.0]), 0.0, 100.0, keep_trace=True
        )
        self.assertAlmostEqual(bottom["discharge_dc_kwh"].iloc[0], 0.0)
        self.assertAlmostEqual(bottom["unserved_kwh"].iloc[0], 1.0)

        charge_summary, charge = simulate(
            no_age, make_profiles([10.0], [0.0]), 1.0, 100.0, keep_trace=True
        )
        expected_headroom = 4.68 * (no_age.soc_max - no_age.initial_soc)
        self.assertAlmostEqual(charge["charge_dc_kwh"].iloc[0], expected_headroom)
        self.assertLessEqual(charge["charge_dc_kwh"].iloc[0], 0.5 * 4.68)

        discharge_case = replace(no_age, initial_soc=no_age.soc_max)
        discharge_summary, discharge = simulate(
            discharge_case, make_profiles([0.0], [10.0]), 0.0, 100.0, keep_trace=True
        )
        expected_power_limited_dc = 0.5 * 4.68
        self.assertAlmostEqual(discharge["discharge_dc_kwh"].iloc[0], expected_power_limited_dc)
        self.assertAlmostEqual(discharge["unserved_kwh"].iloc[0], 10.0 - 0.95 * expected_power_limited_dc)
        for trace in (top, bottom, charge, discharge):
            self.assertTrue((trace["charge_dc_kwh"] >= 0).all())
            self.assertTrue((trace["discharge_dc_kwh"] >= 0).all())
            self.assertTrue(((trace["charge_dc_kwh"] * trace["discharge_dc_kwh"]) == 0).all())

    def test_energy_balances_and_converter_efficiencies(self):
        case = make_case()
        profiles = make_profiles(
            [0.0, 3.0, 0.0, 0.25], [1.0, 0.5, 3.5, 1.0], periods=4
        )
        summary, trace = simulate(case, profiles, 1.0, 100.0, keep_trace=True)

        bus_residual = (
            trace["pv_kw"]
            + trace["discharge_ac_kwh"]
            - (trace["load_kw"] - trace["unserved_kwh"])
            - trace["charge_ac_kwh"]
            - trace["curtailed_kwh"]
        )
        battery_residual = (
            trace["energy_kwh"]
            - trace["energy_before_kwh"]
            - trace["charge_dc_kwh"]
            + trace["discharge_dc_kwh"]
            + trace["fade_spill_kwh"]
        )
        self.assertLessEqual(float(bus_residual.abs().max()), 1e-10)
        self.assertLessEqual(float(battery_residual.abs().max()), 1e-10)
        self.assertLessEqual(
            abs(summary["final_energy_kwh"] - trace["energy_kwh"].iloc[-1]), 1e-10
        )
        self.assertTrue(np.allclose(trace["charge_ac_kwh"], trace["charge_dc_kwh"] / 0.95))
        self.assertTrue(np.allclose(trace["discharge_ac_kwh"], trace["discharge_dc_kwh"] * 0.95))

    def test_ageing_disabled_and_final_interval_capacity_clipping(self):
        case = make_case(calendar_fade=0.0, cycle_fade_per_efc=0.0, initial_soc=0.8)
        profiles = make_profiles([0.0, 0.0], [0.0, 0.0], periods=2)
        no_age, no_age_trace = simulate(case, profiles, 0.0, 100.0, keep_trace=True)
        self.assertAlmostEqual(no_age["end_soh_pct"], 100.0)
        self.assertAlmostEqual(no_age["fade_spill_kwh"], 0.0)
        self.assertTrue((no_age_trace["capacity_ah"].diff().dropna() == 0).all())

        aged_case = replace(case, calendar_fade=0.03)
        aged, aged_trace = simulate(aged_case, profiles, 0.0, 100.0, keep_trace=True)
        self.assertLess(aged["end_soh_pct"], 100.0)
        self.assertTrue((aged_trace["capacity_ah"].diff().dropna() <= 0).all())
        self.assertGreater(aged_trace["final_fade_spill_kwh"].iloc[-1], 0.0)
        self.assertLessEqual(
            aged["final_energy_kwh"], 0.8 * aged["end_capacity_ah"] * 46.8 / 1000 + 1e-12
        )
        self.assertAlmostEqual(aged["final_energy_kwh"], aged_trace["energy_kwh"].iloc[-1])
        fade_balance_residual = (
            aged_trace["energy_kwh"] - aged_trace["energy_before_kwh"]
            - aged_trace["charge_dc_kwh"] + aged_trace["discharge_dc_kwh"]
            + aged_trace["fade_spill_kwh"]
        )
        self.assertLessEqual(float(fade_balance_residual.abs().max()), 1e-10)
        self.assertTrue((aged_trace["soc"] >= case.soc_min - 1e-12).all())
        self.assertTrue((aged_trace["soc"] <= case.soc_max + 1e-12).all())

    def test_hourly_index_leap_year_gaps_duplicates_and_local_dst(self):
        case = make_case(start="2020-01-01")
        expected = expected_hours(case)
        self.assertEqual(len(expected), 8784)
        valid = pd.DataFrame(
            {"pv_kw_per_kwp": 0.0, "load_kw": 1.0, "ambient_c": 20.0}, index=expected
        )
        validate_profiles(valid, case)
        with self.assertRaises(ValueError):
            validate_profiles(valid.iloc[:-1], case)
        duplicate = pd.concat([valid.iloc[:-1], valid.iloc[-2:-1]])
        with self.assertRaises(ValueError):
            validate_profiles(duplicate, case)

        load_a = synthetic_load(expected, replace(case, random_seed=67, annual_household_kwh=2800.0))
        load_b = synthetic_load(expected, replace(case, random_seed=67, annual_household_kwh=2800.0))
        load_c = synthetic_load(expected, replace(case, random_seed=68, annual_household_kwh=2800.0))
        self.assertTrue(np.array_equal(load_a.to_numpy(), load_b.to_numpy()))
        self.assertFalse(np.array_equal(load_a.to_numpy(), load_c.to_numpy()))
        self.assertAlmostEqual(float(load_a.sum()), 2800.0, places=8)
        local = expected.tz_convert("Europe/Madrid")
        self.assertEqual(int(local.tz_localize(None).duplicated().sum()), 1)


if __name__ == "__main__":
    unittest.main()