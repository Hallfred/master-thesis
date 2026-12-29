"""Check the offline, single-design replay against the repository model."""

import json
import math
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import check_madrid as checker
from pv_battery_model import Case, expected_hours, simulate


class IndependentReplayTests(unittest.TestCase):
    def test_synthetic_five_year_dispatch(self):
        case = Case()
        hours = expected_hours(case)
        # Synthetic stress sequence includes surplus, prolonged shortage and varying ambient.
        i = np.arange(len(hours))
        sun = np.maximum(0, np.sin(np.pi * (i % 24 - 6) / 12))
        profiles = pd.DataFrame({
            "pv_kw_per_kwp": np.where(i % 247 < 72, 0, sun),
            "load_kw": 14000 / len(hours),
            "ambient_c": 18 + 12 * np.sin(i / 131),
        }, index=hours)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profiles.csv"
            profiles.to_csv(path, index_label="time")
            measured = checker.replay(path, asdict(case))
        model, trace = simulate(case, profiles, 7.25, 425, keep_trace=True)
        for name in checker.EXPECTED:
            self.assertTrue(math.isclose(measured[name], model[name], abs_tol=1e-8, rel_tol=0),
                            (name, measured[name], model[name]))
        self.assertEqual(measured["shortfall_hours"], (trace["unserved_kwh"] > 1e-6).sum())
        self.assertGreater(measured["shortfall_hours"], 0)

    def test_possible_metadata_damage_is_flagged(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            record = {"status": "failed", "failure": {"type": "FileExistsError"}}
            path = root / "run_metadata.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "refused rerun"):
                checker.audit(root)
            self.assertEqual(path.read_bytes(), before)

    def test_unexpected_hour_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profiles.csv"
            path.write_text("time\n2019-01-01 01:00:00+00:00\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unexpected UTC time"):
                checker.replay(path, asdict(Case()))


if __name__ == "__main__":
    unittest.main()
