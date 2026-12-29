"""Offline checks for study archive isolation, replay and failure reporting."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

import run_revision_study as study


class RevisionArchiveTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "revision_test"
        self.metadata = self.root / "metadata.json"
        self.profiles = self.root / "profiles.csv"
        self.design = self.root / "selected_design.csv"

    def prepare_inputs(self):
        # Exercise a real 8,760-hour baseline with just one synthetic design.
        case = study.Case(years=1, pv_options_kwp=(3.0,), battery_options_ah=(200,))
        hours = study.expected_hours(case)
        profiles = pd.DataFrame(
            {"pv_kw_per_kwp": 0.5, "load_kw": 0.25, "ambient_c": 25.0}, index=hours
        )
        self.metadata.write_text(json.dumps({"case": asdict(case)}), encoding="utf-8")
        profiles.to_csv(self.profiles, index_label="time")
        trials, _ = study.size_system(case, profiles)
        trials.to_csv(self.design, index=False)

    def invoke(self, *extra):
        args = ["--profiles", str(self.profiles), "--archive-metadata", str(self.metadata),
                "--output-dir", str(self.output), *extra]
        error = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(error), self.assertRaises(SystemExit) as exit:
            study.main(args)
        self.assertEqual(exit.exception.code, 1)
        return error.getvalue()

    def test_existing_run_is_byte_identical_after_refusal(self):
        self.output.mkdir()
        record = self.output / "run_metadata.json"
        before = b'{"status":"complete","run_id":"original"}\n'
        record.write_bytes(before)
        self.assertIn("Refusing to overwrite", self.invoke())
        self.assertEqual(record.read_bytes(), before)

    def test_concurrent_creator_keeps_its_metadata(self):
        self.prepare_inputs()
        mkdir = Path.mkdir
        record = self.output / "run_metadata.json"
        before = b'{"status":"running"}'

        def race(path, *args, **kwargs):
            if path == self.output:
                mkdir(path)
                record.write_bytes(before)
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", race):
            self.invoke()
        self.assertEqual(record.read_bytes(), before)

    def test_custom_archive_replays_and_logs_new_failure(self):
        self.prepare_inputs()
        with patch.object(study, "expanded_sizing", side_effect=RuntimeError("stop after baseline")):
            self.assertIn("stop after baseline", self.invoke())
        data = json.loads((self.output / "run_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "failed")
        self.assertEqual(data["failure"]["type"], "RuntimeError")
        snapshot = self.output / "source_snapshot" / "check_madrid.py"
        self.assertEqual(study.sha256_file(snapshot), data["source_snapshot"]["sha256"]["check_madrid.py"])
        for key, path in [("selected_design", self.design), ("metadata", self.metadata)]:
            entry = data["reference_inputs"][key]
            self.assertEqual(entry["sha256"], study.sha256_file(path))
            self.assertEqual(Path(entry["copied_path"]).read_bytes(), path.read_bytes())
        result = json.loads((self.output / "baseline_verification.json").read_text(encoding="utf-8"))
        self.assertTrue(result["passed"])

    def test_explicit_comparator_overrides_sibling_and_rejects_missing_metric(self):
        self.prepare_inputs()
        invalid = self.root / "invalid.csv"
        design = pd.read_csv(self.design)
        design["served_pct"] = float("nan")
        design.to_csv(invalid, index=False)
        with patch.object(study, "size_system") as size:
            self.assertIn("must be finite", self.invoke("--archive-selected", str(invalid)))
            size.assert_not_called()

    def test_missing_comparator_does_not_start_a_run(self):
        self.prepare_inputs()
        self.design.unlink()
        self.assertIn(str(self.design), self.invoke())
        self.assertFalse(self.output.exists())

    def test_reproduced_nonfinite_metric_cannot_pass(self):
        self.prepare_inputs()
        design = pd.read_csv(self.design)
        design["served_pct"] = float("nan")
        with patch.object(study, "size_system", return_value=(design, design.iloc[0])):
            self.assertIn("Reproduced baseline differs", self.invoke())
        self.assertFalse((self.output / "baseline_verification.json").exists())
