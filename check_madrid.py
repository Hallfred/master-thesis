"""Read-only Madrid report check, using Python 3.10+ and no third-party modules.

Run from the thesis repository root, or pass the completed revision directory.
Checks the selected hardware only. Does not rerun sizing or validate cell physics.
"""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

RUN_ID = "20261201T174331Z_4739d62d"
DEFAULT = Path("results/madrid_es/2019_2023") / ("revision_" + RUN_ID)
HOURS = 43824
# Appendix A.3 of the submitted preparatory report. Tolerance is half the last
# displayed decimal place for each quantitative simulation output.
EXPECTED = {"served_pct": 99.509, "unserved_kwh": 68.707, "end_soh_pct": 93.164}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_digest(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"SHA-256 mismatch for {path}")


def replay(profile, c):
    """Replay one PV-first design with hourly AC power inputs and DC energy state."""
    nominal = 425 * c["series_cells"] * c["cell_nominal_voltage_v"] / 1000
    require(abs(nominal - 19.89) < 1e-10, "Expected the Madrid 425 Ah, 19.89 kWh pack")
    energy = c["initial_soc"] * nominal
    limit = c["max_c_rate"] * nominal
    eta_in, eta_out = c["charge_efficiency"], c["discharge_efficiency"]
    demand = unmet = weighted_hours = weighted_out = 0.0
    retention = 1.0
    start = datetime(2019, 1, 1, tzinfo=timezone.utc)
    shortfalls = count = 0
    with profile.open(encoding="utf-8-sig", newline="") as source:
        for count, row in enumerate(csv.DictReader(source), 1):
            hour = datetime.fromisoformat(row["time"].replace("Z", "+00:00"))
            require(hour == start + timedelta(hours=count - 1), f"Unexpected UTC time at row {count}")
            sun, load, temp = (float(row[k]) for k in ("pv_kw_per_kwp", "load_kw", "ambient_c"))
            require(all(map(math.isfinite, (sun, load, temp))) and min(sun, load) >= 0,
                    f"Invalid hourly input at row {count}")
            available = nominal * retention
            ceiling, floor = c["soc_max"] * available, c["soc_min"] * available
            energy = min(ceiling, energy)
            net = 7.25 * sun - load
            delivered_dc = 0.0
            if net >= 0:
                energy = min(ceiling, energy + min(limit, net * eta_in))
            else:
                delivered_dc = min(limit, max(0.0, energy - floor), -net / eta_out)
                energy -= delivered_dc
            deficit = max(0.0, -net - delivered_dc * eta_out)
            demand += load
            unmet += deficit
            shortfalls += int(deficit > 1e-6)
            weight = c["temp_multiplier_per_10c"] ** ((temp - c["reference_temp_c"]) / 10)
            weighted_hours += weight
            weighted_out += weight * delivered_dc
            retention = (1.0 - c["calendar_fade"] * math.sqrt(weighted_hours / (365.25 * 24))
                         - c["cycle_fade_per_efc"] * weighted_out / nominal)
            require(0 < retention <= 1, f"Invalid retention at row {count}")
    require(count == HOURS, f"Found {count} hours, expected {HOURS}")
    require(abs(demand - 14000.0) < 1e-6, f"Expected 14,000 kWh of total demand, found {demand}")
    return {"served_pct": 100 * (1 - unmet / demand), "unserved_kwh": unmet,
            "end_soh_pct": retention * 100, "shortfall_hours": shortfalls,
            "margin_kwh": demand * 0.005 - unmet}


def audit(root):
    record = read_json(root / "run_metadata.json")
    if record.get("status") == "failed" and record.get("failure", {}).get("type") == "FileExistsError":
        raise ValueError("FileExistsError in saved metadata. A refused rerun may have changed the "
                         "status. Keep the files intact and compare with a separate backup.")
    require(record.get("status") == "complete", "Expected a completed revision")
    require(record.get("run_id") == RUN_ID, f"Expected submitted run {RUN_ID}")
    hashes = record["source_snapshot"]["sha256"]
    required = {"pv_battery_model.py", "run_revision_study.py", "locations.py", "requirements.txt"}
    require(required <= set(hashes), "Incomplete source hash manifest")
    snapshot = (root / "source_snapshot").resolve()
    for name, digest in hashes.items():
        path = (snapshot / name.replace("\\", "/")).resolve()
        require(path.is_relative_to(snapshot), "Invalid source path in manifest")
        check_digest(path, digest)
    inputs = root / "inputs"
    profile = inputs / "hourly_profiles.csv"
    check_digest(profile, record["profile_input"]["sha256"])
    config = read_json(inputs / "archived_reference_metadata.json")["case"]
    require(config == record["reference_case"], "Copied baseline case differs from revision metadata")
    print(f"Matched {len(hashes)} source files and the input profile against the saved hashes.")
    metrics = replay(profile, config)
    for name, value in metrics.items():
        print(f"{name:20} {value:.9f}")
    for name, expected in EXPECTED.items():
        require(abs(metrics[name] - expected) <= 0.0005000001,
                f"{name} differs from report value {expected}")
    require(metrics["shortfall_hours"] == 217, "Expected 217 hourly intervals with unserved demand")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision_directory", type=Path, nargs="?", default=DEFAULT)
    args = parser.parse_args()
    try:
        audit(args.revision_directory)
    except (OSError, ValueError, ArithmeticError, KeyError, AttributeError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Check stopped: {exc}\n")
    print("Selected design matches the reported energy and retention metrics at published precision.")


if __name__ == "__main__":
    main()
