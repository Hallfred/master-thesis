"""Reproduce the Madrid reference case and run the preparatory-study analyses."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from pv_battery_model import Case, expected_hours, simulate, size_system, synthetic_load, validate_profiles


ARCHIVE = Path("results/madrid_es/2019_2023")
DEFAULT_PROFILES = ARCHIVE / "inputs/hourly_profiles.csv"
DEFAULT_METADATA = ARCHIVE / "results/rule_based/run_metadata.json"
SHORTFALL_TOLERANCE_KWH = 1e-6  # 0.001 Wh per hourly interval


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_provenance():
    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], check=True, capture_output=True, text=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty_tree_status": git("status", "--porcelain"),
    }


def load_reference(profiles_path, metadata_path):
    with Path(metadata_path).open(encoding="utf-8") as source:
        metadata = json.load(source)
    case_values = metadata["case"]
    for key in ("pv_options_kwp", "battery_options_ah"):
        case_values[key] = tuple(case_values[key])
    case = Case(**case_values)
    profiles = pd.read_csv(profiles_path, index_col="time")
    profiles.index = pd.to_datetime(profiles.index, utc=True)
    profiles.index.name = "time"
    if not profiles.index.equals(expected_hours(case)):
        raise ValueError("Saved hourly profiles do not match the archived case timestamps")
    validate_profiles(profiles, case)
    return case, profiles, metadata


def choose_candidate(table, cost_column="example_cost_eur"):
    feasible = table.loc[table["feasible"]]
    if not feasible.empty:
        return feasible.sort_values([cost_column, "served_pct"], ascending=[True, False]).iloc[0]
    return table.sort_values(
        ["served_pct", "end_soh_pct", cost_column], ascending=[False, False, True]
    ).iloc[0]


def evaluate_grid(case, profiles, pv_options, battery_options, prior=None):
    rows = [] if prior is None else prior.to_dict("records")
    tested = {
        (round(float(row["pv_kwp"]), 8), round(float(row["requested_pack_ah"]), 8))
        for row in rows
    }
    for pv_kwp in sorted(set(float(value) for value in pv_options)):
        for battery_ah in sorted(set(float(value) for value in battery_options)):
            key = (round(pv_kwp, 8), round(battery_ah, 8))
            if key in tested:
                continue
            rows.append(simulate(case, profiles, pv_kwp, battery_ah))
            tested.add(key)
    table = pd.DataFrame(rows)
    table["battery_nominal_kwh"] = table["actual_pack_nominal_kwh"]
    table["cost_eur"] = table["example_cost_eur"]
    return table


def expanded_sizing(case, profiles):
    pv_options = set(np.arange(3.0, 15.01, 1.0))
    battery_options = set(np.arange(25.0, 1000.01, 25.0))
    table = evaluate_grid(case, profiles, pv_options, battery_options)
    best = choose_candidate(table)

    refine_pv = np.arange(max(3.0, best.pv_kwp - 1.0), min(15.0, best.pv_kwp + 1.0) + 1e-9, 0.25)
    refine_battery = np.arange(
        max(25.0, best.requested_pack_ah - 100.0),
        min(1000.0, best.requested_pack_ah + 100.0) + 1e-9,
        25.0,
    )
    pv_options.update(float(value) for value in refine_pv)
    battery_options.update(float(value) for value in refine_battery)
    table = evaluate_grid(case, profiles, pv_options, battery_options, table)

    while table["pv_kwp"].max() < 24.0 and choose_candidate(table).pv_kwp >= table["pv_kwp"].max() - 1e-9:
        next_max = min(24.0, float(table["pv_kwp"].max()) + 3.0)
        pv_options.update(np.arange(float(table["pv_kwp"].max()) + 1.0, next_max + 1e-9, 1.0))
        table = evaluate_grid(case, profiles, pv_options, battery_options, table)

    while table["requested_pack_ah"].max() < 2000.0 and (
        choose_candidate(table).requested_pack_ah >= table["requested_pack_ah"].max() - 1e-9
    ):
        next_max = min(2000.0, float(table["requested_pack_ah"].max()) + 200.0)
        battery_options.update(
            np.arange(float(table["requested_pack_ah"].max()) + 100.0, next_max + 1e-9, 100.0)
        )
        table = evaluate_grid(case, profiles, pv_options, battery_options, table)

    while table["requested_pack_ah"].min() > 5.0 and (
        choose_candidate(table).requested_pack_ah <= table["requested_pack_ah"].min() + 1e-9
    ):
        battery_options.update(np.arange(5.0, float(table["requested_pack_ah"].min()), 5.0))
        table = evaluate_grid(case, profiles, pv_options, battery_options, table)

    selected = choose_candidate(table)
    boundary = {
        "selected_at_max_pv": bool(selected.pv_kwp >= table["pv_kwp"].max() - 1e-9),
        "selected_at_min_battery": bool(
            selected.requested_pack_ah <= table["requested_pack_ah"].min() + 1e-9
        ),
        "selected_at_max_battery": bool(
            selected.requested_pack_ah >= table["requested_pack_ah"].max() - 1e-9
        ),
    }
    return table, selected, sorted(pv_options), sorted(battery_options), boundary


def refine_local_grid(table, case, profiles, pv_floor=3.0, pv_ceiling=15.0,
                      battery_floor=25.0, battery_ceiling=1000.0):
    coarse_count = len(table)
    coarse_selected = choose_candidate(table)
    pv_options = np.arange(
        max(pv_floor, float(coarse_selected.pv_kwp) - 1.0),
        min(pv_ceiling, float(coarse_selected.pv_kwp) + 1.0) + 1e-9,
        0.25,
    )
    battery_options = np.arange(
        max(battery_floor, float(coarse_selected.requested_pack_ah) - 100.0),
        min(battery_ceiling, float(coarse_selected.requested_pack_ah) + 100.0) + 1e-9,
        25.0,
    )
    refined = evaluate_grid(case, profiles, pv_options, battery_options, prior=table)
    return refined, coarse_selected, coarse_count


def normalize_annual_demand(load, case):
    normalized = load.astype(float).copy()
    for year in np.unique(normalized.index.year):
        mask = normalized.index.year == year
        annual_total = float(normalized.loc[mask].sum())
        if annual_total <= 0:
            raise ValueError(f"Cannot normalize zero demand in {year}")
        normalized.loc[mask] *= case.annual_household_kwh / annual_total
    return normalized


def alternative_load_profiles(profiles, case):
    reference = profiles["load_kw"].astype(float)
    reference_annual = reference.groupby(reference.index.year).sum()
    if not np.allclose(reference_annual.to_numpy(), case.annual_household_kwh,
                       rtol=0.0, atol=1e-8):
        reference = normalize_annual_demand(reference, case)
    local_index = profiles.index.tz_convert(case.local_timezone)
    local_dates = pd.Series(local_index.date, index=profiles.index)
    daily_totals = reference.groupby(local_dates).transform("sum")
    daily_hours = reference.groupby(local_dates).transform("size")
    daily_flat = normalize_annual_demand(daily_totals / daily_hours, case)

    daytime_weight = np.where(
        (local_index.hour >= 10) & (local_index.hour < 16), 1.5,
        np.where((local_index.hour >= 18) & (local_index.hour < 23), 0.7, 1.0),
    )
    daytime_shifted = normalize_annual_demand(
        reference * daytime_weight, case
    )

    winter_weight = np.select(
        [np.isin(local_index.month, [12, 1, 2]), np.isin(local_index.month, [6, 7, 8])],
        [1.25, 0.75], default=1.0,
    )
    summer_weight = np.select(
        [np.isin(local_index.month, [12, 1, 2]), np.isin(local_index.month, [6, 7, 8])],
        [0.75, 1.25], default=1.0,
    )
    return {
        "reference morning/evening": reference,
        "flat within local day": daily_flat,
        "daytime weighted": daytime_shifted,
        "winter weighted": normalize_annual_demand(reference * winter_weight, case),
        "summer weighted": normalize_annual_demand(reference * summer_weight, case),
    }


def reliability_outputs(trace, tolerance=SHORTFALL_TOLERANCE_KWH):
    shortfall = trace["unserved_kwh"] > tolerance
    records = []
    start_positions = np.flatnonzero(shortfall.to_numpy() & np.r_[True, ~shortfall.to_numpy()[:-1]])
    end_positions = np.flatnonzero(shortfall.to_numpy() & np.r_[~shortfall.to_numpy()[1:], True])
    for number, (start_pos, end_pos) in enumerate(zip(start_positions, end_positions), 1):
        event = trace.iloc[start_pos:end_pos + 1]
        records.append({
            "event": number,
            "start_utc": event.index[0],
            "end_utc": event.index[-1],
            "duration_hours": len(event),
            "unserved_kwh": float(event["unserved_kwh"].sum()),
            "classification": "unserved-energy event; intervals may be partially unmet",
        })
    events = pd.DataFrame(records, columns=[
        "event", "start_utc", "end_utc", "duration_hours", "unserved_kwh", "classification"
    ])

    annual_records = []
    monthly_records = []
    combined = pd.DataFrame({
        "demand_kwh": trace["load_kw"],
        "unserved_kwh": trace["unserved_kwh"],
        "pv_available_kwh": trace["pv_kw"],
        "curtailed_kwh": trace["curtailed_kwh"],
    }, index=trace.index)
    annual = combined.groupby(combined.index.year)
    for year, values in annual:
        demand = float(values["demand_kwh"].sum())
        unserved = float(values["unserved_kwh"].sum())
        annual_records.append({
            "year": year,
            "demand_kwh": demand,
            "demand_delivered_kwh": demand - unserved,
            "unserved_kwh": unserved,
            "pv_generation_kwh": float(values["pv_available_kwh"].sum()),
            "curtailed_pv_kwh": float(values["curtailed_kwh"].sum()),
            "served_pct": 100.0 if demand == 0 else 100.0 * (1.0 - unserved / demand),
            "unserved_intervals": int((values["unserved_kwh"] > tolerance).sum()),
        })
    monthly = combined.groupby(combined.index.tz_localize(None).to_period("M"))
    for month, values in monthly:
        demand = float(values["demand_kwh"].sum())
        unserved = float(values["unserved_kwh"].sum())
        monthly_records.append({
            "month": str(month),
            "demand_kwh": demand,
            "demand_delivered_kwh": demand - unserved,
            "unserved_kwh": unserved,
            "pv_generation_kwh": float(values["pv_available_kwh"].sum()),
            "curtailed_pv_kwh": float(values["curtailed_kwh"].sum()),
            "served_pct": 100.0 if demand == 0 else 100.0 * (1.0 - unserved / demand),
            "unserved_intervals": int((values["unserved_kwh"] > tolerance).sum()),
        })
    annual_table = pd.DataFrame(annual_records)
    monthly_table = pd.DataFrame(monthly_records)
    worst_month = monthly_table.loc[monthly_table["served_pct"].idxmin()]
    total_demand = float(trace["load_kw"].sum())
    metrics = {
        "service_fraction_pct": 100.0 if total_demand == 0 else 100.0 * (
            1.0 - float(trace["unserved_kwh"].sum()) / total_demand
        ),
        "unserved_kwh": float(trace["unserved_kwh"].sum()),
        "unserved_hourly_intervals": int(shortfall.sum()),
        "shortfall_events": len(events),
        "longest_shortfall_event_hours": int(events["duration_hours"].max()) if len(events) else 0,
        "worst_month": worst_month["month"],
        "worst_month_service_pct": float(worst_month["served_pct"]),
        "shortfall_tolerance_kwh_per_hour": tolerance,
    }
    return metrics, annual_table, monthly_table, events


def accounting_outputs(trace, summary):
    initial_energy = float(trace["energy_before_kwh"].iloc[0])
    final_energy = float(trace["energy_kwh"].iloc[-1])
    ac_residual = (
        trace["pv_kw"] + trace["discharge_ac_kwh"]
        - (trace["load_kw"] - trace["unserved_kwh"])
        - trace["charge_ac_kwh"] - trace["curtailed_kwh"]
    )
    battery_residual_by_hour = (
        trace["energy_kwh"] - trace["energy_before_kwh"]
        - trace["charge_dc_kwh"] + trace["discharge_dc_kwh"]
        + trace["fade_spill_kwh"]
    )
    ac_bus_residual = float(ac_residual.sum())
    battery_residual = float(battery_residual_by_hour.sum())
    values = {
        "pv_available_ac_kwh": float(trace["pv_kw"].sum()),
        "direct_pv_to_load_ac_kwh": float(trace["direct_pv_to_load_kwh"].sum()),
        "battery_charge_ac_input_kwh": float(trace["charge_ac_kwh"].sum()),
        "battery_charge_dc_stored_kwh": float(trace["charge_dc_kwh"].sum()),
        "battery_discharge_dc_removed_kwh": float(trace["discharge_dc_kwh"].sum()),
        "battery_discharge_ac_output_kwh": float(trace["discharge_ac_kwh"].sum()),
        "demand_delivered_ac_kwh": float((trace["load_kw"] - trace["unserved_kwh"]).sum()),
        "unserved_demand_ac_kwh": float(trace["unserved_kwh"].sum()),
        "curtailed_pv_ac_kwh": float(trace["curtailed_kwh"].sum()),
        "converter_loss_kwh": float(trace["converter_loss_kwh"].sum()),
        "capacity_fade_state_adjustment_kwh": float(trace["fade_spill_kwh"].sum()),
        "initial_stored_energy_kwh": initial_energy,
        "final_stored_energy_kwh": final_energy,
        "net_stored_energy_change_kwh": final_energy - initial_energy,
        "ac_bus_energy_balance_residual_kwh": ac_bus_residual,
        "max_abs_ac_bus_interval_residual_kwh": float(ac_residual.abs().max()),
        "battery_energy_balance_residual_kwh": battery_residual,
        "max_abs_battery_interval_residual_kwh": float(battery_residual_by_hour.abs().max()),
        "calendar_fade_contribution_pct": float(summary["calendar_fade_pct"]),
        "cycle_fade_contribution_pct": float(summary["cycle_fade_pct"]),
        "unweighted_equivalent_full_cycles": float(summary["unweighted_efc"]),
        "temperature_weighted_equivalent_full_cycles": float(summary["weighted_efc"]),
    }
    return pd.DataFrame([values])


def annual_utilisation(trace, nominal_kwh):
    annual = pd.DataFrame({
        "year": trace.index.year,
        "charge_dc_kwh": trace["charge_dc_kwh"].to_numpy(),
        "discharge_dc_kwh": trace["discharge_dc_kwh"].to_numpy(),
        "weighted_discharge_kwh": trace["weighted_discharge_kwh"].to_numpy(),
        "calendar_fade_pct_cumulative": trace["calendar_fade_pct"].to_numpy(),
        "cycle_fade_pct_cumulative": trace["cycle_fade_pct"].to_numpy(),
    }).groupby("year").agg({
        "charge_dc_kwh": "sum",
        "discharge_dc_kwh": "sum",
        "weighted_discharge_kwh": "sum",
        "calendar_fade_pct_cumulative": "last",
        "cycle_fade_pct_cumulative": "last",
    })
    annual["unweighted_efc"] = annual["discharge_dc_kwh"] / nominal_kwh
    annual["weighted_efc"] = annual["weighted_discharge_kwh"] / nominal_kwh
    annual["calendar_fade_pct_increment"] = annual["calendar_fade_pct_cumulative"].diff().fillna(
        annual["calendar_fade_pct_cumulative"]
    )
    annual["cycle_fade_pct_increment"] = annual["cycle_fade_pct_cumulative"].diff().fillna(
        annual["cycle_fade_pct_cumulative"]
    )
    return annual.reset_index()


def seasonal_soc(trace, case):
    local_index = trace.index.tz_convert(case.local_timezone)
    months = local_index.month
    seasons = np.select(
        [np.isin(months, [12, 1, 2]), np.isin(months, [3, 4, 5]),
         np.isin(months, [6, 7, 8]), np.isin(months, [9, 10, 11])],
        ["Winter", "Spring", "Summer", "Autumn"], default="Unknown"
    )
    data = pd.DataFrame({"season": seasons, "soc": trace["soc"].to_numpy()})
    result = data.groupby("season", sort=False)["soc"].agg(["min", "mean", "max", "count"])
    result["hours_near_lower_bound"] = data.assign(
        at_bound=data["soc"] <= case.soc_min + 1e-3
    ).groupby("season")["at_bound"].sum()
    result["hours_near_upper_bound"] = data.assign(
        at_bound=data["soc"] >= case.soc_max - 1e-3
    ).groupby("season")["at_bound"].sum()
    result["fraction_near_either_bound"] = (
        result["hours_near_lower_bound"] + result["hours_near_upper_bound"]
    ) / result["count"]
    return result.reset_index()


def shortfall_causes(trace, nominal_kwh, case, tolerance=SHORTFALL_TOLERANCE_KWH):
    dispatch_fade_spill = trace["fade_spill_kwh"] - trace["final_fade_spill_kwh"]
    available_dc = np.maximum(
        0.0,
        trace["energy_before_kwh"].to_numpy()
        - dispatch_fade_spill.to_numpy()
        - case.soc_min * trace["dispatch_capacity_kwh"].to_numpy(),
    )
    power_limit = case.max_c_rate * nominal_kwh
    power_limited_kwh = 0.0
    energy_limited_kwh = 0.0
    other_limited_kwh = 0.0
    power_hours = energy_hours = other_hours = 0
    for row in trace.loc[trace["unserved_kwh"] > tolerance].itertuples():
        position = trace.index.get_loc(row.Index)
        available = available_dc[position]
        if available < power_limit - 1e-9:
            energy_limited_kwh += row.unserved_kwh
            energy_hours += 1
        elif row.discharge_dc_kwh >= power_limit - 1e-9:
            power_limited_kwh += row.unserved_kwh
            power_hours += 1
        else:
            other_limited_kwh += row.unserved_kwh
            other_hours += 1
    return pd.DataFrame([
        {"limiting_mechanism": "available battery energy / lower SOC bound",
         "unserved_kwh": energy_limited_kwh, "unserved_intervals": energy_hours},
        {"limiting_mechanism": "battery transfer-power limit",
         "unserved_kwh": power_limited_kwh, "unserved_intervals": power_hours},
        {"limiting_mechanism": "other or overlapping constraint",
         "unserved_kwh": other_limited_kwh, "unserved_intervals": other_hours},
    ])


def non_dominated(table):
    ordered = table.sort_values(["cost_eur", "served_pct"], ascending=[True, False])
    frontier_indices = []
    best_service = -np.inf
    for index, row in ordered.iterrows():
        if row.served_pct > best_service + 1e-12:
            frontier_indices.append(index)
            best_service = row.served_pct
    return table.loc[frontier_indices].sort_values("served_pct")


def threshold_rankings(table, case):
    retention = table["desired_capacity_ah"] >= case.min_soh * table["initial_capacity_ah"]
    years = sorted(
        int(column.removeprefix("served_").removesuffix("_pct"))
        for column in table.columns
        if column.startswith("served_") and column.endswith("_pct") and column != "served_pct"
    )
    rankings = []
    for target in (99.0, 99.5, 99.9, 100.0):
        candidates = table.loc[retention & (table["served_pct"] >= target)]
        selected = candidates.sort_values("cost_eur").iloc[0] if not candidates.empty else None
        rankings.append({
            "criterion": f"aggregate service >= {target:.1f}%",
            "target_service_pct": target,
            "feasible_candidates": len(candidates),
            "status": "feasible" if selected is not None else "infeasible on tested grid",
            "selected_pv_kwp": selected.pv_kwp if selected is not None else np.nan,
            "selected_battery_kwh": selected.battery_nominal_kwh if selected is not None else np.nan,
            "selected_battery_ah": selected.requested_pack_ah if selected is not None else np.nan,
            "selected_service_pct": selected.served_pct if selected is not None else np.nan,
            "selected_cost_eur": selected.cost_eur if selected is not None else np.nan,
        })
    annual_filter = retention.copy()
    for year in years:
        annual_filter &= table[f"served_{year}_pct"] >= 99.5
    candidates = table.loc[annual_filter]
    selected = candidates.sort_values("cost_eur").iloc[0] if not candidates.empty else None
    rankings.append({
        "criterion": "annual service >= 99.5% in every study year",
        "target_service_pct": np.nan,
        "feasible_candidates": len(candidates),
        "status": "feasible" if selected is not None else "infeasible on tested grid",
        "selected_pv_kwp": selected.pv_kwp if selected is not None else np.nan,
        "selected_battery_kwh": selected.battery_nominal_kwh if selected is not None else np.nan,
        "selected_battery_ah": selected.requested_pack_ah if selected is not None else np.nan,
        "selected_service_pct": selected.served_pct if selected is not None else np.nan,
        "selected_cost_eur": selected.cost_eur if selected is not None else np.nan,
    })
    return pd.DataFrame(rankings)


def select_representatives(table, selected):
    feasible = table.loc[table["feasible"]]
    pool = feasible if not feasible.empty else table
    representatives = [
        ("least_cost_tested", table.loc[table["cost_eur"].idxmin()]),
        ("pv_heavy_feasible", pool.loc[pool["pv_kwp"].idxmax()]),
        ("battery_heavy_feasible", pool.loc[pool["requested_pack_ah"].idxmax()]),
        ("highest_service", table.sort_values(
            ["served_pct", "cost_eur"], ascending=[False, True]
        ).iloc[0]),
        ("selected_least_cost_feasible", selected),
    ]
    rows = []
    for label, row in representatives:
        values = row.to_dict()
        values["representative_type"] = label
        rows.append(values)
    return pd.DataFrame(rows).drop_duplicates(
        subset=["pv_kwp", "requested_pack_ah", "representative_type"]
    )


def make_plots(table, selected, trace, alternative_trace, critical_start, critical_end,
               accounting, output_dir, case):
    frontier = non_dominated(table)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(table["cost_eur"], table["served_pct"], s=18, alpha=.45,
               color="#7192a8", label="Tested configurations")
    ax.plot(frontier["cost_eur"], frontier["served_pct"], color="#d79419", lw=1.8,
            marker="o", ms=3, label="Non-dominated frontier")
    ax.scatter([selected.cost_eur], [selected.served_pct], marker="*", s=180,
               color="#a84646", edgecolor="black", linewidth=.5, label="Selected design", zorder=5)
    archived_design = table.loc[
        np.isclose(table["pv_kwp"], 8.0) & np.isclose(table["requested_pack_ah"], 400.0)
    ]
    if not archived_design.empty:
        archived_design = archived_design.iloc[0]
        ax.scatter([archived_design.cost_eur], [archived_design.served_pct], marker="X", s=100,
                   color="#263b57", edgecolor="white", linewidth=.7,
                   label="Archived 8 kWp / 18.72 kWh design", zorder=5)
    ax.axhline(100 * case.target_service_fraction, color="#a84646", ls="--",
               label=f"Service criterion ({100 * case.target_service_fraction:g}%)")
    ax.set(xlabel="Illustrative capital cost [EUR]", ylabel="Demand served [%]",
           title="PV–battery sizing: cost and aggregate demand adequacy")
    ax.grid(alpha=.22)
    ax.legend(fontsize="small", loc="upper center", bbox_to_anchor=(.5, -.12),
              ncol=3)
    inset = ax.inset_axes([0.54, 0.10, 0.43, 0.43])
    inset.scatter(table["cost_eur"], table["served_pct"], s=10, alpha=.5,
                  color="#7192a8")
    inset.plot(frontier["cost_eur"], frontier["served_pct"], color="#d79419",
               lw=1.4, marker="o", ms=2)
    inset.scatter([selected.cost_eur], [selected.served_pct], marker="*", s=90,
                  color="#a84646", edgecolor="black", linewidth=.4, zorder=5)
    inset.axhline(100 * case.target_service_fraction, color="#a84646", ls="--", lw=1)
    inset.set_xlim(max(0, selected.cost_eur - 3500), selected.cost_eur + 5000)
    inset.set_ylim(max(98.8, 100 * case.target_service_fraction - 0.45), 100.05)
    inset.tick_params(labelsize=7)
    inset.grid(alpha=.2)
    ax.indicate_inset_zoom(inset, edgecolor="#555555", linewidth=.8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"cost_service_frontier.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    flows = accounting.iloc[0]
    pv_total = flows["pv_available_ac_kwh"]
    demand_total = flows["demand_delivered_ac_kwh"] + flows["unserved_demand_ac_kwh"]
    rows = [
        ("PV available", pv_total, [
            ("Direct PV to load", flows["direct_pv_to_load_ac_kwh"], "#d79419"),
            ("PV to battery (AC input)", flows["battery_charge_ac_input_kwh"], "#6397b1"),
            ("Curtailed PV", flows["curtailed_pv_ac_kwh"], "#c9c9c9"),
        ]),
        ("Household demand", demand_total, [
            ("Direct PV", flows["direct_pv_to_load_ac_kwh"], "#d79419"),
            ("Battery output (AC)", flows["battery_discharge_ac_output_kwh"], "#285c87"),
            ("Unserved", flows["unserved_demand_ac_kwh"], "#a84646"),
        ]),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for y, (label, total, segments) in enumerate(rows[::-1]):
        left = 0.0
        for segment_label, value, color in segments:
            width = 100.0 * value / total if total else 0.0
            ax.barh(y, width, left=left, color=color, edgecolor="white", height=.58)
            if width >= 8.0:
                ax.text(left + width / 2, y, f"{width:.1f}%",
                        ha="center", va="center", fontsize=8,
                        color="white" if color == "#285c87" else "#222222")
            elif value > 0:
                ax.annotate(f"{segment_label}: {value:.1f} kWh ({width:.2f}%)",
                            xy=(left + width / 2, y), xytext=(99, y + .33),
                            ha="right", va="bottom", fontsize=7,
                            arrowprops={"arrowstyle": "-", "lw": .6, "color": color})
            left += width
    ax.set_xlim(0, 100)
    ax.set_ylim(-.25, 1.3)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([
        f"Household demand\n{demand_total / 1000:.2f} MWh",
        f"PV available\n{pv_total / 1000:.2f} MWh",
    ])
    ax.set_xlabel("Share of PV generation or household demand [%]")
    ax.set_title("Where the PV energy goes and how demand is supplied")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    legend_handles = [
        Patch(facecolor="#d79419", label=f"Direct PV to load: {flows['direct_pv_to_load_ac_kwh'] / 1000:.2f} MWh"),
        Patch(facecolor="#6397b1", label=f"PV to battery (AC): {flows['battery_charge_ac_input_kwh'] / 1000:.2f} MWh"),
        Patch(facecolor="#c9c9c9", label=f"Curtailed PV: {flows['curtailed_pv_ac_kwh'] / 1000:.2f} MWh"),
        Patch(facecolor="#285c87", label=f"Battery output to load: {flows['battery_discharge_ac_output_kwh'] / 1000:.2f} MWh"),
        Patch(facecolor="#a84646", label=f"Unserved demand: {flows['unserved_demand_ac_kwh']:.1f} kWh"),
    ]
    fig.subplots_adjust(left=.25, right=.98, bottom=.32, top=.86)
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(.61, .01),
               ncol=3, fontsize=7.5, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"energy_utilisation.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    daily_soc = trace["soc"].resample("D").agg(["min", "median", "max"])
    axes[0].fill_between(daily_soc.index, 100 * daily_soc["min"], 100 * daily_soc["max"],
                         color="#6397b1", alpha=.18, label="Daily minimum–maximum")
    axes[0].plot(daily_soc.index, 100 * daily_soc["median"], color="#285c87", lw=1.0,
                 label="Daily median")
    axes[0].axhline(100 * case.soc_min, color="#777777", ls="--", lw=1,
                    label="Operating SOC limits")
    axes[0].axhline(100 * case.soc_max, color="#777777", ls="--", lw=1)
    axes[0].set_ylabel("SOC [%]")
    axes[0].set_ylim(100 * case.soc_min - 3, 100 * case.soc_max + 3)
    axes[0].legend(loc="lower right", fontsize="small")
    initial_capacity_ah = trace["capacity_ah"].iloc[0]
    axes[1].plot(trace.index, 100 * trace["capacity_ah"] / initial_capacity_ah,
                 color="#a84646", lw=1.6)
    axes[1].set_ylabel("Capacity retention [%]")
    axes[1].set_xlabel("Time (UTC)")
    axes[1].set_ylim(80, 101)
    for axis in axes:
        axis.grid(alpha=.2)
    fig.suptitle("Five-year battery SOC and modelled capacity-retention trajectory")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"capacity_soc_trajectory.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    def node(x, y, width, height, title, detail, color):
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.012",
                               facecolor=color, edgecolor="#34495e", linewidth=1.1)
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height * .63, title, ha="center", va="center",
                fontsize=9, weight="bold")
        ax.text(x + width / 2, y + height * .30, detail, ha="center", va="center",
                fontsize=7.5)

    def arrow(start, end, label=None, color="#34495e", style="-|>", connection="arc3"):
        patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12,
                                linewidth=1.2, color=color, connectionstyle=connection)
        ax.add_patch(patch)
        if label:
            ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + .035,
                    label, ha="center", va="bottom", fontsize=7, color=color)

    node(.02, .66, .18, .18, "Weather inputs", "PVGIS hourly PV profile", "#edf2f4")
    node(.27, .66, .18, .18, "PV array", r"$S_{PV} p_{1,t}$", "#fff0c2")
    node(.53, .66, .19, .18, "AC energy bus", "hourly energy balance", "#e5edf2")
    node(.80, .66, .18, .18, "Household load", r"$L_t$", "#e8eef8")
    node(.50, .25, .24, .20, "Battery + converter", r"$E_t, C_t, SOC;\ \eta_c,\eta_d$", "#e2eef2")
    node(.10, .12, .22, .17, "PV curtailment", "surplus not stored", "#f1f1f1")
    node(.76, .12, .22, .17, "Unserved demand", "residual load deficit", "#f7e5e5")
    arrow((.20, .75), (.27, .75))
    arrow((.45, .75), (.53, .75), "PV power")
    arrow((.72, .75), (.80, .75), "served load")
    arrow((.625, .66), (.625, .45), "charge / discharge", style="<->")
    arrow((.53, .66), (.32, .29), "unused surplus", color="#777777", connection="arc3,rad=.15")
    arrow((.89, .66), (.87, .29), "unmet portion", color="#a84646")
    ax.text(.5, .025,
            "Off-grid hourly energy model; no grid exchange, network dynamics or sub-hourly controls",
            ha="center", va="center", fontsize=8, style="italic", color="#555555")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"system_boundary.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)

    selected_week = trace.loc[critical_start:critical_end]
    alternative_week = alternative_trace.loc[critical_start:critical_end]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(selected_week.index, selected_week["pv_kw"], label="Selected PV", color="#d79419")
    axes[0].plot(selected_week.index, selected_week["load_kw"], label="Household demand", color="#285c87")
    axes[0].plot(alternative_week.index, alternative_week["pv_kw"], label="Comparison candidate PV",
                 color="#6397b1", alpha=.8)
    axes[0].set_ylabel("Power [kW]")
    axes[0].legend(fontsize="small", ncol=3)
    axes[1].plot(selected_week.index, 100 * selected_week["soc"], label="Selected design", color="#285c87")
    axes[1].plot(alternative_week.index, 100 * alternative_week["soc"], label="Comparison design",
                 color="#d79419")
    axes[1].axhline(case.soc_min * 100, color="gray", ls="--")
    axes[1].axhline(case.soc_max * 100, color="gray", ls="--")
    axes[1].set_ylabel("SOC [%]")
    axes[1].legend(fontsize="small")
    axes[2].step(selected_week.index, selected_week["unserved_kwh"], where="mid",
                 label="Selected design", color="#a84646")
    axes[2].step(alternative_week.index, alternative_week["unserved_kwh"], where="mid",
                 label="Comparison design", color="#6397b1")
    axes[2].set_ylabel("Unserved energy [kWh/hour]")
    axes[2].set_xlabel("Time (UTC)")
    axes[2].legend(fontsize="small")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle("Critical 168-hour period: selected and comparison candidate")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output_dir / f"critical_week.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")


def run(profiles_path, archive_metadata_path, output_dir, *, archive_selected_path=None):
    profiles_path = Path(profiles_path)
    archive_metadata_path = Path(archive_metadata_path)
    archived_selected_path = (Path(archive_selected_path) if archive_selected_path is not None
                              else archive_metadata_path.with_name("selected_design.csv"))
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing revision output: {output_dir}")
    for source in (profiles_path, archive_metadata_path, archived_selected_path):
        if not source.is_file():
            raise FileNotFoundError(f"Missing archived input: {source}")

    # Only the invocation that creates this directory may record a failed run.
    # Keep the exclusive mkdir outside the handler, including for concurrent starts.
    output_dir.mkdir(parents=True)
    try:
        return _run_in_new_directory(profiles_path, archive_metadata_path,
                                     archived_selected_path, output_dir)
    except Exception as exc:
        # Keep the failure record for an interrupted analysis and re-raise the original error.
        metadata_path = output_dir / "run_metadata.json"
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["status"] = "failed"
                metadata["failure"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                }
                write_json(metadata_path, metadata)
            except (OSError, ValueError, TypeError):
                pass
        raise


def _run_in_new_directory(profiles_path, archive_metadata_path, archived_selected_path, output_dir):
    input_dir = output_dir / "inputs"
    input_dir.mkdir()
    local_profiles = input_dir / "hourly_profiles.csv"
    shutil.copy2(profiles_path, local_profiles)
    local_metadata = input_dir / "archived_reference_metadata.json"
    local_selected = input_dir / "selected_design.csv"
    shutil.copy2(archive_metadata_path, local_metadata)
    shutil.copy2(archived_selected_path, local_selected)
    # Parse the same bytes that the run archives and hashes.
    case, profiles, archived_metadata = load_reference(local_profiles, local_metadata)
    baseline_fields = ("pv_kwp", "requested_pack_ah", "served_pct", "end_soh_pct",
                       "unserved_kwh", "curtailed_kwh", "example_cost_eur")
    selection = pd.read_csv(local_selected)
    if len(selection) != 1 or not set(baseline_fields).issubset(selection.columns):
        raise ValueError(f"Expected one archived design with all baseline fields: {archived_selected_path}")
    archived_selected = selection.iloc[0]
    if not np.isfinite(archived_selected[list(baseline_fields)].to_numpy(dtype=float)).all():
        raise ValueError("Archived baseline metrics must be finite")
    source_files = [
        Path("pv_battery_model.py"), Path("locations.py"),
        Path("run_revision_study.py"), Path("check_madrid.py"), Path("requirements.txt"),
        *sorted(Path("tests").glob("*.py")),
    ]
    source_dir = output_dir / "source_snapshot"
    for source_file in source_files:
        snapshot_file = source_dir / source_file
        snapshot_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, snapshot_file)
    source_snapshot_hashes = {
        str(source_file): sha256_file(source_dir / source_file)
        for source_file in source_files
    }

    run_id = (
        output_dir.name.removeprefix("revision_")
        if output_dir.name.startswith("revision_")
        else f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
    )
    package_versions = {}
    for package in ("numpy", "pandas", "matplotlib", "scipy", "pvlib"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    provenance = {
        "run_id": run_id,
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": [sys.executable, *sys.argv],
        "source_revision": git_provenance(),
        "python_version": sys.version,
        "dependency_versions": package_versions,
        "source_sha256": {
            name: sha256_file(name)
            for name in ("pv_battery_model.py", "locations.py", "run_revision_study.py")
        },
        "source_snapshot": {
            "directory": str(source_dir),
            "sha256": source_snapshot_hashes,
            "description": "Exact source, test, and dependency-manifest files copied before the run.",
        },
        "profile_input": {
            "archive_path": str(profiles_path),
            "copied_path": str(local_profiles),
            "sha256": sha256_file(local_profiles),
            "timestamps": "hourly, UTC, start-inclusive/end-exclusive; household load shaped in Europe/Madrid local time",
            "archived_weather_provenance": archived_metadata.get("provenance", {}),
        },
        "reference_inputs": {
            name: {"archive_path": str(original), "copied_path": str(local),
                   "sha256": sha256_file(local)}
            for name, original, local in (
                ("metadata", archive_metadata_path, local_metadata),
                ("selected_design", archived_selected_path, local_selected),
            )
        },
        "reference_case": {
            **case.__dict__,
            "pv_options_kwp": list(case.pv_options_kwp),
            "battery_options_ah": list(case.battery_options_ah),
        },
        "shortfall_tolerance_kwh_per_interval": SHORTFALL_TOLERANCE_KWH,
        "notes": [
            "The archived reference run is preserved; all new files are written to this unique revision directory.",
            "Numerical verification is not physical validation; ageing and cost coefficients remain illustrative.",
        ],
    }
    write_json(output_dir / "run_metadata.json", provenance)

    baseline_count = len(case.pv_options_kwp) * len(case.battery_options_ah)
    print(f"Reproducing archived {baseline_count}-design baseline...", flush=True)
    archived_case = replace(case)
    baseline_trials, baseline_selected = size_system(archived_case, profiles)
    baseline_differences = {
        field: abs(float(baseline_selected[field]) - float(archived_selected[field]))
        for field in baseline_fields
    }
    if any(not np.isfinite(value) or value > 1e-8 for value in baseline_differences.values()):
        raise AssertionError(f"Reproduced baseline differs from archived selected outputs: {baseline_differences}")
    baseline_trials.to_csv(output_dir / "archived_baseline_reproduction_trials.csv", index=False)
    pd.DataFrame([baseline_selected]).to_csv(
        output_dir / "archived_baseline_reproduction_selected.csv", index=False
    )
    write_json(output_dir / "baseline_verification.json", {
        "archived_selected": archived_selected.to_dict(),
        "reproduced_selected": baseline_selected.to_dict(),
        "absolute_differences": baseline_differences,
        "tolerance": 1e-8,
        "passed": True,
    })

    print("Running expanded/refined sizing grid...", flush=True)
    table, selected, pv_options, battery_options, boundary = expanded_sizing(case, profiles)
    table = table.sort_values(["cost_eur", "served_pct"], ascending=[True, False]).reset_index(drop=True)
    table.to_csv(output_dir / "sizing_trials.csv", index=False)
    pd.DataFrame([selected]).to_csv(output_dir / "selected_design.csv", index=False)
    pd.DataFrame({"pv_kwp": pv_options}).to_csv(output_dir / "pv_search_grid.csv", index=False)
    pd.DataFrame({"requested_pack_ah": battery_options,
                  "nominal_energy_kwh": np.asarray(battery_options) * case.series_cells
                  * case.cell_nominal_voltage_v / 1000}).to_csv(
        output_dir / "battery_search_grid.csv", index=False
    )

    print("Running priority one-at-a-time re-sizing sensitivities...", flush=True)
    sensitivity_specs = [
        ("annual_load_kwh", 2100.0, replace(case, annual_household_kwh=2100.0),
         profiles.assign(load_kw=profiles["load_kw"] * (2100.0 / case.annual_household_kwh))),
        ("annual_load_kwh", 3500.0, replace(case, annual_household_kwh=3500.0),
         profiles.assign(load_kw=profiles["load_kw"] * (3500.0 / case.annual_household_kwh))),
        ("soc_window", "10-90%", replace(case, soc_min=0.10, soc_max=0.90), profiles),
        ("soc_window", "30-70%", replace(case, soc_min=0.30, soc_max=0.70), profiles),
        ("ageing", "disabled", replace(case, calendar_fade=0.0, cycle_fade_per_efc=0.0), profiles),
    ]
    resizing_tables = []
    resizing_selections = []
    grid_refinement_rows = []
    fixed_rows = []

    def add_fixed_metrics(name, value, scenario_case, scenario_profiles, scenario_table=None):
        if scenario_table is None:
            summary = simulate(scenario_case, scenario_profiles, selected.pv_kwp,
                               selected.requested_pack_ah)
        else:
            same = scenario_table.loc[
                np.isclose(scenario_table["pv_kwp"], selected.pv_kwp)
                & np.isclose(scenario_table["requested_pack_ah"], selected.requested_pack_ah)
            ]
            if same.empty:
                summary = simulate(scenario_case, scenario_profiles, selected.pv_kwp,
                                   selected.requested_pack_ah)
            else:
                summary = same.iloc[0]
        fixed_rows.append({
            "parameter": name, "setting": value,
            "pv_kwp": selected.pv_kwp,
            "battery_nominal_kwh": selected.battery_nominal_kwh,
            "battery_requested_ah": selected.requested_pack_ah,
            "served_pct": summary["served_pct"],
            "end_soh_pct": summary["end_soh_pct"],
            "unserved_kwh": summary["unserved_kwh"],
            "curtailed_kwh": summary["curtailed_kwh"],
            "cost_eur_reference": summary["example_cost_eur"],
        })

    add_fixed_metrics("reference", "archived 2800 kWh/year, 20-80% SOC, ageing enabled",
                      case, profiles, table)
    for parameter, setting, scenario_case, scenario_profiles in sensitivity_specs:
        print(f"  {parameter}: {setting}", flush=True)
        coarse_table = evaluate_grid(
            scenario_case, scenario_profiles, pv_options, battery_options
        )
        scenario_table, coarse_selected, coarse_count = refine_local_grid(
            coarse_table, scenario_case, scenario_profiles
        )
        scenario_selected = choose_candidate(scenario_table)
        scenario_table.insert(0, "scenario", f"{parameter}={setting}")
        resizing_tables.append(scenario_table)
        selection = scenario_selected.to_dict()
        selection.update({"parameter": parameter, "setting": setting,
                          "scenario": f"{parameter}={setting}",
                          "grid_candidate_count": len(scenario_table)})
        resizing_selections.append(selection)
        grid_refinement_rows.append({
            "parameter": parameter,
            "setting": setting,
            "coarse_candidate_count": coarse_count,
            "refined_candidate_count": len(scenario_table),
            "additional_candidates": len(scenario_table) - coarse_count,
            "coarse_pv_kwp": float(coarse_selected.pv_kwp),
            "coarse_battery_ah": float(coarse_selected.requested_pack_ah),
            "refined_pv_kwp": float(scenario_selected.pv_kwp),
            "refined_battery_ah": float(scenario_selected.requested_pack_ah),
            "refined_served_pct": float(scenario_selected.served_pct),
            "refined_end_soh_pct": float(scenario_selected.end_soh_pct),
            "refined_cost_eur": float(scenario_selected.cost_eur),
        })
        add_fixed_metrics(parameter, setting, scenario_case, scenario_profiles, scenario_table)

    for efficiency in (0.90, 0.98):
        eff_case = replace(case, charge_efficiency=efficiency, discharge_efficiency=efficiency)
        add_fixed_metrics("charge_discharge_efficiency", efficiency, eff_case, profiles)
    for seed in (1, 42):
        seed_case = replace(case, random_seed=seed)
        seed_profiles = profiles.copy()
        seed_profiles["load_kw"] = synthetic_load(profiles.index, seed_case)
        add_fixed_metrics("load_seed", seed, seed_case, seed_profiles)
    for parameter, values in (
        ("calendar_fade_coefficient", (0.015, 0.045)),
        ("cycle_fade_coefficient", (0.000035, 0.000105)),
    ):
        for value in values:
            changes = {"calendar_fade": value} if parameter == "calendar_fade_coefficient" else {
                "cycle_fade_per_efc": value
            }
            add_fixed_metrics(parameter, value, replace(case, **changes), profiles)

    pd.DataFrame(fixed_rows).to_csv(output_dir / "sensitivity_fixed_hardware.csv", index=False)
    pd.concat(resizing_tables, ignore_index=True).to_csv(
        output_dir / "sizing_sensitivity_trials.csv", index=False
    )
    pd.DataFrame(resizing_selections).to_csv(
        output_dir / "sizing_sensitivity_selected.csv", index=False
    )
    pd.DataFrame(grid_refinement_rows).to_csv(
        output_dir / "sizing_scenario_grid_refinement.csv", index=False
    )

    print("Testing fixed-hardware demand shapes and initial stored energy...", flush=True)
    load_shape_rows = []
    for shape_name, shape_load in alternative_load_profiles(profiles, case).items():
        shape_profiles = profiles.copy()
        shape_profiles["load_kw"] = shape_load
        annual_totals = shape_load.groupby(shape_load.index.year).sum()
        if not np.allclose(annual_totals.to_numpy(), case.annual_household_kwh,
                           rtol=0.0, atol=1e-8):
            raise AssertionError(f"Demand shape {shape_name} changed annual energy")
        summary = simulate(case, shape_profiles, selected.pv_kwp,
                           selected.requested_pack_ah)
        load_shape_rows.append({
            "scenario": shape_name,
            "annual_demand_min_kwh": float(annual_totals.min()),
            "annual_demand_max_kwh": float(annual_totals.max()),
            "pv_kwp": float(selected.pv_kwp),
            "battery_nominal_kwh": float(selected.battery_nominal_kwh),
            "served_pct": float(summary["served_pct"]),
            "unserved_kwh": float(summary["unserved_kwh"]),
            "end_soh_pct": float(summary["end_soh_pct"]),
        })
    pd.DataFrame(load_shape_rows).to_csv(
        output_dir / "demand_shape_fixed_hardware.csv", index=False
    )

    initial_soc_rows = []
    for initial_soc in (case.soc_min, 0.50, case.initial_soc, case.soc_max):
        initial_case = replace(case, initial_soc=initial_soc)
        summary = simulate(initial_case, profiles, selected.pv_kwp,
                           selected.requested_pack_ah)
        initial_soc_rows.append({
            "initial_soc_pct": 100 * initial_soc,
            "initial_stored_energy_kwh": initial_soc * selected.battery_nominal_kwh,
            "pv_kwp": float(selected.pv_kwp),
            "battery_nominal_kwh": float(selected.battery_nominal_kwh),
            "served_pct": float(summary["served_pct"]),
            "unserved_kwh": float(summary["unserved_kwh"]),
            "end_soh_pct": float(summary["end_soh_pct"]),
        })
    pd.DataFrame(initial_soc_rows).to_csv(
        output_dir / "initial_soc_fixed_hardware.csv", index=False
    )

    print("Re-ranking thresholds and illustrative relative costs...", flush=True)
    threshold_rankings(table, case).to_csv(output_dir / "service_threshold_rankings.csv", index=False)
    retention_failures = int(
        (table["desired_capacity_ah"] < case.min_soh * table["initial_capacity_ah"]).sum()
    )
    cost_rows = []
    for pv_price in (750.0, 1000.0, 1250.0):
        for battery_price in (300.0, 400.0, 500.0):
            ranked = table.copy()
            ranked["scenario_cost_eur"] = (
                pv_price * ranked["pv_kwp"] + battery_price * ranked["battery_nominal_kwh"]
            )
            candidates = ranked.loc[ranked["feasible"]]
            winner = candidates.sort_values("scenario_cost_eur").iloc[0] if not candidates.empty else None
            cost_rows.append({
                "pv_cost_eur_per_kwp": pv_price,
                "battery_cost_eur_per_kwh": battery_price,
                "status": "feasible" if winner is not None else "infeasible on tested grid",
                "selected_pv_kwp": winner.pv_kwp if winner is not None else np.nan,
                "selected_battery_kwh": winner.battery_nominal_kwh if winner is not None else np.nan,
                "selected_battery_ah": winner.requested_pack_ah if winner is not None else np.nan,
                "selected_service_pct": winner.served_pct if winner is not None else np.nan,
                "selected_soh_pct": winner.end_soh_pct if winner is not None else np.nan,
                "selected_cost_eur": winner.scenario_cost_eur if winner is not None else np.nan,
            })
    pd.DataFrame(cost_rows).to_csv(output_dir / "relative_cost_rankings.csv", index=False)

    print("Extracting selected-design reliability and energy accounting...", flush=True)
    selected_case = replace(case, pv_options_kwp=tuple(pv_options),
                            battery_options_ah=tuple(battery_options))
    selected_summary, trace = simulate(
        selected_case, profiles, float(selected.pv_kwp), float(selected.requested_pack_ah),
        keep_trace=True,
    )
    reliability, annual, monthly, events = reliability_outputs(trace)
    write_json(output_dir / "selected_reliability_summary.json", reliability)
    annual.to_csv(output_dir / "annual_reliability.csv", index=False)
    monthly.to_csv(output_dir / "monthly_reliability.csv", index=False)
    events.to_csv(output_dir / "shortfall_events.csv", index=False)
    account = accounting_outputs(trace, selected_summary)
    if account[["max_abs_ac_bus_interval_residual_kwh",
                "max_abs_battery_interval_residual_kwh"]].to_numpy().max() > 1e-10:
        raise AssertionError("Selected-design hourly energy balance exceeds 1e-10 kWh")
    account.to_csv(output_dir / "cumulative_energy_accounting.csv", index=False)
    annual_utilisation(trace, float(selected.actual_pack_nominal_kwh)).to_csv(
        output_dir / "annual_battery_utilisation_and_fade.csv", index=False
    )
    seasonal_soc(trace, selected_case).to_csv(output_dir / "seasonal_soc_statistics.csv", index=False)
    causes = shortfall_causes(trace, float(selected.actual_pack_nominal_kwh), selected_case)
    causes.to_csv(output_dir / "shortfall_limiting_mechanisms.csv", index=False)
    trace.to_csv(output_dir / "selected_hourly_dispatch.csv", index_label="time")

    local_case = replace(selected_case)
    alternative = table.sort_values(["served_pct", "cost_eur"], ascending=[False, True]).iloc[0]
    if alternative.pv_kwp == selected.pv_kwp and alternative.requested_pack_ah == selected.requested_pack_ah:
        larger = table.loc[
            (table["pv_kwp"] > selected.pv_kwp) | (table["requested_pack_ah"] > selected.requested_pack_ah)
        ].sort_values(["served_pct", "cost_eur"], ascending=[False, True])
        if not larger.empty:
            alternative = larger.iloc[0]
    alternative_summary, alternative_trace = simulate(
        local_case, profiles, float(alternative.pv_kwp), float(alternative.requested_pack_ah),
        keep_trace=True,
    )
    rolling_shortfall = trace["unserved_kwh"].rolling(168, min_periods=1).sum()
    critical_end = rolling_shortfall.idxmax()
    critical_end_position = trace.index.get_loc(critical_end)
    critical_start = trace.index[max(0, critical_end_position - 167)]
    critical = trace.loc[critical_start:critical_end].copy()
    comparison = alternative_trace.loc[critical.index].add_prefix("comparison_")
    critical = critical.add_prefix("selected_").join(comparison)
    critical.to_csv(output_dir / "critical_week_dispatch.csv", index_label="time")
    pd.DataFrame([{
        "selected_pv_kwp": selected.pv_kwp,
        "selected_battery_kwh": selected.battery_nominal_kwh,
        "comparison_pv_kwp": alternative.pv_kwp,
        "comparison_battery_kwh": alternative.actual_pack_nominal_kwh,
        "comparison_served_pct": alternative_summary["served_pct"],
        "critical_period_start_utc": critical_start,
        "critical_period_end_utc": critical_end,
        "critical_period_hours": len(critical),
        "critical_period_unserved_kwh": float(trace.loc[critical_start:critical_end, "unserved_kwh"].sum()),
    }]).to_csv(output_dir / "critical_period_summary.csv", index=False)

    representatives = select_representatives(table, selected)
    representatives.to_csv(output_dir / "representative_candidates.csv", index=False)
    frontier = non_dominated(table)
    frontier.to_csv(output_dir / "pareto_frontier.csv", index=False)
    make_plots(table, selected, trace, alternative_trace, critical_start, critical_end,
               account, output_dir, selected_case)

    max_soc_lower_violation = float(table["max_soc_lower_bound_violation"].max())
    max_soc_upper_violation = float(table["max_soc_upper_bound_violation"].max())
    if max(max_soc_lower_violation, max_soc_upper_violation) > 1e-10:
        raise AssertionError("Sizing candidates exceed SOC bounds by more than 1e-10")
    provenance.update({
        "status": "complete",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "sizing_search": {
            "pv_kwp": pv_options,
            "requested_battery_ah": battery_options,
            "candidate_count": len(table),
            "candidate_battery_energy_kwh_range": [
                float(table["battery_nominal_kwh"].min()),
                float(table["battery_nominal_kwh"].max()),
            ],
            "boundary_flags": boundary,
            "retention_infeasible_candidates": retention_failures,
            "capacity_retention_range_pct": [
                float(table["end_soh_pct"].min()), float(table["end_soh_pct"].max())
            ],
            "capacity_retention_constraint_active": retention_failures > 0,
            "selected_design": {
                "pv_kwp": float(selected.pv_kwp),
                "battery_nominal_kwh": float(selected.battery_nominal_kwh),
                "requested_battery_ah": float(selected.requested_pack_ah),
                "served_pct": float(selected.served_pct),
                "end_soh_pct": float(selected.end_soh_pct),
                "cost_eur": float(selected.cost_eur),
            },
        },
        "numerical_verification": {
            "baseline_reproduction": "passed; compared to archived selected output at 1e-8 tolerance",
            "ac_bus_residual_kwh": float(account.iloc[0]["ac_bus_energy_balance_residual_kwh"]),
            "max_abs_ac_bus_interval_residual_kwh": float(
                account.iloc[0]["max_abs_ac_bus_interval_residual_kwh"]
            ),
            "battery_residual_kwh": float(account.iloc[0]["battery_energy_balance_residual_kwh"]),
            "max_abs_battery_interval_residual_kwh": float(
                account.iloc[0]["max_abs_battery_interval_residual_kwh"]
            ),
            "max_soc_lower_bound_violation_fraction": max_soc_lower_violation,
            "max_soc_upper_bound_violation_fraction": max_soc_upper_violation,
            "retention_infeasible_candidates": retention_failures,
            "test_command": "python -m unittest discover -s tests -v",
            "physical_validation": "not performed",
        },
        "sensitivity_scenarios": [f"{parameter}={setting}" for parameter, setting, _, _ in sensitivity_specs],
        "additional_fixed_hardware_studies": [
            "five annual-demand-preserving daily and seasonal load profiles",
            "initial SOC at lower bound, 50%, reference and upper bound",
        ],
        "files": sorted(path.name for path in output_dir.iterdir()),
    })
    write_json(output_dir / "run_metadata.json", provenance)
    print(f"Completed {run_id}; selected {selected.pv_kwp:g} kWp / "
          f"{selected.battery_nominal_kwh:g} kWh ({selected.served_pct:.4f}% served).")
    print(f"Outputs: {output_dir.resolve()}")
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=DEFAULT_PROFILES)
    parser.add_argument("--archive-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--archive-selected", type=Path,
                        help="Original baseline selected_design.csv (defaults to the file "
                             "beside --archive-metadata, including for custom archives)")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        run_id = f"revision_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        args.output_dir = ARCHIVE / run_id
    try:
        run(args.profiles, args.archive_metadata, args.output_dir,
            archive_selected_path=args.archive_selected)
    except (AssertionError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()