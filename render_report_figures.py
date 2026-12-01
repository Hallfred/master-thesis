"""Regenerate the report figures from an archived revision-run directory."""

import argparse
from datetime import timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np
import pandas as pd

from report_plot_style import COLORS, apply_report_style


REQUIRED_FILES = (
    "inputs/hourly_profiles.csv",
    "sizing_trials.csv",
    "pareto_frontier.csv",
    "selected_design.csv",
    "selected_hourly_dispatch.csv",
    "critical_week_dispatch.csv",
    "cumulative_energy_accounting.csv",
)


def _save(fig, output_dir, stem):
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _read_time_series(path):
    frame = pd.read_csv(path, parse_dates=["time"])
    frame = frame.set_index("time").sort_index()
    if frame.index.tz is None:
        frame.index = frame.index.tz_localize("UTC")
    else:
        frame.index = frame.index.tz_convert("UTC")
    return frame


def plot_pv_curves(output_dir):
    theta = 10.0
    voltage_fraction = np.linspace(0.0, 1.0, 1001)
    current_fraction = (
        np.exp(theta) - np.exp(theta * voltage_fraction)
    ) / (np.exp(theta) - 1.0)
    power_fraction = voltage_fraction * current_fraction
    maximum_index = int(np.argmax(power_fraction))

    fig, axes = plt.subplots(1, 2, figsize=(6.45, 2.85), sharex=True)
    axes[0].plot(voltage_fraction, current_fraction, color=COLORS["blue"])
    axes[0].scatter(
        [voltage_fraction[maximum_index]], [current_fraction[maximum_index]],
        color=COLORS["red"], s=25, zorder=3,
    )
    axes[0].set_title("I–V characteristic")
    axes[0].set_ylabel(r"Normalised current, $I/I_{\mathrm{sc}}$")
    axes[1].plot(voltage_fraction, power_fraction, color=COLORS["gold"])
    axes[1].scatter(
        [voltage_fraction[maximum_index]], [power_fraction[maximum_index]],
        color=COLORS["red"], s=25, zorder=3,
    )
    axes[1].set_title("P–V characteristic")
    axes[1].set_ylabel(r"Normalised power, $P/(V_{\mathrm{oc}}I_{\mathrm{sc}})$")
    for axis in axes:
        axis.set_xlabel(r"Normalised voltage, $V/V_{\mathrm{oc}}$")
        axis.set_xlim(0, 1)
        axis.set_ylim(bottom=0)
        axis.grid(alpha=0.22)
    fig.tight_layout(w_pad=1.2)
    _save(fig, output_dir, "pv_curves")


def plot_system_boundary(output_dir):
    fig, axis = plt.subplots(figsize=(6.45, 3.05))
    axis.set(xlim=(0, 1), ylim=(0, 1))
    axis.axis("off")

    def node(x, y, width, height, title, detail, color):
        box = FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0.012",
            facecolor=color, edgecolor=COLORS["dark"], linewidth=0.85,
        )
        axis.add_patch(box)
        axis.text(x + width / 2, y + height * 0.64, title, ha="center",
                  va="center", fontsize=8.5, weight="bold")
        axis.text(x + width / 2, y + height * 0.29, detail, ha="center",
                  va="center", fontsize=7.1)

    def arrow(start, end, label=None, color=COLORS["dark"], style="-|>",
              connection="arc3"):
        axis.add_patch(FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=10, linewidth=1.0,
            color=color, connectionstyle=connection,
        ))
        if label:
            vertical_offset = 0.12 if abs(start[1] - end[1]) < 0.02 else 0.035
            axis.text((start[0] + end[0]) / 2,
                      (start[1] + end[1]) / 2 + vertical_offset,
                      label, ha="center", va="bottom", fontsize=7,
                      color=color, bbox={"facecolor": "white", "edgecolor": "none",
                                         "alpha": 0.86, "pad": 1.0})

    node(0.02, 0.68, 0.18, 0.18, "Weather", "PVGIS hourly profile", "#edf2f4")
    node(0.27, 0.68, 0.18, 0.18, "PV array", r"$S_{\mathrm{PV}}p_{1,t}$", "#fff0c2")
    node(0.53, 0.68, 0.19, 0.18, "AC bus", "hourly energy balance", "#e5edf2")
    node(0.80, 0.68, 0.18, 0.18, "Household", r"$L_t$", "#e8eef8")
    node(0.50, 0.30, 0.24, 0.19, "Battery + converter",
         r"$E_t, C_t, z_t;\ \eta_c,\eta_d$", "#e2eef2")
    node(0.11, 0.10, 0.23, 0.17, "PV curtailment", "surplus not stored", "#f1f1f1")
    node(0.70, 0.10, 0.24, 0.17, "Unserved demand", "residual load deficit", "#f7e5e5")

    arrow((0.20, 0.77), (0.27, 0.77))
    arrow((0.45, 0.77), (0.53, 0.77), "PV power")
    arrow((0.72, 0.77), (0.80, 0.77), "served load")
    arrow((0.625, 0.68), (0.625, 0.49), "charge / discharge", style="<->")
    arrow((0.54, 0.68), (0.34, 0.27), "unused surplus", color="#777777",
          connection="arc3,rad=.15")
    arrow((0.89, 0.68), (0.83, 0.27), "unmet portion", color=COLORS["red"])
    axis.text(0.5, 0.025,
              "Off-grid hourly energy model; no grid exchange or network dynamics",
              ha="center", va="center", fontsize=7.2, style="italic",
              color="#555555")
    fig.tight_layout(pad=0.2)
    _save(fig, output_dir, "system_boundary")


def plot_weather(profiles, output_dir):
    year = profiles.loc["2019"]
    daily_irradiation = year["poa_global"].resample("D").sum() / 1000.0
    daily_temperature = year["ambient_c"].resample("D").agg(["min", "mean", "max"])

    fig, axis = plt.subplots(figsize=(6.45, 3.35))
    axis.plot(daily_irradiation.index, daily_irradiation.values,
              color=COLORS["gold"], lw=1.2, label="POA irradiation")
    axis.set_ylabel(r"Daily POA irradiation [kWh m$^{-2}$ day$^{-1}$]")
    axis.set_xlabel("Date (UTC)")
    axis.set_xlim(daily_irradiation.index[0], daily_irradiation.index[-1])
    temperature_axis = axis.twinx()
    temperature_axis.fill_between(
        daily_temperature.index, daily_temperature["min"], daily_temperature["max"],
        color=COLORS["light_blue"], alpha=0.17, label="Ambient daily range",
    )
    temperature_axis.plot(
        daily_temperature.index, daily_temperature["mean"],
        color=COLORS["blue"], lw=1.0, label="Ambient daily mean",
    )
    temperature_axis.set_ylabel("Ambient temperature [°C]")
    axis.xaxis.set_major_locator(mdates.MonthLocator())
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axis.grid(alpha=0.2)
    handles, labels = axis.get_legend_handles_labels()
    temp_handles, temp_labels = temperature_axis.get_legend_handles_labels()
    fig.legend(handles + temp_handles, labels + temp_labels,
               loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, output_dir, "input_weather_overview")


def plot_seasonal_inputs(profiles, output_dir):
    local = profiles.tz_convert("Europe/Madrid")
    windows = (
        ("2019-01-15", "Winter input week"),
        ("2019-07-15", "Summer input week"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(6.45, 4.2), sharex=False)
    for row, (start_text, title) in enumerate(windows):
        start = pd.Timestamp(start_text, tz="Europe/Madrid")
        end = start + pd.DateOffset(days=7)
        week = local.loc[(local.index >= start) & (local.index < end)]
        if len(week) != 168:
            raise ValueError(f"Expected 168 hourly inputs for {title}; found {len(week)}")
        local_times = week.index
        pv_kw = 6.0 * week["pv_kw_per_kwp"]
        axes[row, 0].plot(local_times, pv_kw, color=COLORS["gold"], label="PV, 6 kWp")
        axes[row, 0].plot(local_times, week["load_kw"], color=COLORS["blue"],
                          label="Synthetic demand")
        axes[row, 0].set_ylabel("Power [kW]")
        axes[row, 0].set_title(title)
        if row == 1:
            axes[row, 0].set_xlabel("Local time (Europe/Madrid)")
        axes[row, 1].plot(local_times, week["ambient_c"], color=COLORS["green"])
        axes[row, 1].set_ylabel("Ambient temperature [°C]")
        axes[row, 1].set_title(f"{title.split()[0]} ambient temperature")
        for axis in axes[row]:
            axis.set_xlim(local_times[0], local_times[-1])
            axis.grid(alpha=0.2)
    for axis in axes.flat:
        axis.xaxis.set_major_locator(mdates.DayLocator(interval=2, tz=local.index.tz))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=local.index.tz))
    for axis in axes[-1]:
        axis.set_xlabel("Local time (Europe/Madrid)")
    legend_handles, legend_labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(legend_handles, legend_labels, loc="lower center",
               bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1), h_pad=1.0, w_pad=1.1)
    _save(fig, output_dir, "input_winter_summer_weeks")


def plot_cost_service(run_dir, output_dir):
    trials = pd.read_csv(run_dir / "sizing_trials.csv")
    frontier = pd.read_csv(run_dir / "pareto_frontier.csv")
    selected = pd.read_csv(run_dir / "selected_design.csv").iloc[0]
    archived = trials.loc[
        np.isclose(trials["pv_kwp"], 8.0)
        & np.isclose(trials["requested_pack_ah"], 400.0)
    ]

    fig, (axis, zoom) = plt.subplots(
        1, 2, figsize=(6.45, 4.7), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )
    axis.scatter(trials["cost_eur"], trials["served_pct"], s=13, alpha=0.40,
                 color=COLORS["light_blue"], label="Tested configurations")
    axis.plot(frontier["cost_eur"], frontier["served_pct"], marker="o", ms=2.8,
              lw=1.5, color=COLORS["gold"], label="Non-dominated frontier")
    axis.scatter([selected["cost_eur"]], [selected["served_pct"]], marker="*", s=105,
                 color=COLORS["red"], edgecolor="black", linewidth=0.45,
                 label="Least-cost feasible")
    if not archived.empty:
        old = archived.iloc[0]
        axis.scatter([old["cost_eur"]], [old["served_pct"]], marker="X", s=55,
                     color=COLORS["dark"], edgecolor="white", linewidth=0.55,
                     label="Archived 8 kWp / 400 Ah")
    axis.axhline(99.5, color=COLORS["red"], ls="--", lw=0.9,
                 label="99.5% service criterion")
    axis.set_xlabel("Illustrative capital-cost score [EUR]")
    axis.set_ylabel("Aggregate demand served [%]")
    axis.set_ylim(44, 100.4)
    axis.grid(alpha=0.2)
    zoom.scatter(trials["cost_eur"], trials["served_pct"], s=11, alpha=0.42,
                 color=COLORS["light_blue"], label="Tested configurations")
    zoom.plot(frontier["cost_eur"], frontier["served_pct"], marker="o", ms=2.4,
              lw=1.3, color=COLORS["gold"], label="Non-dominated frontier")
    zoom.scatter([selected["cost_eur"]], [selected["served_pct"]], marker="*", s=75,
                 color=COLORS["red"], edgecolor="black", linewidth=0.4,
                 label="Least-cost feasible")
    if not archived.empty:
        old = archived.iloc[0]
        zoom.scatter([old["cost_eur"]], [old["served_pct"]], marker="X", s=40,
                     color=COLORS["dark"], edgecolor="white", linewidth=0.45,
                     label="Archived design")
    zoom.axhline(99.5, color=COLORS["red"], ls="--", lw=0.8,
                 label="99.5% criterion")
    zoom.set_xlim(max(0, selected["cost_eur"] - 3500), selected["cost_eur"] + 5000)
    zoom.set_ylim(99.0, 100.05)
    zoom.set_title("Near service threshold", fontsize=8.5, pad=5)
    zoom.set_xlabel("Score [EUR]")
    zoom.set_ylabel("Served [%]")
    zoom.grid(alpha=0.2)
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.015),
               ncol=3, frameon=False, columnspacing=1.0, handlelength=1.8)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.23, wspace=0.35)
    _save(fig, output_dir, "results_revision_cost_service")


def plot_energy_utilisation(run_dir, output_dir):
    flows = pd.read_csv(run_dir / "cumulative_energy_accounting.csv").iloc[0]
    pv_total = flows["pv_available_ac_kwh"]
    demand_total = flows["demand_delivered_ac_kwh"] + flows["unserved_demand_ac_kwh"]
    rows = (
        ("Household demand\n14.00 MWh", demand_total, (
            ("Direct PV", flows["direct_pv_to_load_ac_kwh"], COLORS["gold"]),
            ("Battery output (AC)", flows["battery_discharge_ac_output_kwh"], COLORS["blue"]),
            ("Unserved", flows["unserved_demand_ac_kwh"], COLORS["red"]),
        )),
        ("PV available\n57.95 MWh", pv_total, (
            ("Direct PV to load", flows["direct_pv_to_load_ac_kwh"], COLORS["gold"]),
            ("PV to battery (AC)", flows["battery_charge_ac_input_kwh"], COLORS["light_blue"]),
            ("Curtailed PV", flows["curtailed_pv_ac_kwh"], COLORS["grey"]),
        )),
    )
    fig, axis = plt.subplots(figsize=(6.45, 3.7))
    for y, (label, total, segments) in enumerate(rows):
        left = 0.0
        for segment_label, value, color in segments:
            width = 100.0 * value / total if total else 0.0
            axis.barh(y, width, left=left, color=color, edgecolor="white", height=0.58)
            if width >= 8:
                text_color = "white" if color == COLORS["blue"] else "#222222"
                axis.text(left + width / 2, y, f"{width:.1f}%", ha="center",
                          va="center", fontsize=7.6, color=text_color)
            elif value > 0:
                axis.annotate(
                    f"Unserved: {value:.1f} kWh ({width:.2f}%)",
                    xy=(left + width / 2, y), xytext=(99, y + 0.32),
                    ha="right", va="bottom", fontsize=7,
                    arrowprops={"arrowstyle": "-", "lw": 0.65, "color": color},
                )
            left += width
    axis.set_xlim(0, 100)
    axis.set_ylim(-0.4, 1.42)
    axis.set_yticks([0, 1], labels=[row[0] for row in rows])
    axis.set_xlabel("Share of household demand or available PV [%]")
    axis.grid(axis="x", alpha=0.18)
    axis.set_axisbelow(True)
    handles = (
        Patch(facecolor=COLORS["gold"], label="Direct PV to load"),
        Patch(facecolor=COLORS["light_blue"], label="PV charging input"),
        Patch(facecolor=COLORS["grey"], label="Curtailed PV"),
        Patch(facecolor=COLORS["blue"], label="Battery output"),
        Patch(facecolor=COLORS["red"], label="Unserved demand"),
    )
    axis.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.42),
                ncol=3, frameon=False, columnspacing=1.0, handlelength=1.4)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.96, bottom=0.34)
    _save(fig, output_dir, "results_revision_energy_utilisation")


def plot_capacity_soc(run_dir, output_dir):
    dispatch = _read_time_series(run_dir / "selected_hourly_dispatch.csv")
    daily_soc = dispatch["soc"].resample("D").agg(["min", "median", "max"])
    retention = 100.0 * dispatch["capacity_ah"] / dispatch["capacity_ah"].iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(6.45, 4.55), sharex=True,
                             gridspec_kw={"height_ratios": [1.1, 0.9]})
    axes[0].fill_between(daily_soc.index, 100 * daily_soc["min"], 100 * daily_soc["max"],
                         color=COLORS["light_blue"], alpha=0.20,
                         label="Daily minimum--maximum")
    axes[0].plot(daily_soc.index, 100 * daily_soc["median"], color=COLORS["blue"],
                 lw=0.8, label="Daily median")
    axes[0].axhline(20, color="#777777", ls="--", lw=0.75, label="Operating limits")
    axes[0].axhline(80, color="#777777", ls="--", lw=0.75)
    axes[0].set_ylabel("SOC [%]")
    axes[0].set_ylim(16, 84)
    soc_handles, soc_labels = axes[0].get_legend_handles_labels()
    axes[1].plot(dispatch.index, retention, color=COLORS["red"], lw=1.15)
    axes[1].set_ylabel("Capacity retention [%]")
    axes[1].set_xlabel("Time (UTC)")
    axes[1].set_ylim(80, 101)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y", tz=timezone.utc))
    axes[1].set_xlim(dispatch.index[0], dispatch.index[-1])
    for axis in axes:
        axis.grid(alpha=0.18)
    fig.legend(soc_handles, soc_labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.7)
    _save(fig, output_dir, "results_revision_capacity_soc")


def plot_critical_week(dispatch_csv, output_dir, stem="results_revision_critical_week",
                       soc_min=0.20, soc_max=0.80):
    dispatch = _read_time_series(dispatch_csv)
    if len(dispatch) != 168:
        raise ValueError(f"Expected a 168-hour critical window; found {len(dispatch)} rows")
    times = dispatch.index
    fig, axes = plt.subplots(3, 1, figsize=(6.45, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [0.9, 1.1, 0.8]})
    axes[0].plot(times, dispatch["selected_pv_kw"], color=COLORS["gold"],
                 label="PV generation")
    axes[0].plot(times, dispatch["selected_load_kw"], color=COLORS["dark"],
                 label="Household demand")
    axes[0].set_ylabel("Power [kW]")
    axes[0].legend(loc="upper right", ncol=2, frameon=True)
    axes[1].axhspan(100 * soc_min, 100 * soc_max, color="#e8eef8", zorder=0,
                    label="Permitted SOC window")
    axes[1].plot(times, 100 * dispatch["selected_soc"], color=COLORS["blue"],
                 label="19.89 kWh battery")
    axes[1].plot(times, 100 * dispatch["comparison_soc"], color=COLORS["gold"],
                 label="42.12 kWh battery")
    axes[1].set_ylabel("SOC [%]")
    axes[1].set_ylim(100 * soc_min - 4, 100 * soc_max + 4)
    soc_handles, soc_labels = axes[1].get_legend_handles_labels()
    axes[2].bar(times, dispatch["selected_unserved_kwh"], width=0.032,
                color=COLORS["red"], alpha=0.84, label="Selected design")
    axes[2].step(times, dispatch["comparison_unserved_kwh"], where="mid",
                 color=COLORS["light_blue"], lw=1.1, label="Larger battery")
    axes[2].set_ylabel("Unserved energy [kWh]")
    axes[2].set_xlabel("Time (UTC)")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc="upper left", ncol=2, frameon=True)
    axes[2].xaxis.set_major_locator(mdates.DayLocator(interval=1, tz=timezone.utc))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=timezone.utc))
    axes[2].set_xlim(times[0], times[-1])
    for axis in axes:
        axis.grid(alpha=0.18)
        axis.set_axisbelow(True)
    fig.legend(soc_handles, soc_labels, loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.45)
    _save(fig, output_dir, stem)


def render(run_dir, output_dir):
    run_dir = Path(run_dir)
    output_dir = Path(output_dir)
    missing = [relative for relative in REQUIRED_FILES if not (run_dir / relative).is_file()]
    if missing:
        raise FileNotFoundError("Missing renderer inputs: " + ", ".join(missing))
    output_dir.mkdir(parents=True, exist_ok=False)
    apply_report_style()
    profiles = _read_time_series(run_dir / "inputs/hourly_profiles.csv")
    plot_system_boundary(output_dir)
    plot_pv_curves(output_dir)
    plot_weather(profiles, output_dir)
    plot_seasonal_inputs(profiles, output_dir)
    plot_cost_service(run_dir, output_dir)
    plot_energy_utilisation(run_dir, output_dir)
    plot_capacity_soc(run_dir, output_dir)
    plot_critical_week(run_dir / "critical_week_dispatch.csv", output_dir)
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    output = render(args.run_dir, args.output_dir)
    print(f"Rendered report figures: {output.resolve()}")


if __name__ == "__main__":
    main()