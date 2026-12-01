"""Render the archived critical-week dispatch as a report-ready comparison plot."""

import argparse
from datetime import timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


def render(dispatch_csv, output_dir, soc_min=0.20, soc_max=0.80):
    dispatch = pd.read_csv(dispatch_csv)
    if len(dispatch) != 168:
        raise ValueError(f"Expected a 168-hour dispatch window, got {len(dispatch)} rows")
    required = {
        "time", "selected_pv_kw", "selected_load_kw", "selected_soc",
        "selected_unserved_kwh", "comparison_soc", "comparison_unserved_kwh",
    }
    missing = required.difference(dispatch.columns)
    if missing:
        raise ValueError(f"Missing dispatch columns: {', '.join(sorted(missing))}")

    times = pd.to_datetime(dispatch.pop("time"), utc=True)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    fig, axes = plt.subplots(
        3, 1, figsize=(12, 8), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.25, 0.85]},
    )
    axes[0].plot(times, dispatch["selected_pv_kw"], color="#d79419", lw=1.8,
                 label="PV generation")
    axes[0].plot(times, dispatch["selected_load_kw"], color="#285c87", lw=1.6,
                 label="Household demand")
    axes[0].set_ylabel("Power [kW]")
    axes[0].legend(loc="upper right", ncol=2, fontsize=9, frameon=True)

    axes[1].axhspan(100 * soc_min, 100 * soc_max, color="#e8eef8", zorder=0,
                    label="Permitted SOC window")
    axes[1].plot(times, 100 * dispatch["selected_soc"], color="#285c87", lw=1.8,
                 label="Selected design")
    axes[1].plot(times, 100 * dispatch["comparison_soc"], color="#d79419", lw=1.8,
                 label="Comparison design")
    axes[1].set_ylabel("SOC [%]")
    axes[1].set_ylim(100 * soc_min - 3, 100 * soc_max + 3)
    axes[1].legend(loc="upper right", ncol=3, fontsize=9, frameon=True)

    axes[2].bar(times, dispatch["selected_unserved_kwh"], width=0.03,
                color="#a84646", alpha=0.85, label="Selected design")
    axes[2].step(times, dispatch["comparison_unserved_kwh"], where="mid",
                 color="#6397b1", lw=1.5, label="Comparison design")
    axes[2].set_ylabel("Unserved energy [kWh/interval]")
    axes[2].set_xlabel("Time (UTC)")
    axes[2].set_ylim(bottom=0)
    axes[2].legend(loc="upper right", ncol=2, fontsize=9, frameon=True)
    axes[2].xaxis.set_major_locator(mdates.DayLocator(interval=1, tz=timezone.utc))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=timezone.utc))

    for axis in axes:
        axis.grid(alpha=0.22)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9)
    axes[2].set_xlim(times.iloc[0], times.iloc[-1])
    fig.suptitle("Critical 168-hour period: PV, battery SOC and unmet demand", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.35)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"critical_week.{extension}", dpi=240,
                    bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--soc-min", type=float, default=0.20)
    parser.add_argument("--soc-max", type=float, default=0.80)
    args = parser.parse_args(argv)
    render(args.dispatch_csv, args.output_dir, args.soc_min, args.soc_max)


if __name__ == "__main__":
    main()