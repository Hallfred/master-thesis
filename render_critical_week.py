"""Render only the archived critical-week comparison figure."""

import argparse
from pathlib import Path

from render_report_figures import plot_critical_week
from report_plot_style import apply_report_style


def render(dispatch_csv, output_dir, soc_min=0.20, soc_max=0.80):
    dispatch_csv = Path(dispatch_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    apply_report_style()
    plot_critical_week(dispatch_csv, output_dir, "critical_week", soc_min, soc_max)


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