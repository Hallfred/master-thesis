"""Shared, print-sized visual style for preparatory-report figures."""

import matplotlib as mpl


COLORS = {
    "blue": "#285c87",
    "light_blue": "#6397b1",
    "gold": "#d79419",
    "red": "#a84646",
    "grey": "#b8bdc2",
    "dark": "#263b57",
    "green": "#4f8068",
}


def apply_report_style():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.35,
        "grid.linewidth": 0.55,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })