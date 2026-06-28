"""Reusable Fano-factor analysis and plotting implementation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statoverflow.config import (
    ACTIVE_TIME_WINDOWS_COL,
    ANALYSIS_FANO_FACTOR_DIR,
    DAY_WINDOW,
    DPI,
    D_ACTIVITY_STATS_FILE,
    FANO_FACTOR_COL,
    FIG_SIZE,
    MEAN_ACTIVITY_COL,
    PLOTS_MAIN_COLOR,
    WEEK_WINDOW,
    W_ACTIVITY_STATS_FILE,
)
from statoverflow.analysis.common import select_daily_exact_else_weekly


def sturges_bins(values: pd.Series) -> int:
    """
    Compute the number of histogram bins using Sturges' rule.

    :param values: Numeric values to be plotted. Missing values are ignored.
    :return: Number of bins according to ``ceil(log2(n) + 1)``.

    Empty or all-missing inputs preserve the notebook behavior: the conversion
    from infinity to ``int`` raises ``OverflowError``.
    """
    n = values.dropna().shape[0]
    return int(np.ceil(np.log2(n) + 1))


def plot_histogram(
    values: pd.Series,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Optional[Path] = None,
    bins: int = 50,
    log_x: bool = False,
    log_y: bool = False,
    legend_items: Optional[dict[str, Any]] = None,
) -> None:
    """
    Plot a histogram of a numeric series.

    :param values: Numeric values to plot.
    :param title: Plot title.
    :param xlabel: Label for the x-axis.
    :param ylabel: Label for the y-axis.
    :param output_path: Optional path for saving the figure.
    :param bins: Number of histogram bins.
    :param log_x: Whether to use a logarithmic x-axis.
    :param log_y: Whether to use a logarithmic y-axis.
    :param legend_items: Optional key/value items to show in the annotation box.
    :return: ``None``. The figure is shown and optionally saved.
    """
    values = values.dropna()
    if log_x:
        values = values[values > 0]

    plt.figure(figsize=FIG_SIZE)

    plt.hist(values, bins=bins, color=PLOTS_MAIN_COLOR)

    if log_x:
        plt.xscale("log")
    if log_y:
        plt.yscale("log")

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)

    if legend_items:
        legend_text = "\n".join(f"{key}: {value}" for key, value in legend_items.items())

        plt.gca().text(
            0.98,
            0.98,
            legend_text,
            transform=plt.gca().transAxes,
            ha="right",
            va="top",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
        )

    plt.tight_layout()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=DPI)

    plt.show()


def plot_fano_statistics(activity_stats: pd.DataFrame, output_dir: Path, window_string: str) -> None:
    """
    Plot Fano-factor distributions and related scatter plots.

    This helper focuses on the Fano factor, variance divided by mean activity,
    and produces five figures: two Fano-factor histograms, a log10 Fano-factor
    histogram, Fano factor versus mean activity, and Fano factor versus active
    time windows.

    :param activity_stats: DataFrame containing per-user activity statistics.
    :param output_dir: Directory where plots should be saved.
    :param window_string: Time-window label used for weekly versus daily titles.
    :return: ``None``. Figures are shown and saved into ``output_dir``.
    """
    # Ensure the output directory exists.
    output_dir.mkdir(parents=True, exist_ok=True)

    # Extract Fano factor values and drop any missing entries.
    fano_vals = activity_stats[FANO_FACTOR_COL].dropna()

    # Filter to strictly positive Fano factors for logarithmic axes.
    fano_positive = fano_vals[fano_vals > 0]

    # 1. Histogram of Fano factors (log-log scale).
    plot_histogram(
        values=fano_positive,
        title="Fano Factor Distribution",
        xlabel="Fano factor (log)",
        ylabel="Count (log)",
        output_path=output_dir / "fano_factor_distribution_log_log.png",
        bins=sturges_bins(fano_positive),
        log_x=True,
        log_y=True,
        legend_items={"Median": f"{np.median(fano_positive):.3f}", "Mean": f"{np.mean(fano_positive):.3f}"},
    )

    plot_histogram(
        values=fano_positive,
        title="Fano Factor Distribution",
        xlabel="Fano factor",
        ylabel="Count",
        output_path=output_dir / "fano_factor_distribution.png",
        bins=sturges_bins(fano_positive),
        log_x=False,
        log_y=False,
    )

    # 2. Histogram of log10(Fano factor).
    log10_fano = fano_positive.apply(np.log10)
    plot_histogram(
        values=log10_fano,
        title="Log10 Fano Factor Distribution",
        xlabel="Log10 Fano factor",
        ylabel="Count",
        output_path=output_dir / "log10_fano_distribution.png",
        bins=50,
        log_x=False,
        log_y=True,
    )

    # 3. Scatter of Fano factor vs mean weekly activity.
    plt.figure(figsize=FIG_SIZE)
    plt.scatter(activity_stats[MEAN_ACTIVITY_COL], fano_vals, alpha=0.5, color=PLOTS_MAIN_COLOR)
    # Use logarithmic scales because both variables can span several orders of magnitude.
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Mean weekly answers")
    plt.ylabel("Fano factor")
    plt.title("Fano Factor vs Mean Weekly Activity" if window_string == WEEK_WINDOW else "Fano Factor vs Mean Daily Activity")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "fano_vs_mean_activity.png", dpi=DPI)
    plt.show()

    # 4. Scatter of Fano factor vs number of active time windows.
    plt.figure(figsize=FIG_SIZE)
    plt.scatter(activity_stats[ACTIVE_TIME_WINDOWS_COL], fano_vals, alpha=0.5, color=PLOTS_MAIN_COLOR)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of active time windows")
    plt.ylabel("Fano factor")
    plt.title("Fano Factor vs Active Time Windows")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_dir / "fano_vs_active_windows.png", dpi=DPI)
    plt.show()


def plot_stats_window(window: str) -> None:
    """
    Plot Fano statistics for a configured activity-statistics window.

    :param window: Time-window label. ``DAY_WINDOW`` uses the daily CSV; every
        other value preserves the notebook behavior by using the weekly CSV.
    :return: ``None``. Figures are shown and saved under
        ``ANALYSIS_FANO_FACTOR_DIR / window``.
    """
    activity_stats_file = select_daily_exact_else_weekly(
        window,
        D_ACTIVITY_STATS_FILE,
        W_ACTIVITY_STATS_FILE,
    )

    activity_stats = pd.read_csv(activity_stats_file)
    output_dir = ANALYSIS_FANO_FACTOR_DIR / window
    plot_fano_statistics(activity_stats, output_dir, window_string=window)
