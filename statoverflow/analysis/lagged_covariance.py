"""Reusable lagged covariance and correlation analysis implementation."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Final, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from statoverflow.config import (
    ANALYSIS_DIR,
    ANALYSIS_LAGGED_COV_DIR,
    DAY_WINDOW,
    DEFAULT_SEED,
    DEST_COL,
    DPI,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    EDGE_ARGS_DICT,
    EDGE_TITLE_PREFIX,
    EDGE_TITLE_PREFIX_CORR,
    FIG_SIZE,
    NON_EDGE_ARGS_DICT,
    NON_EDGE_TITLE_PREFIX,
    NON_EDGE_TITLE_PREFIX_CORR,
    PLOTS_MAIN_COLOR,
    SOURCE_COL,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)

EDGE_VALS_KEY: Final[str] = "edge_vals"
NON_EDGE_VALS_KEY: Final[str] = "non_edge_vals"
N_BINS_KEY: Final[str] = "n_bins"
HIST_X_LBL_KEY: Final[str] = "hist_x_label"
PAIR_MEAN_PRDCT_KEY: Final[str] = "pair_mean_product"
EDGE_COVS_KEY: Final[str] = "edge_covs"
FINITE_MASK_KEY: Final[str] = "finite_mask"


def lagged_covariance(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute the lagged covariance ``Cov(y[t+1], x[t])`` for aligned sequences.

    :param x: Source activity sequence.
    :param y: Destination activity sequence.
    :return: Population mean of the centered product, or ``NaN`` when either
        sequence has fewer than two observations.
    """
    if len(x) < 2 or len(y) < 2:
        return float("nan")
    x0 = x[:-1]
    y1 = y[1:]
    return float(np.mean((x0 - x0.mean()) * (y1 - y1.mean())))


def lagged_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute Pearson correlation between ``x[t]`` and ``y[t+1]``.

    :param x: Source activity sequence.
    :param y: Destination activity sequence.
    :return: Pearson correlation, or ``NaN`` when fewer than two finite aligned
        observations remain or either aligned sequence is constant.
    """
    if len(x) < 2 or len(y) < 2:
        return float("nan")

    x0 = np.asarray(x[:-1], dtype=float)
    y1 = np.asarray(y[1:], dtype=float)

    # Pairwise removal if missing or infinite values are present.
    valid = np.isfinite(x0) & np.isfinite(y1)
    x0 = x0[valid]
    y1 = y1[valid]

    if len(x0) < 2:
        return float("nan")

    # Correlation is undefined when either aligned series is constant.
    if np.isclose(x0.std(), 0) or np.isclose(y1.std(), 0):
        return float("nan")

    return float(np.corrcoef(x0, y1)[0, 1])


def compute_lagged_covariances(
    activity_matrix: pd.DataFrame,
    pairs: list[tuple[int, int]],
) -> np.ndarray:
    """
    Compute lagged covariances for source/destination user pairs.

    :param activity_matrix: User-by-time activity matrix indexed by user ID.
    :param pairs: Ordered ``(source, destination)`` user pairs.
    :return: NumPy array of lagged covariances in the same order as ``pairs``.
        Missing users produce ``NaN`` entries.
    """
    matrix_values = activity_matrix.values
    user_index = {user: idx for idx, user in enumerate(activity_matrix.index)}
    covs = []
    for src, dst in pairs:
        src_idx = user_index.get(src)
        dst_idx = user_index.get(dst)
        if src_idx is None or dst_idx is None:
            covs.append(float("nan"))
            continue
        x = matrix_values[src_idx]
        y = matrix_values[dst_idx]
        covs.append(lagged_covariance(x, y))
    return np.array(covs)


def compute_lagged_correlations(
    activity_matrix: pd.DataFrame,
    pairs: list[tuple[int, int]],
) -> np.ndarray:
    """
    Compute lagged correlations for source/destination user pairs.

    :param activity_matrix: User-by-time activity matrix indexed by user ID.
    :param pairs: Ordered ``(source, destination)`` user pairs.
    :return: NumPy array of lagged correlations in the same order as ``pairs``.
        Missing users produce ``NaN`` entries.
    """
    matrix_values = activity_matrix.to_numpy()
    user_index = {user: idx for idx, user in enumerate(activity_matrix.index)}

    correlations = []

    for src, dst in pairs:
        src_idx = user_index.get(src)
        dst_idx = user_index.get(dst)

        if src_idx is None or dst_idx is None:
            correlations.append(float("nan"))
            continue

        src_activity = matrix_values[src_idx]
        dst_activity = matrix_values[dst_idx]

        correlations.append(lagged_correlation(src_activity, dst_activity))

    return np.asarray(correlations)


def _count_available_directed_non_edges(
    users: list[int],
    edge_set: set[tuple[int, int]],
) -> int:
    unique_users = set(users)
    possible_directed_pairs = len(unique_users) * (len(unique_users) - 1)
    occupied = {
        (src, dst)
        for src, dst in edge_set
        if src in unique_users and dst in unique_users and src != dst
    }
    return possible_directed_pairs - len(occupied)


def sample_non_edge_pairs(
    users: list[int],
    edge_set: set[tuple[int, int]],
    num_pairs: int,
    rng: Optional[random.Random] = None,
) -> list[tuple[int, int]]:
    """
    Randomly sample directed non-edge user pairs.

    :param users: User IDs to sample from.
    :param edge_set: Observed directed edge pairs to reject.
    :param num_pairs: Number of unique non-edge pairs to return.
    :param rng: Optional Python RNG controlling rejection sampling. When
        omitted, a fresh ``DEFAULT_SEED`` generator is used.
    :return: A list of sampled ``(u, v)`` pairs where ``u != v`` and the pair is
        absent from ``edge_set``.
    """
    if num_pairs < 0:
        raise ValueError("num_pairs must be non-negative")
    if num_pairs == 0:
        return []
    available_non_edges = _count_available_directed_non_edges(users, edge_set)
    if num_pairs > available_non_edges:
        raise ValueError(
            f"insufficient directed non-edges available: requested {num_pairs}, "
            f"available {available_non_edges}"
        )

    if rng is None:
        rng = random.Random(DEFAULT_SEED)

    sampled = set()
    total_users = len(users)
    while len(sampled) < num_pairs:
        u = users[rng.randrange(total_users)]
        v = users[rng.randrange(total_users)]
        if u == v or (u, v) in edge_set:
            continue
        sampled.add((u, v))
    return list(sampled)


def run_lagged_covariance_analysis(
    analysis_root: Path,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    rng: Optional[random.Random] = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], pd.DataFrame]:
    """
    Run the lagged covariance analysis and save CSV outputs.

    :param analysis_root: Root analysis directory.
    :param activity_matrix_file: Path to the preprocessed activity matrix CSV.
    :param static_edges_file: Path to the static edges CSV.
    :param source_col: Column name for edge source user IDs.
    :param dest_col: Column name for edge destination user IDs.
    :param rng: Optional Python RNG for non-edge sampling. When omitted, a
        fresh ``DEFAULT_SEED`` generator is used.
    :return: Tuple of edge covariance array, sampled non-edge covariance array,
        retained edge pairs, and the loaded activity matrix.
    """
    if rng is None:
        rng = random.Random(DEFAULT_SEED)

    # Load preprocessed data.
    activity_matrix = pd.read_csv(activity_matrix_file, index_col=0)
    activity_matrix.index = activity_matrix.index.astype(int)
    static_edges = pd.read_csv(static_edges_file)

    if activity_matrix.shape[0] < 2:
        raise ValueError("lagged covariance analysis requires at least two users")
    if activity_matrix.shape[1] < 2:
        raise ValueError("lagged covariance analysis requires at least two time windows")

    # Filter edges to users present in the activity matrix.
    valid_users = set(activity_matrix.index)
    filtered_edges = static_edges[
        static_edges[source_col].isin(valid_users) & static_edges[dest_col].isin(valid_users)
    ].copy()

    # Build edge list and compute lagged covariances.
    edge_pairs = list(
        zip(filtered_edges[source_col].astype(int), filtered_edges[dest_col].astype(int))
    )
    if not edge_pairs:
        raise ValueError("no observed edges remain after filtering to activity-matrix users")
    edge_covs = compute_lagged_covariances(activity_matrix, edge_pairs)

    # Sample non-edge baseline.
    edge_set = set(edge_pairs)
    all_users = list(valid_users)
    non_edge_pairs = sample_non_edge_pairs(all_users, edge_set, len(edge_pairs), rng=rng)
    non_edge_covs = compute_lagged_covariances(activity_matrix, non_edge_pairs)

    # Ensure the analysis output directory exists.
    analysis_root.mkdir(parents=True, exist_ok=True)

    # Save results.
    results = pd.DataFrame(
        {
            "type": ["edge"] * len(edge_covs) + ["non_edge"] * len(non_edge_covs),
            "covariance": np.concatenate([edge_covs, non_edge_covs]),
        }
    )
    results.to_csv(analysis_root / "lagged_covariances.csv", index=False)

    # Summary statistics.
    summary = results.groupby("type")["covariance"].agg(["mean", "median", "std", "min", "max", "count"])
    summary.to_csv(analysis_root / "lagged_covariance_summary.csv")

    return edge_covs, non_edge_covs, edge_pairs, activity_matrix


def run_lagged_correlation_analysis(
    analysis_root: Path,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    rng: Optional[random.Random] = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]], pd.DataFrame]:
    """
    Run the lagged correlation analysis and save CSV outputs.

    :param analysis_root: Root analysis directory.
    :param activity_matrix_file: Path to the preprocessed activity matrix CSV.
    :param static_edges_file: Path to the static edges CSV.
    :param source_col: Column name for edge source user IDs.
    :param dest_col: Column name for edge destination user IDs.
    :param rng: Optional Python RNG for non-edge sampling. When omitted, a
        fresh ``DEFAULT_SEED`` generator is used.
    :return: Tuple of edge correlation array, sampled non-edge correlation array,
        retained edge pairs, and the loaded activity matrix.
    """
    if rng is None:
        rng = random.Random(DEFAULT_SEED)

    # Load preprocessed data.
    activity_matrix = pd.read_csv(activity_matrix_file, index_col=0)
    activity_matrix.index = activity_matrix.index.astype(int)
    static_edges = pd.read_csv(static_edges_file)

    if activity_matrix.shape[0] < 2:
        raise ValueError("lagged correlation analysis requires at least two users")
    if activity_matrix.shape[1] < 3:
        raise ValueError("lagged correlation analysis requires at least three time windows")

    # Filter edges to users present in the activity matrix.
    valid_users = set(activity_matrix.index)
    filtered_edges = static_edges[
        static_edges[source_col].isin(valid_users) & static_edges[dest_col].isin(valid_users)
    ].copy()

    # Build edge list and compute lagged covariances.
    edge_pairs = list(
        zip(filtered_edges[source_col].astype(int), filtered_edges[dest_col].astype(int))
    )
    if not edge_pairs:
        raise ValueError("no observed edges remain after filtering to activity-matrix users")
    edge_corrs = compute_lagged_correlations(activity_matrix, edge_pairs)

    # Sample non-edge baseline.
    edge_set = set(edge_pairs)
    all_users = list(valid_users)
    non_edge_pairs = sample_non_edge_pairs(all_users, edge_set, len(edge_pairs), rng=rng)
    non_edge_corrs = compute_lagged_correlations(activity_matrix, non_edge_pairs)

    # Ensure the analysis output directory exists.
    analysis_root.mkdir(parents=True, exist_ok=True)

    # Save results.
    results = pd.DataFrame(
        {
            "type": ["edge"] * len(edge_corrs) + ["non_edge"] * len(non_edge_corrs),
            "correlation": np.concatenate([edge_corrs, non_edge_corrs]),
        }
    )
    results.to_csv(analysis_root / "lagged_correlations.csv", index=False)

    # Summary statistics.
    summary = results.groupby("type")["correlation"].agg(["mean", "median", "std", "min", "max", "count"])
    summary.to_csv(analysis_root / "lagged_correlation_summary.csv")

    return edge_corrs, non_edge_corrs, edge_pairs, activity_matrix


def window_title_suffix(window: str) -> str:
    """
    Return the notebook title suffix for a time window string.

    :param window: Lowercase time-window string.
    :return: Daily suffix for ``DAY_WINDOW.lower()`` and weekly suffix otherwise.
    """
    return " - daily activity".title() if window == DAY_WINDOW.lower() else " - weekly activity".title()


def plot_histogram(
    edge_vals: np.ndarray,
    non_edge_vals: np.ndarray,
    n_bins: int,
    edge_args: dict[str, Any],
    non_edge_args: dict[str, Any],
    hist_x_label: str,
    title: str,
    save_path: Path,
    y_log: bool = False,
    common_bins: Optional[np.ndarray] = None,
) -> None:
    """
    Plot edge and non-edge lagged statistic histograms.

    :param edge_vals: Values for observed edges.
    :param non_edge_vals: Values for sampled non-edges.
    :param n_bins: Number of histogram bins to use when ``common_bins`` is not supplied.
    :param edge_args: Keyword arguments forwarded to the edge histogram.
    :param non_edge_args: Keyword arguments forwarded to the non-edge histogram.
    :param hist_x_label: X-axis label.
    :param title: Figure title.
    :param save_path: PNG path to write.
    :param y_log: Whether to use a logarithmic y-axis.
    :param common_bins: Optional explicit shared bin edges.
    :return: ``None``. The figure is saved and shown.
    """
    plt.figure(figsize=FIG_SIZE)

    if common_bins is None:
        combined = np.concatenate([edge_vals, non_edge_vals])
        finite_combined = combined[np.isfinite(combined)]
        if len(finite_combined) == 0:
            raise ValueError("histogram input contains no finite values")
        common_bins = np.linspace(finite_combined.min(), finite_combined.max(), n_bins + 1)

    plt.hist(edge_vals, bins=common_bins, **edge_args)  # type: ignore[arg-type]
    plt.hist(non_edge_vals, bins=common_bins, **non_edge_args)  # type: ignore[arg-type]
    if y_log:
        plt.yscale("log")
    plt.xlabel(hist_x_label)
    plt.ylabel("Count (log scale)" if y_log else "Count")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI)
    plt.show()


def plot_scatter(
    pair_mean_product: np.ndarray,
    edge_covs: np.ndarray,
    finite_mask: np.ndarray,
    save_path: Path,
) -> None:
    """
    Plot edge lagged covariance against product of source/destination means.

    :param pair_mean_product: Product of mean activities for each edge pair.
    :param edge_covs: Lagged covariance values for edge pairs.
    :param finite_mask: Boolean mask selecting finite covariance values.
    :param save_path: PNG path to write.
    :return: ``None``. The figure is saved and shown.
    """
    plt.figure(figsize=FIG_SIZE)
    plt.scatter(pair_mean_product[finite_mask], edge_covs[finite_mask], alpha=0.4, color=PLOTS_MAIN_COLOR)
    plt.xscale("log")
    plt.xlabel("Product of mean activities (src × dst)")
    plt.ylabel("Lagged covariance (edge)")
    plt.title("Edge lagged covariance vs product of mean activities".title())
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=DPI)
    plt.show()


def run_analysis_pipeline(
    analysis_root: Path = ANALYSIS_DIR / WEEK_WINDOW,
    activity_matrix_file: Path = W_ACTIVITY_MATRIX_FILE,
    static_edges_file: Path = W_STATIC_EDGES_FILE,
    source_col: str = SOURCE_COL,
    dest_col: str = DEST_COL,
    window_string: str = WEEK_WINDOW.lower(),
    rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """
    Run lagged covariance analysis, write summary outputs, and create plots.

    :param analysis_root: Root directory for analysis outputs.
    :param activity_matrix_file: Path to the preprocessed activity matrix CSV.
    :param static_edges_file: Path to the static edges CSV.
    :param source_col: Column name for source user IDs in the edge list.
    :param dest_col: Column name for destination user IDs in the edge list.
    :param window_string: Lowercase time-window string for labels.
    :param rng: Optional Python RNG for non-edge sampling. When omitted, a
        fresh ``DEFAULT_SEED`` generator is used. Supplying the same generator
        across calls intentionally continues one deterministic stream.
    :return: Dictionary of notebook output values, including edge/non-edge plot
        values, bin count, histogram label, mean-activity products, edge
        covariances, and finite mask.
    """
    if rng is None:
        rng = random.Random(DEFAULT_SEED)

    edge_covs, non_edge_covs, edge_pairs, activity_matrix = run_lagged_covariance_analysis(
        analysis_root,
        activity_matrix_file,
        static_edges_file,
        source_col,
        dest_col,
        rng=rng,
    )

    # Drop NaN values for plotting.
    edge_vals = edge_covs[~np.isnan(edge_covs)]
    non_edge_vals = non_edge_covs[~np.isnan(non_edge_covs)]

    if len(edge_vals[np.isfinite(edge_vals)]) == 0:
        raise ValueError("no finite edge covariance values are available for plotting")

    # Compute number of bins using Sturges' rule.
    n_bins = int(np.ceil(np.log2(len(edge_vals)) + 1))

    hist_x_label = (
        fr"Lagged covariance $\mathrm{{Cov}}(X_{{v}}({window_string})"
        fr"\mathrm{{, }}X_{{u}}({window_string}+1))$"
    )

    # Histogram on linear scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=EDGE_TITLE_PREFIX + window_title_suffix(window_string),
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_covariance_histogram_linear.png",
    )

    # Histogram on log y-scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=NON_EDGE_TITLE_PREFIX + window_title_suffix(window_string) + " (log y-axis)",
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_covariance_histogram_log.png",
        y_log=True,
    )

    # Scatter plot of edge covariance vs product of mean activities.
    mean_activity = activity_matrix.mean(axis=1)
    src_means = np.array([mean_activity[src] for src, _ in edge_pairs])  # type: ignore[index]
    dst_means = np.array([mean_activity[dst] for _, dst in edge_pairs])  # type: ignore[index]
    pair_mean_product = src_means * dst_means
    finite_mask = ~np.isnan(edge_covs)

    plot_scatter(
        pair_mean_product=pair_mean_product,
        edge_covs=edge_covs,
        finite_mask=finite_mask,
        save_path=analysis_root / "edge_covariance_vs_mean_product.png",
    )

    return {
        EDGE_VALS_KEY: edge_vals,
        NON_EDGE_VALS_KEY: non_edge_vals,
        N_BINS_KEY: n_bins,
        HIST_X_LBL_KEY: hist_x_label,
        PAIR_MEAN_PRDCT_KEY: pair_mean_product,
        EDGE_COVS_KEY: edge_covs,
        FINITE_MASK_KEY: finite_mask,
    }


def run_analysis_pipeline_corr(
    analysis_root: Path = ANALYSIS_DIR / WEEK_WINDOW,
    activity_matrix_file: Path = W_ACTIVITY_MATRIX_FILE,
    static_edges_file: Path = W_STATIC_EDGES_FILE,
    source_col: str = SOURCE_COL,
    dest_col: str = DEST_COL,
    window_string: str = WEEK_WINDOW.lower(),
    rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """
    Run lagged correlation analysis, write summary outputs, and create histograms.

    :param analysis_root: Root directory for analysis outputs.
    :param activity_matrix_file: Path to the preprocessed activity matrix CSV.
    :param static_edges_file: Path to the static edges CSV.
    :param source_col: Column name for source user IDs in the edge list.
    :param dest_col: Column name for destination user IDs in the edge list.
    :param window_string: Lowercase time-window string for labels.
    :param rng: Optional Python RNG for non-edge sampling. When omitted, a
        fresh ``DEFAULT_SEED`` generator is used. Supplying the same generator
        across calls intentionally continues one deterministic stream.
    :return: Dictionary of notebook output values. The correlation array is
        intentionally stored under ``EDGE_COVS_KEY`` to preserve notebook behavior.
    """
    if rng is None:
        rng = random.Random(DEFAULT_SEED)

    edge_covs, non_edge_covs, edge_pairs, activity_matrix = run_lagged_correlation_analysis(
        analysis_root,
        activity_matrix_file,
        static_edges_file,
        source_col,
        dest_col,
        rng=rng,
    )

    # Preserve currently unused locals from the notebook implementation.
    _ = edge_pairs, activity_matrix

    # Drop NaN values for plotting.
    edge_vals = edge_covs[~np.isnan(edge_covs)]
    non_edge_vals = non_edge_covs[~np.isnan(non_edge_covs)]

    if len(edge_vals[np.isfinite(edge_vals)]) == 0:
        raise ValueError("no finite edge correlation values are available for plotting")

    # Compute number of bins using Sturges' rule.
    n_bins = int(np.ceil(np.log2(len(edge_vals)) + 1))

    hist_x_label = (
        fr"Lagged correlation $\mathrm{{Corr}}(X_{{v}}({window_string})"
        fr"\mathrm{{, }}X_{{u}}({window_string}+1))$"
    )
    common_bins = np.linspace(-1, 1, n_bins + 1)

    # Histogram on linear scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=EDGE_TITLE_PREFIX_CORR + window_title_suffix(window_string),
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_correlation_histogram_linear.png",
        common_bins=common_bins,
    )

    # Histogram on log y-scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=NON_EDGE_TITLE_PREFIX_CORR + window_title_suffix(window_string) + " (log y-axis)",
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_correlation_histogram_log.png",
        y_log=True,
        common_bins=common_bins,
    )

    # The notebook's correlation scatter plot remains intentionally inactive.

    return {
        EDGE_VALS_KEY: edge_vals,
        NON_EDGE_VALS_KEY: non_edge_vals,
        N_BINS_KEY: n_bins,
        HIST_X_LBL_KEY: hist_x_label,
        EDGE_COVS_KEY: edge_covs,
    }


def run_pipeline_time_window(
    window: str,
    is_corr: bool = False,
    rng: Optional[random.Random] = None,
) -> dict[str, Any]:
    """
    Run the lagged analysis pipeline for a configured time window.

    :param window: Time window to run, using ``DAY_WINDOW`` for daily and any
        other value for weekly behavior.
    :param is_corr: Whether to run the correlation analysis instead of covariance.
    :param rng: Optional Python RNG for non-edge sampling. When omitted, the
        selected pipeline creates a fresh ``DEFAULT_SEED`` generator. Supplying
        the same generator across calls intentionally continues one deterministic
        stream.
    :return: Dictionary returned by the selected pipeline.
    """
    if window == DAY_WINDOW:
        activity_matrix_file = D_ACTIVITY_MATRIX_FILE
        static_edges_file = D_STATIC_EDGES_FILE
    else:  # window == WEEK_WINDOW
        activity_matrix_file = W_ACTIVITY_MATRIX_FILE
        static_edges_file = W_STATIC_EDGES_FILE

    return (
        run_analysis_pipeline(
            analysis_root=ANALYSIS_LAGGED_COV_DIR / window,
            activity_matrix_file=activity_matrix_file,
            static_edges_file=static_edges_file,
            window_string=window.lower(),
            rng=rng,
        )
        if is_corr is False
        else run_analysis_pipeline_corr(
            analysis_root=ANALYSIS_LAGGED_COV_DIR / window,
            activity_matrix_file=activity_matrix_file,
            static_edges_file=static_edges_file,
            window_string=window.lower(),
            rng=rng,
        )
    )


def rerun_plots(
    edge_vals: np.ndarray,
    non_edge_vals: np.ndarray,
    n_bins: int,
    window_string: str,
    hist_x_label: str,
    analysis_root: Path,
    pair_mean_product: np.ndarray,
    edge_covs: np.ndarray,
    finite_mask: np.ndarray,
) -> None:
    """
    Regenerate covariance plots from previously computed notebook values.

    :param edge_vals: Finite edge covariance values for histograms.
    :param non_edge_vals: Finite non-edge covariance values for histograms.
    :param n_bins: Number of histogram bins.
    :param window_string: Lowercase time-window string for titles.
    :param hist_x_label: Histogram x-axis label.
    :param analysis_root: Output directory for regenerated plots.
    :param pair_mean_product: Product of mean activities for edge pairs.
    :param edge_covs: Full edge covariance array.
    :param finite_mask: Boolean mask selecting finite edge covariances.
    :return: ``None``. The figures are saved and shown.
    """
    # Histogram on linear scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=EDGE_TITLE_PREFIX + window_title_suffix(window_string),
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_covariance_histogram_linear.png",
    )

    # Histogram on log y-scale.
    plot_histogram(
        edge_vals=edge_vals,
        non_edge_vals=non_edge_vals,
        n_bins=n_bins,
        edge_args=EDGE_ARGS_DICT,
        non_edge_args=NON_EDGE_ARGS_DICT,
        title=NON_EDGE_TITLE_PREFIX + window_title_suffix(window_string) + " (log y-axis)",
        hist_x_label=hist_x_label,
        save_path=analysis_root / "lagged_covariance_histogram_log.png",
        y_log=True,
    )

    # Scatter plot of edge covariance vs product of mean activities.
    plot_scatter(
        pair_mean_product=pair_mean_product,
        edge_covs=edge_covs,
        finite_mask=finite_mask,
        save_path=analysis_root / "edge_covariance_vs_mean_product.png",
    )
