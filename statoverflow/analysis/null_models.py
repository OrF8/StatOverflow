"""Reusable null-model comparison analyses for lagged activity covariance."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from tqdm.auto import trange

from statoverflow.config import (
    ANALYSIS_ACTIVITY_MATCHED_DIR,
    ANALYSIS_REWIRED_DIR,
    ANALYSIS_TIME_SHUFFLED_DIR,
    DAY_WINDOW,
    DEFAULT_SEED,
    DEST_COL,
    DPI,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    EDGE_ARGS_DICT,
    FIG_SIZE,
    NON_EDGE_ARGS_DICT,
    NULL_MODEL_REPLICATES,
    NULL_MODEL_REWIRE_SWAP_FRACTION,
    NULL_MODEL_SUBSET_FRACTION,
    SOURCE_COL,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)
from statoverflow.analysis.lagged_covariance import compute_lagged_covariances

SEED: int = DEFAULT_SEED
N_REPLICATES: int = NULL_MODEL_REPLICATES
SUBSET_FRACTION: float = NULL_MODEL_SUBSET_FRACTION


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


def _load_validated_null_model_inputs(
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    replicates: int,
    subset_fraction: float,
) -> tuple[pd.DataFrame, pd.DataFrame, list[tuple[int, int]]]:
    if replicates < 1:
        raise ValueError("replicates must be at least 1")
    if not 0 < subset_fraction <= 1:
        raise ValueError("subset_fraction must be greater than 0 and at most 1")

    activity_matrix = pd.read_csv(activity_matrix_file, index_col=0)
    activity_matrix.index = activity_matrix.index.astype(int)
    static_edges = pd.read_csv(static_edges_file)

    if activity_matrix.shape[0] < 2:
        raise ValueError("null-model analysis requires at least two users")
    if activity_matrix.shape[1] < 2:
        raise ValueError("null-model analysis requires at least two time windows")

    valid_users = set(activity_matrix.index)
    filtered_edges = static_edges[
        static_edges[source_col].isin(valid_users) & static_edges[dest_col].isin(valid_users)
    ].copy()
    edge_pairs = list(zip(filtered_edges[source_col].astype(int), filtered_edges[dest_col].astype(int)))
    if not edge_pairs:
        raise ValueError("no observed edges remain after filtering to activity-matrix users")

    return activity_matrix, filtered_edges, edge_pairs


def sample_non_edge_pair(
    users: list[int],
    edge_set: set[tuple[int, int]],
    rng: Optional[random.Random] = None,
) -> tuple[int, int]:
    """
    Randomly sample one directed non-edge pair.

    :param users: User IDs available in the activity matrix.
    :param edge_set: Existing directed edges that must not be sampled.
    :param rng: Optional Python RNG controlling rejection sampling. When
        omitted, a fresh ``SEED`` generator is used.
    :return: A ``(source, destination)`` pair with different users that is not
        present in ``edge_set``.
    """
    if _count_available_directed_non_edges(users, edge_set) < 1:
        raise ValueError("no directed non-edge is available")

    if rng is None:
        rng = random.Random(SEED)

    total_users = len(users)
    while True:
        u = users[rng.randrange(total_users)]
        v = users[rng.randrange(total_users)]
        if u != v and (u, v) not in edge_set:
            return u, v


def activity_matched_non_edge_pairs(
    edge_pairs: list[tuple[int, int]],
    user_means: pd.Series,
    edge_set: set[tuple[int, int]],
    bins: int = 10,
    max_attempts: int = 100,
    rng: Optional[random.Random] = None,
) -> list[tuple[int, int]]:
    """
    Generate mean-activity-bin-matched non-edge pairs.

    Each user is assigned to a quantile bin based on mean activity. For each
    observed edge, the function tries to sample a unique non-edge whose source
    and destination users come from the corresponding source and destination
    activity bins. If matching fails within ``max_attempts``, it falls back to
    random non-edge sampling.

    :param edge_pairs: Ordered observed directed edge pairs.
    :param user_means: Mean activity by user ID.
    :param edge_set: Existing directed edges to reject.
    :param bins: Number of quantile bins used for activity matching.
    :param max_attempts: Attempts to find a bin-matched pair before fallback.
    :param rng: Optional Python RNG for matching and fallback sampling. When
        omitted, a fresh ``SEED`` generator is used.
    :return: Unique non-edge pairs in the same count and order as
        ``edge_pairs``.
    """
    if not edge_pairs:
        return []

    users = list(user_means.index)
    available_non_edges = _count_available_directed_non_edges(users, edge_set)
    if len(edge_pairs) > available_non_edges:
        raise ValueError(
            f"insufficient directed non-edges available: requested {len(edge_pairs)}, "
            f"available {available_non_edges}"
        )

    if rng is None:
        rng = random.Random(SEED)

    quantile_bins = pd.qcut(
        user_means.rank(method="first"),
        q=bins,
        labels=False,
        duplicates="drop",
    )
    user_bin: dict[int, int] = quantile_bins.to_dict()
    used_pairs: set[tuple[int, int]] = set()
    matched_pairs: list[tuple[int, int]] = []
    users_by_bin: dict[int, list[int]] = defaultdict(list)

    for user, b in user_bin.items():
        users_by_bin[b].append(user)

    for src, dst in edge_pairs:
        src_bin = user_bin.get(src)
        dst_bin = user_bin.get(dst)
        pair_found = False
        if src_bin is not None and dst_bin is not None:
            for _ in range(max_attempts):
                u_candidates = users_by_bin.get(src_bin, [])
                v_candidates = users_by_bin.get(dst_bin, [])
                if not u_candidates or not v_candidates:
                    break
                u = rng.choice(u_candidates)
                v = rng.choice(v_candidates)
                if u != v and (u, v) not in edge_set and (u, v) not in used_pairs:
                    matched_pairs.append((u, v))
                    used_pairs.add((u, v))
                    pair_found = True
                    break
        if not pair_found:
            candidate = sample_non_edge_pair(users, edge_set | used_pairs, rng=rng)
            matched_pairs.append(candidate)
            used_pairs.add(candidate)
    return matched_pairs


def shuffle_activity_matrix(
    activity_matrix: pd.DataFrame,
    rng: Optional[random.Random] = None,
) -> pd.DataFrame:
    """
    Independently shuffle each user's activity values across time windows.

    :param activity_matrix: User-by-time activity matrix.
    :param rng: Optional Python RNG for row-wise shuffling. When omitted, a
        fresh ``SEED`` generator is used.
    :return: New DataFrame with the same index, columns, and shape, with each
        row shuffled independently. The input DataFrame is not modified.
    """
    if rng is None:
        rng = random.Random(SEED)

    shuffled_values = activity_matrix.values.copy()
    for i in range(shuffled_values.shape[0]):
        rng.shuffle(shuffled_values[i])
    return pd.DataFrame(shuffled_values, index=activity_matrix.index, columns=activity_matrix.columns)


def compute_summary_stats(values: np.ndarray) -> dict[str, float]:
    """
    Compute null-model summary statistics for covariance values.

    :param values: Array of lagged covariance values.
    :return: Ordered dictionary-style mapping with mean, median, population
        standard deviation, percentiles, and strictly positive fraction. If no
        non-NaN values remain, every metric is ``NaN``.
    """
    finite_vals = values[~np.isnan(values)]
    if len(finite_vals) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "p75": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "positive_fraction": float("nan"),
        }
    return {
        "mean": float(np.mean(finite_vals)),
        "median": float(np.median(finite_vals)),
        "std": float(np.std(finite_vals)),
        "p75": float(np.percentile(finite_vals, 75)),
        "p90": float(np.percentile(finite_vals, 90)),
        "p95": float(np.percentile(finite_vals, 95)),
        "p99": float(np.percentile(finite_vals, 99)),
        "positive_fraction": float((finite_vals > 0).sum() / len(finite_vals)),
    }


def window_title_suffix(window: str) -> str:
    """
    Return the title suffix for a null-model time window.

    :param window: Lowercase time-window string.
    :return: Daily suffix for ``DAY_WINDOW.lower()`` and weekly suffix for every
        other value.
    """
    return "(daily activity)".title() if window == DAY_WINDOW.lower() else "(weekly activity)".title()


def run_activity_matched_analysis(
    analysis_dir: Path,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    window_string: str,
    bins: int = 10,
    replicates: int = N_REPLICATES,
    subset_fraction: float = SUBSET_FRACTION,
    seed: int = SEED,
) -> None:
    """
    Run the activity-matched non-edge null model and write summaries and plots.

    :param analysis_dir: Root output directory for the activity-matched model.
    :param activity_matrix_file: Activity matrix CSV path.
    :param static_edges_file: Static directed edge CSV path.
    :param source_col: Source-user column in the static edge CSV.
    :param dest_col: Destination-user column in the static edge CSV.
    :param window_string: Lowercase window label used in output paths and plots.
    :param bins: Number of mean-activity quantile bins for matching.
    :param replicates: Number of replicate subsamples to run.
    :param subset_fraction: Fraction of observed edges sampled per replicate.
    :param seed: Base seed. Replicate ``r`` uses local Python and NumPy legacy
        streams seeded with ``seed + r``.
    :return: ``None``. Writes two CSV summaries and two PNG histograms under
        ``analysis_dir / window_string.upper()`` and shows/closes figures.
    """
    if bins < 1:
        raise ValueError("bins must be at least 1")

    activity_matrix, filtered_edges, edge_pairs = _load_validated_null_model_inputs(
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        replicates=replicates,
        subset_fraction=subset_fraction,
    )
    edge_set = set(edge_pairs)
    user_means = activity_matrix.mean(axis=1)
    subset_size = max(1, int(len(edge_pairs) * subset_fraction))

    out_dir = analysis_dir / window_string.upper()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_edge_covs = []
    all_null_covs = []
    replicate_summaries = []

    for r in trange(replicates, desc="Producing replicates for activity matching analysis"):
        py_rng = random.Random(seed + r)
        np_rng = np.random.RandomState(seed + r)

        idxs = np_rng.choice(len(edge_pairs), size=subset_size, replace=False)
        selected_edges = [edge_pairs[i] for i in idxs]  # type: ignore
        edge_covs = compute_lagged_covariances(activity_matrix, selected_edges)  # type: ignore
        null_pairs = activity_matched_non_edge_pairs(selected_edges, user_means, edge_set, bins=bins, rng=py_rng)  # type: ignore
        null_covs = compute_lagged_covariances(activity_matrix, null_pairs)

        all_edge_covs.append(edge_covs)
        all_null_covs.append(null_covs)

        edge_stats = compute_summary_stats(edge_covs)
        null_stats = compute_summary_stats(null_covs)
        replicate_summaries.append({"replicate": r, "edge": edge_stats, "activity_matched_non_edge": null_stats})

    metrics = list(replicate_summaries[0]["edge"].keys()) if replicate_summaries else []
    agg_rows = []

    for metric in metrics:
        edge_vals = [rep["edge"][metric] for rep in replicate_summaries]
        null_vals = [rep["activity_matched_non_edge"][metric] for rep in replicate_summaries]
        p_val = (1 + sum(n >= e for e, n in zip(edge_vals, null_vals))) / (1 + len(edge_vals))
        agg_rows.append(
            {
                "metric": metric,
                "edge_mean": float(np.mean(edge_vals)),
                "null_mean": float(np.mean(null_vals)),
                "p_value_null_greater_equal": float(p_val),
            }
        )
    pd.DataFrame(agg_rows).to_csv(out_dir / "activity_matched_aggregated_summary.csv", index=False)

    rows = []
    for rep in replicate_summaries:
        r = rep["replicate"]
        for typ in ["edge", "activity_matched_non_edge"]:
            for metric in metrics:
                rows.append({"replicate": r, "type": typ, "metric": metric, "value": rep[typ][metric]})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "activity_matched_replicate_summary.csv", index=False)

    concatenated_edges = np.concatenate([vals[~np.isnan(vals)] for vals in all_edge_covs]) if all_edge_covs else np.array([])
    concatenated_nulls = np.concatenate([vals[~np.isnan(vals)] for vals in all_null_covs]) if all_null_covs else np.array([])

    n_bins = int(np.ceil(np.log2(len(concatenated_edges)) + 1)) if len(concatenated_edges) > 0 else 10
    non_edge_args = NON_EDGE_ARGS_DICT.copy()
    non_edge_args["label"] = "Activity-matched non-edges"
    xlabel = fr"Lagged covariance $\mathrm{{Cov}}(X_{{v}}({window_string})\mathrm{{, }}X_{{u}}({window_string}+1))$"

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_nulls) > 0:
        plt.hist(concatenated_nulls, bins=n_bins, **non_edge_args)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(f"Lagged covariance: edges vs activity-matched non-edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "activity_matched_covariance_histogram_linear.png", dpi=DPI)
    plt.show()
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_nulls) > 0:
        plt.hist(concatenated_nulls, bins=n_bins, **non_edge_args)
    plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel("Count (log scale)")
    plt.title(f"Lagged covariance (log y): edges vs activity-matched non-edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "activity_matched_covariance_histogram_log.png", dpi=DPI)
    plt.show()
    plt.close()


def run_rewired_analysis(
    analysis_dir: Path,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    window_string: str,
    replicates: int = N_REPLICATES,
    subset_fraction: float = SUBSET_FRACTION,
    seed: int = SEED,
) -> None:
    """
    Run the degree-preserving rewired-edge null model and write outputs.

    :param analysis_dir: Root output directory for the rewired model.
    :param activity_matrix_file: Activity matrix CSV path.
    :param static_edges_file: Static directed edge CSV path.
    :param source_col: Source-user column in the static edge CSV.
    :param dest_col: Destination-user column in the static edge CSV.
    :param window_string: Lowercase window label used in output paths and plots.
    :param replicates: Number of replicate subsamples to run.
    :param subset_fraction: Fraction of observed edges sampled per replicate.
    :param seed: Base seed for NetworkX rewiring and per-replicate NumPy legacy
        streams.
    :return: ``None``. Writes two CSV summaries and two PNG histograms under
        ``analysis_dir / window_string.upper()`` and shows/closes figures.
    """
    activity_matrix, filtered_edges, edge_pairs = _load_validated_null_model_inputs(
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        replicates=replicates,
        subset_fraction=subset_fraction,
    )

    subset_size = max(1, int(len(edge_pairs) * subset_fraction))

    G_obs = nx.DiGraph()
    G_obs.add_edges_from(edge_pairs)

    nswap = max(1, int(len(edge_pairs) * NULL_MODEL_REWIRE_SWAP_FRACTION))
    max_tries = nswap * 10

    G_rewired = G_obs.copy()
    nx.algorithms.swap.directed_edge_swap(G_rewired, nswap=nswap, max_tries=max_tries, seed=seed)
    rewired_full_edges = list(G_rewired.edges())

    out_dir = analysis_dir / window_string.upper()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_edge_covs = []
    all_rewired_covs = []
    replicate_summaries = []

    for r in trange(replicates, desc="Producing replicates for rewiring analysis"):
        np_rng = np.random.RandomState(seed + r)
        idxs = np_rng.choice(len(edge_pairs), size=subset_size, replace=False)
        selected_edges = [edge_pairs[i] for i in idxs]  # type: ignore
        rewired_selected_edges = [rewired_full_edges[i] for i in idxs]  # type: ignore
        edge_covs = compute_lagged_covariances(activity_matrix, selected_edges)  # type: ignore
        rewired_covs = compute_lagged_covariances(activity_matrix, rewired_selected_edges)  # type: ignore
        all_edge_covs.append(edge_covs)
        all_rewired_covs.append(rewired_covs)
        edge_stats = compute_summary_stats(edge_covs)
        rewired_stats = compute_summary_stats(rewired_covs)
        replicate_summaries.append({"replicate": r, "edge": edge_stats, "rewired_edge": rewired_stats})

    metrics = list(replicate_summaries[0]["edge"].keys()) if replicate_summaries else []
    agg_rows = []
    for metric in metrics:
        edge_vals = [rep["edge"][metric] for rep in replicate_summaries]
        rewired_vals = [rep["rewired_edge"][metric] for rep in replicate_summaries]
        p_val = (1 + sum(n >= e for e, n in zip(edge_vals, rewired_vals))) / (1 + len(edge_vals))
        agg_rows.append(
            {
                "metric": metric,
                "edge_mean": float(np.mean(edge_vals)),
                "rewired_mean": float(np.mean(rewired_vals)),
                "p_value_rewired_greater_equal": float(p_val),
            }
        )
    pd.DataFrame(agg_rows).to_csv(out_dir / "rewired_aggregated_summary.csv", index=False)

    rows = []
    for rep in replicate_summaries:
        r = rep["replicate"]
        for typ in ["edge", "rewired_edge"]:
            for metric in metrics:
                rows.append({"replicate": r, "type": typ, "metric": metric, "value": rep[typ][metric]})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "rewired_replicate_summary.csv", index=False)

    concatenated_edges = np.concatenate([vals[~np.isnan(vals)] for vals in all_edge_covs]) if all_edge_covs else np.array([])
    concatenated_rewired = np.concatenate([vals[~np.isnan(vals)] for vals in all_rewired_covs]) if all_rewired_covs else np.array([])

    n_bins = int(np.ceil(np.log2(len(concatenated_edges)) + 1)) if len(concatenated_edges) > 0 else 10

    non_edge_args = NON_EDGE_ARGS_DICT.copy()
    non_edge_args["label"] = "Rewired edges"
    xlabel = fr"Lagged covariance $\mathrm{{Cov}}(X_{{v}}({window_string})\mathrm{{, }}X_{{u}}({window_string}+1))$"

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_rewired) > 0:
        plt.hist(concatenated_rewired, bins=n_bins, **non_edge_args)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(f"Lagged covariance: edges vs rewired edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "rewired_covariance_histogram_linear.png", dpi=DPI)
    plt.show()
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_rewired) > 0:
        plt.hist(concatenated_rewired, bins=n_bins, **non_edge_args)
    plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel("Count (log scale)")
    plt.title(f"Lagged covariance (log y): edges vs rewired edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "rewired_covariance_histogram_log.png", dpi=DPI)
    plt.show()
    plt.close()


def run_time_shuffled_analysis(
    analysis_dir: Path,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str,
    dest_col: str,
    window_string: str,
    replicates: int = N_REPLICATES,
    subset_fraction: float = SUBSET_FRACTION,
    seed: int = SEED,
) -> None:
    """
    Run the row-wise time-shuffled activity null model and write outputs.

    :param analysis_dir: Root output directory for the time-shuffled model.
    :param activity_matrix_file: Activity matrix CSV path.
    :param static_edges_file: Static directed edge CSV path.
    :param source_col: Source-user column in the static edge CSV.
    :param dest_col: Destination-user column in the static edge CSV.
    :param window_string: Lowercase window label used in output paths and plots.
    :param replicates: Number of replicate subsamples to run.
    :param subset_fraction: Fraction of observed edges sampled per replicate.
    :param seed: Base seed. Replicate ``r`` uses local Python and NumPy legacy
        streams seeded with ``seed + r``.
    :return: ``None``. Writes two CSV summaries and two PNG histograms under
        ``analysis_dir / window_string.upper()`` and shows/closes figures.
    """
    activity_matrix, filtered_edges, edge_pairs = _load_validated_null_model_inputs(
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        replicates=replicates,
        subset_fraction=subset_fraction,
    )
    subset_size = max(1, int(len(edge_pairs) * subset_fraction))

    out_dir = analysis_dir / window_string.upper()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_edge_covs = []
    all_shuffled_covs = []
    replicate_summaries = []

    for r in trange(replicates, desc="Producing replicates for time shuffling analysis"):
        py_rng = random.Random(seed + r)
        np_rng = np.random.RandomState(seed + r)

        idxs = np_rng.choice(len(edge_pairs), size=subset_size, replace=False)
        selected_edges = [edge_pairs[i] for i in idxs]  # type: ignore
        edge_covs = compute_lagged_covariances(activity_matrix, selected_edges)  # type: ignore
        shuffled_matrix = shuffle_activity_matrix(activity_matrix, rng=py_rng)
        shuffled_covs = compute_lagged_covariances(shuffled_matrix, selected_edges)  # type: ignore

        all_edge_covs.append(edge_covs)
        all_shuffled_covs.append(shuffled_covs)

        edge_stats = compute_summary_stats(edge_covs)
        shuffled_stats = compute_summary_stats(shuffled_covs)
        replicate_summaries.append({"replicate": r, "edge": edge_stats, "time_shuffled_edge": shuffled_stats})

    metrics = list(replicate_summaries[0]["edge"].keys()) if replicate_summaries else []
    agg_rows = []

    for metric in metrics:
        edge_vals = [rep["edge"][metric] for rep in replicate_summaries]
        shuffled_vals = [rep["time_shuffled_edge"][metric] for rep in replicate_summaries]
        p_val = (1 + sum(n >= e for e, n in zip(edge_vals, shuffled_vals))) / (1 + len(edge_vals))
        agg_rows.append(
            {
                "metric": metric,
                "edge_mean": float(np.mean(edge_vals)),
                "shuffled_mean": float(np.mean(shuffled_vals)),
                "p_value_shuffled_greater_equal": float(p_val),
            }
        )

    pd.DataFrame(agg_rows).to_csv(out_dir / "time_shuffled_aggregated_summary.csv", index=False)
    rows = []

    for rep in replicate_summaries:
        r = rep["replicate"]
        for typ in ["edge", "time_shuffled_edge"]:
            for metric in metrics:
                rows.append({"replicate": r, "type": typ, "metric": metric, "value": rep[typ][metric]})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "time_shuffled_replicate_summary.csv", index=False)
    concatenated_edges = np.concatenate([vals[~np.isnan(vals)] for vals in all_edge_covs]) if all_edge_covs else np.array([])
    concatenated_shuffled = np.concatenate([vals[~np.isnan(vals)] for vals in all_shuffled_covs]) if all_shuffled_covs else np.array([])

    n_bins = int(np.ceil(np.log2(len(concatenated_edges)) + 1)) if len(concatenated_edges) > 0 else 10
    non_edge_args = NON_EDGE_ARGS_DICT.copy()
    non_edge_args["label"] = "Time-shuffled edges"
    xlabel = rf"Lagged covariance $\mathrm{{Cov}}(X_{{dst}}({window_string}+1), X_{{src}}({window_string}))$"

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_shuffled) > 0:
        plt.hist(concatenated_shuffled, bins=n_bins, **non_edge_args)
    plt.xlabel(xlabel)
    plt.ylabel("Count")
    plt.title(f"Lagged covariance: edges vs time-shuffled edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "time_shuffled_covariance_histogram_linear.png", dpi=DPI)
    plt.show()
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    if len(concatenated_edges) > 0:
        plt.hist(concatenated_edges, bins=n_bins, **EDGE_ARGS_DICT)
    if len(concatenated_shuffled) > 0:
        plt.hist(concatenated_shuffled, bins=n_bins, **non_edge_args)
    plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel("Count (log scale)")
    plt.title(f"Lagged covariance (log y): edges vs time-shuffled edges ".title() + window_title_suffix(window_string))
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_dir / "time_shuffled_covariance_histogram_log.png", dpi=DPI)
    plt.show()
    plt.close()


def run_null_models_analysis_pipeline(
    window_string: str,
    activity_matrix_file: Path,
    static_edges_file: Path,
    source_col: str = SOURCE_COL,
    dest_col: str = DEST_COL,
    seed: int = SEED,
) -> None:
    """
    Run all configured null-model analyses for one time window.

    :param window_string: Lowercase time-window label.
    :param activity_matrix_file: Activity matrix CSV path for the window.
    :param static_edges_file: Static directed edge CSV path for the window.
    :param source_col: Source-user column in the static edge CSV.
    :param dest_col: Destination-user column in the static edge CSV.
    :param seed: Base seed forwarded to all null-model analyses.
    :return: ``None``. Delegates to the activity-matched, rewired, and
        time-shuffled analyses, each of which writes CSV and PNG outputs.
    """
    run_activity_matched_analysis(
        analysis_dir=ANALYSIS_ACTIVITY_MATCHED_DIR,
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        window_string=window_string,
        seed=seed,
    )

    run_rewired_analysis(
        analysis_dir=ANALYSIS_REWIRED_DIR,
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        window_string=window_string,
        seed=seed,
    )

    run_time_shuffled_analysis(
        analysis_dir=ANALYSIS_TIME_SHUFFLED_DIR,
        activity_matrix_file=activity_matrix_file,
        static_edges_file=static_edges_file,
        source_col=source_col,
        dest_col=dest_col,
        window_string=window_string,
        seed=seed,
    )


def run_null_models_pipeline_time_window(window: str, seed: int = SEED) -> None:
    """
    Run the null-model analysis pipeline for a configured time window.

    :param window: Time window to run, using ``DAY_WINDOW`` for daily inputs and
        weekly inputs for every other value.
    :param seed: Base seed forwarded to the configured window pipeline.
    :return: ``None``. Writes outputs through
        :func:`run_null_models_analysis_pipeline`.
    """
    if window == DAY_WINDOW:
        activity_matrix_file = D_ACTIVITY_MATRIX_FILE
        static_edges_file = D_STATIC_EDGES_FILE
    else:  # window == WEEK_WINDOW
        activity_matrix_file = W_ACTIVITY_MATRIX_FILE
        static_edges_file = W_STATIC_EDGES_FILE

    run_null_models_analysis_pipeline(window.lower(), activity_matrix_file, static_edges_file, SOURCE_COL, DEST_COL, seed=seed)
