"""Shared loading and time-window selection helpers for analysis workflows."""

from pathlib import Path
from typing import TypeVar

import pandas as pd

from statoverflow.config import DAY_WINDOW, WEEK_WINDOW

T = TypeVar("T")


def select_daily_exact_else_weekly(
    window: str,
    daily_value: T,
    weekly_value: T,
) -> T:
    """Return ``daily_value`` only for an exact ``DAY_WINDOW`` match.

    Every other value selects ``weekly_value``. Unsupported values are
    intentionally not rejected.
    """
    return daily_value if window == DAY_WINDOW else weekly_value


def select_weekly_exact_else_daily(
    window: str,
    weekly_value: T,
    daily_value: T,
) -> T:
    """Return ``weekly_value`` only for an exact ``WEEK_WINDOW`` match.

    Every other value selects ``daily_value``. Unsupported values are
    intentionally not rejected.
    """
    return weekly_value if window == WEEK_WINDOW else daily_value


def load_directed_activity_inputs(
    activity_matrix_file: Path,
    static_edges_file: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load directed activity-analysis CSV inputs without validation.

    :param activity_matrix_file: Path to the activity matrix CSV, read with
        ``index_col=0``.
    :param static_edges_file: Path to the static directed edge CSV.
    :return: The loaded activity matrix and static edge DataFrame. Only the
        activity matrix index is cast to ``int``; no validation, filtering,
        deduplication, sorting, or schema changes are performed.
    """
    activity_matrix = pd.read_csv(activity_matrix_file, index_col=0)
    activity_matrix.index = activity_matrix.index.astype(int)
    static_edges = pd.read_csv(static_edges_file)
    return activity_matrix, static_edges


def filter_directed_edges_to_activity_users(
    activity_matrix: pd.DataFrame,
    static_edges: pd.DataFrame,
    source_col: str,
    dest_col: str,
) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """Filter directed edges to users present in an activity matrix.

    :param activity_matrix: User-by-time activity matrix whose index defines the
        valid user set.
    :param static_edges: Static directed edge DataFrame to filter.
    :param source_col: Column containing source user IDs.
    :param dest_col: Column containing destination user IDs.
    :return: A copied filtered edge DataFrame and ordered ``(source,
        destination)`` pairs. Filtering preserves row order, duplicate edges,
        self-loops, extra columns, and the original filtered DataFrame index;
        no validation, deduplication, sorting, or index reset is performed.
    """
    valid_users = set(activity_matrix.index)
    filtered_edges = static_edges[
        static_edges[source_col].isin(valid_users) & static_edges[dest_col].isin(valid_users)
    ].copy()
    edge_pairs = list(
        zip(
            filtered_edges[source_col].astype(int),
            filtered_edges[dest_col].astype(int),
        )
    )
    return filtered_edges, edge_pairs
