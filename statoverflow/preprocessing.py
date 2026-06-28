"""Reusable preprocessing implementation for the Stack Overflow edge list."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from IPython.display import display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from statoverflow.config import (
    ACTIVE_TIME_WINDOWS_COL,
    ACTIVITY_COL,
    COLUMN_NAMES,
    DATA_FILE,
    DATA_FILE_SEP,
    DATE_TIME_COL,
    DAY_WINDOW,
    DEST_COL,
    DPI,
    D_MIN_ACTIVE_WINDOWS,
    D_MIN_ACTIVITY,
    EDGE_RETENTION_FRACTION_COL,
    FANO_FACTOR_COL,
    FIG_SIZE,
    MEAN_ACTIVITY_COL,
    MIN_ACTIVE_WINDOWS_COL,
    MIN_ACTIVE_WINDOW_VALUES,
    MIN_TOTAL_ACTIVITY_COL,
    NUM_STATIC_EDGES_COL,
    NUM_TEMPORAL_EDGES_COL,
    NUM_USERS_COL,
    PREPROCESSING_RES_DIR,
    SOURCE_COL,
    THRESHOLDS,
    TIME_WINDOW_COL,
    TIMESTAMP_COL,
    TOTAL_ACTIVITY_COL,
    USER_COL,
    VAR_ACTIVITY_COL,
    WEEK_WINDOW,
    W_MIN_ACTIVE_WINDOWS,
    W_MIN_ACTIVITY,
)
from statoverflow.analysis.common import select_daily_exact_else_weekly


def load_stackoverflow_edges(file_path: Path = DATA_FILE) -> pd.DataFrame:
    """
    Load the SNAP Stack Overflow temporal edge list.

    :param file_path: Path to the compressed or uncompressed SNAP edge-list file.
    :return: DataFrame with columns ['src', 'dst', 'timestamp'].
    """
    return pd.read_csv(
        file_path,
        sep=DATA_FILE_SEP,
        names=COLUMN_NAMES,
        compression="gzip",
    )


def add_datetime_column(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Add a datetime column converted from the Unix timestamp column.

    :param edges: DataFrame with a 'timestamp' column containing Unix timestamps in seconds.
    :return: Copy of the input DataFrame with an added 'datetime' column.
    """
    edges = edges.copy()
    edges[DATE_TIME_COL] = pd.to_datetime(edges[TIMESTAMP_COL], unit="s")
    return edges


def add_time_window_column(
    edges: pd.DataFrame,
    window: str,
    start_time: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """
    Add a discrete time-window column to the temporal edge list.

    :param edges: DataFrame with a 'datetime' column.
    :param window: Pandas-compatible time window string, such as 'D', 'W', or 'M'.
    :param start_time: Optional reference time for indexing windows. If None, the minimum datetime is used.
    :return: Copy of the input DataFrame with an added 'time_window' column.
    """
    edges = edges.copy()

    if start_time is None:
        start_time = edges[DATE_TIME_COL].min()

    if window == DAY_WINDOW:
        window_delta = pd.Timedelta(days=1)
    elif window == WEEK_WINDOW:
        window_delta = pd.Timedelta(weeks=1)
    else:
        window_delta = pd.to_timedelta(window)

    edges[TIME_WINDOW_COL] = ((edges[DATE_TIME_COL] - start_time) / window_delta).astype(int)
    return edges


def compute_user_total_activity(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the total number of answers written by each source user.

    :param edges: DataFrame with a 'src' column.
    :return: DataFrame with columns ['user', 'total_activity'].
    """
    edges = edges.copy()

    user_activity = edges.groupby(SOURCE_COL).size().reset_index(name=TOTAL_ACTIVITY_COL)

    user_activity.rename(columns={SOURCE_COL: USER_COL}, inplace=True)  # type: ignore

    return user_activity  # type: ignore


def build_user_metadata(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Build a per-user metadata table summarizing activity over time.

    :param edges: DataFrame with columns ['src', 'time_window'].
    :return: DataFrame with columns ['user', 'total_activity', 'active_time_windows'].
    """
    edges = edges.copy()

    user_metadata = edges.groupby(SOURCE_COL).agg(
        total_activity=(SOURCE_COL, "size"),
        active_time_windows=(TIME_WINDOW_COL, "nunique"),
    ).reset_index()

    user_metadata.rename(columns={SOURCE_COL: USER_COL}, inplace=True)

    return user_metadata


def get_active_users(
    edges: pd.DataFrame,
    min_total_activity: int,
    min_active_windows: Optional[int] = None,
) -> pd.Series:
    """
    Get users with sufficient answer-writing activity.

    :param edges: DataFrame with columns ['src', 'dst', 'time_window'].
    :param min_total_activity: Minimum total number of answers required for a user to be retained.
    :param min_active_windows: Optional minimum number of active time windows required.
    :return: Series containing the user IDs that passed the activity filter.
    """
    user_metadata = build_user_metadata(edges)

    active_users_mask = user_metadata[TOTAL_ACTIVITY_COL] >= min_total_activity

    if min_active_windows is not None:
        active_users_mask &= user_metadata[ACTIVE_TIME_WINDOWS_COL] >= min_active_windows

    return user_metadata.loc[active_users_mask, USER_COL]


def filter_edges_to_active_sources(edges: pd.DataFrame, active_users: pd.Series) -> pd.DataFrame:
    """
    Filter the edge list to edges whose source user is active.

    :param edges: DataFrame with a 'src' column.
    :param active_users: Series containing active source-user IDs.
    :return: Filtered DataFrame containing only edges whose source user is active.
    """
    return edges[edges[SOURCE_COL].isin(active_users)].copy()


def aggregate_activity_long(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate temporal edges into user-by-time activity counts in long format.

    :param edges: DataFrame with columns ['src', 'time_window'].
    :return: DataFrame with columns ['user', 'time_window', 'activity'].
    """
    edges = edges.copy()

    activity_long = edges.groupby([SOURCE_COL, TIME_WINDOW_COL]).size().reset_index(name=ACTIVITY_COL)
    activity_long.rename(columns={SOURCE_COL: USER_COL}, inplace=True)  # type: ignore

    return activity_long  # type: ignore


def build_activity_matrix(
    activity_long: pd.DataFrame,
    all_time_windows: Optional[Sequence[int]] = None,
    fill_missing: bool = True,
) -> pd.DataFrame:
    """
    Convert long-format activity data into a user-by-time activity matrix.

    :param activity_long: DataFrame with columns ['user', 'time_window', 'activity'].
    :param all_time_windows: Optional full sequence of time-window indices to include as columns.
    :param fill_missing: If True, missing user-window entries are filled with zero.
    :return: Activity matrix as a DataFrame indexed by user.
    """
    if activity_long.empty and all_time_windows is None:
        raise ValueError("empty activity data requires explicit time windows")

    activity_matrix = activity_long.pivot(
        index=USER_COL,
        columns=TIME_WINDOW_COL,
        values=ACTIVITY_COL,
    )

    if all_time_windows is None:
        all_time_windows = range(
            int(activity_long[TIME_WINDOW_COL].min()),
            int(activity_long[TIME_WINDOW_COL].max()) + 1,
        )

    activity_matrix = activity_matrix.reindex(columns=all_time_windows)

    if fill_missing:
        activity_matrix = activity_matrix.fillna(0)

    activity_matrix = activity_matrix.sort_index(axis=0).sort_index(axis=1)
    activity_matrix.index.name = USER_COL

    return activity_matrix


def compute_activity_statistics(activity_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Compute basic fluctuation statistics for each user.

    :param activity_matrix: User-by-time activity matrix.
    :return: DataFrame with per-user activity statistics and Fano factors.
    """
    activity_matrix = activity_matrix.copy()
    stats = pd.DataFrame({
        USER_COL: activity_matrix.index,
        MEAN_ACTIVITY_COL: activity_matrix.mean(axis=1),
        VAR_ACTIVITY_COL: activity_matrix.var(axis=1, ddof=0),
        TOTAL_ACTIVITY_COL: activity_matrix.sum(axis=1),
        ACTIVE_TIME_WINDOWS_COL: (activity_matrix > 0).sum(axis=1),
    })
    stats[FANO_FACTOR_COL] = stats[VAR_ACTIVITY_COL] / stats[MEAN_ACTIVITY_COL].replace(0, np.nan)
    return stats


def build_static_interaction_graph_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Build a static directed interaction edge list from the temporal edge list.

    :param edges: DataFrame with columns ['src', 'dst'].
    :return: DataFrame with unique directed edges ['src', 'dst'].
    """
    return edges[[SOURCE_COL, DEST_COL]].drop_duplicates().reset_index(drop=True)


def compute_threshold_diagnostics(
    edges: pd.DataFrame,
    thresholds: Sequence[int],
    min_active_windows_values: Optional[Sequence[Optional[int]]] = None,
) -> pd.DataFrame:
    """
    Compute preprocessing diagnostics for multiple active-user thresholds.

    :param edges: DataFrame with columns ['src', 'dst', 'time_window'].
    :param thresholds: Candidate minimum-total-activity thresholds to evaluate.
    :param min_active_windows_values: Optional candidate minimum-active-window thresholds.
    :return: DataFrame summarizing diagnostics for each threshold combination.
    """
    diagnostics = []
    active_window_options: Sequence[Optional[int]]

    if min_active_windows_values is None:
        active_window_options = [None]
    else:
        active_window_options = list(min_active_windows_values)

    total_edges = len(edges)
    if total_edges == 0:
        raise ValueError("empty edge data cannot be used for threshold diagnostics")

    for threshold in tqdm(thresholds, desc="Thresholds"):
        for min_active_windows in tqdm(active_window_options, desc=f"min_active_windows for {threshold}"):
            active_users = get_active_users(
                edges=edges,
                min_total_activity=threshold,
                min_active_windows=min_active_windows,
            )
            filtered_edges = filter_edges_to_active_sources(edges, active_users)
            static_edges = build_static_interaction_graph_edges(filtered_edges)

            diagnostics.append({
                MIN_TOTAL_ACTIVITY_COL: threshold,
                MIN_ACTIVE_WINDOWS_COL: min_active_windows,
                NUM_USERS_COL: len(active_users),
                NUM_TEMPORAL_EDGES_COL: len(filtered_edges),
                NUM_STATIC_EDGES_COL: len(static_edges),
                EDGE_RETENTION_FRACTION_COL: len(filtered_edges) / total_edges,
            })

    return pd.DataFrame(diagnostics)


def save_dataframe(df: pd.DataFrame, output_path: Path, save_index: bool = False) -> None:
    """
    Save a DataFrame to disk.

    :param df: DataFrame to save.
    :param output_path: Destination file path.
    :param save_index: Whether to save the DataFrame index.
    :return: None.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=save_index)


def plot_threshold_diagnostic(
    diagnostics: pd.DataFrame,
    y_col: str,
    output_path: Optional[Path] = None,
    title: Optional[str] = None,
) -> None:
    """
    Plot a threshold diagnostic as a function of the minimum total activity threshold.

    :param diagnostics: DataFrame returned by compute_threshold_diagnostics.
    :param y_col: Name of the diagnostic column to plot on the y-axis.
    :param output_path: Optional path for saving the figure. If None, the figure is only shown.
    :param title: Optional plot title. If None, a default title is generated.
    :return: None.
    """
    plt.figure(figsize=FIG_SIZE)

    if MIN_ACTIVE_WINDOWS_COL in diagnostics.columns:
        for min_active_windows, group in diagnostics.groupby(MIN_ACTIVE_WINDOWS_COL, dropna=False):
            group = group.sort_values(MIN_TOTAL_ACTIVITY_COL)

            label = "no active window filter" if pd.isna(min_active_windows) else f"min active windows = {int(min_active_windows)}"  # type: ignore

            plt.plot(group[MIN_TOTAL_ACTIVITY_COL], group[y_col], marker="o", label=label)
    else:
        diagnostics = diagnostics.sort_values(MIN_TOTAL_ACTIVITY_COL)
        plt.plot(diagnostics[MIN_TOTAL_ACTIVITY_COL], diagnostics[y_col], marker="o")

    xlabel = "Minimum total activity threshold".title()

    plt.xlabel(xlabel)
    plt.ylabel(y_col.replace("_", " ").title())
    plt.title(title if title is not None else y_col.replace("_", " ").title() + " vs. " + xlabel)
    plt.grid(True)
    handles, labels = plt.gca().get_legend_handles_labels()
    if labels:
        plt.legend()
    plt.tight_layout()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=DPI)

    plt.show()


def plot_all_threshold_diagnostics(diagnostics: pd.DataFrame, output_dir: Path) -> None:
    """
    Plot the main threshold diagnostics and save them to disk.

    :param diagnostics: DataFrame returned by compute_threshold_diagnostics.
    :param output_dir: Directory where the diagnostic plots should be saved.
    :return: None.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    columns_to_plot = [
        NUM_USERS_COL,
        NUM_TEMPORAL_EDGES_COL,
        NUM_STATIC_EDGES_COL,
        EDGE_RETENTION_FRACTION_COL,
    ]

    for y_col in columns_to_plot:
        plot_threshold_diagnostic(
            diagnostics=diagnostics,
            y_col=y_col,
            output_path=output_dir / f"{y_col}_by_threshold.png",
        )


def collect_and_plot_diagnostics(
    output_dir: Path = PREPROCESSING_RES_DIR,
    thresholds: Sequence[int] = THRESHOLDS,
    min_active_windows_values: Optional[Sequence[Optional[int]]] = MIN_ACTIVE_WINDOW_VALUES,
    window: str = WEEK_WINDOW,
) -> None:
    """
    Collect threshold diagnostics and plot them.

    :param output_dir: Directory where diagnostics and plots should be saved.
    :param thresholds: Candidate minimum-total-activity thresholds to evaluate.
    :param min_active_windows_values: Optional candidate minimum-active-window thresholds.
    :param window: Pandas-compatible time window string, such as 'D', 'W', or 'M'.
    :return: None.
    """
    edges = load_stackoverflow_edges()
    if edges.empty:
        raise ValueError("empty edge data cannot be used for threshold diagnostics")
    edges = add_datetime_column(edges)
    edges = add_time_window_column(edges, window)

    diagnostics = compute_threshold_diagnostics(
        edges=edges,
        thresholds=thresholds,
        min_active_windows_values=min_active_windows_values,
    )

    output_dir = output_dir / window
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_all_threshold_diagnostics(diagnostics, output_dir)

    save_dataframe(diagnostics, output_dir / "threshold_diagnostics.csv")
    display(diagnostics)


def compute_user_degrees(static_edges: pd.DataFrame) -> pd.DataFrame:
    """
    Compute directed in-degree, out-degree, and total degree for each user.

    :param static_edges: DataFrame with unique directed edges ['src', 'dst'].
    :return: DataFrame with columns ['user', 'out_degree', 'in_degree', 'total_degree'].
    """
    out_degree = static_edges.groupby(SOURCE_COL).size().reset_index(name="out_degree")
    out_degree.rename(columns={SOURCE_COL: USER_COL}, inplace=True)  # type: ignore
    in_degree = static_edges.groupby(DEST_COL).size().reset_index(name="in_degree")
    in_degree.rename(columns={DEST_COL: USER_COL}, inplace=True)  # type: ignore
    user_degrees = pd.merge(out_degree, in_degree, on=USER_COL, how="outer").fillna(0)  # type: ignore
    user_degrees["total_degree"] = user_degrees["out_degree"] + user_degrees["in_degree"]
    user_degrees = user_degrees.astype({"out_degree": int, "in_degree": int, "total_degree": int})
    return user_degrees


def run_preprocessing_pipeline(
    output_dir: Path = PREPROCESSING_RES_DIR,
    raw_file_path: Path = DATA_FILE,
    window: str = WEEK_WINDOW,
    min_total_activity: int = W_MIN_ACTIVITY,
    min_active_windows: Optional[int] = W_MIN_ACTIVE_WINDOWS,
) -> None:
    """
    Run the full Stack Overflow preprocessing pipeline and save outputs.

    :param output_dir: Base preprocessing output directory.
    :param raw_file_path: Path to the raw compressed SNAP edge-list file.
    :param window: Pandas-compatible time window string, such as 'D', 'W', or 'M'.
    :param min_total_activity: Minimum total source-user activity threshold.
    :param min_active_windows: Optional minimum number of active time windows.
    :return: None.
    """
    edges = load_stackoverflow_edges(raw_file_path)
    if edges.empty:
        raise ValueError("raw edge data is empty")

    edges = add_datetime_column(edges)
    edges = add_time_window_column(edges, window)
    active_users = get_active_users(
        edges=edges,
        min_total_activity=min_total_activity,
        min_active_windows=min_active_windows,
    )
    if active_users.empty:
        raise ValueError("no active users remain after applying preprocessing filters")

    filtered_edges = filter_edges_to_active_sources(edges, active_users)
    activity_long = aggregate_activity_long(filtered_edges)
    all_time_windows = range(int(edges[TIME_WINDOW_COL].min()), int(edges[TIME_WINDOW_COL].max()) + 1)
    activity_matrix = build_activity_matrix(activity_long, all_time_windows=all_time_windows, fill_missing=True)
    activity_stats = compute_activity_statistics(activity_matrix)
    static_edges = build_static_interaction_graph_edges(filtered_edges)
    user_metadata = build_user_metadata(filtered_edges)
    user_degrees = compute_user_degrees(static_edges)
    suffix = f"min_activity_{min_total_activity}"
    if min_active_windows is not None:
        suffix += f"_min_windows_{min_active_windows}"

    output_dir = output_dir / window

    save_dataframe(filtered_edges, output_dir / f"filtered_edges_{suffix}.csv")
    save_dataframe(activity_long, output_dir / f"activity_long_{suffix}.csv")
    save_dataframe(activity_matrix, output_dir / f"activity_matrix_{suffix}.csv", save_index=True)
    save_dataframe(activity_stats, output_dir / f"activity_stats_{suffix}.csv")
    save_dataframe(static_edges, output_dir / f"static_edges_{suffix}.csv")
    save_dataframe(user_metadata, output_dir / f"user_metadata_{suffix}.csv")
    save_dataframe(user_degrees, output_dir / f"user_degrees_{suffix}.csv")


def run_pipeline_time_window(window: str) -> None:
    """
    Run the pipeline with the configured thresholds for a time window.

    :param window: The time window to run the pipeline for.
    :return: None.
    """
    min_total_activity, min_active_windows = select_daily_exact_else_weekly(
        window,
        (D_MIN_ACTIVITY, D_MIN_ACTIVE_WINDOWS),
        (W_MIN_ACTIVITY, W_MIN_ACTIVE_WINDOWS),
    )

    run_preprocessing_pipeline(
        output_dir=PREPROCESSING_RES_DIR,
        raw_file_path=DATA_FILE,
        window=window,
        min_total_activity=min_total_activity,
        min_active_windows=min_active_windows,
    )
