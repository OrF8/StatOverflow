"""Reusable inverse-network reconstruction analyses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import trange

from statoverflow.config import (
    ANALYSIS_INVERSE_PROBLEM_DIR,
    DEFAULT_SEED,
    DPI,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    FIG_SIZE,
    PLOTS_MAIN_COLOR,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)
from statoverflow.analysis.common import select_weekly_exact_else_daily

_TOP_PAIR_COLUMNS = ["src", "dst", "score"]
_METRIC_COLUMNS = ["K", "Precision@K", "Lift@K", "Edge_Density", "Correct_Edges"]


def load_activity_matrix(activity_matrix_file: Path) -> pd.DataFrame:
    """Load a wide activity matrix from a CSV file.

    The matrix is expected to have a column named ``user`` or an index
    representing users and columns representing time windows.

    :param activity_matrix_file: Path to the CSV file.
    :return: DataFrame with the ``user`` column as index when present.
    """
    if not activity_matrix_file.exists():
        raise FileNotFoundError(f"Expected activity matrix file {activity_matrix_file} not found. Run preprocessing or provide a synthetic dataset.")
    df = pd.read_csv(activity_matrix_file)
    # If there is a user column, set it as index
    if 'user' in df.columns:
        df = df.set_index('user')
    return df


def load_static_edges(static_edges_file: Path) -> pd.DataFrame:
    """Load the static edge list from a CSV file.

    Directed rows are normalized into unique undirected edges.

    :param static_edges_file: Path to the CSV file containing source and destination columns.
    :return: DataFrame with columns ``u`` and ``v`` representing undirected edges.
    """
    if not static_edges_file.exists():
        raise FileNotFoundError(f"Expected static edges file {static_edges_file} not found.")
    edges = pd.read_csv(static_edges_file)
    # Deduplicate undirected edges by sorting src/dst within each row and dropping duplicates
    edges[['u', 'v']] = np.sort(edges[['src', 'dst']].values, axis=1)
    edges = edges[['u', 'v']].drop_duplicates().reset_index(drop=True)
    return edges


def clean_activity_signals(activity_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Removes each user's mean and regress out the global activity fluctuation.

    :param activity_matrix: DataFrame of shape (n_users, n_time_windows).
    :return: Cleaned activity matrix with the original index and columns.
    """
    users = activity_matrix.index
    columns = activity_matrix.columns

    X = activity_matrix.to_numpy(dtype=np.float32)

    centered = X - X.mean(axis=1, keepdims=True)

    global_signal = centered.mean(axis=0)
    global_norm = float(global_signal @ global_signal)

    if global_norm == 0:
        return pd.DataFrame(centered, index=users, columns=columns)

    beta = (centered @ global_signal) / global_norm
    cleaned = centered - beta[:, None] * global_signal[None, :]

    return pd.DataFrame(cleaned, index=users, columns=columns)


def compute_lagged_covariance_matrix(cleaned_matrix: pd.DataFrame) -> np.ndarray:
    """
    Compute Cov(Y_i(t+1), Y_j(t)) for all ordered pairs using matrix multiplication.

    :param cleaned_matrix: DataFrame with users as index and time windows as columns.
    :return: Matrix S where S[i, j] = Cov(Y_i(t+1), Y_j(t)).
    """
    if cleaned_matrix.shape[1] < 3:
        raise ValueError("lagged covariance matrix requires at least three time windows")

    Y = cleaned_matrix.to_numpy(dtype=np.float32)

    Y_next = Y[:, 1:]
    Y_prev = Y[:, :-1]

    Y_next = Y_next - Y_next.mean(axis=1, keepdims=True)
    Y_prev = Y_prev - Y_prev.mean(axis=1, keepdims=True)

    denominator = Y_next.shape[1] - 1

    cov_matrix = (Y_next @ Y_prev.T) / denominator

    np.fill_diagonal(cov_matrix, -np.inf)

    return cov_matrix


def get_top_scoring_undirected_pairs(score_matrix: np.ndarray, users: list[Any], top_k: int) -> pd.DataFrame:
    """
    Return only the top-k unordered user pairs by lagged covariance score.

    For each unordered pair {i, j}, the score is defined as:

        :math:`\\operatorname{max}(S_{i, j}, S_{j, i})`

    where S[i, j] = Cov(Y_i(t+1), Y_j(t)).

    :param score_matrix: Directed score matrix where score_matrix[i, j] is the score from j to i.
    :param users: User IDs corresponding to matrix rows/columns.
    :param top_k: Number of top unordered pairs to return.
    :return: DataFrame with columns src, dst, score.
    """
    n_users = len(users)
    max_possible_pairs = n_users * (n_users - 1) // 2
    top_k = min(top_k, max_possible_pairs)
    if top_k <= 0:
        return pd.DataFrame(columns=_TOP_PAIR_COLUMNS)

    # Convert directed scores into an undirected score matrix.
    undirected_scores = np.maximum(score_matrix, score_matrix.T)
    np.fill_diagonal(undirected_scores, -np.inf)

    flat_scores = undirected_scores.ravel()

    # We oversample because each unordered pair appears twice in the symmetric matrix.
    candidate_count = min(flat_scores.size, max(2 * top_k + n_users, 10_000))

    rows = []
    seen_pairs = set()

    while len(rows) < top_k:
        candidate_indices = np.argpartition(flat_scores, -candidate_count)[-candidate_count:]
        candidate_indices = candidate_indices[np.argsort(flat_scores[candidate_indices])[::-1]]

        for flat_idx in candidate_indices:
            i, j = np.unravel_index(flat_idx, undirected_scores.shape)

            if i == j:
                continue

            pair = tuple(sorted((i, j)))

            if pair in seen_pairs:
                continue

            seen_pairs.add(pair)
            rows.append({
                "src": users[pair[0]],
                "dst": users[pair[1]],
                "score": undirected_scores[pair[0], pair[1]]
            })

            if len(rows) == top_k:
                break

        if candidate_count == flat_scores.size:
            break

        candidate_count = min(flat_scores.size, candidate_count * 2)  # type: ignore

    return pd.DataFrame(rows)


def merge_top_k_candidates(
    global_src: np.ndarray,
    global_dst: np.ndarray,
    global_scores: np.ndarray,
    local_src: np.ndarray,
    local_dst: np.ndarray,
    local_scores: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Merge local block candidates into the current global top-k candidates.

    :param global_src: Current global source indices.
    :param global_dst: Current global destination indices.
    :param global_scores: Current global scores.
    :param local_src: Local source indices from the current block.
    :param local_dst: Local destination indices from the current block.
    :param local_scores: Local scores from the current block.
    :param top_k: Number of global candidates to keep.
    :return: Updated source indices, destination indices, and scores.
    """
    if len(global_scores) == 0:
        src = local_src
        dst = local_dst
        scores = local_scores
    else:
        src = np.concatenate([global_src, local_src])
        dst = np.concatenate([global_dst, local_dst])
        scores = np.concatenate([global_scores, local_scores])

    if top_k <= 0:
        return src[:0], dst[:0], scores[:0]

    if len(scores) <= top_k:
        return src, dst, scores

    keep_indices = np.argpartition(scores, -top_k)[-top_k:]

    return src[keep_indices], dst[keep_indices], scores[keep_indices]


def get_top_scoring_undirected_pairs_blockwise(
    score_matrix: np.ndarray,
    users: list[Any],
    top_k: int,
    block_size: int = 500,
) -> pd.DataFrame:
    """
    Return the exact top-k unordered user pairs by score using block-wise extraction.

    For each unordered pair {i, j}, the score is:

        max(S[i, j], S[j, i])

    where S[i, j] is the directed score from user j to user i.

    This version is exact: from each block, it keeps the local top-k candidates,
    then merges them into the global top-k candidates.

    :param score_matrix: Directed score matrix.
    :param users: User IDs corresponding to matrix rows/columns.
    :param top_k: Number of top unordered pairs to return.
    :param block_size: Number of rows to process at once.
    :return: DataFrame with columns src, dst, score.
    """
    n_users = len(users)
    max_possible_pairs = n_users * (n_users - 1) // 2
    top_k = min(top_k, max_possible_pairs)
    if top_k <= 0:
        return pd.DataFrame(columns=_TOP_PAIR_COLUMNS)

    global_src = np.array([], dtype=np.int32)
    global_dst = np.array([], dtype=np.int32)
    global_scores = np.array([], dtype=np.float32)

    num_blocks = int(np.ceil(n_users / block_size))

    print(f"Extracting exact top {top_k} undirected pairs block-wise.")
    print(f"Using block_size={block_size}, num_blocks={num_blocks}.")

    for start in range(0, n_users, block_size):
        end = min(start + block_size, n_users)

        forward_block = score_matrix[start:end, :]
        reverse_block = score_matrix[:, start:end].T

        block_scores = np.maximum(forward_block, reverse_block).astype(np.float32, copy=True)
        block_scores = np.nan_to_num(block_scores, nan=-np.inf)

        # Keep each unordered pair exactly once: only global column j > global row i.
        for local_i, global_i in enumerate(range(start, end)):
            block_scores[local_i, :global_i + 1] = -np.inf

        valid_count = int(sum(n_users - i - 1 for i in range(start, end)))

        if valid_count <= 0:
            continue

        local_k = min(top_k, valid_count)

        flat_block = block_scores.ravel()

        local_candidate_indices = np.argpartition(flat_block, -local_k)[-local_k:]

        local_scores = flat_block[local_candidate_indices]
        finite_mask = np.isfinite(local_scores)

        local_candidate_indices = local_candidate_indices[finite_mask]
        local_scores = local_scores[finite_mask].astype(np.float32, copy=False)

        local_rows, local_cols = np.unravel_index(local_candidate_indices, block_scores.shape)

        local_src = (local_rows + start).astype(np.int32, copy=False)  # type: ignore
        local_dst = local_cols.astype(np.int32, copy=False)

        global_src, global_dst, global_scores = merge_top_k_candidates(
            global_src=global_src,
            global_dst=global_dst,
            global_scores=global_scores,
            local_src=local_src,
            local_dst=local_dst,
            local_scores=local_scores,
            top_k=top_k,
        )

        del block_scores
        del flat_block

    order = np.argsort(global_scores)[::-1]

    global_src = global_src[order]
    global_dst = global_dst[order]
    global_scores = global_scores[order]

    return pd.DataFrame({
        "src": [users[i] for i in global_src],
        "dst": [users[j] for j in global_dst],
        "score": global_scores,
    })


def compute_top_k_metrics(scores_df: pd.DataFrame, edge_df: pd.DataFrame, n_users: int, top_ks: list[int]) -> pd.DataFrame:
    """
    Computes Precision@K and Lift@K for the top-ranked inferred pairs.

    :param scores_df: DataFrame containing top-ranked pairs.
    :param edge_df: DataFrame with undirected true edges in columns ['u', 'v'].
    :param n_users: Number of users in the activity matrix.
    :param top_ks: List of K values.
    :return: DataFrame with Precision@K and Lift@K.
    """
    if n_users < 2:
        raise ValueError("top-k metrics require at least two users")
    if not top_ks:
        return pd.DataFrame(columns=_METRIC_COLUMNS)
    if any(k <= 0 for k in top_ks):
        raise ValueError("top-k metric requests must be positive")
    if scores_df.empty:
        raise ValueError("no scored pairs are available for positive K requests")

    true_edges = set(frozenset((u, v)) for u, v in edge_df[["u", "v"]].values)

    possible_undirected_pairs = n_users * (n_users - 1) / 2
    edge_density = len(true_edges) / possible_undirected_pairs

    rows = []

    for k in top_ks:
        k = min(k, len(scores_df))
        top_k_df = scores_df.head(k)

        correct = sum(
            frozenset((row.src, row.dst)) in true_edges  # type: ignore
            for row in top_k_df.itertuples(index=False)
        )

        precision = correct / k
        lift = precision / edge_density if edge_density > 0 else np.nan

        rows.append({
            "K": k,
            "Precision@K": precision,
            "Lift@K": lift,
            "Edge_Density": edge_density,
            "Correct_Edges": correct
        })

    return pd.DataFrame(rows)


def run_inverse_problem(activity_matrix: pd.DataFrame, static_edges: pd.DataFrame, prefix: str) -> None:
    """Run the lagged-covariance inverse problem analysis.

    :param activity_matrix: Wide activity matrix (users x time windows).
    :param static_edges: DataFrame of undirected edges.
    :param prefix: Prefix used for output directory names.
    :return: None.

    Side effects: writes ranked scores, metrics, and Precision/Lift plots beneath
    ``ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper()``.
    """
    if activity_matrix.shape[0] < 2:
        raise ValueError("inverse problem requires at least two users")
    if activity_matrix.shape[1] < 3:
        raise ValueError("inverse problem requires at least three time windows")

    active_users = set(activity_matrix.index)

    static_edges = static_edges[
        static_edges["u"].isin(active_users) & static_edges["v"].isin(active_users)
    ].reset_index(drop=True)

    users = activity_matrix.index.to_list()
    num_true_edges = len(static_edges)

    top_k_values = sorted({100, 500, 1000, 5000, 10_000, num_true_edges // 10, num_true_edges // 4, num_true_edges // 2, num_true_edges})

    top_k_values = [k for k in top_k_values if k > 0]

    print(f"Running inverse problem on {len(users)} active users.")
    print(f"Using {num_true_edges} true edges among active users.")
    print(f"Evaluating Precision@K for K values: {top_k_values}")

    cleaned = clean_activity_signals(activity_matrix)

    cov_matrix = compute_lagged_covariance_matrix(cleaned)

    top_pairs_to_keep = max(top_k_values)

    scores_df = get_top_scoring_undirected_pairs(
        score_matrix=cov_matrix,
        users=users,
        top_k=top_pairs_to_keep,
    )

    out_dir: Path = ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper()
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / "top_undirected_lagged_covariance_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"Saved ranked pair scores to {scores_path}")

    metrics_df = compute_top_k_metrics(
        scores_df=scores_df,
        edge_df=static_edges,
        n_users=len(users),
        top_ks=top_k_values,
    )
    metrics_path = out_dir / "performance_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved performance metrics to {metrics_path}")

    # Plot Precision@K
    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df['K'], metrics_df['Precision@K'], marker='o', color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Precision@$k$')
    plt.title(r'Precision@$k$ for lagged covariance network reconstruction')
    plt.grid(True)
    fig_path = out_dir / "precision_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df['K'], metrics_df['Lift@K'], marker='o', color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Lift@$k$')
    plt.title(r'Lift@$k$ for lagged covariance network reconstruction')
    plt.grid(True)
    fig_path = out_dir / "lift_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    print(f"Saved Precision@K plot to {fig_path}")


def _load_inverse_inputs_for_window(
    window: str,
) -> tuple[pd.DataFrame, pd.DataFrame, Path, Path]:
    """Load inverse-problem inputs for a configured time window.

    :param window: Time-window label; exact ``WEEK_WINDOW`` selects weekly
        inputs and every other value selects daily inputs.
    :return: The loaded activity matrix, loaded static edge DataFrame, selected
        activity matrix path, and selected static edge path. The activity loader
        is called before the static-edge loader, and no validation or printing
        is performed here.
    """
    activity_matrix_file, static_edges_file = select_weekly_exact_else_daily(
        window,
        (W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE),
        (D_ACTIVITY_MATRIX_FILE, D_STATIC_EDGES_FILE),
    )
    activity_matrix = load_activity_matrix(activity_matrix_file)
    static_edges = load_static_edges(static_edges_file)
    return activity_matrix, static_edges, activity_matrix_file, static_edges_file


def run_for_window(window: str) -> None:
    """Load configured data for a window and run lagged-covariance reconstruction.

    :param window: Time-window label; ``WEEK_WINDOW`` selects weekly files and any
        other value selects daily files.
    :return: None.

    Side effects: reads configured preprocessing CSV files and delegates output
    creation to :func:`run_inverse_problem`.
    """
    activity_matrix, static_edges, activity_matrix_file, static_edges_file = _load_inverse_inputs_for_window(window)
    print(f"Loaded {activity_matrix.shape[0]} users and {activity_matrix.shape[1]} time windows from {activity_matrix_file}.")
    print(f"Loaded {len(static_edges)} undirected edges from {static_edges_file}.")

    run_inverse_problem(activity_matrix, static_edges, prefix=window.lower())


def compute_lagged_correlation_matrix(cleaned_matrix: pd.DataFrame) -> np.ndarray:
    """
    Compute Corr(Y_i(t+1), Y_j(t)) for all ordered pairs using matrix multiplication.

    This is the normalized analogue of the lagged covariance score. Each user's
    lagged activity vectors are centered and divided by their own standard deviation
    before the matrix multiplication.

    :param cleaned_matrix: DataFrame with users as index and time windows as columns.
    :return: Matrix S where S[i, j] = Corr(Y_i(t+1), Y_j(t)).
    """
    if cleaned_matrix.shape[1] < 3:
        raise ValueError("lagged correlation matrix requires at least three time windows")

    Y = cleaned_matrix.to_numpy(dtype=np.float32)

    Y_next = Y[:, 1:]
    Y_prev = Y[:, :-1]

    # Center the two lagged views separately.
    Y_next = Y_next - Y_next.mean(axis=1, keepdims=True)
    Y_prev = Y_prev - Y_prev.mean(axis=1, keepdims=True)

    # Compute row-wise standard deviations with ddof=1 to match the covariance denominator.
    next_std = Y_next.std(axis=1, ddof=1, keepdims=True)
    prev_std = Y_prev.std(axis=1, ddof=1, keepdims=True)

    # Avoid division by zero for users with no remaining variation.
    next_std[next_std == 0] = np.inf
    prev_std[prev_std == 0] = np.inf

    Y_next = Y_next / next_std
    Y_prev = Y_prev / prev_std

    denominator = Y_next.shape[1] - 1

    corr_matrix = (Y_next @ Y_prev.T) / denominator

    np.fill_diagonal(corr_matrix, -np.inf)

    return corr_matrix


def run_inverse_problem_lagged_correlation(activity_matrix: pd.DataFrame, static_edges: pd.DataFrame, prefix: str) -> None:
    """
    Run the inverse problem analysis using lagged correlation instead of lagged covariance.

    :param activity_matrix: Wide activity matrix after preprocessing.
    :param static_edges: DataFrame of undirected true edges.
    :param prefix: Prefix used for output directory names.
    :return: None.

    Side effects: writes ranked scores, metrics, and Precision/Lift plots beneath
    ``ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "lagged_correlation"``.
    """
    if activity_matrix.shape[0] < 2:
        raise ValueError("lagged-correlation inverse problem requires at least two users")
    if activity_matrix.shape[1] < 3:
        raise ValueError("lagged-correlation inverse problem requires at least three time windows")

    active_users = set(activity_matrix.index)

    static_edges = static_edges[
        static_edges["u"].isin(active_users) & static_edges["v"].isin(active_users)
    ].reset_index(drop=True)

    users = activity_matrix.index.to_list()
    num_true_edges = len(static_edges)

    top_k_values = sorted({
        100,
        500,
        1000,
        5000,
        10_000,
        num_true_edges // 10,
        num_true_edges // 4,
        num_true_edges // 2,
        num_true_edges
    })

    top_k_values = [k for k in top_k_values if k > 0]

    print(f"Running lagged-correlation inverse problem on {len(users)} active users.")
    print(f"Using {num_true_edges} true edges among active users.")
    print(f"Evaluating Precision@K for K values: {top_k_values}")

    cleaned = clean_activity_signals(activity_matrix)

    corr_matrix = compute_lagged_correlation_matrix(cleaned)

    top_pairs_to_keep = max(top_k_values)

    scores_df = get_top_scoring_undirected_pairs_blockwise(
        score_matrix=corr_matrix,
        users=users,
        top_k=top_pairs_to_keep,
    )

    out_dir: Path = ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "lagged_correlation"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / "top_undirected_lagged_correlation_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"Saved ranked pair scores to {scores_path}")

    metrics_df = compute_top_k_metrics(
        scores_df=scores_df,
        edge_df=static_edges,
        n_users=len(users),
        top_ks=top_k_values,
    )

    metrics_path = out_dir / "performance_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved performance metrics to {metrics_path}")

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Precision@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Precision@$k$')
    plt.title(r"Precision@$k$ for lagged correlation network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "precision_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Lift@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Lift@$k$')
    plt.title(r"Lift@$k$ for lagged correlation network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "lift_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    print(f"Saved Precision@K plot to {fig_path}")


def run_lagged_correlation_for_window(window: str) -> None:
    """
    Load the preprocessed data for a given time window and run the lagged-correlation inverse analysis.

    :param window: Time-window label; ``WEEK_WINDOW`` selects weekly files and any
        other value selects daily files.
    :return: None.

    Side effects: reads configured preprocessing CSV files and delegates output
    creation to :func:`run_inverse_problem_lagged_correlation`.
    """
    activity_matrix, static_edges, activity_matrix_file, static_edges_file = _load_inverse_inputs_for_window(window)

    print(f"Loaded {activity_matrix.shape[0]} users and {activity_matrix.shape[1]} time windows from {activity_matrix_file}.")
    print(f"Loaded {len(static_edges)} undirected edges from {static_edges_file}.")

    run_inverse_problem_lagged_correlation(
        activity_matrix=activity_matrix,
        static_edges=static_edges,
        prefix=window.lower(),
    )


def get_top_pairs_from_node_scores_blockwise(
    node_scores: pd.Series,
    top_k: int,
    block_size: int = 500,
    output_score_col: str = "score",
) -> pd.DataFrame:
    """
    Extract the exact top-k unordered pairs according to a multiplicative node-score baseline.

    For each unordered pair {i, j}, the pair score is:

        score(i, j) = node_score[i] * node_score[j]

    This version is exact: from each row block, it keeps the local top-k pairs,
    then merges them into the global top-k pairs.

    :param node_scores: Series indexed by user IDs, containing one score per user.
    :param top_k: Number of top unordered pairs to return.
    :param block_size: Number of rows to process at once.
    :param output_score_col: Name of the score column before final normalization.
    :return: DataFrame with columns src, dst, and score.
    """
    users = node_scores.index.to_list()
    scores = node_scores.to_numpy(dtype=np.float32)

    n_users = len(users)
    max_possible_pairs = n_users * (n_users - 1) // 2
    top_k = min(top_k, max_possible_pairs)
    if top_k <= 0:
        return pd.DataFrame(columns=_TOP_PAIR_COLUMNS)

    global_src = np.array([], dtype=np.int32)
    global_dst = np.array([], dtype=np.int32)
    global_scores = np.array([], dtype=np.float32)

    num_blocks = int(np.ceil(n_users / block_size))

    print(f"Extracting exact top {top_k} baseline pairs block-wise.")
    print(f"Using block_size={block_size}, num_blocks={num_blocks}.")

    for start in range(0, n_users, block_size):
        end = min(start + block_size, n_users)

        block_scores = (scores[start:end, None] * scores[None, :]).astype(np.float32, copy=True)
        block_scores = np.nan_to_num(block_scores, nan=-np.inf)

        # Keep each unordered pair exactly once: only global column j > global row i.
        for local_i, global_i in enumerate(range(start, end)):
            block_scores[local_i, :global_i + 1] = -np.inf

        valid_count = int(sum(n_users - i - 1 for i in range(start, end)))

        if valid_count <= 0:
            continue

        local_k = min(top_k, valid_count)

        flat_block = block_scores.ravel()

        local_candidate_indices = np.argpartition(flat_block, -local_k)[-local_k:]

        local_scores = flat_block[local_candidate_indices]
        finite_mask = np.isfinite(local_scores)

        local_candidate_indices = local_candidate_indices[finite_mask]
        local_scores = local_scores[finite_mask].astype(np.float32, copy=False)

        local_rows, local_cols = np.unravel_index(local_candidate_indices, block_scores.shape)

        local_src = (local_rows + start).astype(np.int32, copy=False)  # type: ignore
        local_dst = local_cols.astype(np.int32, copy=False)

        global_src, global_dst, global_scores = merge_top_k_candidates(
            global_src=global_src,
            global_dst=global_dst,
            global_scores=global_scores,
            local_src=local_src,
            local_dst=local_dst,
            local_scores=local_scores,
            top_k=top_k,
        )

        del block_scores
        del flat_block

    order = np.argsort(global_scores)[::-1]

    global_src = global_src[order]
    global_dst = global_dst[order]
    global_scores = global_scores[order]

    result = pd.DataFrame({
        "src": [users[i] for i in global_src],
        "dst": [users[j] for j in global_dst],
        output_score_col: global_scores,
    })

    if output_score_col != "score":
        result = result.rename(columns={output_score_col: "score"})

    return result


def run_activity_baseline_inverse_problem(
    activity_matrix: pd.DataFrame,
    static_edges: pd.DataFrame,
    prefix: str,
    block_size: int = 500,
) -> None:
    """
    Run an activity-only inverse reconstruction baseline.

    Pair score is total_activity_i * total_activity_j.

    :param activity_matrix: Wide activity matrix after preprocessing.
    :param static_edges: DataFrame of undirected true edges.
    :param prefix: Prefix used for output directory names.
    :param block_size: Number of rows to process at once.
    :return: None.

    Side effects: writes ranked scores, metrics, and Precision/Lift plots beneath
    ``ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "activity_baseline"``.
    """
    if activity_matrix.shape[0] < 2:
        raise ValueError("activity baseline requires at least two users")
    if activity_matrix.shape[1] < 1:
        raise ValueError("activity baseline requires at least one activity-matrix column")

    active_users = set(activity_matrix.index)

    static_edges = static_edges[
        static_edges["u"].isin(active_users) & static_edges["v"].isin(active_users)
    ].reset_index(drop=True)

    num_true_edges = len(static_edges)

    top_k_values = sorted({
        100,
        500,
        1000,
        5000,
        10_000,
        num_true_edges // 10,
        num_true_edges // 4,
        num_true_edges // 2,
        num_true_edges,
    })

    top_k_values = [k for k in top_k_values if k > 0]
    top_pairs_to_keep = max(top_k_values)

    print(f"Running activity baseline on {activity_matrix.shape[0]} active users.")
    print(f"Using {num_true_edges} true edges among active users.")
    print(f"Evaluating Precision@K for K values: {top_k_values}")

    total_activity = activity_matrix.sum(axis=1).astype(float)

    scores_df = get_top_pairs_from_node_scores_blockwise(
        node_scores=total_activity,
        top_k=top_pairs_to_keep,
        block_size=block_size,
    )

    out_dir: Path = ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "activity_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / "top_activity_baseline_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"Saved activity baseline scores to {scores_path}")

    metrics_df = compute_top_k_metrics(
        scores_df=scores_df,
        edge_df=static_edges,
        n_users=activity_matrix.shape[0],
        top_ks=top_k_values,
    )

    metrics_path = out_dir / "performance_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved activity baseline metrics to {metrics_path}")

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Precision@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Precision@$k$')
    plt.title(r"Precision@$k$ for activity baseline network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "precision_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Lift@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Lift@$k$')
    plt.title(r"Lift@$k$ for activity baseline network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "lift_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    print(f"Saved activity baseline Precision@K plot to {fig_path}")


def compute_user_degrees_from_edges(static_edges: pd.DataFrame, users: pd.Index) -> pd.Series:
    """
    Compute undirected degree for each user in the active-user set.

    :param static_edges: DataFrame with columns ['u', 'v'].
    :param users: Index of active users.
    :return: Series indexed by user ID with undirected degree.
    """
    degree = pd.Series(0, index=users, dtype=np.float32)

    u_counts = static_edges["u"].value_counts()
    v_counts = static_edges["v"].value_counts()

    degree = degree.add(u_counts, fill_value=0)
    degree = degree.add(v_counts, fill_value=0)

    return degree.reindex(users).fillna(0).astype(np.float32)


def run_degree_baseline_inverse_problem(
    activity_matrix: pd.DataFrame,
    static_edges: pd.DataFrame,
    prefix: str,
    block_size: int = 500,
) -> None:
    """
    Run a degree-only inverse reconstruction baseline.

    Pair score is degree_i * degree_j.

    This uses the observed graph and is therefore a diagnostic baseline, not a real
    inference method.

    :param activity_matrix: Wide activity matrix after preprocessing.
    :param static_edges: DataFrame of undirected true edges.
    :param prefix: Prefix used for output directory names.
    :param block_size: Number of rows to process at once.
    :return: None.

    Side effects: writes ranked scores, metrics, and Precision/Lift plots beneath
    ``ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "degree_baseline"``.
    """
    if activity_matrix.shape[0] < 2:
        raise ValueError("degree baseline requires at least two users")
    if activity_matrix.shape[1] < 1:
        raise ValueError("degree baseline requires at least one activity-matrix column")

    active_users = set(activity_matrix.index)

    static_edges = static_edges[
        static_edges["u"].isin(active_users) & static_edges["v"].isin(active_users)
    ].reset_index(drop=True)

    num_true_edges = len(static_edges)

    top_k_values = sorted({
        100,
        500,
        1000,
        5000,
        10_000,
        num_true_edges // 10,
        num_true_edges // 4,
        num_true_edges // 2,
        num_true_edges,
    })

    top_k_values = [k for k in top_k_values if k > 0]
    top_pairs_to_keep = max(top_k_values)

    print(f"Running degree baseline on {activity_matrix.shape[0]} active users.")
    print(f"Using {num_true_edges} true edges among active users.")
    print(f"Evaluating Precision@K for K values: {top_k_values}")

    degrees = compute_user_degrees_from_edges(static_edges, activity_matrix.index)

    scores_df = get_top_pairs_from_node_scores_blockwise(
        node_scores=degrees,
        top_k=top_pairs_to_keep,
        block_size=block_size,
    )

    out_dir: Path = ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "degree_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_path = out_dir / "top_degree_baseline_scores.csv"
    scores_df.to_csv(scores_path, index=False)
    print(f"Saved degree baseline scores to {scores_path}")

    metrics_df = compute_top_k_metrics(
        scores_df=scores_df,
        edge_df=static_edges,
        n_users=activity_matrix.shape[0],
        top_ks=top_k_values,
    )

    metrics_path = out_dir / "performance_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved degree baseline metrics to {metrics_path}")

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Precision@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Precision@$k$')
    plt.title(r"Precision@$k$ for degree baseline network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "precision_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    plt.plot(metrics_df["K"], metrics_df["Lift@K"], marker="o", color=PLOTS_MAIN_COLOR)
    plt.xlabel(r"$k$")
    plt.ylabel(r'Lift@$k$')
    plt.title(r"Lift@$k$ for degree baseline network reconstruction")
    plt.grid(True)

    fig_path = out_dir / "lift_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    print(f"Saved degree baseline Precision@K plot to {fig_path}")


def shuffle_rows_independently(matrix: pd.DataFrame, seed: int) -> pd.DataFrame:
    """
    Shuffle each user's cleaned activity time series independently.

    This preserves each user's marginal activity fluctuation distribution, but
    destroys temporal alignment between different users.

    :param matrix: DataFrame with users as rows and time windows as columns.
    :param seed: Random seed.
    :return: Row-wise shuffled DataFrame with the same shape.
    """
    rng = np.random.default_rng(seed)

    values = matrix.to_numpy(dtype=np.float32)
    shuffled = np.empty_like(values)

    for i in range(values.shape[0]):
        shuffled[i] = rng.permutation(values[i])

    return pd.DataFrame(shuffled, index=matrix.index, columns=matrix.columns)


def run_time_shuffled_covariance_baseline(
    activity_matrix: pd.DataFrame,
    static_edges: pd.DataFrame,
    prefix: str,
    n_replicates: int = 3,
    block_size: int = 500,
) -> None:
    """
    Run a time-shuffled lagged-covariance inverse reconstruction baseline.

    Each replicate independently shuffles each user's cleaned activity time series
    over time, then recomputes lagged covariance and evaluates network reconstruction.

    :param activity_matrix: Wide activity matrix after preprocessing.
    :param static_edges: DataFrame of undirected true edges.
    :param prefix: Prefix used for output directory names.
    :param n_replicates: Number of shuffled replicates.
    :param block_size: Number of rows to process at once when extracting top pairs.
    :return: None.

    Side effects: writes per-replicate scores, all-replicate metrics, summary
    metrics, and Precision/Lift error-bar plots beneath
    ``ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "time_shuffled_covariance_baseline"``.
    """
    if activity_matrix.shape[0] < 2:
        raise ValueError("time-shuffled covariance baseline requires at least two users")
    if activity_matrix.shape[1] < 3:
        raise ValueError("time-shuffled covariance baseline requires at least three time windows")
    if n_replicates < 1:
        raise ValueError("time-shuffled covariance baseline requires at least one replicate")

    active_users = set(activity_matrix.index)

    static_edges = static_edges[
        static_edges["u"].isin(active_users) & static_edges["v"].isin(active_users)
    ].reset_index(drop=True)

    num_true_edges = len(static_edges)

    top_k_values = sorted({
        100,
        500,
        1000,
        5000,
        10_000,
        num_true_edges // 10,
        num_true_edges // 4,
        num_true_edges // 2,
        num_true_edges,
    })

    top_k_values = [k for k in top_k_values if k > 0]
    top_pairs_to_keep = max(top_k_values)

    print(f"Running time-shuffled covariance baseline on {activity_matrix.shape[0]} active users.")
    print(f"Using {num_true_edges} true edges among active users.")
    print(f"Evaluating Precision@K for K values: {top_k_values}")
    print(f"Running {n_replicates} shuffled replicates.")

    cleaned = clean_activity_signals(activity_matrix)

    all_metrics = []

    out_dir: Path = ANALYSIS_INVERSE_PROBLEM_DIR / prefix.upper() / "time_shuffled_covariance_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    for replicate in trange(n_replicates, desc="Shuffled replicates"):

        shuffled = shuffle_rows_independently(
            matrix=cleaned,
            seed=DEFAULT_SEED + replicate,
        )

        shuffled_cov_matrix = compute_lagged_covariance_matrix(shuffled)

        scores_df = get_top_scoring_undirected_pairs_blockwise(
            score_matrix=shuffled_cov_matrix,
            users=activity_matrix.index.to_list(),
            top_k=top_pairs_to_keep,
            block_size=block_size,
        )

        scores_path = out_dir / f"replicate_{replicate}_top_time_shuffled_covariance_scores.csv"
        scores_df.to_csv(scores_path, index=False)
        print(f"Saved shuffled replicate scores to {scores_path}")

        metrics_df = compute_top_k_metrics(
            scores_df=scores_df,
            edge_df=static_edges,
            n_users=activity_matrix.shape[0],
            top_ks=top_k_values,
        )

        metrics_df["replicate"] = replicate
        all_metrics.append(metrics_df)

        # Free memory before next replicate.
        del shuffled
        del shuffled_cov_matrix
        del scores_df
        del metrics_df

    all_metrics_df = pd.concat(all_metrics, ignore_index=True)

    all_metrics_path = out_dir / "all_replicate_performance_metrics.csv"
    all_metrics_df.to_csv(all_metrics_path, index=False)
    print(f"Saved all shuffled metrics to {all_metrics_path}")

    summary_df = (
        all_metrics_df
        .groupby("K", as_index=False)
        .agg(
            precision_mean=("Precision@K", "mean"),
            precision_std=("Precision@K", "std"),
            lift_mean=("Lift@K", "mean"),
            lift_std=("Lift@K", "std"),
            edge_density=("Edge_Density", "mean"),
            correct_edges_mean=("Correct_Edges", "mean"),
            correct_edges_std=("Correct_Edges", "std"),
        )
    )

    summary_path = out_dir / "summary_performance_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved shuffled summary metrics to {summary_path}")

    plt.figure(figsize=FIG_SIZE)
    plt.errorbar(
        summary_df["K"],
        summary_df["precision_mean"],
        yerr=summary_df["precision_std"],
        marker="o",
        capsize=3,
    )
    plt.xlabel(r"$k$")
    plt.ylabel(r'Precision@$k$')
    plt.title(r"Precision@$k$ for time-shuffled lagged covariance baseline")
    plt.grid(True)

    fig_path = out_dir / "precision_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()

    plt.figure(figsize=FIG_SIZE)
    plt.errorbar(
        summary_df["K"],
        summary_df["lift_mean"],
        yerr=summary_df["lift_std"],
        marker="o",
        capsize=3,
    )
    plt.xlabel(r"$k$")
    plt.ylabel(r'Lift@$k$')
    plt.title(r"Lift@$k$ for time-shuffled lagged covariance baseline")
    plt.grid(True)

    fig_path = out_dir / "lift_at_k.png"
    plt.savefig(fig_path, dpi=DPI)
    plt.close()
    print(f"Saved time-shuffled Precision@K plot to {fig_path}")


def run_inverse_baselines_for_window(
    window: str,
    run_activity: bool = True,
    run_degree: bool = True,
    run_time_shuffled: bool = True,
    n_shuffle_replicates: int = 5,
    block_size: int = 500,
) -> None:
    """
    Run activity, degree, and time-shuffled inverse-problem baselines for a chosen time window.

    :param window: Time-window label; ``WEEK_WINDOW`` selects weekly files and any
        other value selects daily files.
    :param run_activity: Whether to run the activity baseline.
    :param run_degree: Whether to run the degree baseline.
    :param run_time_shuffled: Whether to run the time-shuffled covariance baseline.
    :param n_shuffle_replicates: Number of shuffled replicates for the time-shuffled baseline.
    :param block_size: Number of rows to process at once in block-wise top-pair extraction.
    :return: None.

    Side effects: reads configured preprocessing CSV files and conditionally
    delegates output creation to the activity, degree, and time-shuffled baseline
    runners.
    """
    activity_matrix, static_edges, activity_matrix_file, static_edges_file = _load_inverse_inputs_for_window(window)

    print(f"Loaded {activity_matrix.shape[0]} users and {activity_matrix.shape[1]} time windows from {activity_matrix_file}.")
    print(f"Loaded {len(static_edges)} undirected edges from {static_edges_file}.")

    prefix = window.lower()

    if run_activity:
        run_activity_baseline_inverse_problem(
            activity_matrix=activity_matrix,
            static_edges=static_edges,
            prefix=prefix,
            block_size=block_size,
        )

    if run_degree:
        run_degree_baseline_inverse_problem(
            activity_matrix=activity_matrix,
            static_edges=static_edges,
            prefix=prefix,
            block_size=block_size,
        )

    if run_time_shuffled:
        run_time_shuffled_covariance_baseline(
            activity_matrix=activity_matrix,
            static_edges=static_edges,
            prefix=prefix,
            n_replicates=n_shuffle_replicates,
            block_size=block_size,
        )
