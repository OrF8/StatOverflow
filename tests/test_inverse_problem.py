import ast
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from statoverflow.config import (
    DAY_WINDOW,
    DEFAULT_SEED,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)
from statoverflow.analysis import inverse_problem as ip


EXTRACTED_FUNCTIONS = [
    "load_activity_matrix",
    "load_static_edges",
    "clean_activity_signals",
    "compute_lagged_covariance_matrix",
    "get_top_scoring_undirected_pairs",
    "merge_top_k_candidates",
    "get_top_scoring_undirected_pairs_blockwise",
    "compute_top_k_metrics",
    "run_inverse_problem",
    "run_for_window",
    "compute_lagged_correlation_matrix",
    "run_inverse_problem_lagged_correlation",
    "run_lagged_correlation_for_window",
    "get_top_pairs_from_node_scores_blockwise",
    "run_activity_baseline_inverse_problem",
    "compute_user_degrees_from_edges",
    "run_degree_baseline_inverse_problem",
    "shuffle_rows_independently",
    "run_time_shuffled_covariance_baseline",
    "run_inverse_baselines_for_window",
]


class InverseProblemTestCase(unittest.TestCase):
    @staticmethod
    def synthetic_activity() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "t0": [0, 1, 4, 3, 2, 5],
                "t1": [1, 1, 3, 4, 2, 4],
                "t2": [3, 1, 1, 6, 2, 3],
                "t3": [6, 1, 2, 7, 2, 2],
                "t4": [10, 1, 5, 7, 2, 1],
                "t5": [15, 1, 9, 8, 2, 0],
            },
            index=pd.Index([101, 102, 103, 104, 105, 106], name="user"),
        )

    @staticmethod
    def synthetic_edges() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "u": [101, 103, 104, 105, 999],
                "v": [102, 104, 105, 106, 101],
            }
        )

    @staticmethod
    def manual_clean(activity_matrix: pd.DataFrame) -> pd.DataFrame:
        values = activity_matrix.to_numpy(dtype=np.float32)
        centered = values - values.mean(axis=1, keepdims=True)
        global_signal = centered.mean(axis=0)
        global_norm = float(global_signal @ global_signal)
        if global_norm == 0:
            cleaned = centered
        else:
            beta = (centered @ global_signal) / global_norm
            cleaned = centered - beta[:, None] * global_signal[None, :]
        return pd.DataFrame(cleaned, index=activity_matrix.index, columns=activity_matrix.columns)

    @staticmethod
    def manual_covariance(cleaned_matrix: pd.DataFrame) -> np.ndarray:
        values = cleaned_matrix.to_numpy(dtype=np.float32)
        y_next = values[:, 1:]
        y_prev = values[:, :-1]
        y_next = y_next - y_next.mean(axis=1, keepdims=True)
        y_prev = y_prev - y_prev.mean(axis=1, keepdims=True)
        result = (y_next @ y_prev.T) / (y_next.shape[1] - 1)
        np.fill_diagonal(result, -np.inf)
        return result

    @staticmethod
    def manual_correlation(cleaned_matrix: pd.DataFrame) -> np.ndarray:
        values = cleaned_matrix.to_numpy(dtype=np.float32)
        y_next = values[:, 1:]
        y_prev = values[:, :-1]
        y_next = y_next - y_next.mean(axis=1, keepdims=True)
        y_prev = y_prev - y_prev.mean(axis=1, keepdims=True)
        next_std = y_next.std(axis=1, ddof=1, keepdims=True)
        prev_std = y_prev.std(axis=1, ddof=1, keepdims=True)
        next_std[next_std == 0] = np.inf
        prev_std[prev_std == 0] = np.inf
        y_next = y_next / next_std
        y_prev = y_prev / prev_std
        result = (y_next @ y_prev.T) / (y_next.shape[1] - 1)
        np.fill_diagonal(result, -np.inf)
        return result

    @staticmethod
    def brute_force_pairs(score_matrix: np.ndarray, users: list[int], top_k: int) -> pd.DataFrame:
        rows = []
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                rows.append((users[i], users[j], max(score_matrix[i, j], score_matrix[j, i])))
        rows.sort(key=lambda row: row[2], reverse=True)
        rows = rows[: min(top_k, len(rows))]
        return pd.DataFrame(rows, columns=["src", "dst", "score"])  # type: ignore

    @staticmethod
    def brute_force_node_pairs(node_scores: pd.Series, top_k: int) -> pd.DataFrame:
        users = node_scores.index.to_list()
        scores = node_scores.to_numpy(dtype=np.float32)
        rows = []
        for i in range(len(users)):
            for j in range(i + 1, len(users)):
                rows.append((users[i], users[j], np.float32(scores[i] * scores[j])))
        rows.sort(key=lambda row: row[2], reverse=True)
        rows = rows[: min(top_k, len(rows))]
        return pd.DataFrame(rows, columns=["src", "dst", "score"])  # type: ignore

    @staticmethod
    def assert_pipeline_files(testcase: unittest.TestCase, base: Path, expected_scores: str) -> None:
        expected = [
            expected_scores,
            "performance_metrics.csv",
            "precision_at_k.png",
            "lift_at_k.png",
        ]
        for name in expected:
            path = base / name
            testcase.assertTrue(path.exists(), name)
            testcase.assertGreater(path.stat().st_size, 0, name)

    def test_activity_matrix_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with_user = tmp_path / "with_user.csv"
            without_user = tmp_path / "without_user.csv"
            pd.DataFrame({"user": [2, 1], "b": [4, 5], "a": [6, 7]}).to_csv(with_user, index=False)
            pd.DataFrame({"b": [4, 5], "a": [6, 7]}).to_csv(without_user, index=False)

            loaded_with = ip.load_activity_matrix(with_user)
            self.assertEqual([2, 1], loaded_with.index.to_list())
            self.assertEqual(["b", "a"], loaded_with.columns.to_list())

            loaded_without = ip.load_activity_matrix(without_user)
            self.assertEqual([0, 1], loaded_without.index.to_list())
            self.assertEqual(["b", "a"], loaded_without.columns.to_list())

            with self.assertRaises(FileNotFoundError):
                ip.load_activity_matrix(tmp_path / "missing.csv")

    def test_static_edge_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edges.csv"
            pd.DataFrame(
                {
                    "src": [3, 1, 3, 2, 2],
                    "dst": [1, 3, 1, 4, 4],
                    "ignored": [9, 8, 7, 6, 5],
                }
            ).to_csv(path, index=False)

            loaded = ip.load_static_edges(path)
            expected = pd.DataFrame({"u": [1, 2], "v": [3, 4]})
            assert_frame_equal(loaded, expected)
            self.assertEqual([0, 1], loaded.index.to_list())

            with self.assertRaises(FileNotFoundError):
                ip.load_static_edges(Path(tmp) / "missing.csv")

    def test_activity_cleaning(self) -> None:
        activity = self.synthetic_activity()
        original = activity.copy(deep=True)
        cleaned = ip.clean_activity_signals(activity)
        expected = self.manual_clean(activity)

        assert_frame_equal(cleaned, expected)
        self.assertEqual(np.float32, cleaned.to_numpy().dtype)
        self.assertEqual(activity.index.to_list(), cleaned.index.to_list())
        self.assertEqual(activity.columns.to_list(), cleaned.columns.to_list())
        assert_frame_equal(activity, original)

        zero_global = pd.DataFrame([[1, 2, 3], [3, 2, 1]], index=[10, 11], columns=["a", "b", "c"])  # type: ignore
        zero_cleaned = ip.clean_activity_signals(zero_global)
        expected_centered = zero_global.to_numpy(dtype=np.float32)
        expected_centered = expected_centered - expected_centered.mean(axis=1, keepdims=True)
        np.testing.assert_array_equal(zero_cleaned.to_numpy(), expected_centered)

    def test_lagged_covariance_matrix(self) -> None:
        cleaned = self.manual_clean(self.synthetic_activity())
        original = cleaned.copy(deep=True)
        result = ip.compute_lagged_covariance_matrix(cleaned)
        expected = self.manual_covariance(cleaned)

        np.testing.assert_allclose(result, expected)
        self.assertEqual(cleaned.shape[0:1] * 2, result.shape)
        self.assertTrue(np.isneginf(np.diag(result)).all())
        assert_frame_equal(cleaned, original)

    def test_lagged_covariance_matrix_rejects_one_and_two_time_windows(self) -> None:
        for columns in [["t0"], ["t0", "t1"]]:
            with self.assertRaisesRegex(ValueError, "at least three time windows"):
                ip.compute_lagged_covariance_matrix(pd.DataFrame([[1, 2][: len(columns)], [3, 4][: len(columns)]], columns=columns))

    def test_lagged_correlation_matrix(self) -> None:
        cleaned = pd.DataFrame(
            [
                [1, 2, 3, 4, 5, 6],
                [2, 2, 2, 2, 2, 2],
                [6, 5, 3, 4, 1, 0],
            ],
            index=[1, 2, 3],  # type: ignore
        )
        original = cleaned.copy(deep=True)
        result = ip.compute_lagged_correlation_matrix(cleaned)
        expected = self.manual_correlation(cleaned)

        np.testing.assert_allclose(result, expected)
        self.assertEqual((3, 3), result.shape)
        self.assertTrue(np.isneginf(np.diag(result)).all())
        self.assertEqual(0.0, result[0, 1])
        assert_frame_equal(cleaned, original)

    def test_lagged_correlation_matrix_rejects_one_and_two_time_windows(self) -> None:
        for columns in [["t0"], ["t0", "t1"]]:
            with self.assertRaisesRegex(ValueError, "at least three time windows"):
                ip.compute_lagged_correlation_matrix(pd.DataFrame([[1, 2][: len(columns)], [3, 4][: len(columns)]], columns=columns))

    def test_non_blockwise_top_pairs(self) -> None:
        score_matrix = np.array(
            [
                [-np.inf, 1, 2, 3],
                [9, -np.inf, 4, 5],
                [8, 7, -np.inf, 6],
                [0, -1, -2, -np.inf],
            ],
            dtype=np.float32,
        )
        users = [10, 20, 30, 40]
        result = ip.get_top_scoring_undirected_pairs(score_matrix, users, top_k=100)
        expected = self.brute_force_pairs(score_matrix, users, top_k=100)

        assert_frame_equal(result, expected)
        self.assertEqual(["src", "dst", "score"], result.columns.to_list())
        self.assertEqual(6, len(result))
        self.assertEqual(len(result), len({frozenset((r.src, r.dst)) for r in result.itertuples()}))  # type: ignore
        self.assertFalse(any(r.src == r.dst for r in result.itertuples()))  # type: ignore

    def test_top_pair_helpers_return_exact_empty_schema_for_zero_top_k_and_one_user(self) -> None:
        score_matrix = np.array([[-np.inf, 1.0], [2.0, -np.inf]], dtype=np.float32)
        users = [10, 20]
        node_scores = pd.Series([1.0, 2.0], index=users)

        results = [
            ip.get_top_scoring_undirected_pairs(score_matrix, users, top_k=0),
            ip.get_top_scoring_undirected_pairs_blockwise(score_matrix, users, top_k=0, block_size=1),
            ip.get_top_pairs_from_node_scores_blockwise(node_scores, top_k=0, block_size=1),
            ip.get_top_scoring_undirected_pairs(np.array([[-np.inf]], dtype=np.float32), [10], top_k=1),
            ip.get_top_scoring_undirected_pairs_blockwise(np.array([[-np.inf]], dtype=np.float32), [10], top_k=1),
            ip.get_top_pairs_from_node_scores_blockwise(pd.Series([1.0], index=[10]), top_k=1),
        ]

        for result in results:
            self.assertEqual(["src", "dst", "score"], result.columns.to_list())
            self.assertTrue(result.empty)

    def test_merge_top_k_candidates(self) -> None:
        local_src = np.array([1, 2], dtype=np.int32)
        local_dst = np.array([3, 4], dtype=np.int32)
        local_scores = np.array([0.1, 0.2], dtype=np.float32)

        merged = ip.merge_top_k_candidates(
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            local_src,
            local_dst,
            local_scores,
            top_k=5,
        )
        np.testing.assert_array_equal(merged[0], local_src)
        np.testing.assert_array_equal(merged[1], local_dst)
        np.testing.assert_array_equal(merged[2], local_scores)

        below = ip.merge_top_k_candidates(
            np.array([0], dtype=np.int32),
            np.array([9], dtype=np.int32),
            np.array([0.9], dtype=np.float32),
            local_src,
            local_dst,
            local_scores,
            top_k=3,
        )
        self.assertEqual(3, len(below[2]))

        above = ip.merge_top_k_candidates(
            np.array([0, 5], dtype=np.int32),
            np.array([9, 6], dtype=np.int32),
            np.array([0.9, 0.3], dtype=np.float32),
            local_src,
            local_dst,
            local_scores,
            top_k=3,
        )
        kept = {(int(s), int(d), float(score)) for s, d, score in zip(*above)}
        self.assertEqual({(0, 9, np.float32(0.9)), (5, 6, np.float32(0.3)), (2, 4, np.float32(0.2))}, kept)

    def test_merge_top_k_candidates_zero_preserves_empty_dtypes(self) -> None:
        src, dst, scores = ip.merge_top_k_candidates(
            np.array([], dtype=np.int32),
            np.array([], dtype=np.int32),
            np.array([], dtype=np.float32),
            np.array([1, 2], dtype=np.int64),
            np.array([3, 4], dtype=np.int64),
            np.array([0.1, 0.2], dtype=np.float64),
            top_k=0,
        )

        self.assertEqual(0, len(scores))
        self.assertEqual(np.int64, src.dtype)
        self.assertEqual(np.int64, dst.dtype)
        self.assertEqual(np.float64, scores.dtype)

    def test_blockwise_top_pairs(self) -> None:
        users = [1, 2, 3, 4, 5]
        matrix = np.arange(25, dtype=np.float32).reshape(5, 5)
        np.fill_diagonal(matrix, -np.inf)
        expected = self.brute_force_pairs(matrix, users, top_k=7)

        for block_size in [1, 2, 3, 10]:
            result = ip.get_top_scoring_undirected_pairs_blockwise(matrix, users, top_k=7, block_size=block_size)
            assert_frame_equal(result, expected)
            self.assertEqual(["src", "dst", "score"], result.columns.to_list())
            self.assertEqual(np.float32, result["score"].dtype)

    def test_multiplicative_node_score_top_pairs(self) -> None:
        scores = pd.Series([2, 3, 5, 11, 17], index=[10, 20, 30, 40, 50], dtype=np.float64)
        expected = self.brute_force_node_pairs(scores, top_k=100)

        for block_size in [1, 2, 10]:
            result = ip.get_top_pairs_from_node_scores_blockwise(scores, top_k=100, block_size=block_size)
            assert_frame_equal(result, expected)
            self.assertEqual(["src", "dst", "score"], result.columns.to_list())
            self.assertEqual(10, len(result))

        custom = ip.get_top_pairs_from_node_scores_blockwise(scores, top_k=3, block_size=2, output_score_col="node_score")
        self.assertEqual(["src", "dst", "score"], custom.columns.to_list())
        assert_frame_equal(custom, expected.head(3))

    @staticmethod
    def test_top_k_metrics() -> None:
        scores = pd.DataFrame(
            {
                "src": ["a", "b", "c", "a"],
                "dst": ["b", "c", "d", "d"],
                "score": [4.0, 3.0, 2.0, 1.0],
            }
        )
        edges = pd.DataFrame({"u": ["b", "x", "d"], "v": ["a", "y", "c"]})
        result = ip.compute_top_k_metrics(scores, edges, n_users=4, top_ks=[1, 3, 10, 10])
        expected = pd.DataFrame(
            {
                "K": [1, 3, 4, 4],
                "Precision@K": [1.0, 2 / 3, 0.5, 0.5],
                "Lift@K": [2.0, 4 / 3, 1.0, 1.0],
                "Edge_Density": [0.5, 0.5, 0.5, 0.5],
                "Correct_Edges": [1, 2, 2, 2],
            }
        )
        assert_frame_equal(result, expected)

    def test_top_k_metrics_edge_case_validation_and_empty_true_edges(self) -> None:
        scores = pd.DataFrame({"src": [1, 1], "dst": [2, 3], "score": [2.0, 1.0]})
        empty_edges = pd.DataFrame(columns=["u", "v"])

        with self.assertRaisesRegex(ValueError, "at least two users"):
            ip.compute_top_k_metrics(scores, empty_edges, n_users=1, top_ks=[1])

        empty_top_ks = ip.compute_top_k_metrics(scores, empty_edges, n_users=3, top_ks=[])
        self.assertEqual(["K", "Precision@K", "Lift@K", "Edge_Density", "Correct_Edges"], empty_top_ks.columns.to_list())
        self.assertTrue(empty_top_ks.empty)

        with self.assertRaisesRegex(ValueError, "positive"):
            ip.compute_top_k_metrics(scores, empty_edges, n_users=3, top_ks=[0])

        with self.assertRaisesRegex(ValueError, "no scored pairs"):
            ip.compute_top_k_metrics(pd.DataFrame(columns=["src", "dst", "score"]), empty_edges, n_users=3, top_ks=[1])

        result = ip.compute_top_k_metrics(scores, empty_edges, n_users=3, top_ks=[1, 2])
        self.assertEqual([0.0, 0.0], result["Precision@K"].to_list())
        self.assertTrue(result["Lift@K"].isna().all())
        self.assertEqual([0, 0], result["Correct_Edges"].to_list())

    def test_user_degrees(self) -> None:
        edges = pd.DataFrame({"u": [1, 2, 2], "v": [2, 3, 4]})
        original = edges.copy(deep=True)
        users = pd.Index([4, 1, 5, 2, 3])
        result = ip.compute_user_degrees_from_edges(edges, users)
        expected = pd.Series([1, 1, 0, 3, 1], index=users, dtype=np.float32)
        assert_series_equal(result, expected)
        self.assertEqual(np.float32, result.dtype)
        assert_frame_equal(edges, original)

    def test_independent_row_shuffling(self) -> None:
        matrix = self.synthetic_activity().astype(np.float32)
        original = matrix.copy(deep=True)
        shuffled_a = ip.shuffle_rows_independently(matrix, seed=7)
        shuffled_b = ip.shuffle_rows_independently(matrix, seed=7)
        shuffled_c = ip.shuffle_rows_independently(matrix, seed=8)

        assert_frame_equal(shuffled_a, shuffled_b)
        self.assertFalse(shuffled_a.equals(shuffled_c))
        for user in matrix.index:
            self.assertEqual(sorted(matrix.loc[user].to_list()), sorted(shuffled_a.loc[user].to_list()))
        self.assertEqual(matrix.index.to_list(), shuffled_a.index.to_list())
        self.assertEqual(matrix.columns.to_list(), shuffled_a.columns.to_list())
        self.assertEqual(matrix.shape, shuffled_a.shape)
        self.assertEqual(np.float32, shuffled_a.to_numpy().dtype)
        assert_frame_equal(matrix, original)

    def test_independent_row_shuffling_preserves_default_seed_snapshot_and_global_states(self) -> None:
        matrix = self.synthetic_activity().astype(np.float32)
        expected = pd.DataFrame(
            [
                [6.0, 3.0, 15.0, 10.0, 0.0, 1.0],
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                [2.0, 1.0, 4.0, 9.0, 5.0, 3.0],
                [8.0, 7.0, 6.0, 4.0, 7.0, 3.0],
                [2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
                [3.0, 4.0, 2.0, 0.0, 5.0, 1.0],
            ],
            index=matrix.index,
            columns=matrix.columns,
            dtype=np.float32,
        )

        random.seed(8675309)
        np.random.seed(314159)
        py_state = random.getstate()
        np_state = np.random.get_state()
        shuffled = ip.shuffle_rows_independently(matrix, seed=DEFAULT_SEED)

        assert_frame_equal(shuffled, expected)
        self.assertEqual(py_state, random.getstate())
        after_np_state = np.random.get_state()
        self.assertEqual(np_state[0], after_np_state[0])
        self.assertTrue(np.array_equal(np_state[1], after_np_state[1]))
        self.assertEqual(np_state[2:], after_np_state[2:])

    def test_covariance_inverse_pipeline(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        activity_original = activity.copy(deep=True)
        edges_original = edges.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            ip.run_inverse_problem(activity, edges, prefix="syn")
            out_dir = Path(tmp) / "SYN"
            self.assert_pipeline_files(self, out_dir, "top_undirected_lagged_covariance_scores.csv")
            self.assertEqual(["src", "dst", "score"], pd.read_csv(out_dir / "top_undirected_lagged_covariance_scores.csv").columns.to_list())
            self.assertEqual(
                ["K", "Precision@K", "Lift@K", "Edge_Density", "Correct_Edges"],
                pd.read_csv(out_dir / "performance_metrics.csv").columns.to_list(),
            )
        assert_frame_equal(activity, activity_original)
        assert_frame_equal(edges, edges_original)

    def test_correlation_inverse_pipeline(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        activity_original = activity.copy(deep=True)
        edges_original = edges.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            ip.run_inverse_problem_lagged_correlation(activity, edges, prefix="syn")
            out_dir = Path(tmp) / "SYN" / "lagged_correlation"
            self.assert_pipeline_files(self, out_dir, "top_undirected_lagged_correlation_scores.csv")
            self.assertEqual(["src", "dst", "score"], pd.read_csv(out_dir / "top_undirected_lagged_correlation_scores.csv").columns.to_list())
            self.assertEqual(
                ["K", "Precision@K", "Lift@K", "Edge_Density", "Correct_Edges"],
                pd.read_csv(out_dir / "performance_metrics.csv").columns.to_list(),
            )
        assert_frame_equal(activity, activity_original)
        assert_frame_equal(edges, edges_original)

    def test_activity_baseline_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            ip.run_activity_baseline_inverse_problem(self.synthetic_activity(), self.synthetic_edges(), prefix="syn", block_size=2)
            out_dir = Path(tmp) / "SYN" / "activity_baseline"
            self.assert_pipeline_files(self, out_dir, "top_activity_baseline_scores.csv")
            self.assertEqual(["src", "dst", "score"], pd.read_csv(out_dir / "top_activity_baseline_scores.csv").columns.to_list())

    def test_degree_baseline_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            ip.run_degree_baseline_inverse_problem(self.synthetic_activity(), self.synthetic_edges(), prefix="syn", block_size=2)
            out_dir = Path(tmp) / "SYN" / "degree_baseline"
            self.assert_pipeline_files(self, out_dir, "top_degree_baseline_scores.csv")
            self.assertEqual(["src", "dst", "score"], pd.read_csv(out_dir / "top_degree_baseline_scores.csv").columns.to_list())

    def test_time_shuffled_covariance_pipeline(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        activity_original = activity.copy(deep=True)
        edges_original = edges.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", root):
                ip.run_time_shuffled_covariance_baseline(activity, edges, prefix="syn", n_replicates=2, block_size=2)
            out_dir = root / "SYN" / "time_shuffled_covariance_baseline"
            expected = [
                "replicate_0_top_time_shuffled_covariance_scores.csv",
                "replicate_1_top_time_shuffled_covariance_scores.csv",
                "all_replicate_performance_metrics.csv",
                "summary_performance_metrics.csv",
                "precision_at_k.png",
                "lift_at_k.png",
            ]
            first_hashes = {}
            for name in expected:
                path = out_dir / name
                self.assertTrue(path.exists(), name)
                self.assertGreater(path.stat().st_size, 0, name)
                first_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()

            all_metrics = pd.read_csv(out_dir / "all_replicate_performance_metrics.csv")
            self.assertEqual(
                ["K", "Precision@K", "Lift@K", "Edge_Density", "Correct_Edges", "replicate"],
                all_metrics.columns.to_list(),
            )
            self.assertEqual({0, 1}, set(all_metrics["replicate"]))

            summary = pd.read_csv(out_dir / "summary_performance_metrics.csv")
            self.assertEqual(
                [
                    "K",
                    "precision_mean",
                    "precision_std",
                    "lift_mean",
                    "lift_std",
                    "edge_density",
                    "correct_edges_mean",
                    "correct_edges_std",
                ],
                summary.columns.to_list(),
            )

            with patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", root):
                ip.run_time_shuffled_covariance_baseline(activity, edges, prefix="syn", n_replicates=2, block_size=2)
            second_hashes = {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in expected}
            self.assertEqual(first_hashes, second_hashes)

        assert_frame_equal(activity, activity_original)
        assert_frame_equal(edges, edges_original)

    def test_inverse_pipelines_reject_insufficient_users_windows_and_replicates_without_outputs(self) -> None:
        one_user = pd.DataFrame([[1, 2, 3]], index=[1], columns=["t0", "t1", "t2"])
        two_windows = pd.DataFrame([[1, 2], [2, 3]], index=[1, 2], columns=["t0", "t1"])
        valid_activity = self.synthetic_activity()
        edges = pd.DataFrame(columns=["u", "v"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            root = Path(tmp)
            for runner in [ip.run_inverse_problem, ip.run_inverse_problem_lagged_correlation, ip.run_time_shuffled_covariance_baseline]:
                with self.assertRaisesRegex(ValueError, "at least two users"):
                    runner(one_user, edges, prefix="bad_users")
                with self.assertRaisesRegex(ValueError, "at least three time windows"):
                    runner(two_windows, edges, prefix="bad_windows")

            with self.assertRaisesRegex(ValueError, "at least one replicate"):
                ip.run_time_shuffled_covariance_baseline(valid_activity, edges, prefix="zero_reps", n_replicates=0)

            self.assertEqual([], [path for path in root.iterdir()])

    def test_inverse_activity_and_degree_baselines_reject_insufficient_shape_without_outputs(self) -> None:
        one_user = pd.DataFrame([[1]], index=[1], columns=["t0"])
        zero_columns = pd.DataFrame(index=[1, 2])
        edges = pd.DataFrame(columns=["u", "v"])

        with tempfile.TemporaryDirectory() as tmp, patch.object(ip, "ANALYSIS_INVERSE_PROBLEM_DIR", Path(tmp)):
            root = Path(tmp)
            for runner in [ip.run_activity_baseline_inverse_problem, ip.run_degree_baseline_inverse_problem]:
                with self.assertRaisesRegex(ValueError, "at least two users"):
                    runner(one_user, edges, prefix="bad_users")
                with self.assertRaisesRegex(ValueError, "at least one activity-matrix column"):
                    runner(zero_columns, edges, prefix="bad_columns")

            self.assertEqual([], [path for path in root.iterdir()])

    def test_covariance_window_dispatch(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        calls = []

        def fake_activity(path: Path) -> pd.DataFrame:
            calls.append(("activity", path))
            return activity

        def fake_edges(path: Path) -> pd.DataFrame:
            calls.append(("edges", path))
            return edges

        def fake_runner(activity_matrix: pd.DataFrame, static_edges: pd.DataFrame, prefix: str) -> None:
            calls.append(("runner", activity_matrix, static_edges, prefix))

        with (
            patch.object(ip, "load_activity_matrix", side_effect=fake_activity),
            patch.object(ip, "load_static_edges", side_effect=fake_edges),
            patch.object(ip, "run_inverse_problem", side_effect=fake_runner),
        ):
            ip.run_for_window(WEEK_WINDOW)
            ip.run_for_window(DAY_WINDOW)
            ip.run_for_window("Z")

        self.assertEqual(("activity", W_ACTIVITY_MATRIX_FILE), calls[0])
        self.assertEqual(("edges", W_STATIC_EDGES_FILE), calls[1])
        self.assertEqual(("runner", activity, edges, "w"), calls[2])
        self.assertEqual(("activity", D_ACTIVITY_MATRIX_FILE), calls[3])
        self.assertEqual(("edges", D_STATIC_EDGES_FILE), calls[4])
        self.assertEqual(("runner", activity, edges, "d"), calls[5])
        self.assertEqual(("activity", D_ACTIVITY_MATRIX_FILE), calls[6])
        self.assertEqual(("edges", D_STATIC_EDGES_FILE), calls[7])
        self.assertEqual(("runner", activity, edges, "z"), calls[8])

    def test_correlation_window_dispatch(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        calls = []

        with (
            patch.object(ip, "load_activity_matrix", side_effect=lambda path: calls.append(("activity", path)) or activity),
            patch.object(ip, "load_static_edges", side_effect=lambda path: calls.append(("edges", path)) or edges),
            patch.object(ip, "run_inverse_problem_lagged_correlation", side_effect=lambda **kwargs: calls.append(("runner", kwargs))),
        ):
            ip.run_lagged_correlation_for_window(WEEK_WINDOW)
            ip.run_lagged_correlation_for_window(DAY_WINDOW)
            ip.run_lagged_correlation_for_window("Z")

        self.assertEqual(("activity", W_ACTIVITY_MATRIX_FILE), calls[0])
        self.assertEqual(("edges", W_STATIC_EDGES_FILE), calls[1])
        self.assertEqual("w", calls[2][1]["prefix"])
        self.assertIs(activity, calls[2][1]["activity_matrix"])
        self.assertIs(edges, calls[2][1]["static_edges"])
        self.assertEqual(("activity", D_ACTIVITY_MATRIX_FILE), calls[3])
        self.assertEqual(("edges", D_STATIC_EDGES_FILE), calls[4])
        self.assertEqual("d", calls[5][1]["prefix"])
        self.assertEqual(("activity", D_ACTIVITY_MATRIX_FILE), calls[6])
        self.assertEqual(("edges", D_STATIC_EDGES_FILE), calls[7])
        self.assertEqual("z", calls[8][1]["prefix"])

    def test_baseline_window_dispatch_and_flags(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        calls = []

        with (
            patch.object(ip, "load_activity_matrix", side_effect=lambda path: calls.append(("activity", path)) or activity),
            patch.object(ip, "load_static_edges", side_effect=lambda path: calls.append(("edges", path)) or edges),
            patch.object(ip, "run_activity_baseline_inverse_problem", side_effect=lambda **kwargs: calls.append(("activity_runner", kwargs))),
            patch.object(ip, "run_degree_baseline_inverse_problem", side_effect=lambda **kwargs: calls.append(("degree_runner", kwargs))),
            patch.object(ip, "run_time_shuffled_covariance_baseline", side_effect=lambda **kwargs: calls.append(("shuffle_runner", kwargs))),
        ):
            ip.run_inverse_baselines_for_window(WEEK_WINDOW, n_shuffle_replicates=2, block_size=7)
            ip.run_inverse_baselines_for_window(DAY_WINDOW, run_activity=False, run_degree=True, run_time_shuffled=False, block_size=3)
            ip.run_inverse_baselines_for_window(DAY_WINDOW, run_activity=True, run_degree=False, run_time_shuffled=False)
            ip.run_inverse_baselines_for_window("Z", run_activity=False, run_degree=False, run_time_shuffled=True)

        self.assertEqual([call[0] for call in calls[:5]], ["activity", "edges", "activity_runner", "degree_runner", "shuffle_runner"])
        self.assertEqual(W_ACTIVITY_MATRIX_FILE, calls[0][1])
        self.assertEqual(W_STATIC_EDGES_FILE, calls[1][1])
        self.assertEqual("w", calls[2][1]["prefix"])
        self.assertEqual(7, calls[2][1]["block_size"])
        self.assertEqual(7, calls[3][1]["block_size"])
        self.assertEqual(2, calls[4][1]["n_replicates"])
        self.assertEqual(7, calls[4][1]["block_size"])
        self.assertEqual([call[0] for call in calls[5:8]], ["activity", "edges", "degree_runner"])
        self.assertEqual(D_ACTIVITY_MATRIX_FILE, calls[5][1])
        self.assertEqual(D_STATIC_EDGES_FILE, calls[6][1])
        self.assertEqual("d", calls[7][1]["prefix"])
        self.assertEqual(3, calls[7][1]["block_size"])
        self.assertEqual([call[0] for call in calls[8:11]], ["activity", "edges", "activity_runner"])
        self.assertEqual([call[0] for call in calls[11:14]], ["activity", "edges", "shuffle_runner"])
        self.assertEqual(D_ACTIVITY_MATRIX_FILE, calls[11][1])
        self.assertEqual(D_STATIC_EDGES_FILE, calls[12][1])
        self.assertEqual("z", calls[13][1]["prefix"])

    def test_private_inverse_loader_delegates_to_weekly_exact_selector_and_preserves_loader_order(self) -> None:
        activity = self.synthetic_activity()
        edges = self.synthetic_edges()
        selected = (Path("activity.csv"), Path("edges.csv"))
        calls = []

        with (
            patch.object(ip, "select_weekly_exact_else_daily", return_value=selected) as selector,
            patch.object(ip, "load_activity_matrix", side_effect=lambda path: calls.append(("activity", path)) or activity),
            patch.object(ip, "load_static_edges", side_effect=lambda path: calls.append(("edges", path)) or edges),
        ):
            loaded_activity, loaded_edges, activity_file, edges_file = ip._load_inverse_inputs_for_window("Z")

        selector.assert_called_once_with(
            "Z",
            (W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE),
            (D_ACTIVITY_MATRIX_FILE, D_STATIC_EDGES_FILE),
        )
        self.assertEqual(calls, [("activity", selected[0]), ("edges", selected[1])])
        self.assertIs(loaded_activity, activity)
        self.assertIs(loaded_edges, edges)
        self.assertEqual(activity_file, selected[0])
        self.assertEqual(edges_file, selected[1])

        with (
            patch.object(ip, "select_weekly_exact_else_daily", return_value=selected),
            patch.object(ip, "load_activity_matrix", side_effect=ValueError("activity failed")) as activity_loader,
            patch.object(ip, "load_static_edges") as edge_loader,
        ):
            with self.assertRaisesRegex(ValueError, "activity failed"):
                ip._load_inverse_inputs_for_window("Z")
        activity_loader.assert_called_once_with(selected[0])
        edge_loader.assert_not_called()

    def test_inverse_window_dispatchers_have_no_local_window_selection_branch(self) -> None:
        module_tree = ast.parse(Path("statoverflow/analysis/inverse_problem.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        for function_name in [
            "_load_inverse_inputs_for_window",
            "run_for_window",
            "run_lagged_correlation_for_window",
            "run_inverse_baselines_for_window",
        ]:
            dispatch_ifs = [
                node
                for node in ast.walk(functions[function_name])
                if isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "window"
            ]
            self.assertEqual([], dispatch_ifs, function_name)

    def test_notebook_module_separation(self) -> None:
        nb = json.loads(Path("inverse_problem.ipynb").read_text(encoding="utf-8"))
        code_sources = ["".join(cell.get("source", [])) for cell in nb["cells"] if cell["cell_type"] == "code"]
        markdown_sources = ["".join(cell.get("source", [])) for cell in nb["cells"] if cell["cell_type"] == "markdown"]

        for source in code_sources:
            tree = ast.parse(source)
            function_names = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
            self.assertFalse(set(function_names) & set(EXTRACTED_FUNCTIONS))

        self.assertTrue(any("# Inverse problem:" in source for source in markdown_sources))
        self.assertTrue(any("## Lagged correlation / z-scored activity check" in source for source in markdown_sources))
        self.assertTrue(any("## Additional inverse-problem baselines" in source for source in markdown_sources))

        calls = [source.strip() for source in code_sources if source.strip().startswith("run_")]
        self.assertEqual(
            [
                "run_for_window(WEEK_WINDOW)",
                "run_lagged_correlation_for_window(WEEK_WINDOW)",
                "run_inverse_baselines_for_window(window=WEEK_WINDOW)",
            ],
            calls,
        )
        self.assertFalse(any("DAY_WINDOW" in source or 'run_for_window("D")' in source for source in code_sources))

        module_tree = ast.parse(Path("statoverflow/analysis/inverse_problem.py").read_text(encoding="utf-8"))
        module_functions = [node.name for node in module_tree.body if isinstance(node, ast.FunctionDef)]
        for function in EXTRACTED_FUNCTIONS:
            self.assertEqual(1, module_functions.count(function), function)


if __name__ == "__main__":
    unittest.main()
