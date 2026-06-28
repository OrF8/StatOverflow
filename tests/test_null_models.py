import ast
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from typing import Optional
from unittest.mock import call, patch

import matplotlib

matplotlib.use("Agg")

import networkx as nx
import numpy as np
import pandas as pd

from statoverflow.config import (
    ANALYSIS_ACTIVITY_MATCHED_DIR,
    ANALYSIS_REWIRED_DIR,
    ANALYSIS_TIME_SHUFFLED_DIR,
    DAY_WINDOW,
    DEST_COL,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    NULL_MODEL_REWIRE_SWAP_FRACTION,
    SOURCE_COL,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)
from statoverflow.analysis import null_models as nm


SUMMARY_METRICS = [
    "mean",
    "median",
    "std",
    "p75",
    "p90",
    "p95",
    "p99",
    "positive_fraction",
]
EXTRACTED_FUNCTIONS = {
    "sample_non_edge_pair",
    "activity_matched_non_edge_pairs",
    "shuffle_activity_matrix",
    "compute_summary_stats",
    "window_title_suffix",
    "run_activity_matched_analysis",
    "run_rewired_analysis",
    "run_time_shuffled_analysis",
    "run_null_models_analysis_pipeline",
    "run_null_models_pipeline_time_window",
}


class NullModelTests(unittest.TestCase):
    def tearDown(self) -> None:
        nm.plt.close("all")

    def test_shared_lagged_implementation_is_reused(self) -> None:
        module_source = Path("statoverflow/analysis/null_models.py").read_text(encoding="utf-8")
        module_tree = ast.parse(module_source)
        defined = {node.name for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        self.assertNotIn("lagged_covariance", defined)
        self.assertNotIn("compute_lagged_covariances", defined)
        self.assertIn(
            "from statoverflow.analysis.lagged_covariance import compute_lagged_covariances",
            module_source,
        )

        notebook = json.loads(Path("null_model_comparisons.ipynb").read_text(encoding="utf-8"))
        nb_defined = self._notebook_function_names(notebook)
        self.assertNotIn("lagged_covariance", nb_defined)
        self.assertNotIn("compute_lagged_covariances", nb_defined)

    def test_sample_non_edge_pair_is_valid_and_deterministic(self) -> None:
        users = [1, 2, 3, 4]
        edge_set = {(1, 2), (2, 3), (3, 4)}
        first = nm.sample_non_edge_pair(users, edge_set, rng=random.Random(nm.SEED))
        second = nm.sample_non_edge_pair(users, edge_set, rng=random.Random(nm.SEED))

        self.assertEqual(first, second)
        self.assertIn(first[0], users)
        self.assertIn(first[1], users)
        self.assertNotEqual(first[0], first[1])
        self.assertNotIn(first, edge_set)

    def test_sample_non_edge_pair_rejects_one_user_and_saturated_graph(self) -> None:
        with self.assertRaisesRegex(ValueError, "no directed non-edge"):
            nm.sample_non_edge_pair([1], set())

        saturated = {(src, dst) for src in [1, 2, 3] for dst in [1, 2, 3] if src != dst}
        with self.assertRaisesRegex(ValueError, "no directed non-edge"):
            nm.sample_non_edge_pair([1, 2, 3], saturated)

    def test_sample_non_edge_pair_feasible_request_preserves_seeded_snapshot(self) -> None:
        self.assertEqual((1, 3), nm.sample_non_edge_pair([1, 2, 3, 4], {(1, 2), (2, 3), (3, 4)}, rng=random.Random(nm.SEED)))

    def test_activity_matched_non_edge_pairs_matching_fallback_and_immutability(self) -> None:
        edge_pairs = [(1, 2), (3, 4), (1, 4), (3, 2)]
        original_edges = list(edge_pairs)
        user_means = pd.Series({1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0, 5: 15.0, 6: 35.0})
        original_means = user_means.copy()
        edge_set = set(edge_pairs)

        rng = random.Random(nm.SEED)
        matched = nm.activity_matched_non_edge_pairs(edge_pairs, user_means, edge_set, bins=2, max_attempts=100, rng=rng)

        self.assertEqual(len(matched), len(edge_pairs))
        self.assertEqual(len(set(matched)), len(matched))
        quantile_bins = pd.qcut(user_means.rank(method="first"), q=2, labels=False, duplicates="drop").to_dict()
        for observed, candidate in zip(edge_pairs, matched):
            self.assertNotEqual(candidate[0], candidate[1])
            self.assertNotIn(candidate, edge_set)
            self.assertIn(candidate[0], user_means.index)
            self.assertIn(candidate[1], user_means.index)
            self.assertEqual(quantile_bins[candidate[0]], quantile_bins[observed[0]])
            self.assertEqual(quantile_bins[candidate[1]], quantile_bins[observed[1]])

        fallback_edges = [(1, 2)]
        fallback_set = {(1, 2), (2, 1), (1, 3), (3, 1)}
        fallback_means = pd.Series({1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0})
        fallback_rng = random.Random(nm.SEED)
        with patch.object(nm, "sample_non_edge_pair", return_value=(2, 4)) as sampler:
            fallback = nm.activity_matched_non_edge_pairs(
                fallback_edges,
                fallback_means,
                fallback_set,
                bins=4,
                max_attempts=1,
                rng=fallback_rng,
            )
        self.assertEqual(fallback, [(2, 4)])
        sampler.assert_called()
        self.assertIs(sampler.call_args.kwargs["rng"], fallback_rng)
        self.assertEqual(edge_pairs, original_edges)
        pd.testing.assert_series_equal(user_means, original_means)

    def test_activity_matched_empty_input_returns_empty_without_random_draw(self) -> None:
        rng = random.Random(nm.SEED)
        state = rng.getstate()

        result = nm.activity_matched_non_edge_pairs([], pd.Series({1: 1.0, 2: 2.0}), set(), bins=2, rng=rng)

        self.assertEqual([], result)
        self.assertEqual(state, rng.getstate())

    def test_activity_matched_rejects_request_exceeding_available_non_edges(self) -> None:
        with self.assertRaisesRegex(ValueError, "insufficient directed non-edges"):
            nm.activity_matched_non_edge_pairs(
                [(1, 2), (2, 1), (1, 2)],
                pd.Series({1: 1.0, 2: 2.0}),
                set(),
                bins=2,
            )

    def test_activity_matched_fallback_excludes_used_pairs_and_terminates(self) -> None:
        users = pd.Series({1: 1.0, 2: 2.0, 3: 3.0})
        edge_set = {(1, 2), (2, 1), (1, 3), (3, 1)}
        rng = random.Random(nm.SEED)

        result = nm.activity_matched_non_edge_pairs(
            [(1, 2), (1, 2)],
            users,
            edge_set,
            bins=3,
            max_attempts=0,
            rng=rng,
        )

        self.assertEqual(2, len(result))
        self.assertEqual(2, len(set(result)))
        self.assertTrue(set(result) <= {(2, 3), (3, 2)})

    def test_activity_matched_valid_output_preserves_seeded_snapshot(self) -> None:
        result = nm.activity_matched_non_edge_pairs(
            [(1, 2), (3, 4), (1, 4), (3, 2)],
            pd.Series({1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0, 5: 15.0, 6: 35.0}),
            {(1, 2), (3, 4), (1, 4), (3, 2)},
            bins=2,
            max_attempts=100,
            rng=random.Random(nm.SEED),
        )

        self.assertEqual([(5, 2), (6, 3), (5, 3), (4, 1)], result)

    def test_shuffle_activity_matrix_preserves_shape_labels_rows_and_seed(self) -> None:
        activity = pd.DataFrame([[1, 2, 3, 4], [10, 20, 30, 40], [5, 6, 7, 8]], index=[101, 102, 103])  # type: ignore
        original = activity.copy(deep=True)

        shuffled = nm.shuffle_activity_matrix(activity, rng=random.Random(nm.SEED))
        shuffled_again = nm.shuffle_activity_matrix(activity, rng=random.Random(nm.SEED))

        self.assertEqual(list(shuffled.index), list(activity.index))
        self.assertEqual(list(shuffled.columns), list(activity.columns))
        self.assertEqual(shuffled.shape, activity.shape)
        for idx in activity.index:
            self.assertCountEqual(shuffled.loc[idx].tolist(), activity.loc[idx].tolist())
        self.assertFalse(shuffled.loc[101].equals(shuffled.loc[102]))
        pd.testing.assert_frame_equal(shuffled, shuffled_again)
        pd.testing.assert_frame_equal(activity, original)

    def test_helpers_use_explicit_rng_defaults_and_preserve_global_states(self) -> None:
        users = [1, 2, 3, 4]
        edge_set = {(1, 2), (2, 3), (3, 4)}
        self.assertEqual(nm.sample_non_edge_pair(users, edge_set), nm.sample_non_edge_pair(users, edge_set))
        self.assertNotEqual(
            nm.sample_non_edge_pair(users, edge_set, rng=random.Random(nm.SEED)),
            nm.sample_non_edge_pair(users, edge_set, rng=random.Random(nm.SEED + 1)),
        )

        rng = random.Random(nm.SEED)
        before = rng.getstate()
        nm.sample_non_edge_pair(users, edge_set, rng=rng)
        self.assertNotEqual(before, rng.getstate())

        random.seed(8675309)
        np.random.seed(314159)
        py_state = random.getstate()
        np_state = np.random.get_state()
        nm.activity_matched_non_edge_pairs(
            [(1, 2), (3, 4), (1, 4), (3, 2)],
            pd.Series({1: 10.0, 2: 20.0, 3: 30.0, 4: 40.0, 5: 15.0, 6: 35.0}),
            {(1, 2), (3, 4), (1, 4), (3, 2)},
            bins=2,
            max_attempts=100,
            rng=random.Random(nm.SEED),
        )
        nm.shuffle_activity_matrix(pd.DataFrame([[1, 2, 3], [4, 5, 6]]), rng=random.Random(nm.SEED))
        self.assertEqual(py_state, random.getstate())
        after_np_state = np.random.get_state()
        self.assertEqual(np_state[0], after_np_state[0])
        self.assertTrue(np.array_equal(np_state[1], after_np_state[1]))
        self.assertEqual(np_state[2:], after_np_state[2:])

    def test_compute_summary_stats_values_nan_and_key_order(self) -> None:
        values = np.array([1.0, 2.0, 3.0, 0.0, -1.0])
        stats = nm.compute_summary_stats(values)

        self.assertEqual(list(stats), SUMMARY_METRICS)
        self.assertEqual(stats["mean"], float(np.mean(values)))
        self.assertEqual(stats["median"], float(np.median(values)))
        self.assertEqual(stats["std"], float(np.std(values)))
        self.assertEqual(stats["p75"], float(np.percentile(values, 75)))
        self.assertEqual(stats["p90"], float(np.percentile(values, 90)))
        self.assertEqual(stats["p95"], float(np.percentile(values, 95)))
        self.assertEqual(stats["p99"], float(np.percentile(values, 99)))
        self.assertEqual(stats["positive_fraction"], 3 / 5)

        nan_stats = nm.compute_summary_stats(np.array([np.nan, 2.0]))
        self.assertEqual(nan_stats["mean"], 2.0)
        self.assertEqual(nm.compute_summary_stats(np.array([0.0]))["positive_fraction"], 0.0)
        all_nan = nm.compute_summary_stats(np.array([np.nan, np.nan]))
        self.assertEqual(list(all_nan), SUMMARY_METRICS)
        self.assertTrue(all(math.isnan(value) for value in all_nan.values()))

    def test_window_title_suffix_preserves_current_dispatch(self) -> None:
        self.assertEqual(nm.window_title_suffix(DAY_WINDOW.lower()), "(Daily Activity)")
        self.assertEqual(nm.window_title_suffix(WEEK_WINDOW.lower()), "(Weekly Activity)")
        self.assertEqual(nm.window_title_suffix("unsupported"), "(Weekly Activity)")

    def test_activity_matched_analysis_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with patch.object(nm.plt, "show"), patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)):
                nm.run_activity_matched_analysis(
                    root / "activity_matched_non_edges",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    bins=2,
                    replicates=2,
                    subset_fraction=0.5,
                    seed=nm.SEED,
                )
            out_dir = root / "activity_matched_non_edges" / "W"
            self._assert_files(out_dir, "activity_matched")
            self._assert_replicate_csv(out_dir / "activity_matched_replicate_summary.csv", {"edge", "activity_matched_non_edge"})
            self._assert_aggregated_csv(
                out_dir / "activity_matched_aggregated_summary.csv",
                ["metric", "edge_mean", "null_mean", "p_value_null_greater_equal"],
            )

    def test_activity_matched_replicates_use_local_rngs_and_legacy_choice_args(self) -> None:
        original_random = random.Random
        original_random_state = np.random.RandomState
        py_seeds = []
        np_seeds = []
        choice_calls = []

        class RecordingRandomState:
            def __init__(self, seed: int) -> None:
                np_seeds.append(seed)
                self._delegate = original_random_state(seed)

            def choice(self, *args, **kwargs):
                choice_calls.append((args, kwargs))
                return self._delegate.choice(*args, **kwargs)

        def recording_random(seed: int) -> random.Random:
            py_seeds.append(seed)
            return original_random(seed)

        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(nm.random, "Random", side_effect=recording_random),
                patch.object(nm.np.random, "RandomState", side_effect=RecordingRandomState),
            ):
                nm.run_activity_matched_analysis(
                    root / "activity_matched_non_edges",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    bins=2,
                    replicates=2,
                    subset_fraction=0.5,
                    seed=100,
                )

        self.assertEqual(py_seeds, [100, 101])
        self.assertEqual(np_seeds, [100, 101])
        self.assertEqual(
            choice_calls,
            [
                ((6,), {"size": 3, "replace": False}),
                ((6,), {"size": 3, "replace": False}),
            ],
        )

    def test_rewired_analysis_outputs_and_swap_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(nm.nx.algorithms.swap, "directed_edge_swap", side_effect=self._deterministic_swap) as swap,
            ):
                nm.run_rewired_analysis(
                    root / "degree_preserving_rewired",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    replicates=2,
                    subset_fraction=0.5,
                    seed=nm.SEED,
                )
            out_dir = root / "degree_preserving_rewired" / "W"
            self._assert_files(out_dir, "rewired")
            self._assert_replicate_csv(out_dir / "rewired_replicate_summary.csv", {"edge", "rewired_edge"})
            self._assert_aggregated_csv(
                out_dir / "rewired_aggregated_summary.csv",
                ["metric", "edge_mean", "rewired_mean", "p_value_rewired_greater_equal"],
            )
            self.assertEqual(swap.call_count, 1)

    def test_rewired_analysis_calls_networkx_swap_with_configured_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(nm.nx.algorithms.swap, "directed_edge_swap", side_effect=lambda graph, **kwargs: graph) as swap,
            ):
                nm.run_rewired_analysis(
                    root / "rewired",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    replicates=2,
                    subset_fraction=0.5,
                    seed=nm.SEED + 7,
                )

        self.assertEqual(swap.call_count, 1)
        graph_arg = swap.call_args.args[0]
        self.assertIsInstance(graph_arg, nx.DiGraph)
        expected_swaps = max(1, int(6 * NULL_MODEL_REWIRE_SWAP_FRACTION))
        self.assertEqual(swap.call_args.kwargs["nswap"], expected_swaps)
        self.assertEqual(swap.call_args.kwargs["max_tries"], expected_swaps * 10)
        self.assertEqual(swap.call_args.kwargs["seed"], nm.SEED + 7)

    def test_time_shuffled_analysis_outputs_and_preserves_input_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            before = activity_file.read_bytes()
            with patch.object(nm.plt, "show"), patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)):
                nm.run_time_shuffled_analysis(
                    root / "time_shuffled_activity",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    replicates=2,
                    subset_fraction=0.5,
                    seed=nm.SEED,
                )
            self.assertEqual(activity_file.read_bytes(), before)
            out_dir = root / "time_shuffled_activity" / "W"
            self._assert_files(out_dir, "time_shuffled")
            self._assert_replicate_csv(out_dir / "time_shuffled_replicate_summary.csv", {"edge", "time_shuffled_edge"})
            self._assert_aggregated_csv(
                out_dir / "time_shuffled_aggregated_summary.csv",
                ["metric", "edge_mean", "shuffled_mean", "p_value_shuffled_greater_equal"],
            )

    def test_activity_matched_p_value_formula(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(nm, "activity_matched_non_edge_pairs", return_value=[(1, 3), (2, 4), (3, 5)]),
                patch.object(
                    nm,
                    "compute_lagged_covariances",
                    side_effect=[
                        np.array([1.0]),
                        np.array([2.0]),
                        np.array([3.0]),
                        np.array([1.0]),
                    ],
                ),
            ):
                nm.run_activity_matched_analysis(root / "activity", activity_file, edges_file, "src", "dst", "w", replicates=2, subset_fraction=0.5, seed=nm.SEED)
            agg = pd.read_csv(root / "activity" / "W" / "activity_matched_aggregated_summary.csv")
            self.assertEqual(float(agg.loc[agg["metric"] == "mean", "p_value_null_greater_equal"].iloc[0]), 2 / 3)

    def test_rewired_p_value_formula(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(nm.nx.algorithms.swap, "directed_edge_swap", side_effect=self._deterministic_swap),
                patch.object(
                    nm,
                    "compute_lagged_covariances",
                    side_effect=[np.array([1.0]), np.array([2.0]), np.array([3.0]), np.array([1.0])],
                ),
            ):
                nm.run_rewired_analysis(root / "rewired", activity_file, edges_file, "src", "dst", "w", replicates=2, subset_fraction=0.5, seed=nm.SEED)
            agg = pd.read_csv(root / "rewired" / "W" / "rewired_aggregated_summary.csv")
            self.assertEqual(float(agg.loc[agg["metric"] == "mean", "p_value_rewired_greater_equal"].iloc[0]), 2 / 3)

    def test_time_shuffled_p_value_formula(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            with (
                patch.object(nm.plt, "show"),
                patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)),
                patch.object(
                    nm,
                    "compute_lagged_covariances",
                    side_effect=[np.array([1.0]), np.array([2.0]), np.array([3.0]), np.array([1.0])],
                ),
            ):
                nm.run_time_shuffled_analysis(root / "time", activity_file, edges_file, "src", "dst", "w", replicates=2, subset_fraction=0.5, seed=nm.SEED)
            agg = pd.read_csv(root / "time" / "W" / "time_shuffled_aggregated_summary.csv")
            self.assertEqual(float(agg.loc[agg["metric"] == "mean", "p_value_shuffled_greater_equal"].iloc[0]), 2 / 3)

    def test_null_model_pipelines_reject_unusable_inputs_before_outputs(self) -> None:
        runners = [
            nm.run_activity_matched_analysis,
            nm.run_rewired_analysis,
            nm.run_time_shuffled_analysis,
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            valid_activity = pd.DataFrame([[1, 2], [2, 3]], index=[1, 2], columns=["t0", "t1"])
            valid_activity_file = root / "valid_activity.csv"
            valid_activity.to_csv(valid_activity_file)
            outside_edges_file = root / "outside_edges.csv"
            pd.DataFrame({"src": [99], "dst": [100]}).to_csv(outside_edges_file, index=False)

            one_user_file = root / "one_user.csv"
            pd.DataFrame([[1, 2]], index=[1], columns=["t0", "t1"]).to_csv(one_user_file)
            one_window_file = root / "one_window.csv"
            pd.DataFrame([[1], [2]], index=[1, 2], columns=["t0"]).to_csv(one_window_file)
            valid_edges_file = root / "valid_edges.csv"
            pd.DataFrame({"src": [1], "dst": [2]}).to_csv(valid_edges_file, index=False)

            for runner in runners:
                with self.assertRaisesRegex(ValueError, "no observed edges remain"):
                    runner(root / f"{runner.__name__}_no_edges", valid_activity_file, outside_edges_file, "src", "dst", "w")
                with self.assertRaisesRegex(ValueError, "at least two users"):
                    runner(root / f"{runner.__name__}_users", one_user_file, valid_edges_file, "src", "dst", "w")
                with self.assertRaisesRegex(ValueError, "at least two time windows"):
                    runner(root / f"{runner.__name__}_windows", one_window_file, valid_edges_file, "src", "dst", "w")

            self.assertEqual([], [path for path in root.iterdir() if path.is_dir()])

    def test_null_model_pipelines_reject_invalid_replicates_subset_and_bins(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            runners = [
                nm.run_activity_matched_analysis,
                nm.run_rewired_analysis,
                nm.run_time_shuffled_analysis,
            ]

            for runner in runners:
                with self.assertRaisesRegex(ValueError, "replicates"):
                    runner(root / runner.__name__, activity_file, edges_file, SOURCE_COL, DEST_COL, "w", replicates=0)
                with self.assertRaisesRegex(ValueError, "subset_fraction"):
                    runner(root / runner.__name__, activity_file, edges_file, SOURCE_COL, DEST_COL, "w", subset_fraction=0)
                with self.assertRaisesRegex(ValueError, "subset_fraction"):
                    runner(root / runner.__name__, activity_file, edges_file, SOURCE_COL, DEST_COL, "w", subset_fraction=1.1)

            with self.assertRaisesRegex(ValueError, "bins"):
                nm.run_activity_matched_analysis(
                    root / "activity_bins",
                    activity_file,
                    edges_file,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    bins=0,
                )

    def test_main_orchestration_call_order_and_arguments(self) -> None:
        activity_file = Path("activity.csv")
        edges_file = Path("edges.csv")
        calls = []

        def record(name):
            def _inner(**kwargs):
                calls.append((name, kwargs))

            return _inner

        with (
            patch.object(nm, "run_activity_matched_analysis", side_effect=record("activity")),
            patch.object(nm, "run_rewired_analysis", side_effect=record("rewired")),
            patch.object(nm, "run_time_shuffled_analysis", side_effect=record("time")),
        ):
            nm.run_null_models_analysis_pipeline("w", activity_file, edges_file, "source", "dest", seed=123)

        self.assertEqual([name for name, _ in calls], ["activity", "rewired", "time"])
        self.assertEqual(calls[0][1]["analysis_dir"], ANALYSIS_ACTIVITY_MATCHED_DIR)
        self.assertEqual(calls[1][1]["analysis_dir"], ANALYSIS_REWIRED_DIR)
        self.assertEqual(calls[2][1]["analysis_dir"], ANALYSIS_TIME_SHUFFLED_DIR)
        for _, kwargs in calls:
            self.assertEqual(kwargs["activity_matrix_file"], activity_file)
            self.assertEqual(kwargs["static_edges_file"], edges_file)
            self.assertEqual(kwargs["source_col"], "source")
            self.assertEqual(kwargs["dest_col"], "dest")
            self.assertEqual(kwargs["window_string"], "w")
            self.assertEqual(kwargs["seed"], 123)

    def test_window_dispatch_weekly_daily_and_fallback(self) -> None:
        with patch.object(nm, "run_null_models_analysis_pipeline") as pipeline:
            nm.run_null_models_pipeline_time_window(WEEK_WINDOW)
            nm.run_null_models_pipeline_time_window(DAY_WINDOW, seed=123)
            nm.run_null_models_pipeline_time_window("Z", seed=456)

        self.assertEqual(
            pipeline.call_args_list,
            [
                call(WEEK_WINDOW.lower(), W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE, SOURCE_COL, DEST_COL, seed=nm.SEED),
                call(DAY_WINDOW.lower(), D_ACTIVITY_MATRIX_FILE, D_STATIC_EDGES_FILE, SOURCE_COL, DEST_COL, seed=123),
                call("z", W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE, SOURCE_COL, DEST_COL, seed=456),
            ],
        )

    def test_window_dispatch_delegates_to_daily_exact_selector(self) -> None:
        selected = (Path("activity.csv"), Path("edges.csv"))
        with (
            patch.object(nm, "select_daily_exact_else_weekly", return_value=selected) as selector,
            patch.object(nm, "run_null_models_analysis_pipeline") as pipeline,
        ):
            nm.run_null_models_pipeline_time_window("Z", seed=456)

        selector.assert_called_once_with(
            "Z",
            (D_ACTIVITY_MATRIX_FILE, D_STATIC_EDGES_FILE),
            (W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE),
        )
        pipeline.assert_called_once_with("z", selected[0], selected[1], SOURCE_COL, DEST_COL, seed=456)

    def test_validated_input_loader_delegates_after_parameter_and_shape_checks(self) -> None:
        activity = pd.DataFrame([[1, 2], [3, 4]], index=[1, 2])
        static_edges = pd.DataFrame({SOURCE_COL: [1], DEST_COL: [2]})
        filtered = static_edges.copy()

        with (
            patch.object(nm, "load_directed_activity_inputs", return_value=(activity, static_edges)) as loader,
            patch.object(nm, "filter_directed_edges_to_activity_users", return_value=(filtered, [(1, 2)])) as edge_filter,
        ):
            loaded_activity, loaded_edges, edge_pairs = nm._load_validated_null_model_inputs(
                Path("activity.csv"),
                Path("edges.csv"),
                SOURCE_COL,
                DEST_COL,
                replicates=1,
                subset_fraction=1,
            )

        loader.assert_called_once_with(Path("activity.csv"), Path("edges.csv"))
        edge_filter.assert_called_once_with(activity, static_edges, SOURCE_COL, DEST_COL)
        self.assertIs(loaded_activity, activity)
        self.assertIs(loaded_edges, filtered)
        self.assertEqual(edge_pairs, [(1, 2)])

    def test_validated_input_loader_validation_order(self) -> None:
        with patch.object(nm, "load_directed_activity_inputs") as loader:
            with self.assertRaisesRegex(ValueError, "replicates must be at least 1"):
                nm._load_validated_null_model_inputs(
                    Path("activity.csv"),
                    Path("edges.csv"),
                    SOURCE_COL,
                    DEST_COL,
                    replicates=0,
                    subset_fraction=1,
                )
        loader.assert_not_called()

        with patch.object(nm, "load_directed_activity_inputs") as loader:
            with self.assertRaisesRegex(ValueError, "subset_fraction must be greater than 0 and at most 1"):
                nm._load_validated_null_model_inputs(
                    Path("activity.csv"),
                    Path("edges.csv"),
                    SOURCE_COL,
                    DEST_COL,
                    replicates=1,
                    subset_fraction=0,
                )
        loader.assert_not_called()

        static_edges = pd.DataFrame({"not_src": [1], "not_dst": [2]})
        for activity, message in [
            (pd.DataFrame([[1, 2]], index=[1]), "at least two users"),
            (pd.DataFrame([[1], [2]], index=[1, 2]), "at least two time windows"),
        ]:
            with (
                patch.object(nm, "load_directed_activity_inputs", return_value=(activity, static_edges)),
                patch.object(nm, "filter_directed_edges_to_activity_users") as edge_filter,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    nm._load_validated_null_model_inputs(
                        Path("activity.csv"),
                        Path("edges.csv"),
                        SOURCE_COL,
                        DEST_COL,
                        replicates=1,
                        subset_fraction=1,
                    )
            edge_filter.assert_not_called()

        valid_activity = pd.DataFrame([[1, 2], [2, 3]], index=[1, 2])
        with (
            patch.object(nm, "load_directed_activity_inputs", return_value=(valid_activity, static_edges)),
            patch.object(nm, "filter_directed_edges_to_activity_users", return_value=(static_edges.iloc[0:0], [])),
        ):
            with self.assertRaisesRegex(ValueError, "no observed edges remain after filtering to activity-matrix users"):
                nm._load_validated_null_model_inputs(
                    Path("activity.csv"),
                    Path("edges.csv"),
                    SOURCE_COL,
                    DEST_COL,
                    replicates=1,
                    subset_fraction=1,
                )

    def test_removed_loading_filtering_and_window_branch_patterns_stay_out_of_null_model_functions(self) -> None:
        module_tree = ast.parse(Path("statoverflow/analysis/null_models.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in module_tree.body if isinstance(node, ast.FunctionDef)}

        read_csv_calls = [
            node
            for node in ast.walk(functions["_load_validated_null_model_inputs"])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "read_csv"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "pd"
        ]
        self.assertEqual([], read_csv_calls)

        dispatch_ifs = [
            node
            for node in ast.walk(functions["run_null_models_pipeline_time_window"])
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "window"
        ]
        self.assertEqual([], dispatch_ifs)

    def test_notebook_module_separation(self) -> None:
        notebook = json.loads(Path("null_model_comparisons.ipynb").read_text(encoding="utf-8"))
        nb_defined = self._notebook_function_names(notebook)
        for name in EXTRACTED_FUNCTIONS | {"lagged_covariance", "compute_lagged_covariances"}:
            self.assertNotIn(name, nb_defined)
        assigned = self._notebook_assigned_names(notebook)
        self.assertFalse({"SEED", "N_REPLICATES", "SUBSET_FRACTION"} & assigned)

        self.assertTrue("Null model comparisons" in "".join(notebook["cells"][0]["source"]))
        code_sources = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertIn("from statoverflow.config import DAY_WINDOW, WEEK_WINDOW\n", code_sources[0])
        self.assertIn("from statoverflow.analysis.null_models import run_null_models_pipeline_time_window\n", code_sources[0])
        self.assertEqual(code_sources[1].strip(), "run_null_models_pipeline_time_window(window=WEEK_WINDOW)")
        self.assertEqual(code_sources[2].strip(), "run_null_models_pipeline_time_window(window=DAY_WINDOW)")

        module_tree = ast.parse(Path("statoverflow/analysis/null_models.py").read_text(encoding="utf-8"))
        module_defs = [node.name for node in module_tree.body if isinstance(node, ast.FunctionDef)]
        for name in EXTRACTED_FUNCTIONS:
            self.assertEqual(module_defs.count(name), 1)

    @staticmethod
    def _write_synthetic_inputs(root: Path) -> tuple[Path, Path, Path]:
        activity = pd.DataFrame(
            [
                [1, 2, 3, 5, 8, 13],
                [2, 3, 5, 8, 13, 21],
                [3, 5, 8, 13, 21, 34],
                [5, 8, 13, 21, 34, 55],
                [8, 13, 21, 34, 55, 89],
                [13, 21, 34, 55, 89, 144],
            ],
            index=[1, 2, 3, 4, 5, 6],  # type: ignore
            columns=[f"t{i}" for i in range(6)],  # type: ignore
        )
        edges = pd.DataFrame({"src": [1, 2, 3, 4, 5, 6, 99], "dst": [2, 3, 4, 5, 6, 1, 1]})
        activity_file = root / "activity.csv"
        edges_file = root / "edges.csv"
        activity.to_csv(activity_file)
        edges.to_csv(edges_file, index=False)
        return root, activity_file, edges_file

    @staticmethod
    def _deterministic_swap(
        graph: nx.DiGraph,
        nswap: int = 1,
        max_tries: int = 100,
        seed: Optional[int] = None,
    ) -> nx.DiGraph:
        for edge in list(graph.edges()):
            graph.remove_edge(*edge)
        graph.add_edges_from([(1, 3), (2, 4), (3, 5), (4, 6), (5, 1), (6, 2)])
        return graph

    def _assert_files(self, out_dir: Path, prefix: str) -> None:
        expected = {
            f"{prefix}_aggregated_summary.csv",
            f"{prefix}_replicate_summary.csv",
            f"{prefix}_covariance_histogram_linear.png",
            f"{prefix}_covariance_histogram_log.png",
        }
        actual_files = {path.name for path in out_dir.iterdir() if path.is_file()}
        self.assertTrue(expected <= actual_files)
        for png in [name for name in expected if name.endswith(".png")]:
            self.assertGreater((out_dir / png).stat().st_size, 0)

    def _assert_replicate_csv(self, path: Path, expected_types: set[str]) -> None:
        df = pd.read_csv(path)
        self.assertEqual(list(df.columns), ["replicate", "type", "metric", "value"])
        self.assertEqual(set(df["type"]), expected_types)
        self.assertEqual(set(df["replicate"]), {0, 1})
        self.assertEqual(list(dict.fromkeys(df["metric"])), SUMMARY_METRICS)

    def _assert_aggregated_csv(self, path: Path, expected_columns: list[str]) -> None:
        df = pd.read_csv(path)
        self.assertEqual(list(df.columns), expected_columns)
        self.assertEqual(list(df["metric"]), SUMMARY_METRICS)

    @staticmethod
    def _notebook_function_names(notebook: dict) -> set[str]:
        names = set()
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            names.update(node.name for node in tree.body if isinstance(node, ast.FunctionDef))
        return names

    @staticmethod
    def _notebook_assigned_names(notebook: dict) -> set[str]:
        names = set()
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            for node in tree.body:
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                if isinstance(node, ast.Assign):
                    names.update(target.id for target in node.targets if isinstance(target, ast.Name))
        return names


if __name__ == "__main__":
    unittest.main()
