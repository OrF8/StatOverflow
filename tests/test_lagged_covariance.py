import ast
import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from statoverflow.config import (
    ANALYSIS_LAGGED_COV_DIR,
    DAY_WINDOW,
    DEFAULT_SEED,
    DEST_COL,
    D_ACTIVITY_MATRIX_FILE,
    D_STATIC_EDGES_FILE,
    SOURCE_COL,
    WEEK_WINDOW,
    W_ACTIVITY_MATRIX_FILE,
    W_STATIC_EDGES_FILE,
)
from statoverflow.analysis import lagged_covariance as lagged


SUMMARY_COLUMNS = ["mean", "median", "std", "min", "max", "count"]
EXTRACTED_FUNCTIONS = {
    "lagged_covariance",
    "lagged_correlation",
    "compute_lagged_covariances",
    "compute_lagged_correlations",
    "sample_non_edge_pairs",
    "run_lagged_covariance_analysis",
    "run_lagged_correlation_analysis",
    "window_title_suffix",
    "plot_histogram",
    "plot_scatter",
    "run_analysis_pipeline",
    "run_analysis_pipeline_corr",
    "run_pipeline_time_window",
    "rerun_plots",
}
OUTPUT_KEY_CONSTANTS = {
    "EDGE_VALS_KEY",
    "NON_EDGE_VALS_KEY",
    "N_BINS_KEY",
    "HIST_X_LBL_KEY",
    "PAIR_MEAN_PRDCT_KEY",
    "EDGE_COVS_KEY",
    "FINITE_MASK_KEY",
}


class LaggedCovarianceTests(unittest.TestCase):
    def tearDown(self) -> None:
        lagged.plt.close("all")

    def test_lagged_covariance_known_direction_short_input_and_immutability(self) -> None:
        x = np.array([1.0, 2.0, 4.0])
        y = np.array([10.0, 20.0, 50.0])
        original_x = x.copy()
        original_y = y.copy()

        expected = np.mean((x[:-1] - x[:-1].mean()) * (y[1:] - y[1:].mean()))
        self.assertEqual(lagged.lagged_covariance(x, y), expected)
        self.assertNotEqual(
            lagged.lagged_covariance(x, y),
            lagged.lagged_covariance(y, x),
        )
        self.assertTrue(math.isnan(lagged.lagged_covariance(np.array([1.0]), y)))
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y, original_y)

    def test_lagged_correlation_cases_and_immutability(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y_positive = np.array([100.0, 2.0, 4.0, 6.0])
        y_negative = np.array([100.0, -2.0, -4.0, -6.0])
        original_x = x.copy()
        original_y = y_positive.copy()

        self.assertAlmostEqual(lagged.lagged_correlation(x, y_positive), 1.0)
        self.assertAlmostEqual(lagged.lagged_correlation(x, y_negative), -1.0)

        x_nonfinite = np.array([1.0, np.nan, 3.0, 4.0])
        y_nonfinite = np.array([0.0, 2.0, 999.0, 6.0])
        self.assertAlmostEqual(lagged.lagged_correlation(x_nonfinite, y_nonfinite), 1.0)

        self.assertTrue(math.isnan(lagged.lagged_correlation(np.array([1.0, 1.0, 1.0]), np.array([0.0, 2.0, 4.0]))))
        self.assertTrue(math.isnan(lagged.lagged_correlation(np.array([1.0, np.nan]), np.array([2.0, 3.0]))))
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y_positive, original_y)

    def test_compute_lagged_covariances_preserves_order_direction_and_missing_users(self) -> None:
        activity = pd.DataFrame(
            [[1.0, 2.0, 4.0], [10.0, 20.0, 50.0], [5.0, 3.0, 8.0]],
            index=[10, 20, 30],  # type: ignore
        )
        pairs = [(10, 20), (20, 10), (10, 99)]

        covs = lagged.compute_lagged_covariances(activity, pairs)

        self.assertEqual(len(covs), len(pairs))
        self.assertEqual(covs[0], lagged.lagged_covariance(activity.loc[10].values, activity.loc[20].values))
        self.assertEqual(covs[1], lagged.lagged_covariance(activity.loc[20].values, activity.loc[10].values))
        self.assertNotEqual(covs[0], covs[1])
        self.assertTrue(math.isnan(covs[2]))

    def test_compute_lagged_correlations_preserves_order_direction_and_missing_users(self) -> None:
        activity = pd.DataFrame(
            [[1.0, 2.0, 4.0, 8.0], [0.0, 1.0, 4.0, 9.0], [9.0, 4.0, 1.0, 0.0]],
            index=[10, 20, 30],  # type: ignore
        )
        pairs = [(10, 20), (20, 10), (10, 99)]

        corrs = lagged.compute_lagged_correlations(activity, pairs)

        self.assertEqual(len(corrs), len(pairs))
        self.assertEqual(corrs[0], lagged.lagged_correlation(activity.loc[10].values, activity.loc[20].values))
        self.assertEqual(corrs[1], lagged.lagged_correlation(activity.loc[20].values, activity.loc[10].values))
        self.assertNotEqual(corrs[0], corrs[1])
        self.assertTrue(math.isnan(corrs[2]))

    def test_sample_non_edge_pairs_returns_unique_valid_pairs(self) -> None:
        rng = random.Random(DEFAULT_SEED)
        users = [1, 2, 3, 4, 5]
        edge_set = {(1, 2), (2, 3), (3, 4)}

        pairs = lagged.sample_non_edge_pairs(users, edge_set, 6, rng=rng)

        self.assertEqual(len(pairs), 6)
        self.assertEqual(len(set(pairs)), 6)
        for src, dst in pairs:
            self.assertNotEqual(src, dst)
            self.assertNotIn((src, dst), edge_set)
            self.assertIn(src, users)
            self.assertIn(dst, users)

    def test_sample_non_edge_pairs_rejects_negative_request_without_random_draw(self) -> None:
        rng = random.Random(DEFAULT_SEED)
        state = rng.getstate()

        with self.assertRaisesRegex(ValueError, "non-negative"):
            lagged.sample_non_edge_pairs([1, 2], set(), -1, rng=rng)

        self.assertEqual(state, rng.getstate())

    def test_sample_non_edge_pairs_zero_request_returns_empty_without_random_draw(self) -> None:
        rng = random.Random(DEFAULT_SEED)
        state = rng.getstate()

        self.assertEqual([], lagged.sample_non_edge_pairs([1], set(), 0, rng=rng))

        self.assertEqual(state, rng.getstate())

    def test_sample_non_edge_pairs_rejects_one_user_saturated_and_oversized_requests(self) -> None:
        with self.assertRaisesRegex(ValueError, "insufficient directed non-edges"):
            lagged.sample_non_edge_pairs([1], set(), 1)

        saturated = {(src, dst) for src in [1, 2, 3] for dst in [1, 2, 3] if src != dst}
        with self.assertRaisesRegex(ValueError, "insufficient directed non-edges"):
            lagged.sample_non_edge_pairs([1, 2, 3], saturated, 1)

        with self.assertRaisesRegex(ValueError, "insufficient directed non-edges"):
            lagged.sample_non_edge_pairs([1, 2, 3], {(1, 2)}, 6)

    def test_sample_non_edge_pairs_feasible_request_preserves_seeded_snapshot(self) -> None:
        rng = random.Random(DEFAULT_SEED)

        pairs = lagged.sample_non_edge_pairs([1, 2, 3, 4, 5], {(1, 2), (2, 3), (3, 4)}, 6, rng=rng)

        self.assertEqual([(4, 3), (1, 5), (5, 4), (3, 2), (1, 3), (5, 2)], pairs)

    def test_sample_non_edge_pairs_uses_explicit_rng_and_preserves_global_states(self) -> None:
        users = [1, 2, 3, 4, 5]
        edge_set = {(1, 2), (2, 3), (3, 4)}
        first = lagged.sample_non_edge_pairs(users, edge_set, 6, rng=random.Random(DEFAULT_SEED))
        second = lagged.sample_non_edge_pairs(users, edge_set, 6, rng=random.Random(DEFAULT_SEED))
        different = lagged.sample_non_edge_pairs(users, edge_set, 6, rng=random.Random(DEFAULT_SEED + 1))
        self.assertEqual(first, second)
        self.assertNotEqual(first, different)

        rng = random.Random(DEFAULT_SEED)
        before = rng.getstate()
        lagged.sample_non_edge_pairs(users, edge_set, 1, rng=rng)
        self.assertNotEqual(before, rng.getstate())

        random.seed(8675309)
        np.random.seed(314159)
        py_state = random.getstate()
        np_state = np.random.get_state()
        lagged.sample_non_edge_pairs(users, edge_set, 6, rng=random.Random(DEFAULT_SEED))
        self.assertEqual(py_state, random.getstate())
        after_np_state = np.random.get_state()
        self.assertEqual(np_state[0], after_np_state[0])
        self.assertTrue(np.array_equal(np_state[1], after_np_state[1]))
        self.assertEqual(np_state[2:], after_np_state[2:])

    def test_sample_non_edge_pairs_default_is_deterministic_and_isolated(self) -> None:
        users = [1, 2, 3, 4, 5]
        edge_set = {(1, 2), (2, 3), (3, 4)}
        self.assertEqual(
            lagged.sample_non_edge_pairs(users, edge_set, 6),
            lagged.sample_non_edge_pairs(users, edge_set, 6),
        )

    def test_covariance_file_pipeline_filters_edges_and_writes_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            rng = random.Random(DEFAULT_SEED)

            edge_covs, non_edge_covs, edge_pairs, activity_matrix = lagged.run_lagged_covariance_analysis(
                root / "cov",
                activity_file,
                edges_file,
                SOURCE_COL,
                DEST_COL,
                rng=rng,
            )

            self.assertEqual(edge_pairs, [(1, 2), (2, 3), (3, 4)])
            self.assertEqual(len(edge_covs), 3)
            self.assertEqual(len(non_edge_covs), 3)
            self.assertEqual(activity_matrix.index.dtype.kind, "i")

            results = pd.read_csv(root / "cov" / "lagged_covariances.csv")
            summary = pd.read_csv(root / "cov" / "lagged_covariance_summary.csv", index_col=0)
            self.assertEqual(list(results.columns), ["type", "covariance"])
            self.assertEqual(set(results["type"]), {"edge", "non_edge"})
            self.assertEqual(list(summary.columns), SUMMARY_COLUMNS)

    def test_correlation_file_pipeline_filters_edges_and_writes_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root, activity_file, edges_file = self._write_synthetic_inputs(Path(tmpdir))
            rng = random.Random(DEFAULT_SEED)

            edge_corrs, non_edge_corrs, edge_pairs, activity_matrix = lagged.run_lagged_correlation_analysis(
                root / "corr",
                activity_file,
                edges_file,
                SOURCE_COL,
                DEST_COL,
                rng=rng,
            )

            self.assertEqual(edge_pairs, [(1, 2), (2, 3), (3, 4)])
            self.assertEqual(len(edge_corrs), 3)
            self.assertEqual(len(non_edge_corrs), 3)
            self.assertEqual(activity_matrix.index.dtype.kind, "i")

            results = pd.read_csv(root / "corr" / "lagged_correlations.csv")
            summary = pd.read_csv(root / "corr" / "lagged_correlation_summary.csv", index_col=0)
            self.assertEqual(list(results.columns), ["type", "correlation"])
            self.assertEqual(set(results["type"]), {"edge", "non_edge"})
            self.assertEqual(list(summary.columns), SUMMARY_COLUMNS)

    def test_lagged_file_analyses_reject_insufficient_users_windows_and_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            one_user = pd.DataFrame([[1, 2, 3]], index=[1], columns=["t0", "t1", "t2"])
            one_user_file = root / "one_user.csv"
            one_user.to_csv(one_user_file)
            edges_file = root / "edges.csv"
            pd.DataFrame({SOURCE_COL: [1], DEST_COL: [2]}).to_csv(edges_file, index=False)
            with self.assertRaisesRegex(ValueError, "at least two users"):
                lagged.run_lagged_covariance_analysis(root / "out_users", one_user_file, edges_file, SOURCE_COL, DEST_COL)

            one_window = pd.DataFrame([[1], [2]], index=[1, 2], columns=["t0"])
            one_window_file = root / "one_window.csv"
            one_window.to_csv(one_window_file)
            with self.assertRaisesRegex(ValueError, "at least two time windows"):
                lagged.run_lagged_covariance_analysis(root / "out_windows", one_window_file, edges_file, SOURCE_COL, DEST_COL)

            two_windows = pd.DataFrame([[1, 2], [2, 3]], index=[1, 2], columns=["t0", "t1"])
            two_window_file = root / "two_windows.csv"
            two_windows.to_csv(two_window_file)
            with self.assertRaisesRegex(ValueError, "at least three time windows"):
                lagged.run_lagged_correlation_analysis(root / "out_corr_windows", two_window_file, edges_file, SOURCE_COL, DEST_COL)

            no_retained_edges = root / "outside_edges.csv"
            pd.DataFrame({SOURCE_COL: [99], DEST_COL: [100]}).to_csv(no_retained_edges, index=False)
            two_windows_file = root / "valid_cov.csv"
            two_windows.to_csv(two_windows_file)
            with self.assertRaisesRegex(ValueError, "no observed edges remain"):
                lagged.run_lagged_covariance_analysis(root / "out_no_cov_edges", two_windows_file, no_retained_edges, SOURCE_COL, DEST_COL)

            pd.DataFrame([[1, 2, 3], [2, 3, 4]], index=[1, 2], columns=["t0", "t1", "t2"]).to_csv(two_windows_file)
            with self.assertRaisesRegex(ValueError, "no observed edges remain"):
                lagged.run_lagged_correlation_analysis(root / "out_no_corr_edges", two_windows_file, no_retained_edges, SOURCE_COL, DEST_COL)

            self.assertFalse((root / "out_users").exists())
            self.assertFalse((root / "out_windows").exists())
            self.assertFalse((root / "out_corr_windows").exists())
            self.assertFalse((root / "out_no_cov_edges").exists())
            self.assertFalse((root / "out_no_corr_edges").exists())

    def test_window_title_suffix_preserves_dispatch_behavior(self) -> None:
        self.assertEqual(lagged.window_title_suffix(DAY_WINDOW.lower()), " - Daily Activity")
        self.assertEqual(lagged.window_title_suffix(WEEK_WINDOW.lower()), " - Weekly Activity")
        self.assertEqual(lagged.window_title_suffix(DAY_WINDOW), " - Weekly Activity")
        self.assertEqual(lagged.window_title_suffix(WEEK_WINDOW), " - Weekly Activity")

    def test_plot_histogram_creates_png_scales_bins_show_and_preserves_inputs(self) -> None:
        edge_vals = np.array([0.1, 0.2, 0.3])
        non_edge_vals = np.array([0.0, 0.4])
        edge_original = edge_vals.copy()
        non_edge_original = non_edge_vals.copy()
        common_bins = np.array([0.0, 0.25, 0.5])

        with tempfile.TemporaryDirectory() as tmpdir:
            linear_path = Path(tmpdir) / "linear.png"
            log_path = Path(tmpdir) / "log.png"
            with (
                patch.object(lagged.plt, "show") as show,
                patch.object(lagged.plt, "hist", wraps=lagged.plt.hist) as hist,
                patch.object(lagged.plt, "yscale", wraps=lagged.plt.yscale) as yscale,
            ):
                lagged.plot_histogram(
                    edge_vals,
                    non_edge_vals,
                    2,
                    {"alpha": 0.6, "label": "Edges", "color": "blue"},
                    {"alpha": 0.6, "label": "Non-edges", "color": "red"},
                    "Lag",
                    "Linear",
                    linear_path,
                    common_bins=common_bins,
                )
                lagged.plot_histogram(
                    edge_vals,
                    non_edge_vals,
                    2,
                    {"alpha": 0.6, "label": "Edges", "color": "blue"},
                    {"alpha": 0.6, "label": "Non-edges", "color": "red"},
                    "Lag",
                    "Log",
                    log_path,
                    y_log=True,
                    common_bins=common_bins,
                )

            self.assertTrue(linear_path.exists())
            self.assertTrue(log_path.exists())
            self.assertGreater(linear_path.stat().st_size, 0)
            self.assertGreater(log_path.stat().st_size, 0)
            self.assertIs(hist.call_args_list[0].kwargs["bins"], common_bins)
            yscale.assert_called_once_with("log")
            self.assertEqual(show.call_count, 2)

        np.testing.assert_array_equal(edge_vals, edge_original)
        np.testing.assert_array_equal(non_edge_vals, non_edge_original)

    def test_plot_scatter_creates_png_filters_finite_values_and_preserves_inputs(self) -> None:
        pair_mean_product = np.array([1.0, 10.0, 100.0])
        edge_covs = np.array([0.5, np.nan, 1.5])
        finite_mask = np.array([True, False, True])
        original_products = pair_mean_product.copy()
        original_covs = edge_covs.copy()
        original_mask = finite_mask.copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "scatter.png"
            with (
                patch.object(lagged.plt, "show") as show,
                patch.object(lagged.plt, "scatter", wraps=lagged.plt.scatter) as scatter,
                patch.object(lagged.plt, "xscale", wraps=lagged.plt.xscale) as xscale,
            ):
                lagged.plot_scatter(pair_mean_product, edge_covs, finite_mask, output_path)

            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
            np.testing.assert_array_equal(scatter.call_args.args[0], np.array([1.0, 100.0]))
            np.testing.assert_array_equal(scatter.call_args.args[1], np.array([0.5, 1.5]))
            xscale.assert_called_once_with("log")
            show.assert_called_once()

        np.testing.assert_array_equal(pair_mean_product, original_products)
        np.testing.assert_array_equal(edge_covs, original_covs)
        np.testing.assert_array_equal(finite_mask, original_mask)

    def test_covariance_pipeline_orchestration(self) -> None:
        activity = pd.DataFrame([[1.0, 3.0, 5.0], [2.0, 4.0, 6.0], [3.0, 6.0, 9.0]], index=[1, 2, 3])  # type: ignore
        edge_covs = np.array([1.0, np.nan, 3.0])
        non_edge_covs = np.array([0.0, 2.0])
        edge_pairs = [(1, 2), (2, 3), (3, 1)]

        with (
            patch.object(
                lagged,
                "run_lagged_covariance_analysis",
                return_value=(edge_covs, non_edge_covs, edge_pairs, activity),
            ) as run_analysis,
            patch.object(lagged, "plot_histogram") as plot_histogram,
            patch.object(lagged, "plot_scatter") as plot_scatter,
        ):
            rng = random.Random(DEFAULT_SEED)
            result = lagged.run_analysis_pipeline(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", "w", rng=rng)

        run_analysis.assert_called_once_with(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", rng=rng)
        self.assertEqual(plot_histogram.call_count, 2)
        self.assertEqual(plot_scatter.call_count, 1)
        self.assertEqual(plot_histogram.call_args_list[0].kwargs["save_path"], Path("out") / "lagged_covariance_histogram_linear.png")
        self.assertEqual(plot_histogram.call_args_list[1].kwargs["save_path"], Path("out") / "lagged_covariance_histogram_log.png")
        self.assertEqual(plot_scatter.call_args.kwargs["save_path"], Path("out") / "edge_covariance_vs_mean_product.png")
        self.assertEqual(list(result.keys()), [
            lagged.EDGE_VALS_KEY,
            lagged.NON_EDGE_VALS_KEY,
            lagged.N_BINS_KEY,
            lagged.HIST_X_LBL_KEY,
            lagged.PAIR_MEAN_PRDCT_KEY,
            lagged.EDGE_COVS_KEY,
            lagged.FINITE_MASK_KEY,
        ])
        self.assertEqual(result[lagged.N_BINS_KEY], int(np.ceil(np.log2(2) + 1)))
        np.testing.assert_array_equal(result[lagged.PAIR_MEAN_PRDCT_KEY], np.array([12.0, 24.0, 18.0]))

    def test_correlation_pipeline_orchestration(self) -> None:
        edge_corrs = np.array([1.0, -1.0, np.nan])
        non_edge_corrs = np.array([0.5, -0.5])

        with (
            patch.object(
                lagged,
                "run_lagged_correlation_analysis",
                return_value=(edge_corrs, non_edge_corrs, [(1, 2)], pd.DataFrame()),
            ) as run_analysis,
            patch.object(lagged, "plot_histogram") as plot_histogram,
            patch.object(lagged, "plot_scatter") as plot_scatter,
        ):
            rng = random.Random(DEFAULT_SEED)
            result = lagged.run_analysis_pipeline_corr(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", "d", rng=rng)

        run_analysis.assert_called_once_with(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", rng=rng)
        self.assertEqual(plot_histogram.call_count, 2)
        plot_scatter.assert_not_called()
        self.assertEqual(plot_histogram.call_args_list[0].kwargs["save_path"], Path("out") / "lagged_correlation_histogram_linear.png")
        self.assertEqual(plot_histogram.call_args_list[1].kwargs["save_path"], Path("out") / "lagged_correlation_histogram_log.png")
        np.testing.assert_array_equal(plot_histogram.call_args_list[0].kwargs["common_bins"], np.linspace(-1, 1, 3))
        self.assertEqual(list(result.keys()), [
            lagged.EDGE_VALS_KEY,
            lagged.NON_EDGE_VALS_KEY,
            lagged.N_BINS_KEY,
            lagged.HIST_X_LBL_KEY,
            lagged.EDGE_COVS_KEY,
        ])
        np.testing.assert_array_equal(result[lagged.EDGE_COVS_KEY], edge_corrs)

    def test_lagged_plotting_pipelines_reject_no_finite_edge_statistics(self) -> None:
        activity = pd.DataFrame([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], index=[1, 2])  # type: ignore

        with patch.object(
            lagged,
            "run_lagged_covariance_analysis",
            return_value=(np.array([np.nan]), np.array([0.0]), [(1, 2)], activity),
        ):
            with self.assertRaisesRegex(ValueError, "no finite edge"):
                lagged.run_analysis_pipeline(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", "w")

        with patch.object(
            lagged,
            "run_lagged_correlation_analysis",
            return_value=(np.array([np.nan]), np.array([0.0]), [(1, 2)], activity),
        ):
            with self.assertRaisesRegex(ValueError, "no finite edge"):
                lagged.run_analysis_pipeline_corr(Path("out"), Path("activity.csv"), Path("edges.csv"), "src", "dst", "w")

    def test_plot_histogram_without_explicit_bins_rejects_empty_or_no_finite_inputs(self) -> None:
        args = {"alpha": 0.6, "label": "Edges", "color": "blue"}
        non_edge_args = {"alpha": 0.6, "label": "Non-edges", "color": "red"}

        with self.assertRaisesRegex(ValueError, "no finite"):
            lagged.plot_histogram(np.array([]), np.array([]), 3, args, non_edge_args, "x", "title", Path("out.png"))

        with self.assertRaisesRegex(ValueError, "no finite"):
            lagged.plot_histogram(
                np.array([np.nan, np.inf]),
                np.array([np.nan, -np.inf]),
                3,
                args,
                non_edge_args,
                "x",
                "title",
                Path("out.png"),
            )

    def test_window_dispatch_all_cases(self) -> None:
        with (
            patch.object(lagged, "run_analysis_pipeline", return_value={"kind": "cov"}) as cov,
            patch.object(lagged, "run_analysis_pipeline_corr", return_value={"kind": "corr"}) as corr,
        ):
            rng = random.Random(DEFAULT_SEED)
            self.assertEqual(lagged.run_pipeline_time_window(WEEK_WINDOW, is_corr=False, rng=rng), {"kind": "cov"})
            self.assertEqual(lagged.run_pipeline_time_window(DAY_WINDOW, is_corr=False, rng=rng), {"kind": "cov"})
            self.assertEqual(lagged.run_pipeline_time_window("Z", is_corr=False, rng=rng), {"kind": "cov"})
            self.assertEqual(lagged.run_pipeline_time_window(WEEK_WINDOW, is_corr=True, rng=rng), {"kind": "corr"})
            self.assertEqual(lagged.run_pipeline_time_window(DAY_WINDOW, is_corr=True, rng=rng), {"kind": "corr"})
            self.assertEqual(lagged.run_pipeline_time_window("Z", is_corr=True, rng=rng), {"kind": "corr"})

        self.assertEqual(cov.call_args_list[0].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / WEEK_WINDOW,
            "activity_matrix_file": W_ACTIVITY_MATRIX_FILE,
            "static_edges_file": W_STATIC_EDGES_FILE,
            "window_string": WEEK_WINDOW.lower(),
            "rng": rng,
        })
        self.assertEqual(cov.call_args_list[1].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / DAY_WINDOW,
            "activity_matrix_file": D_ACTIVITY_MATRIX_FILE,
            "static_edges_file": D_STATIC_EDGES_FILE,
            "window_string": DAY_WINDOW.lower(),
            "rng": rng,
        })
        self.assertEqual(cov.call_args_list[2].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / "Z",
            "activity_matrix_file": W_ACTIVITY_MATRIX_FILE,
            "static_edges_file": W_STATIC_EDGES_FILE,
            "window_string": "z",
            "rng": rng,
        })
        self.assertEqual(corr.call_args_list[0].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / WEEK_WINDOW,
            "activity_matrix_file": W_ACTIVITY_MATRIX_FILE,
            "static_edges_file": W_STATIC_EDGES_FILE,
            "window_string": WEEK_WINDOW.lower(),
            "rng": rng,
        })
        self.assertEqual(corr.call_args_list[1].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / DAY_WINDOW,
            "activity_matrix_file": D_ACTIVITY_MATRIX_FILE,
            "static_edges_file": D_STATIC_EDGES_FILE,
            "window_string": DAY_WINDOW.lower(),
            "rng": rng,
        })
        self.assertEqual(corr.call_args_list[2].kwargs, {
            "analysis_root": ANALYSIS_LAGGED_COV_DIR / "Z",
            "activity_matrix_file": W_ACTIVITY_MATRIX_FILE,
            "static_edges_file": W_STATIC_EDGES_FILE,
            "window_string": "z",
            "rng": rng,
        })

    def test_window_dispatch_delegates_to_daily_exact_selector(self) -> None:
        selected = (Path("activity.csv"), Path("edges.csv"))
        with (
            patch.object(lagged, "select_daily_exact_else_weekly", return_value=selected) as selector,
            patch.object(lagged, "run_analysis_pipeline", return_value={}) as cov,
        ):
            rng = random.Random(DEFAULT_SEED)
            lagged.run_pipeline_time_window("Z", rng=rng)

        selector.assert_called_once_with(
            "Z",
            (D_ACTIVITY_MATRIX_FILE, D_STATIC_EDGES_FILE),
            (W_ACTIVITY_MATRIX_FILE, W_STATIC_EDGES_FILE),
        )
        self.assertEqual(cov.call_args.kwargs["activity_matrix_file"], selected[0])
        self.assertEqual(cov.call_args.kwargs["static_edges_file"], selected[1])
        self.assertIs(cov.call_args.kwargs["rng"], rng)

    def test_file_analyses_delegate_to_directed_loading_and_filtering_helpers(self) -> None:
        filtered = pd.DataFrame({SOURCE_COL: [1], DEST_COL: [2]})
        rng = random.Random(DEFAULT_SEED)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            activity = pd.DataFrame([[1, 2], [3, 4]], index=[1, 2])
            static_edges = pd.DataFrame({SOURCE_COL: [1], DEST_COL: [2]})
            with (
                patch.object(lagged, "load_directed_activity_inputs", return_value=(activity, static_edges)) as loader,
                patch.object(lagged, "filter_directed_edges_to_activity_users", return_value=(filtered, [(1, 2)])) as edge_filter,
                patch.object(lagged, "compute_lagged_covariances", side_effect=[np.array([1.0]), np.array([0.0])]),
                patch.object(lagged, "sample_non_edge_pairs", return_value=[(2, 1)]),
            ):
                edge_covs, non_edge_covs, edge_pairs, loaded_activity = lagged.run_lagged_covariance_analysis(
                    root / "cov",
                    Path("activity.csv"),
                    Path("edges.csv"),
                    SOURCE_COL,
                    DEST_COL,
                    rng=rng,
                )

            loader.assert_called_once_with(Path("activity.csv"), Path("edges.csv"))
            edge_filter.assert_called_once_with(activity, static_edges, SOURCE_COL, DEST_COL)
            self.assertEqual(edge_pairs, [(1, 2)])
            self.assertIs(loaded_activity, activity)
            np.testing.assert_array_equal(edge_covs, np.array([1.0]))
            np.testing.assert_array_equal(non_edge_covs, np.array([0.0]))

            activity_corr = pd.DataFrame([[1, 2, 3], [3, 4, 5]], index=[1, 2])
            with (
                patch.object(lagged, "load_directed_activity_inputs", return_value=(activity_corr, static_edges)) as loader,
                patch.object(lagged, "filter_directed_edges_to_activity_users", return_value=(filtered, [(1, 2)])) as edge_filter,
                patch.object(lagged, "compute_lagged_correlations", side_effect=[np.array([1.0]), np.array([0.0])]),
                patch.object(lagged, "sample_non_edge_pairs", return_value=[(2, 1)]),
            ):
                edge_corrs, non_edge_corrs, edge_pairs, loaded_activity = lagged.run_lagged_correlation_analysis(
                    root / "corr",
                    Path("activity.csv"),
                    Path("edges.csv"),
                    SOURCE_COL,
                    DEST_COL,
                    rng=rng,
                )

            loader.assert_called_once_with(Path("activity.csv"), Path("edges.csv"))
            edge_filter.assert_called_once_with(activity_corr, static_edges, SOURCE_COL, DEST_COL)
            self.assertEqual(edge_pairs, [(1, 2)])
            self.assertIs(loaded_activity, activity_corr)
            np.testing.assert_array_equal(edge_corrs, np.array([1.0]))
            np.testing.assert_array_equal(non_edge_corrs, np.array([0.0]))

    def test_validation_order_rejects_activity_shape_before_edge_column_filtering(self) -> None:
        static_edges = pd.DataFrame({"not_src": [1], "not_dst": [2]})
        cases = [
            (
                lagged.run_lagged_covariance_analysis,
                pd.DataFrame([[1, 2]], index=[1]),
                "at least two users",
            ),
            (
                lagged.run_lagged_covariance_analysis,
                pd.DataFrame([[1], [2]], index=[1, 2]),
                "at least two time windows",
            ),
            (
                lagged.run_lagged_correlation_analysis,
                pd.DataFrame([[1, 2], [2, 3]], index=[1, 2]),
                "at least three time windows",
            ),
        ]

        for runner, activity, message in cases:
            with (
                patch.object(lagged, "load_directed_activity_inputs", return_value=(activity, static_edges)),
                patch.object(lagged, "filter_directed_edges_to_activity_users") as edge_filter,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    runner(Path("out"), Path("activity.csv"), Path("edges.csv"), SOURCE_COL, DEST_COL)
            edge_filter.assert_not_called()

    def test_removed_loading_filtering_and_window_branch_patterns_stay_out_of_lagged_functions(self) -> None:
        module_tree = ast.parse(Path("statoverflow/analysis/lagged_covariance.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in module_tree.body if isinstance(node, ast.FunctionDef)}

        for name in ["run_lagged_covariance_analysis", "run_lagged_correlation_analysis"]:
            calls = [
                node
                for node in ast.walk(functions[name])
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "read_csv"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "pd"
            ]
            self.assertEqual([], calls)

        dispatch_ifs = [
            node
            for node in ast.walk(functions["run_pipeline_time_window"])
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "window"
        ]
        self.assertEqual([], dispatch_ifs)

    def test_rerun_plots_forwards_expected_values(self) -> None:
        edge_vals = np.array([1.0, 2.0])
        non_edge_vals = np.array([0.0, 3.0])
        pair_mean_product = np.array([10.0, 20.0])
        edge_covs = np.array([1.0, 2.0])
        finite_mask = np.array([True, True])

        with (
            patch.object(lagged, "plot_histogram") as plot_histogram,
            patch.object(lagged, "plot_scatter") as plot_scatter,
        ):
            lagged.rerun_plots(edge_vals, non_edge_vals, 3, "w", "Lag", Path("out"), pair_mean_product, edge_covs, finite_mask)

        self.assertEqual(plot_histogram.call_count, 2)
        self.assertEqual(plot_scatter.call_count, 1)
        self.assertEqual(plot_histogram.call_args_list[0].kwargs["save_path"], Path("out") / "lagged_covariance_histogram_linear.png")
        self.assertEqual(plot_histogram.call_args_list[1].kwargs["save_path"], Path("out") / "lagged_covariance_histogram_log.png")
        self.assertEqual(plot_scatter.call_args.kwargs["save_path"], Path("out") / "edge_covariance_vs_mean_product.png")
        np.testing.assert_array_equal(plot_scatter.call_args.kwargs["pair_mean_product"], pair_mean_product)
        np.testing.assert_array_equal(plot_scatter.call_args.kwargs["edge_covs"], edge_covs)
        np.testing.assert_array_equal(plot_scatter.call_args.kwargs["finite_mask"], finite_mask)

    def test_notebook_no_longer_defines_extracted_functions_or_constants(self) -> None:
        notebook = json.loads(Path("lagged_covariance_analysis.ipynb").read_text(encoding="utf-8"))
        active_sources = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell.get("cell_type") == "code"]

        for source in active_sources:
            tree = ast.parse(source)
            defined_functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            assigned_names = {
                target.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            annotated_names = {
                node.target.id
                for node in ast.walk(tree)
                if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
            }
            self.assertFalse(EXTRACTED_FUNCTIONS & defined_functions)
            self.assertFalse(OUTPUT_KEY_CONSTANTS & (assigned_names | annotated_names))

        weekly_cells = [source for source in active_sources if "week_res_dict = run_pipeline_time_window" in source]
        daily_cells = [source for source in active_sources if "day_res_dict = run_pipeline_time_window" in source]
        self.assertEqual(len(weekly_cells), 1)
        self.assertEqual(len(daily_cells), 1)
        self.assertIn("window=WEEK_WINDOW", weekly_cells[0])
        self.assertIn("is_corr=True", weekly_cells[0])
        self.assertIn("rng=rng", weekly_cells[0])
        self.assertIn("window=DAY_WINDOW", daily_cells[0])
        self.assertIn("is_corr=True", daily_cells[0])
        self.assertIn("rng=rng", daily_cells[0])
        self.assertIn("import random", active_sources[0])
        self.assertIn("DEFAULT_SEED", active_sources[0])
        self.assertEqual(sum(source.count("rng = random.Random(DEFAULT_SEED)") for source in active_sources), 1)

        module_tree = ast.parse(Path("statoverflow/analysis/lagged_covariance.py").read_text(encoding="utf-8"))
        module_definitions = [node.name for node in ast.walk(module_tree) if isinstance(node, ast.FunctionDef)]
        for function_name in EXTRACTED_FUNCTIONS:
            self.assertEqual(module_definitions.count(function_name), 1)

    @staticmethod
    def _write_synthetic_inputs(root: Path) -> tuple[Path, Path, Path]:
        activity = pd.DataFrame(
            [
                [1, 3, 2, 5, 4],
                [2, 1, 4, 3, 8],
                [0, 2, 1, 4, 1],
                [5, 3, 6, 2, 7],
                [3, 5, 2, 6, 4],
            ],
            index=[1, 2, 3, 4, 5],  # type: ignore
            columns=["t0", "t1", "t2", "t3", "t4"],  # type: ignore
        )
        edges = pd.DataFrame(
            {
                SOURCE_COL: [1, 2, 3, 99, 1],
                DEST_COL: [2, 3, 4, 1, 99],
            }
        )
        activity_file = root / "activity.csv"
        edges_file = root / "edges.csv"
        activity.to_csv(activity_file)
        edges.to_csv(edges_file, index=False)
        return root, activity_file, edges_file


if __name__ == "__main__":
    unittest.main()
