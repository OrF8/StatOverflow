import ast
import gzip
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from statoverflow.config import (
    ACTIVE_TIME_WINDOWS_COL,
    ACTIVITY_COL,
    DATA_FILE,
    DAY_WINDOW,
    DEST_COL,
    D_MIN_ACTIVE_WINDOWS,
    D_MIN_ACTIVITY,
    EDGE_RETENTION_FRACTION_COL,
    FANO_FACTOR_COL,
    MEAN_ACTIVITY_COL,
    MIN_ACTIVE_WINDOWS_COL,
    MIN_TOTAL_ACTIVITY_COL,
    NUM_STATIC_EDGES_COL,
    NUM_TEMPORAL_EDGES_COL,
    NUM_USERS_COL,
    PREPROCESSING_RES_DIR,
    SOURCE_COL,
    TIME_WINDOW_COL,
    TIMESTAMP_COL,
    TOTAL_ACTIVITY_COL,
    USER_COL,
    VAR_ACTIVITY_COL,
    WEEK_WINDOW,
    W_MIN_ACTIVE_WINDOWS,
    W_MIN_ACTIVITY,
)
from statoverflow import preprocessing as pp


class PreprocessingTests(unittest.TestCase):
    def test_add_datetime_column_converts_without_mutating_input(self) -> None:
        edges = pd.DataFrame({TIMESTAMP_COL: [0, 86_400]})

        result = pp.add_datetime_column(edges)

        self.assertNotIn("datetime", edges.columns)
        self.assertIn("datetime", result.columns)
        self.assertEqual(list(result["datetime"]), [pd.Timestamp("1970-01-01"), pd.Timestamp("1970-01-02")])

    def test_add_time_window_column_daily_weekly_and_explicit_start(self) -> None:
        edges = pd.DataFrame({
            "datetime": [
                pd.Timestamp("2020-01-01"),
                pd.Timestamp("2020-01-02"),
                pd.Timestamp("2020-01-08"),
            ]
        })

        daily = pp.add_time_window_column(edges, DAY_WINDOW)
        weekly = pp.add_time_window_column(edges, WEEK_WINDOW)
        explicit = pp.add_time_window_column(edges, DAY_WINDOW, start_time=pd.Timestamp("2019-12-31"))  # type: ignore

        self.assertNotIn(TIME_WINDOW_COL, edges.columns)
        self.assertEqual(list(daily[TIME_WINDOW_COL]), [0, 1, 7])
        self.assertEqual(list(weekly[TIME_WINDOW_COL]), [0, 0, 1])
        self.assertEqual(list(explicit[TIME_WINDOW_COL]), [1, 2, 8])

    @staticmethod
    def test_compute_user_total_activity_exact_output() -> None:
        edges = pd.DataFrame({SOURCE_COL: [2, 1, 2, 3, 1, 2]})

        result = pp.compute_user_total_activity(edges)

        expected = pd.DataFrame({USER_COL: [1, 2, 3], TOTAL_ACTIVITY_COL: [2, 3, 1]})
        pd.testing.assert_frame_equal(result, expected)

    @staticmethod
    def test_build_user_metadata_counts_total_and_active_windows() -> None:
        edges = pd.DataFrame({
            SOURCE_COL: [2, 1, 2, 3, 1, 2],
            TIME_WINDOW_COL: [0, 0, 1, 1, 0, 1],
        })

        result = pp.build_user_metadata(edges)

        expected = pd.DataFrame({
            USER_COL: [1, 2, 3],
            TOTAL_ACTIVITY_COL: [2, 3, 1],
            ACTIVE_TIME_WINDOWS_COL: [1, 2, 1],
        })
        pd.testing.assert_frame_equal(result, expected)

    def test_get_active_users_applies_total_and_window_thresholds_inclusively(self) -> None:
        edges = pd.DataFrame({
            SOURCE_COL: [1, 1, 2, 2, 2, 3],
            DEST_COL: [9, 8, 7, 6, 5, 4],
            TIME_WINDOW_COL: [0, 1, 0, 0, 1, 2],
        })

        total_only = pp.get_active_users(edges, min_total_activity=2)
        with_windows = pp.get_active_users(edges, min_total_activity=2, min_active_windows=2)

        self.assertEqual(list(total_only), [1, 2])
        self.assertEqual(list(with_windows), [1, 2])
        self.assertEqual(list(pp.get_active_users(edges, min_total_activity=3, min_active_windows=2)), [2])

    @staticmethod
    def test_filter_edges_to_active_sources_uses_only_sources_without_mutating() -> None:
        edges = pd.DataFrame({
            SOURCE_COL: [1, 2, 3],
            DEST_COL: [3, 1, 2],
            TIMESTAMP_COL: [10, 20, 30],
        })
        original = edges.copy()

        result = pp.filter_edges_to_active_sources(edges, pd.Series([1]))

        pd.testing.assert_frame_equal(edges, original)
        pd.testing.assert_frame_equal(result.reset_index(drop=True), edges.iloc[[0]].reset_index(drop=True))

    @staticmethod
    def test_aggregate_activity_long_counts_user_windows() -> None:
        edges = pd.DataFrame({
            SOURCE_COL: [2, 1, 2, 1, 1],
            TIME_WINDOW_COL: [1, 0, 1, 0, 2],
        })

        result = pp.aggregate_activity_long(edges)

        expected = pd.DataFrame({
            USER_COL: [1, 1, 2],
            TIME_WINDOW_COL: [0, 2, 1],
            ACTIVITY_COL: [2, 1, 2],
        })
        pd.testing.assert_frame_equal(result, expected)

    def test_build_activity_matrix_sorts_windows_and_controls_missing_values(self) -> None:
        activity_long = pd.DataFrame({
            USER_COL: [2, 1, 1],
            TIME_WINDOW_COL: [2, 0, 2],
            ACTIVITY_COL: [5, 1, 3],
        })

        filled = pp.build_activity_matrix(activity_long, all_time_windows=[0, 1, 2, 3], fill_missing=True)
        unfilled = pp.build_activity_matrix(activity_long, all_time_windows=[0, 1, 2], fill_missing=False)

        expected = pd.DataFrame(
            [[1.0, 0.0, 3.0, 0.0], [0.0, 0.0, 5.0, 0.0]],
            index=pd.Index([1, 2], name=USER_COL),
            columns=pd.Index([0, 1, 2, 3], name=TIME_WINDOW_COL),
        )
        pd.testing.assert_frame_equal(filled, expected)
        self.assertTrue(math.isnan(unfilled.loc[1, 1]))
        self.assertTrue(math.isnan(unfilled.loc[2, 0]))

    def test_build_activity_matrix_empty_without_explicit_windows_raises(self) -> None:
        activity_long = pd.DataFrame(columns=[USER_COL, TIME_WINDOW_COL, ACTIVITY_COL])

        with self.assertRaisesRegex(ValueError, "empty activity data"):
            pp.build_activity_matrix(activity_long)

    def test_build_activity_matrix_empty_with_explicit_windows_preserves_behavior(self) -> None:
        activity_long = pd.DataFrame(columns=[USER_COL, TIME_WINDOW_COL, ACTIVITY_COL])

        result = pp.build_activity_matrix(activity_long, all_time_windows=[0, 1, 2])

        expected = pd.DataFrame(
            index=pd.Index([], name=USER_COL),
            columns=pd.Index([0, 1, 2], name=TIME_WINDOW_COL),
            dtype=float,
        )
        pd.testing.assert_frame_equal(result, expected)

    def test_compute_activity_statistics_uses_population_variance_and_nan_fano(self) -> None:
        matrix = pd.DataFrame(
            [[1, 2, 3], [0, 0, 0], [0, 3, 0]],
            index=pd.Index([1, 2, 3], name=USER_COL),
            columns=[0, 1, 2],  # type: ignore
        )

        result = pp.compute_activity_statistics(matrix)

        self.assertEqual(list(result.columns), [
            USER_COL,
            MEAN_ACTIVITY_COL,
            VAR_ACTIVITY_COL,
            TOTAL_ACTIVITY_COL,
            ACTIVE_TIME_WINDOWS_COL,
            FANO_FACTOR_COL,
        ])
        self.assertEqual(list(result[USER_COL]), [1, 2, 3])
        self.assertAlmostEqual(result.iloc[0][MEAN_ACTIVITY_COL], 2.0)
        self.assertAlmostEqual(result.iloc[0][VAR_ACTIVITY_COL], 2 / 3)
        self.assertEqual(result.iloc[0][TOTAL_ACTIVITY_COL], 6)
        self.assertEqual(result.iloc[0][ACTIVE_TIME_WINDOWS_COL], 3)
        self.assertAlmostEqual(result.iloc[0][FANO_FACTOR_COL], 1 / 3)
        self.assertTrue(math.isnan(result.iloc[1][FANO_FACTOR_COL]))
        self.assertAlmostEqual(result.iloc[2][FANO_FACTOR_COL], 2.0)

    @staticmethod
    def test_build_static_interaction_graph_edges_deduplicates_directed_edges() -> None:
        edges = pd.DataFrame({
            SOURCE_COL: [1, 1, 2, 2],
            DEST_COL: [2, 2, 1, 3],
            TIMESTAMP_COL: [10, 20, 30, 40],
        })

        result = pp.build_static_interaction_graph_edges(edges)

        expected = pd.DataFrame({SOURCE_COL: [1, 2, 2], DEST_COL: [2, 1, 3]})
        pd.testing.assert_frame_equal(result, expected)

    def test_compute_user_degrees_includes_source_only_destination_only_and_both(self) -> None:
        static_edges = pd.DataFrame({
            SOURCE_COL: [1, 1, 2, 4],
            DEST_COL: [2, 3, 3, 2],
        })

        result = pp.compute_user_degrees(static_edges)

        expected = pd.DataFrame({
            USER_COL: [1, 2, 3, 4],
            "out_degree": [2, 1, 0, 1],
            "in_degree": [0, 2, 2, 0],
            "total_degree": [2, 3, 2, 1],
        })
        pd.testing.assert_frame_equal(result, expected)
        self.assertEqual(str(result["out_degree"].dtype), "int64")
        self.assertEqual(str(result["in_degree"].dtype), "int64")
        self.assertEqual(str(result["total_degree"].dtype), "int64")

    def test_save_dataframe_creates_parents_and_respects_index_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            df = pd.DataFrame({"value": [10, 20]}, index=pd.Index(["a", "b"], name="id"))

            no_index_path = tmp_path / "nested" / "no_index.csv"
            with_index_path = tmp_path / "nested" / "with_index.csv"
            pp.save_dataframe(df, no_index_path, save_index=False)
            pp.save_dataframe(df, with_index_path, save_index=True)

            self.assertTrue(no_index_path.exists())
            self.assertTrue(with_index_path.exists())
            pd.testing.assert_frame_equal(pd.read_csv(no_index_path), pd.DataFrame({"value": [10, 20]}))
            pd.testing.assert_frame_equal(
                pd.read_csv(with_index_path),
                pd.DataFrame({"id": ["a", "b"], "value": [10, 20]}),
            )

    @staticmethod
    def test_run_pipeline_time_window_dispatches_configured_thresholds_and_paths() -> None:
        with patch.object(pp, "run_preprocessing_pipeline") as run_pipeline:
            pp.run_pipeline_time_window(WEEK_WINDOW)

        run_pipeline.assert_called_once_with(
            output_dir=PREPROCESSING_RES_DIR,
            raw_file_path=DATA_FILE,
            window=WEEK_WINDOW,
            min_total_activity=W_MIN_ACTIVITY,
            min_active_windows=W_MIN_ACTIVE_WINDOWS,
        )

        with patch.object(pp, "run_preprocessing_pipeline") as run_pipeline:
            pp.run_pipeline_time_window(DAY_WINDOW)

        run_pipeline.assert_called_once_with(
            output_dir=PREPROCESSING_RES_DIR,
            raw_file_path=DATA_FILE,
            window=DAY_WINDOW,
            min_total_activity=D_MIN_ACTIVITY,
            min_active_windows=D_MIN_ACTIVE_WINDOWS,
        )

        with patch.object(pp, "run_preprocessing_pipeline") as run_pipeline:
            pp.run_pipeline_time_window("Z")

        run_pipeline.assert_called_once_with(
            output_dir=PREPROCESSING_RES_DIR,
            raw_file_path=DATA_FILE,
            window="Z",
            min_total_activity=W_MIN_ACTIVITY,
            min_active_windows=W_MIN_ACTIVE_WINDOWS,
        )

    @staticmethod
    def test_run_pipeline_time_window_delegates_to_daily_exact_selector() -> None:
        with (
            patch.object(pp, "select_daily_exact_else_weekly", return_value=(123, 456)) as selector,
            patch.object(pp, "run_preprocessing_pipeline") as run_pipeline,
        ):
            pp.run_pipeline_time_window("Z")

        selector.assert_called_once_with(
            "Z",
            (D_MIN_ACTIVITY, D_MIN_ACTIVE_WINDOWS),
            (W_MIN_ACTIVITY, W_MIN_ACTIVE_WINDOWS),
        )
        run_pipeline.assert_called_once_with(
            output_dir=PREPROCESSING_RES_DIR,
            raw_file_path=DATA_FILE,
            window="Z",
            min_total_activity=123,
            min_active_windows=456,
        )

    def test_run_pipeline_time_window_has_no_local_window_dispatch_branch(self) -> None:
        module_tree = ast.parse(Path("statoverflow/preprocessing.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        dispatch_ifs = [
            node
            for node in ast.walk(functions["run_pipeline_time_window"])
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "window"
        ]
        self.assertEqual([], dispatch_ifs)

    def test_tiny_end_to_end_preprocessing_pipeline_writes_expected_outputs(self) -> None:
        rows = [
            "1 2 0\n",
            "1 2 86400\n",
            "1 3 172800\n",
            "2 1 0\n",
            "3 1 259200\n",
            "2 3 604800\n",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "edges.txt.gz"
            with gzip.open(raw_path, "wt") as raw_file:
                raw_file.writelines(rows)

            pp.run_preprocessing_pipeline(
                output_dir=tmp_path / "out",
                raw_file_path=raw_path,
                window=DAY_WINDOW,
                min_total_activity=2,
                min_active_windows=1,
            )

            output_dir = tmp_path / "out" / DAY_WINDOW
            suffix = "min_activity_2_min_windows_1"
            expected_files = {
                f"filtered_edges_{suffix}.csv",
                f"activity_long_{suffix}.csv",
                f"activity_matrix_{suffix}.csv",
                f"activity_stats_{suffix}.csv",
                f"static_edges_{suffix}.csv",
                f"user_metadata_{suffix}.csv",
                f"user_degrees_{suffix}.csv",
            }
            self.assertEqual({path.name for path in output_dir.glob("*.csv")}, expected_files)

            filtered_edges = pd.read_csv(output_dir / f"filtered_edges_{suffix}.csv")
            self.assertEqual(list(filtered_edges[SOURCE_COL]), [1, 1, 1, 2, 2])

            activity_long = pd.read_csv(output_dir / f"activity_long_{suffix}.csv")
            expected_long = pd.DataFrame({
                USER_COL: [1, 1, 1, 2, 2],
                TIME_WINDOW_COL: [0, 1, 2, 0, 7],
                ACTIVITY_COL: [1, 1, 1, 1, 1],
            })
            pd.testing.assert_frame_equal(activity_long, expected_long)

            matrix = pd.read_csv(output_dir / f"activity_matrix_{suffix}.csv", index_col=0)
            self.assertEqual(list(matrix.index), [1, 2])
            self.assertEqual(list(matrix.columns), [str(i) for i in range(8)])
            self.assertEqual(matrix.loc[1, "0"], 1.0)
            self.assertEqual(matrix.loc[1, "3"], 0.0)
            self.assertEqual(matrix.loc[2, "7"], 1.0)

            stats = pd.read_csv(output_dir / f"activity_stats_{suffix}.csv")
            self.assertEqual(list(stats.columns), [
                USER_COL,
                MEAN_ACTIVITY_COL,
                VAR_ACTIVITY_COL,
                TOTAL_ACTIVITY_COL,
                ACTIVE_TIME_WINDOWS_COL,
                FANO_FACTOR_COL,
            ])
            self.assertAlmostEqual(stats.loc[0, MEAN_ACTIVITY_COL], 3 / 8)
            self.assertAlmostEqual(stats.loc[0, TOTAL_ACTIVITY_COL], 3)
            self.assertAlmostEqual(stats.loc[1, TOTAL_ACTIVITY_COL], 2)

            static_edges = pd.read_csv(output_dir / f"static_edges_{suffix}.csv")
            expected_static = pd.DataFrame({SOURCE_COL: [1, 1, 2, 2], DEST_COL: [2, 3, 1, 3]})
            pd.testing.assert_frame_equal(static_edges, expected_static)

            metadata = pd.read_csv(output_dir / f"user_metadata_{suffix}.csv")
            expected_metadata = pd.DataFrame({
                USER_COL: [1, 2],
                TOTAL_ACTIVITY_COL: [3, 2],
                ACTIVE_TIME_WINDOWS_COL: [3, 2],
            })
            pd.testing.assert_frame_equal(metadata, expected_metadata)

            degrees = pd.read_csv(output_dir / f"user_degrees_{suffix}.csv")
            expected_degrees = pd.DataFrame({
                USER_COL: [1, 2, 3],
                "out_degree": [2, 2, 0],
                "in_degree": [1, 1, 2],
                "total_degree": [3, 3, 2],
            })
            pd.testing.assert_frame_equal(degrees, expected_degrees)

    def test_plot_all_threshold_diagnostics_writes_figures(self) -> None:
        diagnostics = pd.DataFrame({
            MIN_TOTAL_ACTIVITY_COL: [1, 2],
            MIN_ACTIVE_WINDOWS_COL: [None, None],
            NUM_USERS_COL: [3, 2],
            NUM_TEMPORAL_EDGES_COL: [5, 4],
            NUM_STATIC_EDGES_COL: [4, 3],
            EDGE_RETENTION_FRACTION_COL: [1.0, 0.8],
        })

        with tempfile.TemporaryDirectory() as tmp:
            with patch("matplotlib.pyplot.show"):
                pp.plot_all_threshold_diagnostics(diagnostics, Path(tmp))

            self.assertTrue((Path(tmp) / f"{NUM_USERS_COL}_by_threshold.png").exists())
            self.assertTrue((Path(tmp) / f"{NUM_TEMPORAL_EDGES_COL}_by_threshold.png").exists())
            self.assertTrue((Path(tmp) / f"{NUM_STATIC_EDGES_COL}_by_threshold.png").exists())
            self.assertTrue((Path(tmp) / f"{EDGE_RETENTION_FRACTION_COL}_by_threshold.png").exists())

    def test_compute_threshold_diagnostics_empty_edges_raises(self) -> None:
        edges = pd.DataFrame(columns=[SOURCE_COL, DEST_COL, TIME_WINDOW_COL])

        with self.assertRaisesRegex(ValueError, "empty edge data"):
            pp.compute_threshold_diagnostics(edges, thresholds=[1])

    def test_run_preprocessing_pipeline_empty_raw_input_raises_without_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "empty.txt.gz"
            with gzip.open(raw_path, "wt"):
                pass

            with self.assertRaisesRegex(ValueError, "raw edge data is empty"):
                pp.run_preprocessing_pipeline(
                    output_dir=tmp_path / "out",
                    raw_file_path=raw_path,
                    window=DAY_WINDOW,
                    min_total_activity=1,
                    min_active_windows=1,
                )

            self.assertFalse((tmp_path / "out").exists())

    def test_run_preprocessing_pipeline_no_active_users_raises_without_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_path = tmp_path / "edges.txt.gz"
            with gzip.open(raw_path, "wt") as raw_file:
                raw_file.writelines(["1 2 0\n", "2 3 86400\n"])

            with self.assertRaisesRegex(ValueError, "no active users remain"):
                pp.run_preprocessing_pipeline(
                    output_dir=tmp_path / "out",
                    raw_file_path=raw_path,
                    window=DAY_WINDOW,
                    min_total_activity=3,
                    min_active_windows=1,
                )

            self.assertFalse((tmp_path / "out").exists())


if __name__ == "__main__":
    unittest.main()
