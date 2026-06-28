import ast
import json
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
    ANALYSIS_FANO_FACTOR_DIR,
    DAY_WINDOW,
    D_ACTIVITY_STATS_FILE,
    FANO_FACTOR_COL,
    MEAN_ACTIVITY_COL,
    WEEK_WINDOW,
    W_ACTIVITY_STATS_FILE,
)
from statoverflow.analysis import fano


EXPECTED_FANO_FILES = {
    "fano_factor_distribution_log_log.png",
    "fano_factor_distribution.png",
    "log10_fano_distribution.png",
    "fano_vs_mean_activity.png",
    "fano_vs_active_windows.png",
}


class FanoAnalysisTests(unittest.TestCase):
    def tearDown(self) -> None:
        fano.plt.close("all")

    def test_sturges_bins_known_lengths_and_missing_values(self) -> None:
        self.assertEqual(fano.sturges_bins(pd.Series(range(8))), 4)
        self.assertEqual(fano.sturges_bins(pd.Series([1.0, float("nan"), 2.0, 3.0])), 3)
        self.assertEqual(fano.sturges_bins(pd.Series([42.0])), 1)

    def test_sturges_bins_empty_series_preserves_notebook_behavior(self) -> None:
        with self.assertRaises(OverflowError):
            fano.sturges_bins(pd.Series([], dtype=float))

        with self.assertRaises(OverflowError):
            fano.sturges_bins(pd.Series([float("nan")]))

    def test_plot_histogram_creates_png_and_preserves_input(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0, 4.0])
        original = values.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "histogram.png"
            with patch.object(fano.plt, "show") as show:
                fano.plot_histogram(
                    values,
                    title="Histogram",
                    xlabel="Value",
                    ylabel="Count",
                    output_path=output_path,
                    bins=3,
                )

            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
            show.assert_called_once()

        pd.testing.assert_series_equal(values, original)

    def test_plot_histogram_logarithmic_scales_filter_without_mutating_input(self) -> None:
        values = pd.Series([1.0, 10.0, 0.0, -5.0, float("nan")])
        original = values.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "histogram_log.png"
            with (
                patch.object(fano.plt, "show"),
                patch.object(fano.plt, "xscale", wraps=fano.plt.xscale) as xscale,
                patch.object(fano.plt, "yscale", wraps=fano.plt.yscale) as yscale,
            ):
                fano.plot_histogram(
                    values,
                    title="Histogram",
                    xlabel="Value",
                    ylabel="Count",
                    output_path=output_path,
                    bins=2,
                    log_x=True,
                    log_y=True,
                )

            self.assertTrue(output_path.exists())
            self.assertGreater(output_path.stat().st_size, 0)
            xscale.assert_called_once_with("log")
            yscale.assert_called_once_with("log")

        pd.testing.assert_series_equal(values, original)

    def test_plot_histogram_annotations_include_supplied_items(self) -> None:
        values = pd.Series([1.0, 2.0, 3.0])

        with patch.object(fano.plt, "show"):
            fano.plot_histogram(
                values,
                title="Histogram",
                xlabel="Value",
                ylabel="Count",
                legend_items={"Median": "2.000", "Mean": "2.000"},
            )

        annotation_texts = [text.get_text() for text in fano.plt.gca().texts]
        self.assertIn("Median: 2.000\nMean: 2.000", annotation_texts)

    def test_plot_fano_statistics_creates_expected_files_and_preserves_input(self) -> None:
        activity_stats = pd.DataFrame(
            {
                FANO_FACTOR_COL: [1.0, 2.5, 10.0, 100.0],
                MEAN_ACTIVITY_COL: [1.0, 5.0, float("nan"), 50.0],
                ACTIVE_TIME_WINDOWS_COL: [1, 2, 5, 10],
            }
        )
        original = activity_stats.copy(deep=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            with patch.object(fano.plt, "show") as show:
                fano.plot_fano_statistics(activity_stats, output_dir, window_string=WEEK_WINDOW)

            produced = {path.name for path in output_dir.glob("*.png")}
            self.assertEqual(produced, EXPECTED_FANO_FILES)
            for filename in EXPECTED_FANO_FILES:
                self.assertGreater((output_dir / filename).stat().st_size, 0)
            self.assertEqual(show.call_count, 5)

        pd.testing.assert_frame_equal(activity_stats, original)

    @staticmethod
    def test_plot_stats_window_dispatches_weekly_csv_and_output_dir() -> None:
        loaded = pd.DataFrame({FANO_FACTOR_COL: [1.0]})

        with (
            patch.object(fano.pd, "read_csv", return_value=loaded) as read_csv,
            patch.object(fano, "plot_fano_statistics") as plot_fano_statistics,
        ):
            fano.plot_stats_window(WEEK_WINDOW)

        read_csv.assert_called_once_with(W_ACTIVITY_STATS_FILE)
        plot_fano_statistics.assert_called_once_with(
            loaded,
            ANALYSIS_FANO_FACTOR_DIR / WEEK_WINDOW,
            window_string=WEEK_WINDOW,
        )

    @staticmethod
    def test_plot_stats_window_dispatches_daily_csv_and_output_dir() -> None:
        loaded = pd.DataFrame({FANO_FACTOR_COL: [1.0]})

        with (
            patch.object(fano.pd, "read_csv", return_value=loaded) as read_csv,
            patch.object(fano, "plot_fano_statistics") as plot_fano_statistics,
        ):
            fano.plot_stats_window(DAY_WINDOW)

        read_csv.assert_called_once_with(D_ACTIVITY_STATS_FILE)
        plot_fano_statistics.assert_called_once_with(
            loaded,
            ANALYSIS_FANO_FACTOR_DIR / DAY_WINDOW,
            window_string=DAY_WINDOW,
        )

    @staticmethod
    def test_plot_stats_window_dispatches_unsupported_to_weekly_csv_and_original_output_dir() -> None:
        loaded = pd.DataFrame({FANO_FACTOR_COL: [1.0]})

        with (
            patch.object(fano.pd, "read_csv", return_value=loaded) as read_csv,
            patch.object(fano, "plot_fano_statistics") as plot_fano_statistics,
        ):
            fano.plot_stats_window("Z")

        read_csv.assert_called_once_with(W_ACTIVITY_STATS_FILE)
        plot_fano_statistics.assert_called_once_with(
            loaded,
            ANALYSIS_FANO_FACTOR_DIR / "Z",
            window_string="Z",
        )

    @staticmethod
    def test_plot_stats_window_delegates_to_daily_exact_selector() -> None:
        loaded = pd.DataFrame({FANO_FACTOR_COL: [1.0]})
        selected = Path("selected.csv")

        with (
            patch.object(fano, "select_daily_exact_else_weekly", return_value=selected) as selector,
            patch.object(fano.pd, "read_csv", return_value=loaded) as read_csv,
            patch.object(fano, "plot_fano_statistics") as plot_fano_statistics,
        ):
            fano.plot_stats_window("Z")

        selector.assert_called_once_with("Z", D_ACTIVITY_STATS_FILE, W_ACTIVITY_STATS_FILE)
        read_csv.assert_called_once_with(selected)
        plot_fano_statistics.assert_called_once_with(
            loaded,
            ANALYSIS_FANO_FACTOR_DIR / "Z",
            window_string="Z",
        )

    def test_plot_stats_window_has_no_local_window_dispatch_branch(self) -> None:
        module_tree = ast.parse(Path("statoverflow/analysis/fano.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in module_tree.body if isinstance(node, ast.FunctionDef)}
        dispatch_ifs = [
            node
            for node in ast.walk(functions["plot_stats_window"])
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "window"
        ]
        self.assertEqual([], dispatch_ifs)

    def test_notebook_no_longer_defines_extracted_state_or_functions(self) -> None:
        notebook = json.loads(Path("fano_factor_analysis.ipynb").read_text(encoding="utf-8"))
        forbidden_functions = {"sturges_bins", "plot_histogram", "plot_fano_statistics", "plot_stats_window"}
        forbidden_assignments = {"w_activity_stats", "d_activity_stats"}

        for cell in notebook["cells"]:
            if cell.get("cell_type") != "code":
                continue
            tree = ast.parse("".join(cell.get("source", [])))
            defined_functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
            assigned_names = {
                target.id
                for node in ast.walk(tree)
                if isinstance(node, ast.Assign)
                for target in node.targets
                if isinstance(target, ast.Name)
            }

            self.assertFalse(forbidden_functions & defined_functions)
            self.assertFalse(forbidden_assignments & assigned_names)

        fano_tree = ast.parse(Path("statoverflow/analysis/fano.py").read_text(encoding="utf-8"))
        fano_definitions = [node.name for node in ast.walk(fano_tree) if isinstance(node, ast.FunctionDef)]
        for function_name in forbidden_functions:
            self.assertEqual(fano_definitions.count(function_name), 1)

    def test_sturges_bins_matches_formula_for_known_length(self) -> None:
        values = pd.Series([1, 2, 3, 4, 5, 6, 7])
        expected = int(math.ceil(math.log2(7) + 1))

        self.assertEqual(fano.sturges_bins(values), expected)


if __name__ == "__main__":
    unittest.main()
