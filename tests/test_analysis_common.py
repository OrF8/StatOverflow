import tempfile
import unittest
from pathlib import Path

import pandas as pd

from statoverflow.analysis.common import (
    filter_directed_edges_to_activity_users,
    load_directed_activity_inputs,
    select_daily_exact_else_weekly,
    select_weekly_exact_else_daily,
)
from statoverflow.config import DAY_WINDOW, WEEK_WINDOW


class AnalysisCommonTests(unittest.TestCase):
    def test_select_daily_exact_else_weekly_preserves_fallback_and_identity(self) -> None:
        daily = object()
        weekly = object()

        self.assertIs(select_daily_exact_else_weekly(DAY_WINDOW, daily, weekly), daily)
        self.assertIs(select_daily_exact_else_weekly(WEEK_WINDOW, daily, weekly), weekly)
        self.assertIs(select_daily_exact_else_weekly("Z", daily, weekly), weekly)
        self.assertIs(select_daily_exact_else_weekly(DAY_WINDOW.lower(), daily, weekly), weekly)

        daily_path = Path("daily.csv")
        weekly_path = Path("weekly.csv")
        self.assertIs(select_daily_exact_else_weekly(DAY_WINDOW, daily_path, weekly_path), daily_path)
        self.assertEqual(
            select_daily_exact_else_weekly(
                "unsupported",
                (Path("d_activity.csv"), Path("d_edges.csv")),
                (Path("w_activity.csv"), Path("w_edges.csv")),
            ),
            (Path("w_activity.csv"), Path("w_edges.csv")),
        )
        self.assertEqual(
            select_daily_exact_else_weekly(DAY_WINDOW, (50, 10), (75, 10)),
            (50, 10),
        )

    def test_select_weekly_exact_else_daily_preserves_fallback_and_identity(self) -> None:
        weekly = object()
        daily = object()

        self.assertIs(select_weekly_exact_else_daily(WEEK_WINDOW, weekly, daily), weekly)
        self.assertIs(select_weekly_exact_else_daily(DAY_WINDOW, weekly, daily), daily)
        self.assertIs(select_weekly_exact_else_daily("Z", weekly, daily), daily)
        self.assertIs(select_weekly_exact_else_daily(WEEK_WINDOW.lower(), weekly, daily), daily)

        weekly_files = (Path("w_activity.csv"), Path("w_edges.csv"))
        daily_files = (Path("d_activity.csv"), Path("d_edges.csv"))
        self.assertIs(select_weekly_exact_else_daily(WEEK_WINDOW, weekly_files, daily_files), weekly_files)
        self.assertEqual(select_weekly_exact_else_daily("unsupported", weekly_files, daily_files), daily_files)

    def test_load_directed_activity_inputs_preserves_csv_schema_and_index_cast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            activity_file = root / "activity.csv"
            edges_file = root / "edges.csv"
            activity = pd.DataFrame(
                [[1.5, 2.5], [3.5, 4.5]],
                index=pd.Index(["20", "10"], name="user"),
                columns=["b", "a"],
            )
            edges = pd.DataFrame(
                {
                    "src": [20, 10],
                    "dst": [10, 20],
                    "weight": [0.2, 0.1],
                }
            )
            activity.to_csv(activity_file)
            edges.to_csv(edges_file, index=False)
            before_entries = {path.name for path in root.iterdir()}

            loaded_activity, loaded_edges = load_directed_activity_inputs(activity_file, edges_file)

            self.assertEqual([20, 10], loaded_activity.index.to_list())
            self.assertEqual(loaded_activity.index.dtype.kind, "i")
            self.assertEqual(["b", "a"], loaded_activity.columns.to_list())
            self.assertEqual([[1.5, 2.5], [3.5, 4.5]], loaded_activity.values.tolist())
            pd.testing.assert_frame_equal(loaded_edges, edges)
            self.assertEqual(before_entries, {path.name for path in root.iterdir()})

    def test_load_directed_activity_inputs_propagates_missing_file_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            edges_file = root / "edges.csv"
            pd.DataFrame({"src": [1], "dst": [2]}).to_csv(edges_file, index=False)

            with self.assertRaises(FileNotFoundError):
                load_directed_activity_inputs(root / "missing.csv", edges_file)

    def test_filter_directed_edges_preserves_order_duplicates_self_loops_index_and_inputs(self) -> None:
        activity = pd.DataFrame([[1], [2], [3]], index=pd.Index([10, 20, 30], name="user"))
        edges = pd.DataFrame(
            {
                "source": [10, 20, 20, 30, 40, 10],
                "target": [20, 10, 10, 30, 10, 99],
                "kind": ["a", "b", "b-dup", "loop", "bad-src", "bad-dst"],
            },
            index=[5, 3, 4, 9, 1, 2],
        )
        original_activity = activity.copy(deep=True)
        original_edges = edges.copy(deep=True)

        filtered, pairs = filter_directed_edges_to_activity_users(
            activity,
            edges,
            "source",
            "target",
        )

        expected = edges.loc[[5, 3, 4, 9]]
        pd.testing.assert_frame_equal(filtered, expected)
        self.assertEqual([5, 3, 4, 9], filtered.index.to_list())
        self.assertEqual(["source", "target", "kind"], filtered.columns.to_list())
        self.assertEqual([(10, 20), (20, 10), (20, 10), (30, 30)], pairs)
        pd.testing.assert_frame_equal(activity, original_activity)
        pd.testing.assert_frame_equal(edges, original_edges)

    def test_filter_directed_edges_empty_and_missing_column_behavior(self) -> None:
        activity = pd.DataFrame([[1], [2]], index=[1, 2])
        edges = pd.DataFrame({"src": [3], "dst": [4], "extra": ["x"]}, index=[7])

        filtered, pairs = filter_directed_edges_to_activity_users(activity, edges, "src", "dst")

        pd.testing.assert_frame_equal(filtered, edges.iloc[0:0])
        self.assertEqual([7], edges.index.to_list())
        self.assertEqual([], pairs)

        with self.assertRaises(KeyError):
            filter_directed_edges_to_activity_users(activity, edges, "missing", "dst")


if __name__ == "__main__":
    unittest.main()
