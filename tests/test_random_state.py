import ast
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")

import networkx as nx
import numpy as np
import pandas as pd

from statoverflow.config import DEFAULT_SEED, DEST_COL, SOURCE_COL
from statoverflow.analysis import lagged_covariance as lagged
from statoverflow.analysis import null_models as nm
from statoverflow.analysis import inverse_problem as ip


AFFECTED_MODULES = [
    Path("statoverflow/analysis/lagged_covariance.py"),
    Path("statoverflow/analysis/null_models.py"),
    Path("statoverflow/analysis/inverse_problem.py"),
]


class RandomStateIsolationTests(unittest.TestCase):
    def test_importing_affected_modules_preserves_global_rng_states(self) -> None:
        modules = [
            "statoverflow.analysis.lagged_covariance",
            "statoverflow.analysis.null_models",
            "statoverflow.analysis.inverse_problem",
        ]
        for module in modules:
            with self.subTest(module=module):
                self.assertEqual({"python_same": True, "numpy_same": True}, self._run_import_probe([module]))

        self.assertEqual({"python_same": True, "numpy_same": True}, self._run_import_probe(modules))

    def test_affected_modules_do_not_call_global_rng_apis(self) -> None:
        banned_calls = {
            "random.seed",
            "np.random.seed",
            "random.randrange",
            "random.choice",
            "random.shuffle",
            "np.random.choice",
        }
        for path in AFFECTED_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                call_name = self._call_name(node.func)
                self.assertNotIn(call_name, banned_calls, f"{path}:{node.lineno}")

        for path in AFFECTED_MODULES:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in tree.body:
                call = node.value if isinstance(node, ast.Expr) else None
                if isinstance(call, ast.Call):
                    self.assertNotIn(self._call_name(call.func), {"random.seed", "np.random.seed"})

    def test_explicit_stochastic_calls_preserve_global_rng_states(self) -> None:
        random.seed(8675309)
        np.random.seed(314159)
        py_state = random.getstate()
        np_state = np.random.get_state()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            lagged_activity, lagged_edges = self._write_lagged_inputs(root / "lagged")
            null_activity, null_edges = self._write_null_inputs(root / "null")

            lagged.sample_non_edge_pairs([1, 2, 3, 4, 5], {(1, 2), (2, 3), (3, 4)}, 6, rng=random.Random(DEFAULT_SEED))
            lagged.run_lagged_correlation_analysis(
                root / "lagged_out",
                lagged_activity,
                lagged_edges,
                SOURCE_COL,
                DEST_COL,
                rng=random.Random(DEFAULT_SEED),
            )

            with patch.object(nm.plt, "show"), patch.object(nm, "trange", side_effect=lambda n, desc=None: range(n)):
                nm.run_activity_matched_analysis(
                    root / "activity",
                    null_activity,
                    null_edges,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    bins=2,
                    replicates=2,
                    subset_fraction=0.5,
                    seed=DEFAULT_SEED,
                )
                with patch.object(nm.nx.algorithms.swap, "directed_edge_swap", side_effect=self._deterministic_swap):
                    nm.run_rewired_analysis(
                        root / "rewired",
                        null_activity,
                        null_edges,
                        SOURCE_COL,
                        DEST_COL,
                        "w",
                        replicates=2,
                        subset_fraction=0.5,
                        seed=DEFAULT_SEED,
                    )
                nm.run_time_shuffled_analysis(
                    root / "time",
                    null_activity,
                    null_edges,
                    SOURCE_COL,
                    DEST_COL,
                    "w",
                    replicates=2,
                    subset_fraction=0.5,
                    seed=DEFAULT_SEED,
                )

            matrix = pd.DataFrame([[1, 2, 3], [4, 5, 6]], index=[1, 2]).astype(np.float32)
            ip.shuffle_rows_independently(matrix, seed=DEFAULT_SEED)

        self.assertEqual(py_state, random.getstate())
        after_np_state = np.random.get_state()
        self.assertEqual(np_state[0], after_np_state[0])
        self.assertTrue(np.array_equal(np_state[1], after_np_state[1]))
        self.assertEqual(np_state[2:], after_np_state[2:])

    @staticmethod
    def _call_name(func: ast.expr) -> str:
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            prefix = RandomStateIsolationTests._call_name(func.value)
            return f"{prefix}.{func.attr}" if prefix else func.attr
        return ""

    @staticmethod
    def _run_import_probe(modules: list[str]) -> dict[str, bool]:
        script = """
import importlib
import json
import random
import sys
import numpy as np

random.seed(8675309)
np.random.seed(314159)
py_before = random.getstate()
np_before = np.random.get_state()
for module in sys.argv[1:]:
    importlib.import_module(module)
py_after = random.getstate()
np_after = np.random.get_state()
print(json.dumps({
    "python_same": py_before == py_after,
    "numpy_same": (
        np_before[0] == np_after[0]
        and np.array_equal(np_before[1], np_after[1])
        and np_before[2] == np_after[2]
        and np_before[3] == np_after[3]
        and np_before[4] == np_after[4]
    ),
}))
"""
        with tempfile.TemporaryDirectory() as tmpdir:
            output = subprocess.check_output(
                [sys.executable, "-c", script, *modules],
                cwd=tmpdir,
                text=True,
            )
        return json.loads(output)

    @staticmethod
    def _write_lagged_inputs(root: Path) -> tuple[Path, Path]:
        root.mkdir(parents=True, exist_ok=True)
        activity = pd.DataFrame(
            [
                [1, 3, 2, 5, 4],
                [2, 1, 4, 3, 8],
                [0, 2, 1, 4, 1],
                [5, 3, 6, 2, 7],
                [3, 5, 2, 6, 4],
            ],
            index=[1, 2, 3, 4, 5],
            columns=["t0", "t1", "t2", "t3", "t4"],
        )
        edges = pd.DataFrame({SOURCE_COL: [1, 2, 3, 99, 1], DEST_COL: [2, 3, 4, 1, 99]})
        activity_file = root / "activity.csv"
        edges_file = root / "edges.csv"
        activity.to_csv(activity_file)
        edges.to_csv(edges_file, index=False)
        return activity_file, edges_file

    @staticmethod
    def _write_null_inputs(root: Path) -> tuple[Path, Path]:
        root.mkdir(parents=True, exist_ok=True)
        activity = pd.DataFrame(
            [
                [1, 2, 3, 5, 8, 13],
                [2, 3, 5, 8, 13, 21],
                [3, 5, 8, 13, 21, 34],
                [5, 8, 13, 21, 34, 55],
                [8, 13, 21, 34, 55, 89],
                [13, 21, 34, 55, 89, 144],
            ],
            index=[1, 2, 3, 4, 5, 6],
            columns=[f"t{i}" for i in range(6)],
        )
        edges = pd.DataFrame({"src": [1, 2, 3, 4, 5, 6, 99], "dst": [2, 3, 4, 5, 6, 1, 1]})
        activity_file = root / "activity.csv"
        edges_file = root / "edges.csv"
        activity.to_csv(activity_file)
        edges.to_csv(edges_file, index=False)
        return activity_file, edges_file

    @staticmethod
    def _deterministic_swap(
        graph: nx.DiGraph,
        nswap: int = 1,
        max_tries: int = 100,
        seed: int = DEFAULT_SEED,
    ) -> nx.DiGraph:
        for edge in list(graph.edges()):
            graph.remove_edge(*edge)
        graph.add_edges_from([(1, 3), (2, 4), (3, 5), (4, 6), (5, 1), (6, 2)])
        return graph


if __name__ == "__main__":
    unittest.main()
