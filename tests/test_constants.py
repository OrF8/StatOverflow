import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class ConstantsPathTests(unittest.TestCase):
    REPO_ROOT = Path(__file__).resolve().parents[1]

    def run_subprocess(self, code: str, cwd: Path) -> str:
        env = os.environ.copy()
        python_path = env.get("PYTHONPATH")
        entries = [str(self.REPO_ROOT)]
        if python_path:
            entries.append(python_path)
        env["PYTHONPATH"] = os.pathsep.join(entries)

        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            cwd=cwd,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout

    def serialize_constants_paths(self, cwd: Path) -> dict[str, str]:
        output = self.run_subprocess(
            """
            import json
            from pathlib import Path
            import Constants

            paths = {
                name: str(value.resolve())
                for name, value in vars(Constants).items()
                if name.isupper() and isinstance(value, Path)
            }
            print(json.dumps(dict(sorted(paths.items())), sort_keys=True))
            """,
            cwd=cwd,
        )
        return json.loads(output)

    def test_paths_resolve_relative_to_constants_file_from_external_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            external_cwd = Path(tmpdir).resolve()
            self.assertNotEqual(external_cwd, self.REPO_ROOT)

            output = self.run_subprocess(
                """
                import json
                from pathlib import Path
                import Constants

                selected = {
                    "BASE_DIR": Constants.BASE_DIR,
                    "DATA_DIR": Constants.DATA_DIR,
                    "RESULTS_DIR": Constants.RESULTS_DIR,
                    "PREPROCESSING_RES_DIR": Constants.PREPROCESSING_RES_DIR,
                    "ANALYSIS_DIR": Constants.ANALYSIS_DIR,
                    "ANALYSIS_FANO_FACTOR_DIR": Constants.ANALYSIS_FANO_FACTOR_DIR,
                    "ANALYSIS_LAGGED_COV_DIR": Constants.ANALYSIS_LAGGED_COV_DIR,
                    "ANALYSIS_NULL_MODEL_DIR": Constants.ANALYSIS_NULL_MODEL_DIR,
                    "ANALYSIS_INVERSE_PROBLEM_DIR": Constants.ANALYSIS_INVERSE_PROBLEM_DIR,
                }
                print(json.dumps({
                    "cwd": str(Path.cwd().resolve()),
                    "file_parent": str(Path(Constants.__file__).resolve().parent),
                    "paths": {name: str(value) for name, value in selected.items()},
                }, sort_keys=True))
                """,
                cwd=external_cwd,
            )
            payload = json.loads(output)
            file_parent = Path(payload["file_parent"])
            paths = {name: Path(value) for name, value in payload["paths"].items()}

            self.assertEqual(external_cwd, Path(payload["cwd"]))
            self.assertEqual(paths["BASE_DIR"], file_parent)
            self.assertEqual(paths["DATA_DIR"], paths["BASE_DIR"] / "data")
            self.assertEqual(paths["RESULTS_DIR"], paths["BASE_DIR"] / "results")
            self.assertEqual(paths["PREPROCESSING_RES_DIR"], paths["RESULTS_DIR"] / "preprocessing")
            self.assertEqual(paths["ANALYSIS_DIR"], paths["RESULTS_DIR"] / "analysis")
            self.assertEqual(paths["ANALYSIS_FANO_FACTOR_DIR"], paths["ANALYSIS_DIR"] / "fano_factor_analysis")
            self.assertEqual(paths["ANALYSIS_LAGGED_COV_DIR"], paths["ANALYSIS_DIR"] / "lagged_covariance_analysis")
            self.assertEqual(paths["ANALYSIS_NULL_MODEL_DIR"], paths["ANALYSIS_DIR"] / "lagged_covariance_null_models_analysis")
            self.assertEqual(paths["ANALYSIS_INVERSE_PROBLEM_DIR"], paths["ANALYSIS_DIR"] / "inverse_problem_analysis")

    def test_all_path_constants_are_invariant_across_working_directories(self) -> None:
        root_paths = self.serialize_constants_paths(self.REPO_ROOT)
        with tempfile.TemporaryDirectory() as tmpdir:
            external_paths = self.serialize_constants_paths(Path(tmpdir))

        self.assertEqual(root_paths, external_paths)

    def test_importing_constants_does_not_create_directories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            external_cwd = Path(tmpdir)
            output = self.run_subprocess(
                """
                import json
                from pathlib import Path
                from unittest.mock import patch

                with patch("pathlib.Path.mkdir") as mkdir:
                    import Constants

                print(json.dumps({
                    "mkdir_calls": mkdir.call_count,
                    "data_exists": (Path.cwd() / "data").exists(),
                    "results_exists": (Path.cwd() / "results").exists(),
                }, sort_keys=True))
                """,
                cwd=external_cwd,
            )
            payload = json.loads(output)

            self.assertEqual(0, payload["mkdir_calls"])
            self.assertFalse(payload["data_exists"])
            self.assertFalse(payload["results_exists"])
            self.assertFalse((external_cwd / "data").exists())
            self.assertFalse((external_cwd / "results").exists())

    def test_constants_has_no_module_level_mkdir_calls(self) -> None:
        tree = ast.parse((self.REPO_ROOT / "Constants.py").read_text(encoding="utf-8"))

        for node in tree.body:
            if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign)):
                calls = [child for child in ast.walk(node) if isinstance(child, ast.Call)]
                self.assertFalse(
                    any(isinstance(call.func, ast.Attribute) and call.func.attr == "mkdir" for call in calls)
                )

    def test_inverse_problem_has_no_module_level_mkdir_calls(self) -> None:
        module_path = self.REPO_ROOT / "statoverflow" / "analysis" / "inverse_problem.py"
        tree = ast.parse(module_path.read_text(encoding="utf-8"))

        for node in tree.body:
            if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign)):
                calls = [child for child in ast.walk(node) if isinstance(child, ast.Call)]
                self.assertFalse(
                    any(isinstance(call.func, ast.Attribute) and call.func.attr == "mkdir" for call in calls)
                )


if __name__ == "__main__":
    unittest.main()
