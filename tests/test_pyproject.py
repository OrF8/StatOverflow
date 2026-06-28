import ast
import re
import sys
import unittest
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"

EXPECTED_RUNTIME_DEPENDENCIES = {
    "ipython",
    "matplotlib",
    "networkx",
    "numpy",
    "pandas",
    "tqdm",
}
EXPECTED_PRODUCTION_IMPORT_ROOTS = {
    "IPython",
    "matplotlib",
    "networkx",
    "numpy",
    "pandas",
    "tqdm",
}
EXPECTED_DEV_DEPENDENCIES = {
    "ipykernel",
    "ipywidgets",
    "tomli",
}
EXPECTED_PACKAGES = {
    "statoverflow",
    "statoverflow.analysis",
}
EXPECTED_PACKAGE_LIST = [
    "statoverflow",
    "statoverflow.analysis",
]
LOCAL_IMPORT_ROOTS = {
    "statoverflow",
}
STDLIB_MODULE_NAMES = getattr(
    sys,
    "stdlib_module_names",
    frozenset(sys.builtin_module_names)
    | {
        "__future__",
        "collections",
        "pathlib",
        "random",
        "typing",
    },
)
IMPORT_ROOT_TO_DISTRIBUTION = {
    "IPython": "ipython",
}
DEFERRED_PROJECT_FIELDS = {
    "maintainers",
    "scripts",
    "gui-scripts",
    "entry-points",
}
EXPECTED_AUTHORS = [
    {
        "name": "Or Forshmit",
        "email": "or.forshmit@mail.huji.ac.il",
    },
    {
        "name": "Noam Kimhi",
        "email": "noam.kimhi@mail.huji.ac.il",
    },
]
EXPECTED_LICENSE = {"file": "LICENSE"}


def load_pyproject():
    with PYPROJECT_PATH.open("rb") as pyproject_file:
        return tomllib.load(pyproject_file)


def normalize_distribution_name(name):
    return re.sub(r"[._-]+", "-", name).lower()


def dependency_name(requirement):
    match = re.match(r"\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)", requirement)
    if match is None:
        raise AssertionError(f"Could not parse dependency name from {requirement!r}")
    return normalize_distribution_name(match.group(1))


def distribution_name_for_import(import_root):
    return normalize_distribution_name(
        IMPORT_ROOT_TO_DISTRIBUTION.get(import_root, import_root)
    )


def version_tuple(version):
    return tuple(int(part) for part in version.split(".") if part.isdigit())


class PyprojectMetadataTests(unittest.TestCase):
    def test_pyproject_toml_parses_successfully(self):
        pyproject = load_pyproject()

        self.assertIsInstance(pyproject, dict)

    def test_build_system_configuration(self):
        build_system = load_pyproject()["build-system"]

        self.assertEqual(build_system["build-backend"], "setuptools.build_meta")
        setuptools_requirements = [
            requirement
            for requirement in build_system["requires"]
            if dependency_name(requirement) == "setuptools"
        ]
        self.assertTrue(setuptools_requirements)
        minimums = []
        for requirement in setuptools_requirements:
            match = re.search(r">=\s*([0-9]+(?:\.[0-9]+)*)", requirement)
            if match is not None:
                minimums.append(version_tuple(match.group(1)))
        self.assertTrue(minimums)
        self.assertGreaterEqual(maximum_padded_tuple(minimums), (61,))

    def test_core_project_metadata(self):
        project = load_pyproject()["project"]

        self.assertEqual(project["name"], "StatOverflow")
        self.assertEqual(project["version"], "1.0.0")
        self.assertEqual(project["readme"], "README.md")
        self.assertTrue((REPO_ROOT / project["readme"]).is_file())
        self.assertEqual(project["requires-python"], ">=3.9")
        self.assertEqual(project["authors"], EXPECTED_AUTHORS)
        self.assertEqual(project["license"], "MIT")
        self.assertEqual(project["license-files"], ["LICENSE"])
        self.assertTrue((REPO_ROOT / "LICENSE").is_file())
        self.assertIn("Private :: Do Not Upload", project["classifiers"])
        self.assertFalse(DEFERRED_PROJECT_FIELDS & project.keys())

    def test_runtime_dependency_names(self):
        dependencies = load_pyproject()["project"]["dependencies"]

        dependency_names = {dependency_name(dependency) for dependency in dependencies}
        self.assertEqual(dependency_names, EXPECTED_RUNTIME_DEPENDENCIES)
        for dependency in dependencies:
            self.assertNotIn("==", dependency)
            self.assertRegex(dependency, r">=\s*[0-9]")

    def test_development_dependency_names(self):
        optional_dependencies = load_pyproject()["project"]["optional-dependencies"]

        self.assertEqual(set(optional_dependencies), {"dev"})
        dev_dependencies = optional_dependencies["dev"]
        dependency_names = {
            dependency_name(dependency) for dependency in dev_dependencies
        }
        self.assertEqual(dependency_names, EXPECTED_DEV_DEPENDENCIES)

        tomli_requirements = [
            dependency
            for dependency in dev_dependencies
            if dependency_name(dependency) == "tomli"
        ]
        self.assertEqual(len(tomli_requirements), 1)
        self.assertIn("python_version", tomli_requirements[0])
        self.assertIn("<", tomli_requirements[0])
        self.assertIn("3.11", tomli_requirements[0])

    def test_production_import_coverage(self):
        discovered_import_roots = set()
        for python_file in (REPO_ROOT / "statoverflow").rglob("*.py"):
            tree = ast.parse(python_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        discovered_import_roots.add(alias.name.split(".")[0])
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and node.module is not None
                ):
                    discovered_import_roots.add(node.module.split(".")[0])

        third_party_import_roots = {
            import_root
            for import_root in discovered_import_roots
            if import_root not in STDLIB_MODULE_NAMES
            and import_root not in LOCAL_IMPORT_ROOTS
        }
        self.assertEqual(third_party_import_roots, EXPECTED_PRODUCTION_IMPORT_ROOTS)

        dependencies = load_pyproject()["project"]["dependencies"]
        dependency_names = {dependency_name(dependency) for dependency in dependencies}
        imported_distribution_names = {
            distribution_name_for_import(import_root)
            for import_root in third_party_import_roots
        }
        self.assertEqual(imported_distribution_names, dependency_names)

    def test_explicit_setuptools_package_configuration(self):
        tool_config = load_pyproject()["tool"]
        setuptools_config = tool_config["setuptools"]
        declared_packages = setuptools_config["packages"]

        self.assertNotIn("packages.find", tool_config)
        self.assertEqual(declared_packages, EXPECTED_PACKAGE_LIST)
        self.assertEqual(set(declared_packages), EXPECTED_PACKAGES)
        self.assertEqual(
            len(declared_packages),
            len(set(declared_packages)),
            "Setuptools package declarations must not contain duplicates.",
        )
        self.assertFalse(
            {"tests", "data", "results"} & set(declared_packages),
            "Only source packages should be declared for installation.",
        )
        self.assertNotIsInstance(
            declared_packages,
            dict,
            "Automatic setuptools package discovery must not be configured.",
        )
        self.assertNotIn("find", setuptools_config)
        self.assertEqual(setuptools_config["py-modules"], [])
        self.assertIs(setuptools_config["include-package-data"], False)

        for package_name in declared_packages:
            package_dir = REPO_ROOT.joinpath(*package_name.split("."))
            self.assertTrue(
                package_dir.is_dir(),
                f"Declared package directory does not exist: {package_dir}",
            )
            self.assertTrue(
                (package_dir / "__init__.py").is_file(),
                f"Declared package is missing __init__.py: {package_name}",
            )

def maximum_padded_tuple(version_tuples):
    max_length = max(len(item) for item in version_tuples)
    return max(item + (0,) * (max_length - len(item)) for item in version_tuples)


if __name__ == "__main__":
    unittest.main()
