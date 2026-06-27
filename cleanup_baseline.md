# Pre-cleanup baseline

## Git state

- Branch: `cleanup/reorganize-codebase`
- Baseline tag: `pre-cleanup-baseline`
- Baseline commit: `27c00979` (excludes the commit of this file, and other cleanup commits)
- Python version: `3.9.13`
- Current requirements file: `requirements.txt`

## Main pipeline

List the notebooks/scripts in their normal execution order:

1. `preprocessing.ipynb`
2. `fano_factor_analysis.ipynb`
3. `lagged_covatane_analysis.ipynb`
4. `null_model_analysis.ipynb`
5. `inverse_problem_analysis.ipynb`

## Expensive notebooks

Every cell that executes for daily time windows is expensive.
Besides these, the notebooks below are also time-expensive to run:

| Notebook                         | Approximate runtime | Main outputs                                  |
|----------------------------------|:-------------------:|:----------------------------------------------|
| `lagged_covatane_analysis.ipynb` |     ~60 minutes     | `results/analysis/lagged_covariance_analysis` |
| `null_model_analysis.ipynb`      |     ~60 minutes     | `results/analysis/null_model_analysis`        |
| `inverse_problem_analysis.ipynb` |     ~60 minutes     | `results/analysis/inverse_problem_analysis`   |

## Important saved intermediate files

| File                                                                      | Produced by           | Used by              |
|---------------------------------------------------------------------------|:----------------------|:---------------------|
| `results/preprocessing/W/activity_*_min_activity_75_min_windows_10.csv`   | `preprocessing.ipynb` | Every other notebook |
| `results/preprocessing/W/static_edges_min_activity_75_min_windows_10.csv` | `preprocessing.ipynb` | Every other notebook |
| `results/preprocessing/D/activity_*_min_activity_50_min_windows_10.csv`   | `preprocessing.ipynb` | Every other notebook |
| `results/preprocessing/D/static_edges_min_activity_50_min_windows_10.csv` | `preprocessing.ipynb` | Every other notebook |


## Important final results (weekly)

- Number of retained users:
- Number of edges:
- Mean/median Fano factor:
- Edge covariance statistics:
- Null-model statistics:
- Inverse-problem performance:
- Other presentation results:

## Existing known problems

Not known.