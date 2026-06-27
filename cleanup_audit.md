# Codebase Audit

## 1. Audit scope and methodology

This audit is non-destructive. It documents the current repository state and does not delete, move, rename, refactor, rerun notebooks, clear notebook outputs, or modify dependencies.

Inspected files:

- Cleanup baseline files: `cleanup_baseline.md`, `cleanup_tracked_files_before.txt`, `cleanup_tree_before.txt`.
- Source/config files: `Constants.py`, `.gitignore`, `.gitattributes`, `.github/CODEOWNERS`, `requirements.txt`.
- Notebooks: `preprocessing.ipynb`, `fano_factor_analysis.ipynb`, `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb`, `inverse_problem.ipynb`.
- Tracked raw data and results under `data/` and `results/`, sampled by path, size, CSV headers, and producer/consumer references.
- Git history, where useful, especially around renamed null-model result paths and the current notebook/result lineage.

Static methods used:

- `git ls-files`, `git status`, `git log --name-status`, `git grep`.
- PowerShell `Get-Content`, `Get-ChildItem`, and `Select-String`.
- Python JSON/AST inspection of notebooks without executing cells.
- CSV header sampling only; large CSV files were not fully loaded.
- `python -m ruff --version` was checked, but Ruff is not installed, so no Ruff lint was run or installed.
- `rg` was attempted, but the bundled `rg.exe` returned no matches even for known strings such as `Constants`; `git grep` and PowerShell searches were used instead.

Limitations:

- Heavy notebooks were not rerun. The baseline says daily windows and the lagged covariance, null model, and inverse problem notebooks can take about one hour.
- Notebook analysis is static. It can find definitions, imports, calls, literal paths, and obvious execution cells, but it cannot prove runtime behavior for dynamic paths, manual cell ordering, or hidden state.
- Some result files may have been produced manually or by previous notebook versions. Producers are inferred from current notebook source, current paths, and Git history.
- Notebook metadata may not reflect the environment actually used for the current results.

## 2. High-level project pipeline

The current project analyzes Stack Overflow answer-to-question temporal edges from a SNAP-style edge list. Most reusable settings are in `Constants.py`; most computational logic lives inside notebooks.

| Stage | Entry point | Inputs | Outputs | Downstream consumers | Runtime/cache notes |
|---|---|---|---|---|---|
| Raw Stack Overflow data loading | `preprocessing.ipynb`, `load_stackoverflow_edges` | `data/sx-stackoverflow-a2q.txt.gz` with `src dst timestamp` rows | In-memory edge table with `src`, `dst`, `timestamp` | All preprocessing steps | Raw file is tracked through Git LFS and is about 165 MB compressed. |
| Preprocessing and filtering | `preprocessing.ipynb`, `run_pipeline_time_window` | Raw edges, `W_MIN_ACTIVITY=75`, `D_MIN_ACTIVITY=50`, `*_MIN_ACTIVE_WINDOWS=10` | Filtered edges, activity long tables, static edges, activity stats, user metadata, user degrees under `results/preprocessing/{W,D}` | Fano, lagged covariance/correlation, null models, inverse problem | Cached CSVs allow later notebooks to run without reloading raw data. Current execution cells call diagnostics for `D` and preprocessing for `D`; weekly outputs exist and are referenced by downstream notebooks. |
| Activity-matrix construction | `preprocessing.ipynb`, `aggregate_activity_long`, `build_activity_matrix` | Filtered temporal edges | `activity_matrix_min_activity_*.csv`, `activity_long_min_activity_*.csv` | All later analysis notebooks | Daily matrix is very large, about 656 MB; weekly matrix is about 62 MB. |
| Activity statistics and Fano-factor analysis | `fano_factor_analysis.ipynb` | `W_ACTIVITY_STATS_FILE`, `D_ACTIVITY_STATS_FILE` | Fano distribution and scatter plots under `results/analysis/fano_factor_analysis/{W,D}` | Presentation/results review | Runs from cached activity stats; likely much cheaper than preprocessing/covariance stages. |
| Same-time and lagged covariance/correlation analysis | `lagged_covariance_analysis.ipynb` | Preprocessed activity matrices and static edge lists | `lagged_covariances.csv`, `lagged_covariance_summary.csv`, covariance plots; also correlation CSVs/summaries/plots under `results/analysis/lagged_covariance_analysis/{W,D}` | Null-model comparisons, inverse-problem interpretation, presentation outputs | Baseline marks this as about 60 minutes, especially daily. Results are cached and tracked. |
| Edge versus non-edge comparisons | `lagged_covariance_analysis.ipynb` | Static edges and sampled non-edge pairs | Edge/non-edge covariance and correlation distributions | Null-model comparison context | Non-edge samples are generated inside the notebook and not separately tracked. |
| Null models | `null_model_comparisons.ipynb` | Activity matrices, static edges, constants `NULL_MODEL_REPLICATES=30`, `NULL_MODEL_SUBSET_FRACTION=0.3`, `NULL_MODEL_REWIRE_SWAP_FRACTION=1.0` | Activity-matched, degree-preserving rewired, and time-shuffled summaries/plots under `results/analysis/lagged_covariance_null_models_analysis` | Presentation/results review | Baseline marks this as about 60 minutes. Current outputs are cached and tracked for both `W` and `D`. |
| Inverse-problem analysis | `inverse_problem.ipynb` | Weekly activity matrix and static edges | Top score tables, performance metrics, precision/lift plots, and report under `results/analysis/inverse_problem_analysis/W` | Final analysis/presentation | Current execution cells only call weekly analysis. Baseline marks this as about 60 minutes. Very large score CSVs are tracked. |
| Plotting, tables, and presentation outputs | All analysis notebooks, tracked `results/**/*.png`, `results/**/*.csv`, `results/**/*.md`, `logo.png` | Cached tables and computed metrics | Figures, summary tables, inverse report | Presentation/reproducibility | Some outputs are final figures, some are expensive caches, and some are intermediate tables. |

## 3. Current execution order

The baseline lists a normal order, but with older/misspelled names (`lagged_covatane_analysis.ipynb`, `null_model_analysis.ipynb`, `inverse_problem_analysis.ipynb`). The tracked notebooks indicate this current order:

| Order | Path | Purpose | Inputs | Outputs | Runtime | Notes |
|---:|---|---|---|---|---|---|
| 1 | `preprocessing.ipynb` | Load raw edges, add datetimes/windows, filter active users, build activity matrices, static edges, diagnostics, metadata, degrees | `data/sx-stackoverflow-a2q.txt.gz`, constants | `results/preprocessing/{W,D}/...` | Potentially expensive, especially daily | Static cells currently call `collect_and_plot_diagnostics(window=DAY_WINDOW)` and `run_pipeline_time_window(window=DAY_WINDOW)`. Weekly outputs exist and are consumed. |
| 2 | `fano_factor_analysis.ipynb` | Plot Fano-factor and activity-statistic distributions | `activity_stats` CSVs for `W` and `D` | `results/analysis/fano_factor_analysis/{W,D}/*.png` | Likely fast from cached stats | Runs both weekly and daily via `plot_stats_window`. |
| 3 | `lagged_covariance_analysis.ipynb` | Compare lagged covariance/correlation on edges versus sampled non-edges | Activity matrix and static edges for `W` and `D` | Covariance/correlation CSVs, summaries, plots | About 60 minutes per baseline for expensive windows | Current execution cells call correlation pipeline for `W` and `D`; covariance outputs exist and code can produce them when `is_corr=False`. |
| 4 | `null_model_comparisons.ipynb` | Compare observed edge covariance to activity-matched non-edges, degree-preserving rewires, and time-shuffled activity | Activity matrix and static edges for `W` and `D` | Null-model summaries and plots | About 60 minutes per baseline | Runs weekly then daily. |
| 5 | `inverse_problem.ipynb` | Reconstruct edges from lagged covariance/correlation and compare baselines | Weekly activity matrix and static edges | Weekly score tables, metrics, plots, report | About 60 minutes per baseline | Current execution cells call only `WEEK_WINDOW`. Daily inverse outputs are absent. |

## 4. File inventory

| Path | Type | Purpose | Inputs | Outputs | Imported/called by | Classification | Evidence/notes |
|---|---|---|---|---|---|---|---|
| `.gitattributes` | Config | Routes `data/**` and `results/**` through Git LFS | None | Git attributes | Git | keep | Required for large tracked data/results. |
| `.github/CODEOWNERS` | Config | Assigns owners `@OrF8 @noam-kimhi` | None | GitHub review behavior | GitHub | keep | Small repo-governance file. |
| `.gitignore` | Config | Ignores `.idea` and `.venv` | None | Git ignore behavior | Git | move/refactor | Does not ignore `__pycache__/`, notebook checkpoints, or common generated Python cache files. |
| `Constants.py` | Python module | Central paths, thresholds, column names, plotting defaults, null-model settings | Current working directory | Creates result directories on import | Imported by every notebook via `from Constants import *` | keep | Only tracked `.py` file. Import has side effects through multiple `mkdir` calls. |
| `cleanup_baseline.md` | Documentation | Pre-cleanup baseline | Git state and human notes | Baseline record | Cleanup process | keep | Mentions older/misspelled notebook names and `requirements.txt`. |
| `cleanup_tracked_files_before.txt` | Documentation/generated audit support | Snapshot of tracked files before cleanup | `git ls-files` | Static file list | Cleanup process | generated | Useful baseline artifact. |
| `cleanup_tree_before.txt` | Documentation/generated audit support | Full tree snapshot before cleanup | Working directory tree | Tree listing | Cleanup process | generated | Includes ignored `.venv`/`.idea` content, so it is much larger than tracked-file inventory. |
| `data/sx-stackoverflow-a2q.txt.gz` | Raw data | Stack Overflow temporal answer-to-question edge list | External/SNAP data source | Raw edge rows | `preprocessing.ipynb` | keep | First sampled rows are whitespace-separated triples such as `9 8 1217567877`; about 165 MB. |
| `fano_factor_analysis.ipynb` | Notebook | Fano-factor plots from activity statistics | `W_ACTIVITY_STATS_FILE`, `D_ACTIVITY_STATS_FILE` | Fano plots under `results/analysis/fano_factor_analysis/{W,D}` | User/manual execution | keep as analysis notebook | Contains plotting logic only found in notebook. |
| `inverse_problem.ipynb` | Notebook | Network reconstruction from covariance/correlation and baselines | Weekly activity matrix/static edges | Weekly inverse-problem CSVs, plots, report | User/manual execution | keep as analysis notebook; extract reusable logic later | Contains substantial unique logic and current weekly-only execution cells. |
| `lagged_covariance_analysis.ipynb` | Notebook | Edge/non-edge lagged covariance and correlation analysis | Activity matrices/static edges | Lagged covariance/correlation tables and plots | User/manual execution | keep as analysis notebook; extract reusable logic later | Baseline marks as expensive. |
| `logo.png` | Image asset | Logo/presentation asset | None | Visual asset | No static code references found | uncertain | Tracked, but not referenced by notebooks or code. Could be used outside static repo references. |
| `null_model_comparisons.ipynb` | Notebook | Activity-matched, rewired, and time-shuffled null models | Activity matrices/static edges | Null-model summaries and plots | User/manual execution | keep as analysis notebook; extract reusable logic later | Baseline marks as expensive. |
| `preprocessing.ipynb` | Notebook | Raw-data preprocessing and threshold diagnostics | Raw gz data and constants | Preprocessed CSVs and diagnostic plots | Upstream of all analysis notebooks | keep as orchestration notebook; extract reusable logic later | Defines first `run_preprocessing_pipeline`, then overrides it with a metadata/degree-producing version. |
| `requirements.txt` | Dependency file | Pinned Python/Jupyter/scientific environment | None | Installation environment | Humans/tools | keep | Prompt says `requirement.txt`, but tracked file is `requirements.txt`; do not modify in this PR. |
| `results/preprocessing/{D,W}/filtered_edges_min_activity_*.csv` | Generated CSV | Filtered temporal edge lists | Raw data, filters | Filtered rows | Preprocessing outputs; static edge/activity construction | generated/keep cache | Very large; recomputable but expensive. |
| `results/preprocessing/{D,W}/activity_long_min_activity_*.csv` | Generated CSV | Long-form per-user activity by time window | Filtered edges | Activity long table | Activity matrix/statistics | generated/keep cache | Recomputable from filtered edges. |
| `results/preprocessing/{D,W}/activity_matrix_min_activity_*.csv` | Generated CSV | Wide users x time windows matrix | Activity long table | Activity matrix | All downstream analysis notebooks | generated/keep cache | Critical expensive cache; daily matrix is about 656 MB. |
| `results/preprocessing/{D,W}/activity_stats_min_activity_*.csv` | Generated CSV | Per-user mean, variance, total activity, active windows, Fano factor | Activity matrix | User activity stats | Fano notebook | generated/keep cache | Direct input to Fano analysis. |
| `results/preprocessing/{D,W}/static_edges_min_activity_*.csv` | Generated CSV | Static interaction graph among retained users | Filtered edges | Static edge list | Lagged, null model, inverse notebooks | generated/keep cache | Critical downstream dependency. |
| `results/preprocessing/{D,W}/user_metadata_min_activity_*.csv` | Generated CSV | Per-user total activity and active-window metadata | Filtered edges | Metadata table | Not statically read by current notebooks | generated/uncertain | Produced by overridden preprocessing pipeline; may be presentation/support data. |
| `results/preprocessing/{D,W}/user_degrees_min_activity_*.csv` | Generated CSV | Per-user in/out/total degree | Static edges | Degree table | Not statically read by current notebooks | generated/uncertain | Current inverse degree baseline recomputes degrees from static edges instead of reading this file. |
| `results/preprocessing/{D,W}/threshold_diagnostics.csv` | Generated CSV | Diagnostic counts across activity thresholds | Raw edges and thresholds | Diagnostics table | Diagnostic plots/presentation | generated/keep | Produced by preprocessing diagnostics. |
| `results/preprocessing/{D,W}/num_users_by_threshold.png` | Generated PNG | Threshold diagnostic plot | `threshold_diagnostics.csv` | Figure | Presentation/review | generated | Produced by preprocessing. |
| `results/preprocessing/{D,W}/num_temporal_edges_by_threshold.png` | Generated PNG | Threshold diagnostic plot | `threshold_diagnostics.csv` | Figure | Presentation/review | generated | Produced by preprocessing. |
| `results/preprocessing/{D,W}/num_static_edges_by_threshold.png` | Generated PNG | Threshold diagnostic plot | `threshold_diagnostics.csv` | Figure | Presentation/review | generated | Produced by preprocessing. |
| `results/preprocessing/{D,W}/edge_retention_fraction_by_threshold.png` | Generated PNG | Threshold diagnostic plot | `threshold_diagnostics.csv` | Figure | Presentation/review | generated | Produced by preprocessing. |
| `results/analysis/fano_factor_analysis/{D,W}/*.png` | Generated PNGs | Fano-factor distributions and scatter plots | Activity stats CSVs | Final figures | Presentation/review | generated/keep final output | Produced by `fano_factor_analysis.ipynb`; no CSV summaries produced. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_covariances.csv` | Generated CSV | Edge and sampled non-edge lagged covariance values | Activity matrix, static edges, sampled non-edges | Long covariance table | Summaries/plots/review | generated/keep cache | Very large and expensive to recompute. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_covariance_summary.csv` | Generated CSV | Summary stats for edge/non-edge covariance | Lagged covariance table | Summary table | Presentation/review | generated/keep final output | Current headers: `type,mean,median,std,min,max,count`. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_correlations.csv` | Generated CSV | Edge and sampled non-edge lagged correlation values | Activity matrix, static edges, sampled non-edges | Long correlation table | Summaries/plots/review | generated/keep cache | Added by later history; expensive. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_correlation_summary.csv` | Generated CSV | Summary stats for edge/non-edge correlation | Lagged correlation table | Summary table | Presentation/review | generated/keep final output | Current headers mirror covariance summary. |
| `results/analysis/lagged_covariance_analysis/{D,W}/*histogram*.png` | Generated PNGs | Linear/log covariance/correlation histograms | Lagged values | Figures | Presentation/review | generated/keep final output | Produced by lagged analysis notebook. |
| `results/analysis/lagged_covariance_analysis/{D,W}/edge_covariance_vs_mean_product.png` | Generated PNG | Edge covariance versus activity product | Lagged covariance and activity matrix | Figure | Presentation/review | generated/keep final output | Covariance plotting helper exists even when current execution cells run correlation path. |
| `results/analysis/lagged_covariance_null_models_analysis/activity_matched_non_edges/{D,W}/*` | Generated CSV/PNG | Activity-matched non-edge null summaries and histograms | Activity matrix, static edges, sampled activity-matched non-edges | Aggregated summary, replicate summary, plots | Presentation/review | generated/keep cache/final | Produced by `null_model_comparisons.ipynb`; 30-replicate setting. |
| `results/analysis/lagged_covariance_null_models_analysis/degree_preserving_rewired/{D,W}/*` | Generated CSV/PNG | Degree-preserving rewired null summaries and histograms | Activity matrix, static edges, NetworkX rewired graph | Aggregated summary, replicate summary, plots | Presentation/review | generated/keep cache/final | Git history shows older `lagged_covariance_null_models` directory was renamed. |
| `results/analysis/lagged_covariance_null_models_analysis/time_shuffled_activity/{D,W}/*` | Generated CSV/PNG | Time-shuffled activity null summaries and histograms | Activity matrix, static edges, shuffled rows | Aggregated summary, replicate summary, plots | Presentation/review | generated/keep cache/final | Recomputable but expensive. |
| `results/analysis/inverse_problem_analysis/W/top_undirected_lagged_covariance_scores.csv` | Generated CSV | Top undirected pair scores by lagged covariance | Weekly matrix/static edges | Score table | Metrics/inspection | generated/keep cache | About 34 MB. |
| `results/analysis/inverse_problem_analysis/W/performance_metrics.csv` | Generated CSV | Precision/lift metrics for lagged covariance inverse problem | Score table and static edges | Metrics table | Plots/report | generated/keep final output | Weekly only. |
| `results/analysis/inverse_problem_analysis/W/precision_at_k.png`, `lift_at_k.png` | Generated PNGs | Inverse-problem performance plots | Metrics table | Figures | Presentation/report | generated/keep final output | Weekly only. |
| `results/analysis/inverse_problem_analysis/W/lagged_correlation/*` | Generated CSV/PNG | Lagged-correlation inverse-problem scores/metrics/plots | Weekly matrix/static edges | Score/metric/plot outputs | Report/review | generated/keep cache/final | Weekly only. |
| `results/analysis/inverse_problem_analysis/W/activity_baseline/*` | Generated CSV/PNG | Activity-score baseline outputs | Weekly matrix/static edges | Score/metric/plot outputs | Comparison/report | generated/keep cache/final | Weekly only. |
| `results/analysis/inverse_problem_analysis/W/degree_baseline/*` | Generated CSV/PNG | Degree-score baseline outputs | Weekly static edges | Score/metric/plot outputs | Comparison/report | generated/keep cache/final | Weekly only. |
| `results/analysis/inverse_problem_analysis/W/time_shuffled_covariance_baseline/*` | Generated CSV/PNG | Time-shuffled inverse baseline | Weekly matrix/static edges | Replicate score tables, metrics, summary, plots | Comparison/report | generated/keep cache/final | Current notebook default is 5 shuffled replicates for this inverse baseline. |
| `results/analysis/inverse_problem_analysis/W/inverse_problem_full_analysis.md` | Generated/report Markdown | Narrative inverse-problem report | Inverse results | Report text | Presentation/review | uncertain/keep | Not produced by current code cells found in static scan; likely manually authored or generated earlier. |

## 5. Notebook audit

| Notebook | Purpose | Approx. runtime | Unique logic | External inputs | Saved outputs | Proposed treatment |
|---|---|---:|---|---|---|---|
| `preprocessing.ipynb` | Build all cached preprocessing artifacts and diagnostics | Unknown; daily preprocessing is potentially expensive | Raw edge loading, time-window assignment, active-user filtering, activity matrix/statistics, diagnostics, metadata/degrees | `data/sx-stackoverflow-a2q.txt.gz` | `results/preprocessing/{D,W}` CSVs and diagnostic plots | Keep as orchestration notebook; extract reusable logic into Python module. |
| `fano_factor_analysis.ipynb` | Plot Fano-factor distributions and scatter plots | Likely fast from cached stats | Fano plotting helpers and Sturges-bin helper | Activity stats CSVs | Fano PNGs for `W` and `D` | Keep as analysis/presentation notebook; extract plotting helpers only if reused. |
| `lagged_covariance_analysis.ipynb` | Edge/non-edge lagged covariance and correlation analysis | About 60 minutes per baseline | Lagged covariance/correlation functions, non-edge sampling, histogram/scatter plotting | Activity matrices and static edge lists | Covariance/correlation CSVs, summaries, plots | Keep as analysis notebook; extract computational kernels and sampling helpers. |
| `null_model_comparisons.ipynb` | Null-model comparisons | About 60 minutes per baseline | Activity-matched non-edge sampling, NetworkX rewiring, time shuffling, replicate summaries | Activity matrices and static edge lists | Null-model CSVs and plots | Keep as analysis notebook; extract null-model library code. |
| `inverse_problem.ipynb` | Reconstruct static network from fluctuation scores and baselines | About 60 minutes per baseline | Matrix covariance/correlation scoring, blockwise top-pair extraction, precision/lift metrics, activity/degree/time-shuffled baselines | Weekly activity matrix and static edges | Weekly inverse CSVs, plots, report | Keep as analysis notebook; extract reusable logic and reduce notebook to orchestration. |

Notebook findings:

- Saved code cells currently have zero saved cell outputs in all five notebooks.
- `fano_factor_analysis.ipynb` and `preprocessing.ipynb` have metadata claiming Python 2.7.6; `null_model_comparisons.ipynb` claims Python 3.8; `inverse_problem.ipynb` claims Python 3.13.5; `lagged_covariance_analysis.ipynb` lacks language metadata. Baseline says Python 3.9.13.
- Every notebook uses `from Constants import *`, which hides actual imported names and makes unused-import analysis weaker.
- Several notebooks rely on earlier-cell state, for example `w_activity_stats`, `d_activity_stats`, `week_res_dict`, and `day_res_dict`.
- `preprocessing.ipynb` defines `run_preprocessing_pipeline` twice; the second definition overrides the first and adds metadata/degree outputs.
- `lagged_covariance_analysis.ipynb` has `rerun_plots` plus commented-out calls that depend on variables commented out in adjacent cells.
- `inverse_problem.ipynb` only executes weekly analysis cells, while other notebooks generally execute both weekly and daily paths.

## 6. Possible unused imports

| File | Import | Evidence | Confidence | Notes |
|---|---|---|---|---|
| All notebooks | `from Constants import *` | Wildcard imports prevent precise static import-use accounting. Constants are widely used, but unused imported names cannot be identified safely. | low | Prefer explicit imports in a future refactor. |
| `Constants.py` | `Final`, `Tuple`, `Sequence`, `Optional`, `Dict`, `Any`, `Path` | AST name counts show each imported type/name is used in annotations or path construction. | high | No unused import found in `Constants.py`. |
| `fano_factor_analysis.ipynb` | `pandas`, `numpy`, `matplotlib.pyplot`, `numpy as _np` | AST name counts show all are used. | high | `_np` is imported inside a later cell only for log10 calculation; could be simplified later, but not unused. |
| `inverse_problem.ipynb` | `random`, `numpy`, `pandas`, `matplotlib.pyplot`, `List`, `trange` | AST name counts show all are used. | high | `random` is used for seed setup. |
| `lagged_covariance_analysis.ipynb` | `random`, `numpy`, `pandas`, `matplotlib.pyplot`, `List` | AST name counts show all are used. | high | No clear unused import. |
| `null_model_comparisons.ipynb` | `random`, `numpy`, `pandas`, `matplotlib.pyplot`, `defaultdict`, `Iterable`, `List`, `trange`, `networkx` | AST name counts show all are used. | high | No clear unused import. |
| `preprocessing.ipynb` | `pandas`, `numpy`, `matplotlib.pyplot`, `tqdm` | AST name counts show all are used. | high | `numpy` appears only lightly used, but is not unused. |

Ruff was not run because it is not installed (`python -m ruff --version` reports `No module named ruff`).

## 7. Possible unused functions and classes

| File | Symbol | Definitions found | References found | Confidence | Notes |
|---|---|---:|---|---|---|
| `fano_factor_analysis.ipynb` | `plot_activity_statistics` | 1 | Definition only | high | Produces plots such as total activity and active windows, but current execution path calls `plot_fano_statistics` instead. |
| `fano_factor_analysis.ipynb` | `plot_total_activity_over_time` | 1 | Definition only | high | No current call found. It also expects an activity matrix not loaded by this notebook. |
| `preprocessing.ipynb` | First `run_preprocessing_pipeline` definition | 1 of 2 definitions | Overridden before execution | high | The second definition with metadata/degrees replaces it. Keep behavior untouched for now. |
| `preprocessing.ipynb` | `compute_user_total_activity` | 1 | Definition only | medium | Similar logic exists in `build_user_metadata`; no call found. |
| `lagged_covariance_analysis.ipynb` | `rerun_plots` | 1 | Only commented-out calls/static variable prep | medium | May be a manual helper for plot regeneration; do not remove without asking. |
| `null_model_comparisons.ipynb` | `generate_rewired_edges` | 1 | Definition only | high | Current rewired analysis uses NetworkX `directed_edge_swap` in `run_rewired_analysis` instead. |
| `null_model_comparisons.ipynb` | `create_activity_bins` | 1 | Definition only | high | Appears paired with unused `degree_activity_matched_rewire`. |
| `null_model_comparisons.ipynb` | `degree_activity_matched_rewire` | 1 | Definition only | high | No current call found; similar purpose to current NetworkX rewired null model. |

No Python classes were found in tracked project source/notebooks.

## 8. Possible unused constants

| File | Constant | References found | Confidence | Notes |
|---|---|---|---|---|
| `Constants.py` | `W_ACTIVITY_LONG_FILE`, `D_ACTIVITY_LONG_FILE` | Defined only; current notebooks write activity long files but do not read these constants | medium | Not harmful; could be useful after explicit import refactor. |
| `Constants.py` | `W_FILTERED_EDGES_FILE`, `D_FILTERED_EDGES_FILE` | Defined only; current downstream notebooks read activity matrices/static edges | medium | Generated files exist and may be useful for audit/reproducibility. |
| `Constants.py` | `W_USER_METADATA_FILE`, `D_USER_METADATA_FILE` | Defined only | medium | Metadata CSVs are produced but not consumed by current notebooks. |
| `Constants.py` | `W_USER_DEGREE_FILE`, `D_USER_DEGREE_FILE` | Defined only | medium | Degree CSVs are produced, but inverse degree baseline recomputes degrees from static edges. |
| `Constants.py` | `BASE_DIR`, `DATA_DIR`, `RESULTS_DIR`, `ANALYSIS_DIR`, `ANALYSIS_NULL_MODEL_DIR` | Used for constructing other path constants | high not unused | Found only in `Constants.py`, but they are dependency roots rather than dead values. |
| `Constants.py` | `PLOTS_SECOND_COLOR` | Used indirectly in `NON_EDGE_ARGS_DICT` | high not unused | Static search has low reference count but value is consumed through dict constant. |
| `lagged_covariance_analysis.ipynb` | `EDGE_VALS_KEY`, `NON_EDGE_VALS_KEY`, `N_BINS_KEY`, `HIST_X_LBL_KEY`, `PAIR_MEAN_PRDCT_KEY`, `EDGE_COVS_KEY`, `FINITE_MASK_KEY` | Defined and used to unpack result dictionaries | high not unused | Local notebook configuration; could become module constants if code is extracted. |
| `null_model_comparisons.ipynb` | `SEED`, `N_REPLICATES`, `SUBSET_FRACTION` | Defined from `Constants.py` and used by null-model functions | high not unused | Duplicative aliases but active. |

## 9. Possible obsolete or unused files

| Path | Evidence it may be unused | Risk of removal | Classification | Required verification |
|---|---|---|---|---|
| `logo.png` | No static code/notebook references found. | Medium | uncertain | Ask whether it is used in slides, README, external documents, or presentation material. |
| `cleanup_tree_before.txt` | Generated baseline file, huge because it includes ignored `.venv` and `.idea` tree entries. | Low for code behavior, medium for cleanup-process traceability | generated | Confirm whether baseline artifacts should remain tracked through the cleanup PR series. |
| `cleanup_tracked_files_before.txt` | Generated baseline file. | Low for code behavior, medium for cleanup-process traceability | generated | Confirm retention policy for cleanup support docs. |
| `results/preprocessing/{D,W}/user_metadata_*.csv` | Produced by preprocessing but not statically consumed. | Medium | uncertain/generated | Check presentation/report usage before ignoring or removing. |
| `results/preprocessing/{D,W}/user_degrees_*.csv` | Produced by preprocessing but inverse notebook recomputes degree data. | Medium | uncertain/generated | Verify whether degree CSVs are used outside notebooks. |
| `results/analysis/inverse_problem_analysis/W/inverse_problem_full_analysis.md` | No producer found in current notebook source; likely manually authored/generated in a previous stage. | High | uncertain/keep | Verify with authors before treating as generated. |
| `results/analysis/inverse_problem_analysis/W/time_shuffled_covariance_baseline/replicate_*_top_time_shuffled_covariance_scores.csv` | Large generated replicate caches. | High | generated/keep cache | Expensive to recompute; keep until reproducibility policy is decided. |

No tracked filenames contain obvious cleanup markers such as `old`, `backup`, `deprecated`, `unused`, `tmp`, or `final2`. Search hits for `copy` are normal code/dataframe copy usage, not filenames.

## 10. Duplicated logic

| Logic | Locations | Differences | Recommended future consolidation |
|---|---|---|---|
| Lagged covariance formula | `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb`, matrix version in `inverse_problem.ipynb` | Pairwise scalar functions versus full matrix/blockwise implementations | Extract tested covariance/correlation utilities. |
| Lagged correlation formula | `lagged_covariance_analysis.ipynb`, `inverse_problem.ipynb` | Pairwise loop versus full matrix implementation | Extract shared correlation utility or document why implementations differ. |
| Static edge loading and filtering | `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb`, `inverse_problem.ipynb` | Similar `pd.read_csv`, source/destination filtering, edge pair creation | Add data-loading helpers. |
| Edge/non-edge pair sampling | `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb` | Simple random non-edge sampling versus activity-matched sampling | Extract sampling utilities with explicit seeds. |
| Plot histogram code | `fano_factor_analysis.ipynb`, `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb` | Similar Matplotlib setup/save/show patterns with different labels | Centralize plotting helpers only after preserving figure outputs. |
| Precision/lift plotting | Multiple functions in `inverse_problem.ipynb` | Repeated save path, labels, metric plotting for main and baselines | Extract inverse metric plotting function. |
| Top-K metric calculation | `inverse_problem.ipynb` | Reused across covariance, correlation, activity, degree, shuffled baselines | Keep central in future module; add tests before moving. |
| Random seed handling | `lagged_covariance_analysis.ipynb`, `null_model_comparisons.ipynb`, `inverse_problem.ipynb` | Mix of global `random.seed`, `np.random.seed`, and `np.random.default_rng` | Centralize seed policy and document deterministic scope. |
| Preprocessing pipeline definition | `preprocessing.ipynb` | Two definitions with same name; second overrides first | Remove or archive first definition only after verifying old outputs. |
| Threshold/path suffix construction | `Constants.py`, `preprocessing.ipynb` | Constants define suffixes; notebook reconstructs suffix strings when writing | Use central path builders later. |

## 11. Configuration and hard-coded values

| Value or setting | Locations | Consistent? | Recommended future location |
|---|---|---|---|
| Raw data path `data/sx-stackoverflow-a2q.txt.gz` | `Constants.py` | Yes | Keep in central config. |
| Results root `results/` and analysis/preprocessing subdirs | `Constants.py`, output-writing notebooks | Mostly | Keep in config; consider path helper functions. |
| Weekly threshold `W_MIN_ACTIVITY=75`, `W_MIN_ACTIVE_WINDOWS=10` | `Constants.py`, `preprocessing.ipynb`, filenames | Yes | Central config. |
| Daily threshold `D_MIN_ACTIVITY=50`, `D_MIN_ACTIVE_WINDOWS=10` | `Constants.py`, `preprocessing.ipynb`, filenames | Yes | Central config. |
| Diagnostic thresholds `[25, 50, 75, 100, 150, 200]` | `Constants.py`, `preprocessing.ipynb` | Yes | Central config. |
| Diagnostic active-window values `[None, 5, 10, 20]` | `Constants.py`, `preprocessing.ipynb` | Yes | Central config. |
| Plot DPI `300`, figure size `(8, 5)` | `Constants.py`, all plotting notebooks | Yes | Central config. |
| Plot colors `#f08423`, `red` | `Constants.py`, plotting notebooks via constants/dicts | Mostly | Central style config. |
| Null-model replicates `30` | `Constants.py`, `null_model_comparisons.ipynb` aliases | Yes | Central config. |
| Null-model subset fraction `0.3` | `Constants.py`, `null_model_comparisons.ipynb` alias | Yes | Central config. |
| Null-model rewire swap fraction `1.0` | `Constants.py`, `null_model_comparisons.ipynb` | Yes | Central config. |
| Rewire max tries multiplier `10` | `null_model_comparisons.ipynb` | Local | Config if experiments vary it. |
| Activity-matching bins `10`, max attempts `100` | `null_model_comparisons.ipynb` | Local | Config or function parameter defaults. |
| Inverse top-K values `{100, 500, 1000, 5000, 10_000, fractions of true edges}` | `inverse_problem.ipynb` repeated in multiple functions | Repeated consistently but duplicated | Central inverse-analysis config. |
| Inverse block size `500` | `inverse_problem.ipynb` | Repeated | Central inverse-analysis config. |
| Inverse shuffled replicates `5` | `inverse_problem.ipynb` | Local and different from null-model `30` | Central inverse-analysis config with rationale. |
| Histogram bins `50` in Fano plots | `fano_factor_analysis.ipynb` | Repeated locally | Plot config or helper default. |
| Working-directory root via `Path.cwd()` | `Constants.py` | Depends on launch directory | Consider repo-root detection in future. |

## 12. Generated and tracked artifacts

| Path/pattern | Producer | Consumer | Recomputable? | Expensive? | Recommended future treatment |
|---|---|---|---|---|---|
| `data/sx-stackoverflow-a2q.txt.gz` | External data source | `preprocessing.ipynb` | Not from repo alone | N/A | Keep tracked via LFS or document external download. |
| `results/preprocessing/{D,W}/filtered_edges_*.csv` | `preprocessing.ipynb` | Static edges/activity generation, possible audit | Yes | Yes | Keep as cache until reproducibility policy is set. |
| `results/preprocessing/{D,W}/activity_long_*.csv` | `preprocessing.ipynb` | Activity matrix/statistics | Yes | Yes | Keep cache for now. |
| `results/preprocessing/{D,W}/activity_matrix_*.csv` | `preprocessing.ipynb` | All analysis notebooks | Yes | Yes, especially daily | Keep cache; do not ignore/remove casually. |
| `results/preprocessing/{D,W}/activity_stats_*.csv` | `preprocessing.ipynb` | Fano notebook | Yes | Moderate | Keep or regenerate from activity matrix after tests exist. |
| `results/preprocessing/{D,W}/static_edges_*.csv` | `preprocessing.ipynb` | Lagged/null/inverse notebooks | Yes | Yes | Keep cache; critical downstream input. |
| `results/preprocessing/{D,W}/threshold_diagnostics.csv` and diagnostic PNGs | `preprocessing.ipynb` | Review/presentation | Yes | Moderate | Treat PNGs as final outputs; CSV as reproducibility support. |
| `results/analysis/fano_factor_analysis/{D,W}/*.png` | `fano_factor_analysis.ipynb` | Presentation/review | Yes | Low/moderate | Keep final figures or regenerate in release workflow later. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_covariances.csv` | `lagged_covariance_analysis.ipynb` | Summaries/plots/review | Yes | Yes | Keep expensive cache. |
| `results/analysis/lagged_covariance_analysis/{D,W}/lagged_correlations.csv` | `lagged_covariance_analysis.ipynb` | Summaries/plots/review | Yes | Yes | Keep expensive cache. |
| `results/analysis/lagged_covariance_analysis/{D,W}/*summary.csv` | `lagged_covariance_analysis.ipynb` | Presentation/review | Yes | Derived from expensive caches | Keep final tables. |
| `results/analysis/lagged_covariance_analysis/{D,W}/*.png` | `lagged_covariance_analysis.ipynb` | Presentation/review | Yes | Derived | Keep final figures. |
| `results/analysis/lagged_covariance_null_models_analysis/**/**/*summary.csv` | `null_model_comparisons.ipynb` | Presentation/review | Yes | Yes | Keep summaries; consider making exact regenerate command later. |
| `results/analysis/lagged_covariance_null_models_analysis/**/*.png` | `null_model_comparisons.ipynb` | Presentation/review | Yes | Derived from expensive null runs | Keep final figures. |
| `results/analysis/inverse_problem_analysis/W/**/*scores.csv` | `inverse_problem.ipynb` | Metrics/report/review | Yes | Yes | Keep expensive caches unless storage policy changes. |
| `results/analysis/inverse_problem_analysis/W/**/performance_metrics.csv` | `inverse_problem.ipynb` | Plots/report | Yes | Derived | Keep final metrics. |
| `results/analysis/inverse_problem_analysis/W/**/*.png` | `inverse_problem.ipynb` | Presentation/report | Yes | Derived | Keep final figures. |
| `results/analysis/inverse_problem_analysis/W/inverse_problem_full_analysis.md` | Unknown/manual or previous workflow | Presentation/report | Unclear | Unclear | Keep until producer is identified. |

## 13. Dependency-file observations

The prompt says not to modify `requirement.txt`; the tracked file is `requirements.txt`, and no `requirement.txt` is tracked.

Apparently used third-party packages:

- `pandas`, `numpy`, `matplotlib`, `tqdm`, `networkx`.
- Jupyter/IPython packages are needed to run/edit notebooks: `ipykernel`, `ipython`, `jupyter_client`, `jupyter_core`, widgets packages.

Listed but not obviously imported by project source/notebooks:

- Many transitive/runtime packages such as `asttokens`, `colorama`, `comm`, `debugpy`, `decorator`, `executing`, `fonttools`, `jedi`, `kiwisolver`, `parso`, `pillow`, `platformdirs`, `prompt_toolkit`, `psutil`, `pure_eval`, `Pygments`, `pyparsing`, `python-dateutil`, `pytz`, `pywin32`, `pyzmq`, `six`, `stack-data`, `tornado`, `traitlets`, `typing_extensions`, `tzdata`, `wcwidth`, `zipp`.
- These may be notebook/runtime/transitive pins, not necessarily removable direct dependencies.

Imported but not requiring installation:

- Standard-library modules: `random`, `pathlib`, `typing`, `collections`.

Possible dependency issues:

- Notebook metadata is inconsistent with the baseline and requirements environment: Python 2.7.6 metadata appears in two notebooks, Python 3.8 in one, Python 3.13.5 in one, and metadata is missing in one.
- `requirements.txt` is conventional; no evidence suggests `requirement.txt` is intentional.
- No dependency changes should be made in this PR.

## 14. Risks and uncertainties

- Static analysis cannot prove current notebook cell execution order or hidden state.
- Some weekly preprocessing outputs exist, but current visible preprocessing execution cells only call daily preprocessing; the producer state for weekly outputs may be historical.
- Current inverse-problem execution is weekly-only; daily inverse outputs are absent.
- Result producers are inferred from current notebook code and Git history; some artifacts, especially `inverse_problem_full_analysis.md`, may be manual.
- `Constants.py` uses `Path.cwd()`, so running notebooks from a directory other than the repository root could redirect reads/writes.
- `from Constants import *` makes symbol provenance harder to audit.
- Large generated CSVs are expensive caches; removal or ignore decisions require a reproducibility/storage policy.
- Notebook metadata is stale/inconsistent and should not be trusted as the actual runtime environment.
- The exact random-sampling reproducibility of non-edge/null-model outputs depends on global and local seed handling.

## 15. Recommended cleanup order

Recommendations only; no cleanup actions were performed.

1. Add tiny smoke tests or import checks around `Constants.py` and pure helper functions after extraction targets are chosen.
2. Remove or rewrite only high-confidence unused notebook helpers after author confirmation, starting with unused functions that have no output files tied to them.
3. Convert wildcard notebook imports to explicit imports.
4. Centralize repeated inverse-problem settings: top-K values, block size, shuffled replicate count.
5. Extract reusable preprocessing, covariance/correlation, sampling, null-model, inverse-metric, and plotting helpers into modules.
6. Reduce notebooks to thin orchestration layers that call tested helpers and save the same outputs.
7. Normalize notebook metadata and document the supported Python version.
8. Decide which generated artifacts are final outputs, expensive caches, or disposable intermediates before changing `.gitignore`.
9. Review dependency pins after code is modularized and smoke tests exist.
10. Write a final README with pipeline order, expected runtime, required caches, and limited milestone rerun instructions.

## Verification plan for this audit PR

Fast, non-destructive checks to run before commit:

- `python -m compileall -q .`
- `git diff --check`
- `git status`
- `git diff --stat cleanup/reorganize-codebase...HEAD`
- `git diff cleanup/reorganize-codebase...HEAD`

No full notebook reruns should be performed.
