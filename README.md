<p align="center">
  <img src="assets/logo.png"
       alt="StatOverflow logo"
       width="850">
</p>

# 📊 StatOverflow

**StatOverflow** studies whether natural fluctuations in Stack Overflow user activity retain information about the platform's underlying interaction network. The name combines **Stack Overflow** with **statistical fluctuations**, which is exactly the tension the project explores: ordinary activity traces may carry structural information.

The motivating idea comes from Hilfinger, Norman, and Paulsson's work on complex, stochastic, sparsely characterized systems. Their key lesson is not that fluctuations are harmless noise, but that covariance and related fluctuation statistics can constrain plausible explanations, sometimes rejecting broad model classes without reconstructing every mechanistic detail. StatOverflow borrows this general philosophy and applies it to a social interaction network; it does **not** reproduce the biological method directly.

The project asks a deliberately tricky question: if we observe only how users' answering activity rises and falls over time, can those fluctuations tell us anything about who interacts with whom? The analysis tests both a **forward problem**, where the network is known and fluctuation statistics are compared across edges and non-edges, and an **inverse problem**, where fluctuation-derived scores are used to rank candidate network connections.

> Can we recover who interacts with whom by observing only how their activity fluctuates over time?
>
> **Can temporal fluctuations in user activity be used to reveal the interaction structure of a social network?**

This project was developed by [Or Forshmit](https://github.com/OrF8) and [Noam Kimhi](https://github.com/noam-kimhi) for **67562 – Dynamics, Networks and Computation** at [The Hebrew University of Jerusalem](https://en.huji.ac.il/).

Presentation slides are available in [`Statoverflow Presentation.pptx`](Statoverflow%20Presentation.pptx).

> 🎓 Final Grade: **92**

<p align="center">
  <img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="NumPy 2.0.2+" src="https://img.shields.io/badge/NumPy-2.0.2%2B-013243?style=flat-square&logo=numpy&logoColor=white">
  <img alt="pandas 2.3.3+" src="https://img.shields.io/badge/pandas-2.3.3%2B-150458?style=flat-square&logo=pandas&logoColor=white">
  <img alt="NetworkX 3.2.1+" src="https://img.shields.io/badge/NetworkX-3.2.1%2B-0A66C2?style=flat-square">
  <img alt="Matplotlib 3.9.4+" src="https://img.shields.io/badge/Matplotlib-3.9.4%2B-11557C?style=flat-square">
  <img alt="IPython 8.18.1+" src="https://img.shields.io/badge/IPython-8.18.1%2B-F37626?style=flat-square&logo=jupyter&logoColor=white">
  <img alt="Git LFS" src="https://img.shields.io/badge/Git_LFS-tracked-F64935?style=flat-square&logo=git&logoColor=white">
</p>

---

## 📚 Table of Contents

- [🔎 Overview](#overview)
- [❓ Research Questions](#research-questions)
- [🗃️ Dataset and Network Representation](#dataset-and-network-representation)
- [🧭 Methodology](#methodology)
- [🗂️ Project Structure](#project-structure)
- [🚀 Getting Started](#getting-started)
- [▶️ Running the Analyses](#running-the-analyses)
- [📊 Results](#results)
- [⚠️ Interpretation and Limitations](#interpretation-and-limitations)
- [🔭 Future Directions](#future-directions)
- [🔁 Reproducibility](#reproducibility)
- [🧪 Testing](#testing)
- [🛠️ Technologies](#technologies)
- [👥 Contributors](#contributors)
- [🎓 Course Context](#course-context)
- [📚 References](#references)
- [📄 License](#license)

---

<a id="overview"></a>

## 🔎 Overview

A **node** represents a Stack Overflow user. A raw record is a triple `(u, v, t)` from `data/sx-stackoverflow-a2q.txt.gz`: `u` answered, `v` asked the question, and `t` is the Unix timestamp in seconds. In the repository this is stored as `src`, `dst`, and `timestamp`, so the interaction direction is **answerer → question owner**.

User **activity** is defined as the number of outgoing answer events written by a source user in a time window. The preprocessing code converts timestamps to datetimes, assigns each event to either a daily (`D`) or weekly (`W`) window, filters to sufficiently active source users, and builds user-by-time activity matrices. The notation `X_u(w)` means the number of answers written by user `u` during window `w`; missing user-window counts are filled with zero, so each retained user has a complete daily or weekly time series.

The **static network** is the unique directed edge list obtained after filtering temporal interactions to active source users. It records whether an answerer ever interacted with a question owner during the observed period, while discarding the original timestamps and repeated events.

The project keeps these objects conceptually separate:

- **Temporal interactions:** timestamped answer events.
- **Static connectivity:** unique directed answerer-to-question-owner edges.
- **Activity time series:** daily or weekly outgoing answer counts per user.
- **Covariance:** scale-dependent co-fluctuation between two users' lagged activity sequences.
- **Correlation:** normalized lagged co-fluctuation after removing user-specific scale.
- **Lagged statistics:** comparisons between a source user's activity at time `t` and a destination user's activity at time `t + 1`.

The scientific hook is that fluctuations can be informative. If connected users are not random with respect to activity timing, activity magnitude, or burstiness, then network structure may leave a measurable footprint in the time series.

At a high level, the project follows four stages:

1. **Data processing:** convert timestamped triples into active-user activity matrices and a static interaction graph.
2. **Fixed activity-rate model:** test whether a simple constant-rate Poisson view can explain user activity fluctuations.
3. **Neighbor-driven model:** compare lagged co-fluctuation for connected and non-connected pairs, then challenge the signal with null models.
4. **Inverse problem:** rank candidate pairs from fluctuation-derived scores and ask how much of the known network can be recovered.

---

<a id="research-questions"></a>

## ❓ Research Questions

**Forward problem:** given the known Stack Overflow interaction network, do connected users exhibit different fluctuation patterns from non-connected users?

**Inverse problem:** given user-activity fluctuations, how well can the existence of network connections be inferred?

Focused questions:

- Are connected users more coordinated than non-connected users?
- Are edge/non-edge differences explained only by activity levels?
- Do differences survive degree-preserving rewiring?
- Do they disappear when temporal alignment is destroyed?
- Can fluctuation-derived rankings outperform random, activity, and degree baselines?
- How much of the inverse signal remains after covariance is replaced with lagged correlation?

These are statistical and network-science questions, not causal claims. Covariance can reveal association, but it does not prove direct influence between users.

---

<a id="dataset-and-network-representation"></a>

## 🗃️ Dataset and Network Representation

The input dataset is the SNAP Stack Overflow temporal network, stored at:

```text
data/sx-stackoverflow-a2q.txt.gz
```

The loader reads a whitespace-separated gzip file with three columns. Conceptually each row is `(u, v, t)`: the answerer `u`, the asker `v`, and the Unix timestamp `t`.

| Column      | Meaning in this project   | Verified source                                           |
|-------------|---------------------------|-----------------------------------------------------------|
| `src`       | Answer-writing user `u`   | `statoverflow/config.py`, `statoverflow/preprocessing.py` |
| `dst`       | Question-owning user `v`  | `statoverflow/config.py`, `statoverflow/preprocessing.py` |
| `timestamp` | Unix timestamp in seconds | `statoverflow/preprocessing.py`                           |

Dataset source: [SNAP Stack Overflow temporal network](https://snap.stanford.edu/data/sx-stackoverflow.html).

The repository keeps the compressed raw edge list under Git LFS. Derived `data/` and `results/` artifacts are also configured for Git LFS tracking through `.gitattributes`, so users should fetch LFS objects before expecting large CSVs and PNGs to be present locally.

| Representation               | Construction                                 |                               Current tracked weekly setting |
|------------------------------|----------------------------------------------|-------------------------------------------------------------:|
| Temporal edge list           | Raw answer-to-question events                |                                    `src`, `dst`, `timestamp` |
| Active users                 | Source users with enough activity            |                           ≥ 75 answers and ≥ 10 active weeks |
| Weekly activity matrix       | User rows, week columns, answer counts       |                                     38,740 users × 397 weeks |
| Weekly static directed graph | Unique active-source `src → dst` pairs       | 9,593,081 directed edges before inverse undirected filtering |
| Inverse evaluation graph     | Unique undirected pairs among activity users |                                         1,334,564 true edges |

Daily preprocessing is also tracked, using ≥ 50 answers and ≥ 10 active days.

The presentation focuses on weekly windows for clarity, and the tracked daily summaries show the same qualitative overdispersion and edge/non-edge lagged-covariance pattern.

---

<a id="methodology"></a>

## 🧭 Methodology

```text
Temporal Stack Overflow interactions
        |
        v
1. Data processing: daily and weekly activity aggregation
        |
        v
Active-user filtering and static network construction
        |
        v
2. Fixed activity-rate model: Fano-factor analysis
        |
        v
3. Neighbor-driven model: edge versus non-edge lagged covariance/correlation
        |
        v
Structured null-model comparisons
        |
        v
4. Inverse network reconstruction
        |
        v
Precision@K and lift evaluation
```

### 1. Preprocessing

`statoverflow/preprocessing.py` converts Unix timestamps with `pd.to_datetime(..., unit="s")`, assigns integer daily or weekly windows relative to the first timestamp, and filters users by source-user activity. The configured thresholds are:

| Window       | Minimum total activity  | Minimum active windows  |
|--------------|:-----------------------:|:-----------------------:|
| Daily (`D`)  |       50 answers        |         10 days         |
| Weekly (`W`) |       75 answers        |        10 weeks         |

The preprocessing pipeline writes filtered temporal edges, long-format activity, wide activity matrices, user statistics, static directed edges, user degrees, and threshold diagnostics under `results/preprocessing/`.

### 2. Fano-Factor Analysis

This stage asks whether a user's activity can be explained by a simple fixed-rate process. If a user wrote answers with a constant Poisson rate across windows, the activity variance would be approximately equal to the mean. The Fano factor tests that variance-mean relation:

For each retained user:

```text
Fano factor = variance / mean
```

The variance is computed as population variance (`ddof=0`) over the user's activity time series. A Fano factor below 1 indicates sub-Poisson variability, near 1 is approximately Poisson-like, and above 1 is overdispersed or bursty. Values substantially above 1 reject the simple fixed-rate Poisson model for those users, without ruling out every possible fixed-rate explanation.

### 3. Lagged Covariance and Correlation

For an ordered pair `(src, dst)`, the implemented lagged covariance is:

```text
Cov(dst[t + 1], src[t])
```

The code computes the population mean of the centered product over aligned windows. Lagged correlation is the Pearson correlation between the same aligned sequences, with finite-value filtering and constant-sequence checks.

Observed directed edges are compared with an equal number of sampled directed non-edges among users in the activity matrix. Covariance and correlation provide complementary views: covariance retains activity scale and burst magnitude, while correlation normalizes each pair's lagged co-fluctuation.

The static directed graph contains an edge `u → v` if `u` answered a question asked by `v` at least once. Under an independence baseline, lagged covariance between relevant activity fluctuations would be centered around zero. Observed edge pairs show a broader and more positive distribution than sampled non-edge pairs, but that raw difference is not enough on its own: connected users may simply be more active overall, so structured null models are needed.

### 4. Null Models

The null-model analysis uses 30 replicates and a 30% edge subset per replicate.

| Null model                         | Randomized                                                | Preserved                                            | Alternative explanation tested                                  |
|------------------------------------|-----------------------------------------------------------|------------------------------------------------------|-----------------------------------------------------------------|
| Activity-matched non-edges         | Non-edge pairs sampled within mean-activity quantile bins | Source/destination activity level distribution       | Edge signal is only an activity-level artifact                  |
| Degree-preserving rewired networks | Directed edge endpoints via NetworkX edge swaps           | Approximate in/out degree structure                  | Edge signal is only hub or degree structure                     |
| Time-shuffled activity             | Each user's activity values are shuffled across time      | User activity distribution, labels, and static edges | Edge signal is only marginal burstiness, not temporal alignment |

The activity-matched null model receives special emphasis in the project story: each replicate samples 30% of observed edges, matches each sampled connected pair to a non-connected pair with similar source and destination mean activity, and repeats the comparison 30 times. The implementation uses 10 mean-activity quantile bins, with a random non-edge fallback when a bin match is unavailable.

Together, these null models reduce specific confounds. They suggest that activity level alone, approximate degree structure, and marginal burstiness without temporal alignment do not fully explain the observed edge signal. They do not prove that interactions cause the covariance.

### 5. Inverse Problem

The inverse analysis asks whether the fluctuation signal can be turned around into a ranked prediction problem. It first centers each user's activity and regresses out the global activity fluctuation. It then computes a directed score matrix:

```text
S[i, j] = Cov(Y_i[t + 1], Y_j[t])
```

For undirected evaluation, each unordered pair `{i, j}` receives:

```text
score(i, j) = max(S[i, j], S[j, i])
```

Top-ranked candidate pairs are compared with the undirected true-edge set. Evaluation uses:

```text
Precision@K = true edges among top K pairs / K
Lift@K      = Precision@K / edge density
```

Intuitively, the analysis assigns each candidate pair a fluctuation-derived score, ranks pairs by that score, treats the top `K` as predicted edges, and compares those predictions with the known undirected interaction graph. Lift@K usually decreases as `K` grows because the highest-scoring pairs are selected first; larger `K` values progressively include lower-scoring, less distinctive pairs, so precision moves toward the background edge density.

The current implementation also evaluates an activity baseline (`total_activity_i × total_activity_j`), a diagnostic degree baseline (`degree_i × degree_j`), a time-shuffled covariance baseline, and a lagged-correlation inverse analysis.

---

<a id="project-structure"></a>

## 🗂️ Project Structure

```text
StatOverflow/
├── assets/
│   └── logo.png
├── statoverflow/
│   ├── __init__.py
│   ├── config.py
│   ├── preprocessing.py
│   └── analysis/
│       ├── __init__.py
│       ├── common.py
│       ├── fano.py
│       ├── lagged_covariance.py
│       ├── null_models.py
│       └── inverse_problem.py
├── tests/
├── data/
├── results/
├── preprocessing.ipynb
├── fano_factor_analysis.ipynb
├── lagged_covariance_analysis.ipynb
├── null_model_comparisons.ipynb
├── inverse_problem.ipynb
├── pyproject.toml
├── README.md
└── Statoverflow Presentation.pptx
```

`statoverflow/` contains reusable package logic. The notebooks orchestrate the scientific workflows in a readable order. `tests/` contains regression and characterization tests for the extracted package behavior. `data/` and `results/` contain Git LFS-managed artifacts, including the raw SNAP input, cached preprocessing outputs, summaries, and figures.

`Statoverflow Presentation.pptx` - The final presentation used to present the project, summarizing the motivation, research questions, methodology, null-model analyses, results, conclusions, limitations, and possible future directions. The speaker notes contain the accompanying explanations and script used during the presentation. 

---

<a id="getting-started"></a>

## 🚀 Getting Started

### Prerequisites

- Git
- Git LFS
- Python 3.9 or newer
- `pip`
- A Jupyter-capable editor

### Clone and Fetch LFS Artifacts

```bash
git clone https://github.com/OrF8/StatOverflow.git
cd StatOverflow
git lfs install
git lfs pull
```

Without `git lfs pull`, some tracked files may remain lightweight pointer files rather than usable CSV, gzip, or PNG artifacts.

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Install

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Editable installation makes the local `statoverflow` package importable while keeping source edits immediately visible to notebooks and tests.

---

<a id="running-the-analyses"></a>

## ▶️ Running the Analyses

Run notebooks from the repository root in this order:

1. `preprocessing.ipynb`
2. `fano_factor_analysis.ipynb`
3. `lagged_covariance_analysis.ipynb`
4. `null_model_comparisons.ipynb`
5. `inverse_problem.ipynb`

| Notebook                           | Purpose                                                 | Main inputs                             | Main outputs                                               | Computational notes                              |
|------------------------------------|---------------------------------------------------------|-----------------------------------------|------------------------------------------------------------|--------------------------------------------------|
| `preprocessing.ipynb`              | Build filtered activity and network artifacts           | `data/sx-stackoverflow-a2q.txt.gz`      | `results/preprocessing/{D,W}/`                             | Upstream dependency for all analyses             |
| `fano_factor_analysis.ipynb`       | Plot user-level burstiness                              | Activity statistics CSVs                | `results/analysis/fano_factor_analysis/{D,W}/`             | Uses cached preprocessing outputs                |
| `lagged_covariance_analysis.ipynb` | Compare edge and non-edge lagged covariance/correlation | Activity matrices and static edges      | `results/analysis/lagged_covariance_analysis/{D,W}/`       | Pairwise analysis can be expensive               |
| `null_model_comparisons.ipynb`     | Compare observed edges with structured null models      | Activity matrices and static edges      | `results/analysis/lagged_covariance_null_models_analysis/` | Uses stochastic replicates with local RNGs       |
| `inverse_problem.ipynb`            | Rank candidate network edges from fluctuations          | Weekly activity matrix and static edges | `results/analysis/inverse_problem_analysis/W/`             | Full pair ranking and baselines may be expensive |

Preprocessing is upstream of every later notebook and must be genrated. Cached outputs are tracked, but the daily matrices are large, and covariance, null-model, and inverse analyses should be treated as substantial computations. Reusable logic lives in the `statoverflow` package modules, not inside the notebooks.

---

<a id="results"></a>

## 📊 Results

All numerical claims in this section are grounded in tracked CSV or Markdown outputs.

### Activity Fluctuations

The weekly activity statistics in [`results/preprocessing/W/activity_stats_min_activity_75_min_windows_10.csv`](results/preprocessing/W/activity_stats_min_activity_75_min_windows_10.csv) contain 38,740 active users. The median weekly Fano factor is **6.505**, and more than **99.99%** of retained users have Fano factor above 1. The daily statistics in [`results/preprocessing/D/activity_stats_min_activity_50_min_windows_10.csv`](results/preprocessing/D/activity_stats_min_activity_50_min_windows_10.csv) show a lower but still overdispersed median Fano factor of **2.434**.

These values reject the simple fixed-rate Poisson explanation for many users and suggest bursty activity, especially after weekly aggregation, without committing to a specific stochastic generative model.

<p align="center">
  <img src="results/analysis/fano_factor_analysis/W/fano_factor_distribution_log_log.png"
       alt="Weekly Fano factor distribution on log-log axes"
       width="800">
</p>
<p align="center"><em>Weekly Fano factors are broadly distributed and mostly above the Poisson-like value of 1.</em></p>

### Edge Versus Non-Edge Structure

In the weekly lagged covariance summary, observed directed edges have mean covariance **1.379** and median **0.185**, while sampled non-edges have mean **0.060** and median **-0.048**. The weekly lagged correlation summary shows the same direction: edge mean **0.091** versus non-edge mean **0.010**. These values are from [`results/analysis/lagged_covariance_analysis/W/lagged_covariance_summary.csv`](results/analysis/lagged_covariance_analysis/W/lagged_covariance_summary.csv) and [`results/analysis/lagged_covariance_analysis/W/lagged_correlation_summary.csv`](results/analysis/lagged_covariance_analysis/W/lagged_correlation_summary.csv).

The daily summaries show the same qualitative pattern, with edge mean covariance **0.023** versus non-edge mean **0.001**, from [`results/analysis/lagged_covariance_analysis/D/lagged_covariance_summary.csv`](results/analysis/lagged_covariance_analysis/D/lagged_covariance_summary.csv).

<p align="center">
  <img src="results/analysis/lagged_covariance_analysis/W/lagged_covariance_histogram_log.png"
       alt="Weekly lagged covariance histogram comparing edges and non-edges"
       width="800">
</p>
<p align="center"><em>Connected pairs are associated with larger lagged covariance than sampled non-edges.</em></p>

### Null-Model Comparisons

All three weekly null models retain lower mean and median covariance than the observed-edge samples. For example, the weekly time-shuffled analysis reports observed edge mean **1.379** versus shuffled mean **-0.001**, with observed median **0.185** versus shuffled median **-0.030** in [`results/analysis/lagged_covariance_null_models_analysis/time_shuffled_activity/W/time_shuffled_aggregated_summary.csv`](results/analysis/lagged_covariance_null_models_analysis/time_shuffled_activity/W/time_shuffled_aggregated_summary.csv).

The activity-matched weekly null reports observed edge mean **1.379** versus activity-matched non-edge mean **0.191**, and the degree-preserving rewired weekly null reports observed edge mean **1.379** versus rewired mean **0.881**. Supporting files:

- [`activity_matched_aggregated_summary.csv`](results/analysis/lagged_covariance_null_models_analysis/activity_matched_non_edges/W/activity_matched_aggregated_summary.csv)
- [`rewired_aggregated_summary.csv`](results/analysis/lagged_covariance_null_models_analysis/degree_preserving_rewired/W/rewired_aggregated_summary.csv)
- [`time_shuffled_aggregated_summary.csv`](results/analysis/lagged_covariance_null_models_analysis/time_shuffled_activity/W/time_shuffled_aggregated_summary.csv)

The empirical p-values are **0.032258** for the reported one-sided comparisons where none of 30 null replicates exceeded the corresponding observed statistic. This is the finite-replicate resolution limit, `(1 + 0) / (1 + 30)`, rather than evidence for `p = 0`. The activity-matched comparison is especially important because it directly tests whether the edge/non-edge difference is only an artifact of connected users being more active overall.

<p align="center">
  <img src="results/analysis/lagged_covariance_null_models_analysis/time_shuffled_activity/W/time_shuffled_covariance_histogram_log.png"
       alt="Weekly time-shuffled covariance null model histogram"
       width="800">
</p>
<p align="center"><em>Time shuffling preserves each user's marginal activity distribution but weakens edge-associated lagged covariance.</em></p>

### Inverse Reconstruction

The weekly inverse analysis uses 38,740 active users, 397 weekly windows, 1,334,564 undirected true edges, and an edge density of **0.001779**. Randomly selecting a candidate pair would therefore hit a true edge with probability about **0.178%**, roughly one in 562 pairs. The main lagged-covariance ranking achieves **Precision@100 = 0.190** and **Lift@100 = 106.83**, recovering 19 true edges among the top 100 candidate pairs. At `K = 1,334,564`, it achieves **Precision@K = 0.0253** and **Lift@K = 14.23**. These values are in [`results/analysis/inverse_problem_analysis/W/performance_metrics.csv`](results/analysis/inverse_problem_analysis/W/performance_metrics.csv).

The baselines clarify the interpretation. At `K = 100`, lagged covariance outperforms the activity baseline (**0.190** versus **0.150**) and the time-shuffled covariance baseline mean (**0.080**), but the degree baseline is much stronger (**0.650**) because it uses the observed graph itself as a diagnostic. Lagged correlation remains above random but is weaker (**Precision@100 = 0.010**). Supporting files are:

- [`activity_baseline/performance_metrics.csv`](results/analysis/inverse_problem_analysis/W/activity_baseline/performance_metrics.csv)
- [`degree_baseline/performance_metrics.csv`](results/analysis/inverse_problem_analysis/W/degree_baseline/performance_metrics.csv)
- [`lagged_correlation/performance_metrics.csv`](results/analysis/inverse_problem_analysis/W/lagged_correlation/performance_metrics.csv)
- [`time_shuffled_covariance_baseline/summary_performance_metrics.csv`](results/analysis/inverse_problem_analysis/W/time_shuffled_covariance_baseline/summary_performance_metrics.csv)
- [`inverse_problem_full_analysis.md`](results/analysis/inverse_problem_analysis/W/inverse_problem_full_analysis.md)

Overall, activity fluctuations retain information about network connectivity, but the signal combines activity magnitude, hub structure, and temporal alignment. The inverse problem recovers true edges better than random selection, yet it does not fully reconstruct the network.

<p align="center">
  <img src="results/analysis/inverse_problem_analysis/W/precision_at_k.png"
       alt="Precision at K for weekly lagged covariance network reconstruction"
       width="2400">
</p>
<p align="center"><em>Lagged covariance ranks true interaction pairs far above the random edge-density baseline, especially near the top of the list.</em></p>

---

<a id="interpretation-and-limitations"></a>

## ⚠️ Interpretation and Limitations

- The static network and activity series derive from the same interaction records, so edge/non-edge differences show structural association rather than independent causal evidence.
- Covariance and correlation do not prove direct influence between users.
- Common platform-wide temporal patterns, topic trends, or unobserved user factors may contribute to the observed statistics.
- Daily and weekly aggregation trade off temporal resolution against sparsity.
- Static edges simplify a temporal interaction network by collapsing repeated and time-ordered events.
- Successful ranking does not imply unique or complete network identifiability.
- The degree baseline is diagnostic rather than a realistic inference method because it uses the observed graph.
- Finite null replicates limit empirical p-value resolution; with 30 replicates, the minimum reported one-sided value is 0.032258.

The strongest defensible conclusion is that fluctuations contain meaningful network-related information. User activity is strongly overdispersed relative to a simple fixed-rate Poisson model; connected users show stronger and broader lagged association than non-connected users; structured null models indicate that simple activity level, topology, or temporal alignment do not fully explain the signal; and fluctuation-derived rankings recover true edges better than random selection. The network is not fully reconstructed, and causality is not established.

---

<a id="future-directions"></a>

## 🔭 Future Directions

The current inverse analysis predicts undirected edge existence. Natural next steps are:

1. Infer edge **direction**, not only whether an undirected interaction exists.
2. Study longer lags such as `w + 2` or `w + 3` to estimate the network's temporal memory.
3. Test whether fluctuations can predict **future interactions**, rather than only describe existing ones.
4. Study identifiability more generally: how much of a network's unknown edges, directions, or weights can be recovered from node fluctuations alone?

---

<a id="reproducibility"></a>

## 🔁 Reproducibility

Large raw and derived artifacts are managed with Git LFS. Stochastic functions use local Python or NumPy RNG objects, and tests check that imports and explicit stochastic calls do not alter global Python or NumPy random states. Some workflows intentionally preserve legacy deterministic `RandomState` sequences where the analysis behavior depends on them.

The current package separates reusable logic from notebooks, making it possible to rerun the analysis pipeline from the tracked notebooks while keeping implementation behavior testable. Repository validation after the cleanup reran the complete analysis pipeline and compared SHA-256 manifests for tracked data and result artifacts; the tracked artifacts were confirmed byte-for-byte identical in that validation context.

This does not claim universal bit-for-bit reproducibility across all operating systems, BLAS backends, plotting backends, or future dependency combinations.

---

<a id="testing"></a>

## 🧪 Testing

Run:

```bash
python -m unittest discover -s tests -v
```

The test suite covers preprocessing, Fano calculations, lagged covariance and correlation, non-edge sampling, null models and empirical p-values, inverse scoring and baselines, deterministic randomness, global RNG isolation, daily/weekly loading behavior, and package/notebook separation. The suite uses focused synthetic and regression-style checks; it is not a full-dataset integration test suite.

Current validation on the documentation branch ran 145 tests successfully after updating the package metadata test to treat `readme = "README.md"` as intentional project metadata.

---

<a id="technologies"></a>

## 🛠️ Technologies

| Technology      | Constraint in `pyproject.toml`                    | Role                                                    |
|-----------------|---------------------------------------------------|---------------------------------------------------------|
| Python          | `>=3.9`                                           | Package and notebook runtime                            |
| NumPy           | `>=2.0.2`                                         | Numerical arrays, covariance matrices, random baselines |
| pandas          | `>=2.3.3`                                         | CSV loading, time-window aggregation, summary tables    |
| NetworkX        | `>=3.2.1`                                         | Degree-preserving directed rewiring                     |
| Matplotlib      | `>=3.9.4`                                         | Result figures                                          |
| IPython/Jupyter | `ipython>=8.18.1`, dev extras for kernels/widgets | Notebook workflows                                      |
| tqdm            | `>=4.68.2`                                        | Progress reporting for preprocessing and null models    |
| Git LFS         | repository configuration                          | Large data and result artifacts                         |
| `unittest`      | Python standard library                           | Test runner                                             |

---

<a id="contributors"></a>

## 👥 Contributors

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/OrF8">
        <img src="https://github.com/OrF8.png" width="96" alt="Or Forshmit"><br>
        <sub><b>Or Forshmit</b></sub>
      </a>
    </td>
    <td align="center">
      <a href="https://github.com/noam-kimhi">
        <img src="https://github.com/noam-kimhi.png" width="96" alt="Noam Kimhi"><br>
        <sub><b>Noam Kimhi</b></sub>
      </a>
    </td>
  </tr>
</table>

---

<a id="course-context"></a>

## 🎓 Course Context

> **67562 – Dynamics, Networks and Computation**  
> [The Hebrew University of Jerusalem](https://en.huji.ac.il/)

The project connects course themes around fluctuations in dynamical systems, network structure, inference from partial observations, and forward versus inverse problems. StatOverflow treats Stack Overflow as a temporal interaction network and asks how much structural information can be inferred from the dynamics of observed activity.

---

<a id="references"></a>

## 📚 References

- Hilfinger, Andreas, Thomas M. Norman, and Johan Paulsson. 2016. "Exploiting Natural Fluctuations to Identify Kinetic Mechanisms in Sparsely Characterized Systems." *Cell Systems* 2(4): 251-259. DOI: [10.1016/j.cels.2016.04.002](https://doi.org/10.1016/j.cels.2016.04.002).
- SNAP. "Stack Overflow temporal network." Stanford Network Analysis Project. Dataset page: [https://snap.stanford.edu/data/sx-stackoverflow.html](https://snap.stanford.edu/data/sx-stackoverflow.html).

## 📄 License

The original source code and software documentation in this repository are
licensed under the [MIT License](LICENSE).

The Stack Overflow/SNAP dataset, derived data, third-party research materials,
and other externally sourced content are not relicensed under MIT. They remain
subject to their respective source licenses and attribution requirements.

The project presentation and logo are © 2026 Or Forshmit and Noam Kimhi unless
otherwise stated.
