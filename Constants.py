from typing import Final, Tuple, Sequence, Optional, Dict, Any
from pathlib import Path

DEFAULT_SEED: Final[int] = 0
NULL_MODEL_REPLICATES: Final[int] = 30
NULL_MODEL_SUBSET_FRACTION: Final[float] = 0.3
NULL_MODEL_REWIRE_SWAP_FRACTION: Final[float] = 1.0

DPI: Final[int] = 300
FIG_SIZE: Final[Tuple[int, int]] = (8, 5)

BASE_DIR: Final[Path] = Path.cwd()
DATA_DIR: Final[Path] = BASE_DIR / "data"
RESULTS_DIR: Final[Path] = BASE_DIR / "results"
PREPROCESSING_RES_DIR: Final[Path] = RESULTS_DIR / "preprocessing"
PREPROCESSING_RES_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE: Final[Path] = DATA_DIR / "sx-stackoverflow-a2q.txt.gz"
ANALYSIS_DIR: Final[Path] = RESULTS_DIR / "analysis"
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_FANO_FACTOR_DIR: Final[Path] = ANALYSIS_DIR / "fano_factor_analysis"
ANALYSIS_FANO_FACTOR_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_LAGGED_COV_DIR: Final[Path] = ANALYSIS_DIR / "lagged_covariance_analysis"
ANALYSIS_LAGGED_COV_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_NULL_MODEL_DIR: Final[Path] = ANALYSIS_DIR / "lagged_covariance_null_models_analysis"
ANALYSIS_NULL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_INVERSE_PROBLEM_DIR: Final[Path] = ANALYSIS_DIR / "inverse_problem_analysis"
ANALYSIS_INVERSE_PROBLEM_DIR.mkdir(parents=True, exist_ok=True)

ANALYSIS_ACTIVITY_MATCHED_DIR: Final[Path] = ANALYSIS_NULL_MODEL_DIR / "activity_matched_non_edges"
ANALYSIS_ACTIVITY_MATCHED_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_REWIRED_DIR: Final[Path] = ANALYSIS_NULL_MODEL_DIR / "degree_preserving_rewired"
ANALYSIS_REWIRED_DIR.mkdir(parents=True, exist_ok=True)
ANALYSIS_TIME_SHUFFLED_DIR: Final[Path] = ANALYSIS_NULL_MODEL_DIR / "time_shuffled_activity"
ANALYSIS_TIME_SHUFFLED_DIR.mkdir(parents=True, exist_ok=True)

W_MIN_ACTIVITY: Final[int] = 75
W_MIN_ACTIVE_WINDOWS: Final[Optional[int]] = 10

W_SUFFIX = f"min_activity_{W_MIN_ACTIVITY}_min_windows_{W_MIN_ACTIVE_WINDOWS}"
W_ACTIVITY_LONG_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f"activity_long_{W_SUFFIX}.csv"
W_ACTIVITY_MATRIX_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f"activity_matrix_{W_SUFFIX}.csv"
W_ACTIVITY_STATS_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f"activity_stats_{W_SUFFIX}.csv"
W_FILTERED_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f"filtered_edges_{W_SUFFIX}.csv"
W_STATIC_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f"static_edges_{W_SUFFIX}.csv"
W_USER_METADATA_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f'user_metadata_{W_SUFFIX}.csv'
W_USER_DEGREE_FILE: Final[Path] = PREPROCESSING_RES_DIR / "W" / f'user_degrees_{W_SUFFIX}.csv'

D_MIN_ACTIVITY: Final[int] = 50
D_MIN_ACTIVE_WINDOWS: Final[Optional[int]] = 10

D_SUFFIX = f"min_activity_{D_MIN_ACTIVITY}_min_windows_{D_MIN_ACTIVE_WINDOWS}"
D_ACTIVITY_LONG_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f"activity_long_{D_SUFFIX}.csv"
D_ACTIVITY_MATRIX_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f"activity_matrix_{D_SUFFIX}.csv"
D_ACTIVITY_STATS_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f"activity_stats_{D_SUFFIX}.csv"
D_FILTERED_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f"filtered_edges_{D_SUFFIX}.csv"
D_STATIC_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f"static_edges_{D_SUFFIX}.csv"
D_USER_METADATA_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f'user_metadata_{D_SUFFIX}.csv'
D_USER_DEGREE_FILE: Final[Path] = PREPROCESSING_RES_DIR / "D" / f'user_degrees_{D_SUFFIX}.csv'

DATA_FILE_SEP: Final[str] = r"\s+"
SOURCE_COL: Final[str] = "src"
DEST_COL: Final[str] = "dst"
TIMESTAMP_COL: Final[str] = "timestamp"
COLUMN_NAMES: Final[Sequence[str]] = [SOURCE_COL, DEST_COL, TIMESTAMP_COL]
DATE_TIME_COL: Final[str] = "datetime"
TIME_WINDOW_COL: Final[str] = "time_window"
TOTAL_ACTIVITY_COL: Final[str] = "total_activity"
USER_COL: Final[str] = "user"
ACTIVE_TIME_WINDOWS_COL: Final[str] = "active_time_windows"
ACTIVITY_COL: Final[str] = "activity"
MEAN_ACTIVITY_COL: Final[str] = "mean_activity"
VAR_ACTIVITY_COL: Final[str] = "variance_activity"
FANO_FACTOR_COL: Final[str] = "fano_factor"
MIN_TOTAL_ACTIVITY_COL = "min_total_activity"
MIN_ACTIVE_WINDOWS_COL = "min_active_windows"
NUM_USERS_COL = "num_users"
NUM_TEMPORAL_EDGES_COL = "num_temporal_edges"
NUM_STATIC_EDGES_COL = "num_static_edges"
EDGE_RETENTION_FRACTION_COL = "edge_retention_fraction"

DAY_WINDOW: Final[str] = "D"
WEEK_WINDOW: Final[str] = "W"

THRESHOLDS: Final[Sequence[int]] = [25, 50, 75, 100, 150, 200]
MIN_ACTIVE_WINDOW_VALUES: Final[Sequence[Optional[int]]] = [None, 5, 10, 20]

PLOTS_MAIN_COLOR: Final[str] = '#f08423'
PLOTS_SECOND_COLOR: Final[str] = 'red'

EDGE_ARGS_DICT: Final[Dict[str, Any]] = {
    "alpha": 0.6,
    "label": "Edges",
    "color": PLOTS_MAIN_COLOR
}

NON_EDGE_ARGS_DICT: Final[Dict[str, Any]] = {
    "alpha": 0.6,
    "label": "Non-edges",
    "color": PLOTS_SECOND_COLOR
}

EDGE_TITLE_PREFIX: Final[str] = 'Distribution of lagged covariances: edges vs non-edges'.title()
EDGE_TITLE_PREFIX_CORR: Final[str] = 'Distribution of lagged correlations: edges vs non-edges'.title()
NON_EDGE_TITLE_PREFIX: Final[str] = 'Lagged covariance distributions'.title()
NON_EDGE_TITLE_PREFIX_CORR: Final[str] = 'Lagged correlation distributions'.title()
