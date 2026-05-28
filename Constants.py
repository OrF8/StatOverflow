from typing import Final, Tuple, Sequence, Optional
from pathlib import Path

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

MIN_ACTIVITY: Final[int] = 75
MIN_ACTIVE_WINDOWS: Final[Optional[int]] = 10

SUFFIX = f"min_activity_75_min_windows_10"
ACTIVITY_LONG_FILE: Final[Path] = PREPROCESSING_RES_DIR / f"activity_long_{SUFFIX}.csv"
ACTIVITY_MATRIX_FILE: Final[Path] = PREPROCESSING_RES_DIR / f"activity_matrix_{SUFFIX}.csv"
ACTIVITY_STATS_FILE: Final[Path] = PREPROCESSING_RES_DIR / f"activity_stats_{SUFFIX}.csv"
FILTERED_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / f"filtered_edges_{SUFFIX}.csv"
STATIC_EDGES_FILE: Final[Path] = PREPROCESSING_RES_DIR / f"static_edges_{SUFFIX}.csv"
USER_METADATA_FILE: Final[Path] = PREPROCESSING_RES_DIR / f'user_metadata_{SUFFIX}.csv'
USER_DEGREE_FILE: Final[Path] = PREPROCESSING_RES_DIR / f'user_degrees_{SUFFIX}.csv'

PROCESSED_FILES: Final[Sequence[Path]] = [
    ACTIVITY_LONG_FILE,
    ACTIVITY_MATRIX_FILE,
    ACTIVITY_STATS_FILE,
    FILTERED_EDGES_FILE,
    STATIC_EDGES_FILE
]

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
HOUR_WINDOW: Final[str] = "H"

THRESHOLDS: Final[Sequence[int]] = [25, 50, 75, 100, 150, 200]
MIN_ACTIVE_WINDOW_VALUES: Final[Sequence[Optional[int]]] = [None, 5, 10, 20]