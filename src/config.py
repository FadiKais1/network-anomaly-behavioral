"""
config.py
=========
Single source of truth for all project paths, constants, and tunable
parameters. Every other module imports from here — no path or magic
number should be hardcoded anywhere else.

Usage
-----
    from src.config import PATHS, PARAMS, DATASETS

Structure
---------
    PATHS   — all directory and file paths (pathlib.Path objects)
    PARAMS  — all tunable numeric constants and flags
    DATASETS — per-dataset settings (label columns, log-transform targets)
"""

import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from pathlib import Path



# ══════════════════════════════════════════════════════════════════════════════
# Directory structure
# ══════════════════════════════════════════════════════════════════════════════

# ── Root ──────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent   # project root

# ── Data ──────────────────────────────────────────────────────────────────────
DATA_DIR          = ROOT_DIR / "data"
RAW_DIR           = DATA_DIR / "raw"
PROCESSED_DIR     = DATA_DIR / "processed"

# ── Raw dataset locations ──────────────────────────────────────────────────────
NSL_KDD_PATH      = RAW_DIR / "KDDTrain+.txt"
CICIDS_DIR        = RAW_DIR / "MachineLearningCVE"
UNSW_DIR          = RAW_DIR / "UNSW-NB15"
UNSW_FEATURES_CSV = UNSW_DIR / "NUSW-NB15_features.csv"

# ── Processed dataset files ────────────────────────────────────────────────────
NSL_PROCESSED     = PROCESSED_DIR / "nsl_processed.csv"
NSL_SCALED        = PROCESSED_DIR / "nsl_scaled.csv"
CICIDS_PROCESSED  = PROCESSED_DIR / "cicids_processed.csv"
CICIDS_SCALED     = PROCESSED_DIR / "cicids_scaled.csv"
UNSW_PROCESSED    = PROCESSED_DIR / "unsw_processed.csv"
UNSW_SCALED       = PROCESSED_DIR / "unsw_scaled.csv"
MERGED_PROCESSED  = PROCESSED_DIR / "merged_processed.csv"
MERGED_SCALED     = PROCESSED_DIR / "merged_scaled.csv"

# ── Outputs ────────────────────────────────────────────────────────────────────
OUTPUTS_DIR       = ROOT_DIR / "outputs"
FIGURES_DIR       = OUTPUTS_DIR / "figures"
REPORTS_DIR       = OUTPUTS_DIR / "reports"
MODELS_DIR        = OUTPUTS_DIR / "models"

# Collect all paths that must exist before the pipeline runs
ALL_DIRS = [
    DATA_DIR, RAW_DIR, PROCESSED_DIR,
    OUTPUTS_DIR, FIGURES_DIR, REPORTS_DIR, MODELS_DIR,
]


def create_project_folders() -> None:
    """
    Create all required project directories if they do not exist.
    Call this once at the start of main.py before any pipeline stage runs.
    """
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    print("✓ Project folder structure verified.")


# Convenience namespace — import with: from src.config import PATHS
PATHS = {
    "root":            ROOT_DIR,
    "data":            DATA_DIR,
    "raw":             RAW_DIR,
    "processed":       PROCESSED_DIR,
    "nsl_raw":         NSL_KDD_PATH,
    "cicids_raw":      CICIDS_DIR,
    "unsw_raw":        UNSW_DIR,
    "unsw_features":   UNSW_FEATURES_CSV,
    "nsl_processed":   NSL_PROCESSED,
    "nsl_scaled":      NSL_SCALED,
    "cicids_processed":CICIDS_PROCESSED,
    "cicids_scaled":   CICIDS_SCALED,
    "unsw_processed":  UNSW_PROCESSED,
    "unsw_scaled":     UNSW_SCALED,
    "merged":          MERGED_PROCESSED,
    "merged_scaled":   MERGED_SCALED,
    "figures":         FIGURES_DIR,
    "reports":         REPORTS_DIR,
    "models":          MODELS_DIR,
}


# ══════════════════════════════════════════════════════════════════════════════
# Per-dataset settings
# ══════════════════════════════════════════════════════════════════════════════

DATASETS = {
    "nsl_kdd": {
        "label_col":    "label",
        "dataset_key":  "nsl_kdd",          # used in report filenames
        "normal_label": "normal",           # raw string for normal class
        "log_features": [                   # right-skewed features to log1p
            "duration", "src_bytes", "dst_bytes",
            "num_compromised", "num_root", "num_file_creations",
            "count", "srv_count", "dst_host_count", "dst_host_srv_count",
        ],
        "drop_cols":    ["difficulty"],     # metadata / leakage
        "n_cols_raw":   43,                 # expected column count in raw file
    },
    "cicids": {
        "label_col":    "Label",
        "dataset_key":  "cicids",
        "normal_label": "BENIGN",
        "log_features": [
            "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
            "Total Length of Fwd Packets", "Total Length of Bwd Packets",
            "Fwd Packet Length Max", "Bwd Packet Length Max",
            "Flow Bytes/s", "Flow Packets/s",
        ],
        "drop_cols":    [],
        "n_cols_raw":   None,               # varies by day file
    },
    "unsw": {
        "label_col":    "label",
        "dataset_key":  "unsw",
        "normal_label": None,               # already binary 0/1
        "log_features": [
            "dur", "sbytes", "dbytes",
            "Sload", "Dload", "Sjit", "Djit",
            "Sintpkt", "Dintpkt",
        ],
        "drop_cols":    [                   # identifiers + timestamps
            "srcip", "dstip", "sport", "dsport", "Stime", "Ltime",
        ],
        "n_cols_raw":   49,
    },
}


# ══════════════════════════════════════════════════════════════════════════════
# Tunable parameters
# ══════════════════════════════════════════════════════════════════════════════

PARAMS = {

    # ── Reproducibility ───────────────────────────────────────────────────────
    "random_state":         42,

    # ── Train / test split ────────────────────────────────────────────────────
    "test_size":            0.2,        # 80 % train, 20 % test
    "cv_folds":             5,          # k-fold cross-validation

    # ── Preprocessing ─────────────────────────────────────────────────────────
    "missing_rate":         0.05,       # artificial MCAR rate for imputation experiment
    "include_non_behavioral": True,     # add protocol/service/state (contextual) features;
                                        # flip to False to run the behavioral-only baseline
    "imputation_max_rows":  20_000,     # rows sampled for imputation comparison (speed)
    "imputation_max_feats": 30,         # max features used in MICE (speed)
    "outlier_max_rows":     200_000,    # rows sampled for IQR outlier analysis
    "corr_max_rows":        100_000,    # rows sampled for correlation matrix
    "corr_threshold":       0.90,       # pairs above this are flagged as collinear
    "extreme_lower_q":      0.001,      # lower quantile for winsorizing
    "extreme_upper_q":      0.999,      # upper quantile for winsorizing
    "knn_neighbors":        5,          # k for KNN imputation

    # ── EDA / plotting ────────────────────────────────────────────────────────
    "plot_max_rows":        100_000,    # rows sampled before plotting
    "plot_top_n":           15,         # top N features shown in bar charts
    "figure_dpi":           300,

    # ── Feature selection ─────────────────────────────────────────────────────
    "fs_top_k":             20,         # number of features to select
    "fs_max_rows":          150_000,    # rows sampled for MI / RF importance

    # ── Model training ────────────────────────────────────────────────────────
    "train_max_rows":       30_000,    # rows sampled per feature-group for training
                                        # (single-CPU sandbox; reduced for tractable tuning,
                                        #  applied equally to all 3 groups → fair comparison)
    "merge_max_rows":       200_000,    # rows sampled per dataset in merge

    # ── Random Forest hyperparameter search space ─────────────────────────────
    "rf_param_grid": {
        "n_estimators":      [100, 150],
        "max_depth":         [15, 25],
        "min_samples_split": [2, 5],
        "min_samples_leaf":  [1, 2],
        "class_weight":      [None, "balanced"],
    },
    "rf_n_iter":            3,          # RandomizedSearchCV iterations
    "rf_cv_folds":          2,          # inner CV folds for hyperparameter search

    # ── Isolation Forest ──────────────────────────────────────────────────────
    "if_n_estimators":      200,
    "if_contamination":     "auto",     # let sklearn estimate from data
    "if_max_samples":       "auto",
}


# ══════════════════════════════════════════════════════════════════════════════
# Backward-compatible flat constants
# (kept so existing imports like `from src.config import RANDOM_STATE` still work)
# ══════════════════════════════════════════════════════════════════════════════

RANDOM_STATE       = PARAMS["random_state"]
TEST_SIZE          = PARAMS["test_size"]
RAW_DATA_DIR       = str(RAW_DIR)
PROCESSED_DATA_DIR = str(PROCESSED_DIR)
TABLES_DIR         = str(REPORTS_DIR)   # old alias
TARGET_COL         = "label"            # generic fallback