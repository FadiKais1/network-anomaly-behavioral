"""
classifiers.py
========
Training routines for the classical and ensemble classifiers used in the study:
Isolation Forest (unsupervised), Gaussian Naive Bayes, Random Forest, and
XGBoost. Each routine handles the stratified split, applies SMOTE to the
training rows only, tunes hyperparameters by randomized search, reports
cross-validated metrics, and evaluates on the held-out test set.

These routines drive the exploratory three-way comparison
(``experiments/compare_feature_sets.py``). The results reported in the study
reported for the study are produced by ``src/models/pipeline.py``, which fits
every learned transform inside the split so that no validation row influences
the statistics used to transform it.

Per-model flow
--------------
  1. Select the requested feature columns and clean residual NaNs.
  2. Stratified train/test split.
  3. SMOTE on the training set only when the minority class is small.
  4. Randomized hyperparameter search (Random Forest and XGBoost).
  5. Five-fold cross-validation, reported as mean +/- standard deviation.
  6. Fit the final model and evaluate once on the held-out test set.
  7. Persist the model, metrics, classification report, and confusion matrix.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.metrics import (
    make_scorer,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
)
from imblearn.over_sampling import SMOTE

from src.config import MODELS_DIR, REPORTS_DIR, PARAMS
from src.models.evaluation import (
    evaluate_predictions,
    save_metrics_report,
    save_classification_report,
    plot_confusion_matrix,
)


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_selected_features(dataset_name: str, top_k: int = None) -> list:
    """
    Load the feature list produced by run_feature_selection.py.

    Expected file:
        outputs/reports/{dataset_name}_top_{top_k}_features.csv
    """
    if top_k is None:
        top_k = PARAMS["fs_top_k"]

    path = REPORTS_DIR / f"{dataset_name}_top_{top_k}_features.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Selected features file not found: {path}\n"
            "Run feature selection first:\n"
            "  python run_feature_selection.py"
        )

    selected_df = pd.read_csv(path)

    if "selected_feature" not in selected_df.columns:
        raise ValueError(
            f"{path} must contain a column named 'selected_feature'."
        )

    features = selected_df["selected_feature"].dropna().tolist()
    print(f"  ✓ Loaded {len(features)} selected features from {path.name}")
    return features


def prepare_model_data(
    df: pd.DataFrame,
    label_col: str,
    selected_features: list,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract X and y from the processed DataFrame.
    Validates that all selected features are present.
    Fills any residual NaN / inf values.
    """
    df = df.copy()

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found.")

    missing = [f for f in selected_features if f not in df.columns]
    if missing:
        raise ValueError(
            f"Selected features missing from dataset:\n" + "\n".join(missing)
        )

    X = df[selected_features].copy()
    y = df[label_col].astype(int)

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))

    return X, y


def sample_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int = None,
    random_state: int = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Stratified sample for large datasets to keep training practical.
    If the dataset is smaller than max_rows it is returned unchanged.
    """
    if max_rows is None:
        max_rows = PARAMS["train_max_rows"]
    if random_state is None:
        random_state = PARAMS["random_state"]

    if len(X) <= max_rows:
        return X, y

    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None

    X_s, _, y_s, _ = train_test_split(
        X, y,
        train_size=max_rows,
        random_state=random_state,
        stratify=stratify,
    )
    return X_s, y_s


def _apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    minority_threshold: float = 0.30,
    random_state: int = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOTE to the training set if the minority class is below
    `minority_threshold` (default 30 %).

    SMOTE is applied ONLY to the training set — never to test data.
    This prevents data leakage from synthetic samples into evaluation.

    Returns the (possibly resampled) X_train and y_train.
    """
    if random_state is None:
        random_state = PARAMS["random_state"]

    minority_pct = y_train.value_counts(normalize=True).min()

    if minority_pct >= minority_threshold:
        print(f"  ✓ Class balance OK ({minority_pct*100:.1f} % minority) — SMOTE not needed")
        return X_train, y_train

    print(f"  ⚠ Minority class = {minority_pct*100:.1f} % → applying SMOTE")

    smote = SMOTE(random_state=random_state)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    X_res = pd.DataFrame(X_res, columns=X_train.columns)
    y_res = pd.Series(y_res, name=y_train.name)

    after_pct = y_res.value_counts(normalize=True).min()
    print(f"  ✓ After SMOTE: {len(X_res):,} rows  "
          f"(minority now {after_pct*100:.1f} %)")

    return X_res, y_res


# ══════════════════════════════════════════════════════════════════════════════
# Cross-validation
# ══════════════════════════════════════════════════════════════════════════════

def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    dataset_name: str,
    model_name: str,
    n_folds: int = None,
    random_state: int = None,
) -> pd.DataFrame:
    """
    Run stratified k-fold cross-validation and report mean ± std
    for Accuracy, Precision, Recall, F1-Score, and FPR.

    Reports the mean and standard deviation of every metric across the folds.

    Parameters
    ----------
    model       : fitted or unfitted sklearn estimator
    X, y        : full feature matrix and labels (before train/test split)
    dataset_name, model_name : used in report filename
    n_folds     : number of CV folds (default from PARAMS["cv_folds"] = 5)

    Returns
    -------
    DataFrame with columns: metric, mean, std, min, max
    Saved as: {dataset_name}_{model_name}_cv_results.csv
    """
    if n_folds is None:
        n_folds = PARAMS["cv_folds"]
    if random_state is None:
        random_state = PARAMS["random_state"]

    print(f"\n  Running {n_folds}-fold cross-validation...")

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    def fpr_scorer(y_true, y_pred):
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp = cm[0, 0], cm[0, 1]
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0

    scoring = {
        "accuracy":  "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall":    make_scorer(recall_score,    zero_division=0),
        "f1":        make_scorer(f1_score,        zero_division=0),
        "fpr":       make_scorer(fpr_scorer),
    }

    cv_results = cross_validate(
        model, X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1,
    )

    rows = []
    metric_map = {
        "accuracy":  "Accuracy",
        "precision": "Precision",
        "recall":    "Recall",
        "f1":        "F1-Score",
        "fpr":       "FPR",
    }

    print(f"\n  {'Metric':<12} {'Mean':>8}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*50}")

    for key, label in metric_map.items():
        scores = cv_results[f"test_{key}"]
        row = {
            "metric": label,
            "mean":   round(float(scores.mean()), 6),
            "std":    round(float(scores.std()),  6),
            "min":    round(float(scores.min()),  6),
            "max":    round(float(scores.max()),  6),
            "folds":  n_folds,
        }
        rows.append(row)
        print(f"  {label:<12} {scores.mean()*100:>7.2f}%  "
              f"±{scores.std()*100:>6.2f}%  "
              f"{scores.min()*100:>7.2f}%  "
              f"{scores.max()*100:>7.2f}%")

    report = pd.DataFrame(rows)
    path = REPORTS_DIR / f"{dataset_name}_{model_name}_cv_results.csv"
    report.to_csv(path, index=False)
    print(f"\n  ✓ CV results saved: {path}")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# Model 1 — Isolation Forest (unsupervised baseline)
# ══════════════════════════════════════════════════════════════════════════════

def train_isolation_forest(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    random_state: int = None,
) -> tuple:
    """
    Train an Isolation Forest as the unsupervised baseline.

    Why Isolation Forest?
    ---------------------
    - Requires no labels at training time — models real deployment where
      we may not have labeled attack samples
    - Anomalies (attacks) are isolated in fewer tree splits than normal
      flows, giving them a lower anomaly score
    - Provides a meaningful baseline: any supervised model should
      comfortably beat it on FPR and F1

    Evaluation uses the true labels ONLY at test time (not during training).

    Parameters
    ----------
    top_k     : number of features to use (from feature selection output)
    max_rows  : sample size cap (default from PARAMS)

    Returns
    -------
    (model, metrics_df)
    """
    _ensure_dirs()

    if top_k       is None: top_k       = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows    = PARAMS["train_max_rows"]
    if random_state is None: random_state = PARAMS["random_state"]

    model_name = "isolation_forest"

    print("\n" + "="*60)
    print(f"  Isolation Forest (Unsupervised Baseline) — {dataset_name}")
    print("="*60)

    # ── Load features and prepare data ───────────────────────────────────────
    selected_features = load_selected_features(dataset_name, top_k=top_k)
    X, y = prepare_model_data(df, label_col, selected_features)
    X, y = sample_dataset(X, y, max_rows=max_rows, random_state=random_state)

    print(f"\n  Dataset shape : {X.shape}")
    print(f"  Attack rate   : {y.mean()*100:.1f} %")

    # ── Train/test split (labels used only for evaluation) ───────────────────
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=PARAMS["test_size"],
        random_state=random_state,
        stratify=stratify,
    )

    # ── Train on X_train ONLY — no labels used ───────────────────────────────
    contamination = PARAMS["if_contamination"]
    if contamination == "auto":
        # Estimate contamination from training label distribution
        contamination = round(float(y_train.mean()), 4)
        contamination = max(0.01, min(contamination, 0.50))

    model = IsolationForest(
        n_estimators=PARAMS["if_n_estimators"],
        contamination=contamination,
        max_samples=PARAMS["if_max_samples"],
        random_state=random_state,
        n_jobs=-1,
    )

    print(f"\n  Training Isolation Forest...")
    print(f"  n_estimators  : {PARAMS['if_n_estimators']}")
    print(f"  contamination : {contamination}")
    print(f"  max_samples   : {PARAMS['if_max_samples']}")

    model.fit(X_train)   # ← no labels

    # ── Predict: IF returns +1 (normal) / -1 (anomaly) → convert to 0/1 ─────
    raw_train = model.predict(X_train)
    raw_test  = model.predict(X_test)

    train_pred = np.where(raw_train == -1, 1, 0)
    test_pred  = np.where(raw_test  == -1, 1, 0)

    # ── Evaluate ─────────────────────────────────────────────────────────────
    train_metrics = evaluate_predictions(y_train, train_pred)
    test_metrics  = evaluate_predictions(y_test,  test_pred)

    print(f"\n  {'Metric':<18} {'Train':>8}  {'Test':>8}")
    print(f"  {'-'*38}")
    for metric in ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]:
        tr = train_metrics[metric]
        te = test_metrics[metric]
        print(f"  {metric:<18} {tr*100:>7.2f}%  {te*100:>7.2f}%")

    results_df = save_metrics_report(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        dataset_name=dataset_name,
        model_name=model_name,
    )

    save_classification_report(y_test, test_pred, dataset_name, model_name)
    plot_confusion_matrix(y_test, test_pred, dataset_name, model_name)

    model_path = MODELS_DIR / f"{dataset_name}_{model_name}.joblib"
    joblib.dump(model, model_path)
    print(f"\n  ✓ Model saved: {model_path}")

    return model, results_df


# ══════════════════════════════════════════════════════════════════════════════
# Model 2 — Random Forest (supervised)
# ══════════════════════════════════════════════════════════════════════════════

def train_random_forest(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    test_size: float = None,
    random_state: int = None,
) -> tuple:
    """
    Train a Random Forest classifier with:
      - Stratified train/test split
      - SMOTE if minority class < 30 % of training set
      - RandomizedSearchCV hyperparameter tuning (F1 scoring)
      - 5-fold cross-validation on the full dataset
      - Full evaluation: accuracy, precision, recall, F1, FPR, confusion matrix

    Why Random Forest?
    ------------------
    - Handles mixed numeric/binary features natively
    - Robust to outliers and the correlated features common in network data
    - Provides feature importance scores for explainability
    - Strong baseline for tabular cybersecurity datasets

    Returns
    -------
    (best_model, results_df)
    """
    _ensure_dirs()

    if top_k        is None: top_k        = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows      = PARAMS["train_max_rows"]
    if test_size    is None: test_size     = PARAMS["test_size"]
    if random_state is None: random_state  = PARAMS["random_state"]

    model_name = "random_forest"

    print("\n" + "="*60)
    print(f"  Random Forest Classifier — {dataset_name}")
    print("="*60)

    # ── Load features and prepare data ───────────────────────────────────────
    selected_features = load_selected_features(dataset_name, top_k=top_k)
    X, y = prepare_model_data(df, label_col, selected_features)
    X, y = sample_dataset(X, y, max_rows=max_rows, random_state=random_state)

    print(f"\n  Dataset shape : {X.shape}")
    print(f"  Attack rate   : {y.mean()*100:.1f} %")

    # ── Train/test split ─────────────────────────────────────────────────────
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    print(f"\n  Train size : {len(X_train):,}  |  Test size: {len(X_test):,}")

    # ── SMOTE (training set only) ─────────────────────────────────────────────
    X_train, y_train = _apply_smote(X_train, y_train, random_state=random_state)

    # ── Hyperparameter tuning ─────────────────────────────────────────────────
    base_model = RandomForestClassifier(random_state=random_state, n_jobs=-1)

    param_grid = PARAMS["rf_param_grid"]

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=PARAMS["rf_n_iter"],
        scoring="f1",
        cv=PARAMS["rf_cv_folds"],
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )

    print("\n  Hyperparameter tuning (RandomizedSearchCV)...")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    print(f"\n  Best parameters:")
    for param, val in search.best_params_.items():
        print(f"    {param:<25} {val}")
    print(f"  Best CV F1 (inner): {search.best_score_*100:.2f} %")

    # ── Cross-validation on full dataset with best hyperparams ───────────────
    cv_model = RandomForestClassifier(
        **search.best_params_,
        random_state=random_state,
        n_jobs=-1,
    )
    cv_report = cross_validate_model(
        model=cv_model,
        X=X, y=y,
        dataset_name=dataset_name,
        model_name=model_name,
        n_folds=PARAMS["cv_folds"],
        random_state=random_state,
    )

    # ── Final evaluation on held-out test set ────────────────────────────────
    train_pred = best_model.predict(X_train)
    test_pred  = best_model.predict(X_test)

    train_metrics = evaluate_predictions(y_train, train_pred)
    test_metrics  = evaluate_predictions(y_test,  test_pred)

    print(f"\n  {'Metric':<18} {'Train':>8}  {'Test':>8}")
    print(f"  {'-'*38}")
    for metric in ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]:
        tr = train_metrics[metric]
        te = test_metrics[metric]
        print(f"  {metric:<18} {tr*100:>7.2f}%  {te*100:>7.2f}%")

    results_df = save_metrics_report(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        dataset_name=dataset_name,
        model_name=model_name,
        best_params=search.best_params_,
    )

    save_classification_report(y_test, test_pred, dataset_name, model_name)
    plot_confusion_matrix(y_test, test_pred, dataset_name, model_name)

    # ── Save model ────────────────────────────────────────────────────────────
    model_path = MODELS_DIR / f"{dataset_name}_{model_name}.joblib"
    joblib.dump(best_model, model_path)
    print(f"\n  ✓ Model saved: {model_path}")

    return best_model, results_df

# ══════════════════════════════════════════════════════════════════════════════
# Model 3 — Gaussian Naive Bayes (supervised baseline)
# ══════════════════════════════════════════════════════════════════════════════

def train_naive_bayes(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    test_size: float = None,
    random_state: int = None,
) -> tuple:
    """
    Train a Gaussian Naive Bayes classifier.

    Why Naive Bayes?
    ----------------
    - Fast, probabilistic baseline — a useful low-complexity reference point
    - Assumes features are conditionally independent given the class, which is
      only partly true here, so we expect it to trail the tree-based models
    - No meaningful hyperparameters to tune → straight to CV + evaluation

    Same methodology as the other supervised model:
      - Stratified train/test split
      - SMOTE on the training set only (if minority < 30 %)
      - 5-fold cross-validation on the full dataset
      - Full evaluation: accuracy, precision, recall, F1, FPR, confusion matrix

    Returns
    -------
    (model, results_df)
    """
    _ensure_dirs()

    if top_k        is None: top_k        = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows      = PARAMS["train_max_rows"]
    if test_size    is None: test_size     = PARAMS["test_size"]
    if random_state is None: random_state  = PARAMS["random_state"]

    model_name = "naive_bayes"

    print("\n" + "="*60)
    print(f"  Gaussian Naive Bayes — {dataset_name}")
    print("="*60)

    # ── Load features and prepare data ───────────────────────────────────────
    selected_features = load_selected_features(dataset_name, top_k=top_k)
    X, y = prepare_model_data(df, label_col, selected_features)
    X, y = sample_dataset(X, y, max_rows=max_rows, random_state=random_state)

    print(f"\n  Dataset shape : {X.shape}")
    print(f"  Attack rate   : {y.mean()*100:.1f} %")

    # ── Train/test split ─────────────────────────────────────────────────────
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    print(f"\n  Train size : {len(X_train):,}  |  Test size: {len(X_test):,}")

    # ── SMOTE (training set only) ─────────────────────────────────────────────
    X_train, y_train = _apply_smote(X_train, y_train, random_state=random_state)

    # ── Cross-validation on full dataset ─────────────────────────────────────
    cross_validate_model(
        model=GaussianNB(),
        X=X, y=y,
        dataset_name=dataset_name,
        model_name=model_name,
        n_folds=PARAMS["cv_folds"],
        random_state=random_state,
    )

    # ── Train final model on full training set ───────────────────────────────
    model = GaussianNB()
    model.fit(X_train, y_train)

    # ── Final evaluation on held-out test set ────────────────────────────────
    train_pred = model.predict(X_train)
    test_pred  = model.predict(X_test)

    train_metrics = evaluate_predictions(y_train, train_pred)
    test_metrics  = evaluate_predictions(y_test,  test_pred)

    print(f"\n  {'Metric':<18} {'Train':>8}  {'Test':>8}")
    print(f"  {'-'*38}")
    for metric in ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]:
        tr = train_metrics[metric]
        te = test_metrics[metric]
        print(f"  {metric:<18} {tr*100:>7.2f}%  {te*100:>7.2f}%")

    results_df = save_metrics_report(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        dataset_name=dataset_name,
        model_name=model_name,
    )

    save_classification_report(y_test, test_pred, dataset_name, model_name)
    plot_confusion_matrix(y_test, test_pred, dataset_name, model_name)

    model_path = MODELS_DIR / f"{dataset_name}_{model_name}.joblib"
    joblib.dump(model, model_path)
    print(f"\n  ✓ Model saved: {model_path}")

    return model, results_df


# ══════════════════════════════════════════════════════════════════════════════
# Model 4 — XGBoost (supervised)
# ══════════════════════════════════════════════════════════════════════════════

def train_xgboost(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    test_size: float = None,
    random_state: int = None,
) -> tuple:
    """
    Train an XGBoost classifier with:
      - Stratified train/test split
      - SMOTE on the training set only (if minority < 30 %)
      - RandomizedSearchCV hyperparameter tuning (F1 scoring)
      - 5-fold cross-validation on the full dataset
      - Full evaluation: accuracy, precision, recall, F1, FPR, confusion matrix

    Why XGBoost?
    ------------
    - Gradient-boosted trees often edge out Random Forest on tabular data
    - Captures non-linear feature interactions and is robust to outliers
    - A strong, widely-used benchmark for cybersecurity datasets

    Returns
    -------
    (best_model, results_df)
    """
    _ensure_dirs()

    if top_k        is None: top_k        = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows      = PARAMS["train_max_rows"]
    if test_size    is None: test_size     = PARAMS["test_size"]
    if random_state is None: random_state  = PARAMS["random_state"]

    model_name = "xgboost"

    print("\n" + "="*60)
    print(f"  XGBoost Classifier — {dataset_name}")
    print("="*60)

    # ── Load features and prepare data ───────────────────────────────────────
    selected_features = load_selected_features(dataset_name, top_k=top_k)
    X, y = prepare_model_data(df, label_col, selected_features)
    X, y = sample_dataset(X, y, max_rows=max_rows, random_state=random_state)

    print(f"\n  Dataset shape : {X.shape}")
    print(f"  Attack rate   : {y.mean()*100:.1f} %")

    # ── Train/test split ─────────────────────────────────────────────────────
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
    print(f"\n  Train size : {len(X_train):,}  |  Test size: {len(X_test):,}")

    # ── SMOTE (training set only) ─────────────────────────────────────────────
    X_train, y_train = _apply_smote(X_train, y_train, random_state=random_state)

    # ── Hyperparameter tuning ─────────────────────────────────────────────────
    base_model = XGBClassifier(
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )

    # Inline grid so no config.py change is needed (move to PARAMS if you prefer)
    param_grid = {
        "n_estimators":     [100],
        "max_depth":        [4, 6],
        "learning_rate":    [0.1, 0.2],
        "subsample":        [0.9, 1.0],
        "colsample_bytree": [0.9, 1.0],
    }

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grid,
        n_iter=PARAMS.get("rf_n_iter", 6),
        scoring="f1",
        cv=PARAMS.get("rf_cv_folds", 3),
        random_state=random_state,
        n_jobs=-1,
        verbose=1,
    )

    print("\n  Hyperparameter tuning (RandomizedSearchCV)...")
    search.fit(X_train, y_train)
    best_model = search.best_estimator_

    print(f"\n  Best parameters:")
    for param, val in search.best_params_.items():
        print(f"    {param:<25} {val}")
    print(f"  Best CV F1 (inner): {search.best_score_*100:.2f} %")

    # ── Cross-validation on full dataset with best hyperparams ───────────────
    cv_model = XGBClassifier(
        **search.best_params_,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    cross_validate_model(
        model=cv_model,
        X=X, y=y,
        dataset_name=dataset_name,
        model_name=model_name,
        n_folds=PARAMS["cv_folds"],
        random_state=random_state,
    )

    # ── Final evaluation on held-out test set ────────────────────────────────
    train_pred = best_model.predict(X_train)
    test_pred  = best_model.predict(X_test)

    train_metrics = evaluate_predictions(y_train, train_pred)
    test_metrics  = evaluate_predictions(y_test,  test_pred)

    print(f"\n  {'Metric':<18} {'Train':>8}  {'Test':>8}")
    print(f"  {'-'*38}")
    for metric in ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]:
        tr = train_metrics[metric]
        te = test_metrics[metric]
        print(f"  {metric:<18} {tr*100:>7.2f}%  {te*100:>7.2f}%")

    results_df = save_metrics_report(
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        dataset_name=dataset_name,
        model_name=model_name,
        best_params=search.best_params_,
    )

    save_classification_report(y_test, test_pred, dataset_name, model_name)
    plot_confusion_matrix(y_test, test_pred, dataset_name, model_name)

    model_path = MODELS_DIR / f"{dataset_name}_{model_name}.joblib"
    joblib.dump(best_model, model_path)
    print(f"\n  ✓ Model saved: {model_path}")

    return best_model, results_df

# ══════════════════════════════════════════════════════════════════════════════
# Model comparison report
# ══════════════════════════════════════════════════════════════════════════════

def save_model_comparison(
    dataset_name: str,
    model_names: list = None,
) -> pd.DataFrame:
    """
    Load saved metrics reports for multiple models and combine them into
    a single side-by-side comparison CSV.

    Called after both Isolation Forest and Random Forest have been trained.

    Output
    ------
    outputs/reports/{dataset_name}_model_comparison.csv

    Returns
    -------
    DataFrame with one row per model × split combination
    """
    if model_names is None:
        model_names = ["isolation_forest", "random_forest", "naive_bayes", "xgboost"]

    rows = []
    for model_name in model_names:
        path = REPORTS_DIR / f"{dataset_name}_{model_name}_results.csv"
        if not path.exists():
            print(f"  ⚠ Results not found for {model_name} — skipping")
            continue
        df = pd.read_csv(path)
        df["model_name"] = model_name
        rows.append(df)

    if not rows:
        print("  ⚠ No model results found. Run training first.")
        return pd.DataFrame()

    comparison = pd.concat(rows, ignore_index=True)

    # Keep only test split for the headline comparison
    test_rows = comparison[comparison["split"] == "test"].copy()
    test_rows = test_rows.sort_values(["model_name"])

    out_path = REPORTS_DIR / f"{dataset_name}_model_comparison.csv"
    comparison.to_csv(out_path, index=False)
    print(f"\n  ✓ Model comparison saved: {out_path}")

    print(f"\n  {'Model':<22} {'Accuracy':>9} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8} {'FPR':>8}")
    print(f"  {'-'*68}")
    for _, row in test_rows.iterrows():
        print(
            f"  {row['model']:<22} "
            f"{row.get('accuracy',0)*100:>8.2f}%  "
            f"{row.get('precision',0)*100:>8.2f}%  "
            f"{row.get('recall',0)*100:>7.2f}%  "
            f"{row.get('f1_score',0)*100:>7.2f}%  "
            f"{row.get('false_positive_rate',0)*100:>7.2f}%"
        )

    return comparison