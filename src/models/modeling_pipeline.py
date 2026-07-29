"""
modeling_pipeline.py
====================
Builds the preprocessing-and-model pipeline used to train and evaluate the
supervised classifiers, and tunes each model's decision threshold.

Design
------
The transforms that learn from data (imputation, range clipping, scaling, and
minority oversampling) are fitted on the training rows and then applied
unchanged to held-out rows. Concretely:

  * the data is split once into a stratified training set and an untouched
    test set;
  * the imputer, scaler, and clipping bounds are fitted on the training split
    and applied to the test split;
  * during cross-validation the whole chain is rebuilt separately inside each
    fold, so the statistics used to transform a validation row never depend on
    that row;
  * oversampling (SMOTE) is applied only to each fold's training portion.

Only deterministic, row-independent operations (schema harmonization, the log
transform, and one-hot encoding of a fixed category vocabulary) run before the
split, since they cannot carry information between rows. This keeps the reported
scores a measure of genuine generalization.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline as SkPipeline
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix


class RangeClippedImputer(BaseEstimator, TransformerMixin):
    """Iterative (MICE) imputer whose outputs are clipped to the per-feature
    range observed in the training data.

    Iterative imputation can extrapolate values outside a feature's plausible
    range (for example a rate above one), and the exact values it produces vary
    across library versions. Clipping to the training range keeps every imputed
    value inside the domain the feature actually occupies and makes the result
    reproducible without changing the imputation model itself.
    """

    def __init__(self, max_iter: int = 6, random_state: int = 42):
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.imputer_ = IterativeImputer(max_iter=self.max_iter,
                                         random_state=self.random_state,
                                         sample_posterior=False)
        self.imputer_.fit(X)
        # remember the observed range of each column (ignoring missing entries)
        self.lo_ = np.nanmin(X, axis=0)
        self.hi_ = np.nanmax(X, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        Xi = self.imputer_.transform(X)
        return np.clip(Xi, self.lo_, self.hi_)


class Log1p(BaseEstimator, TransformerMixin):
    """Deterministic log(1 + x) transform for the listed column positions.

    Applied to strongly right-skewed volume, count, and rate features so that
    heavy tails do not dominate the scaler and the imputer. It learns nothing
    from the data, so it is leakage-safe to apply on either side of the split.
    """

    def __init__(self, cols):
        self.cols = cols

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        # infinities (e.g. a per-second rate when duration is 0) are treated as
        # missing and left for the imputer, exactly like structural gaps
        X[~np.isfinite(X)] = np.nan
        for j in self.cols:
            X[:, j] = np.log1p(np.clip(X[:, j], 0, None))
        return X


def build_numeric_pipeline(log_positions):
    """Numeric branch: log transform -> range-clipped MICE -> standardize."""
    return SkPipeline([
        ("log",     Log1p(log_positions)),
        ("impute",  RangeClippedImputer(random_state=42)),
        ("scale",   StandardScaler()),
    ])


def build_estimator(numeric_cols, categorical_cols, log_cols, classifier,
                    use_smote=True):
    """Assemble the full leakage-free estimator for one feature set.

    numeric_cols / categorical_cols : column names of each type
    log_cols                        : subset of numeric_cols to log-transform
    classifier                      : any scikit-learn compatible estimator
    use_smote                       : whether to oversample the minority class
                                      (fitted inside the pipeline, so it only
                                      ever sees training rows)
    """
    from sklearn.preprocessing import OneHotEncoder
    log_positions = [numeric_cols.index(c) for c in log_cols if c in numeric_cols]

    branches = []
    if numeric_cols:
        branches.append(("num", build_numeric_pipeline(log_positions), numeric_cols))
    if categorical_cols:
        branches.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
    pre = ColumnTransformer(branches)

    steps = [("pre", pre)]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=42)))
    steps.append(("clf", classifier))
    return ImbPipeline(steps)


def tune_threshold(estimator, X_train, y_train, n_folds=5, random_state=42):
    """Choose the decision threshold that maximizes F1, using out-of-fold
    predicted probabilities on the training set only.

    The threshold is selected without ever touching the test set: each training
    row is scored by a model that did not see it (cross_val_predict), the F1 for
    a grid of thresholds is measured on those out-of-fold scores, and the best
    threshold is returned. It is later applied to the held-out test set.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    oof = cross_val_predict(estimator, X_train, y_train, cv=cv,
                            method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.linspace(0.05, 0.95, 19)
    f1s = [f1_score(y_train, (oof >= t).astype(int), zero_division=0) for t in grid]
    best = float(grid[int(np.argmax(f1s))])
    return best, float(max(f1s))


def metrics_at_threshold(y_true, proba, threshold):
    """F1 / FPR / precision / recall at a given probability threshold."""
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "f1":        f1_score(y_true, pred, zero_division=0),
        "fpr":       fpr,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall":    recall_score(y_true, pred, zero_division=0),
        "threshold": threshold,
    }
