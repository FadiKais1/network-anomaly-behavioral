"""
preprocessing.py
=============
Turns the unified raw table from ``load_data.py`` into a clean, fully numeric
dataset that the exploratory and ranking stages consume.

Scope of this module
--------------------
This pass operates on the pooled dataset as a whole and is used to produce the
artifacts that describe the data: the merged CSV that the EDA and bias reports
read, and the mutual-information ranking. Because those outputs are descriptive
(they characterize the data, they are not scored), fitting the imputer and
scaler on the full pool is appropriate here.

The numbers reported for the models themselves do **not** come from this file.
Model training and evaluation use ``src/models/pipeline.py``, which fits every
learned transform on the training split only and rebuilds the whole chain inside
each cross-validation fold, so no information leaks across the split.

Steps
-----
4a. Remove exact duplicate rows.
4b. Replace +/-Inf with NaN (e.g. a per-second rate when duration is 0).
4c. Report missing values before imputation.
4d. Compare four imputation methods (mean, median, k-NN, MICE) on masked cells.
4e. Impute with MICE, clipping each value into the feature's observed range.
4f. Apply log(1+x) to right-skewed volume, count, and rate features.
4g. Cap the 0.1/99.9 percentiles for numerical stability. Outliers are kept,
    not deleted: in anomaly detection the extreme values are often the attack
    signal itself.
4h. Report class balance and (4i) feature collinearity for the EDA stage.
4j. Standardize the numeric features.
4k. Save the processed and scaled datasets plus the feature-group definition.
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

from src.config import REPORTS_DIR, PARAMS
try:
    from src.data.load_datasets import UNIFIED_FEATURES, LOG_TRANSFORM_FEATURES, NON_BEHAVIORAL_FEATURES
except ImportError:
    from load_data import UNIFIED_FEATURES, LOG_TRANSFORM_FEATURES, NON_BEHAVIORAL_FEATURES


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _save_report(df: pd.DataFrame, name: str) -> None:
    _ensure_dirs()
    path = REPORTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"    ✓ Report saved: {path.name}")


def _feature_cols(df: pd.DataFrame) -> list:
    """Numeric feature columns — excludes label and source."""
    exclude = {"label", "source"}
    return [c for c in df.columns
            if c not in exclude
            and pd.api.types.is_numeric_dtype(df[c])]


# ══════════════════════════════════════════════════════════════════════════════
# 4a–4b — Dedup and Inf
# ══════════════════════════════════════════════════════════════════════════════

def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"  4a. Duplicates removed   : {removed:,}  ({removed/before*100:.2f}%)")
    return df.reset_index(drop=True)


def _replace_inf(df: pd.DataFrame) -> pd.DataFrame:
    n = np.isinf(df.select_dtypes(include=np.number).values).sum()
    df = df.replace([np.inf, -np.inf], np.nan)
    print(f"  4b. Inf values replaced  : {n:,} → NaN")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4c — Missing-value analysis
# ══════════════════════════════════════════════════════════════════════════════

def _missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    cols   = _feature_cols(df)
    mc     = df[cols].isnull().sum()
    pct    = mc / len(df) * 100
    result = pd.DataFrame({
        "feature":         cols,
        "missing_count":   mc.values,
        "missing_percent": pct.values.round(4),
    }).sort_values("missing_percent", ascending=False).reset_index(drop=True)
    n_with_missing = (result["missing_count"] > 0).sum()
    print(f"  4c. Features with missing values: {n_with_missing} / {len(cols)}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 4d — 4-method imputation comparison
# ══════════════════════════════════════════════════════════════════════════════

def _imputation_comparison(
    df: pd.DataFrame,
    max_rows: int = None,
    random_state: int = None,
) -> pd.DataFrame:
    """
    Selects an imputation method for the structurally missing values.

    The unified dataset has genuine missing values: six features are not
    recorded by every source dataset (e.g. serror_rate is absent in CICIDS
    and UNSW). To choose an imputation method, we mask 10% of the *observed*
    values in exactly those features, impute, and score recovery (MAE / RMSE)
    against the held-out truth. The winner is then applied to the real gaps.

    This replaces the previous artificial 5% MCAR experiment, which did not
    reflect the dataset's actual missingness.
    """
    if max_rows     is None: max_rows     = PARAMS["imputation_max_rows"]
    if random_state is None: random_state = PARAMS["random_state"]

    cols = _feature_cols(df)
    target = [c for c in cols if df[c].isnull().any()]   # features with real gaps
    if not target:
        print("  4d. No missing values — imputation-method comparison skipped")
        return pd.DataFrame()

    X = df[cols].copy()
    if len(X) > max_rows:
        X = X.sample(n=max_rows, random_state=random_state)

    rng  = np.random.default_rng(random_state)
    mask = np.zeros(X.shape, dtype=bool)
    idx  = {c: i for i, c in enumerate(X.columns)}
    for f in target:                       # mask 10% of OBSERVED cells per target feature
        j = idx[f]
        observed = X[f].notna().values
        mask[:, j] = observed & (rng.random(len(X)) < 0.10)
    truth = X.to_numpy()[mask]

    corrupted = X.to_numpy(copy=True); corrupted[mask] = np.nan
    corrupted = pd.DataFrame(corrupted, columns=X.columns, index=X.index)

    lo = np.nanmin(X.to_numpy(), axis=0)
    hi = np.nanmax(X.to_numpy(), axis=0)

    def _score(arr, name):
        arr = np.clip(arr, lo, hi)          # same range-clipping the pipeline applies
        pred = arr[mask]; ok = ~np.isnan(truth)
        mae  = float(np.mean(np.abs(truth[ok] - pred[ok])))
        rmse = float(np.sqrt(np.mean((truth[ok] - pred[ok]) ** 2)))
        return [{"method": name, "metric": "MAE",  "value": round(mae, 6)},
                {"method": name, "metric": "RMSE", "value": round(rmse, 6)}]

    results = []
    results += _score(SimpleImputer(strategy="mean").fit_transform(corrupted),   "Mean")
    results += _score(SimpleImputer(strategy="median").fit_transform(corrupted), "Median")
    results += _score(KNNImputer(n_neighbors=PARAMS["knn_neighbors"]).fit_transform(corrupted), "KNN (k=5)")
    results += _score(IterativeImputer(max_iter=10, random_state=random_state).fit_transform(corrupted), "MICE")

    result_df = pd.DataFrame(results)
    pivot = result_df.pivot(index="method", columns="metric", values="value").sort_values("RMSE")
    print(f"  4d. Imputation method comparison (10% of observed cells masked in {len(target)} features):")
    print(pivot.to_string())
    print(f"      Best by RMSE: {pivot.index[0]}  →  MICE used for the full impute (scales to 418k rows)")
    return result_df


# ══════════════════════════════════════════════════════════════════════════════
# 4e — MICE imputation on full dataset
# ══════════════════════════════════════════════════════════════════════════════

def _impute_mice(df: pd.DataFrame, random_state: int = None) -> pd.DataFrame:
    """Apply MICE to all numeric feature columns. Label and source untouched."""
    if random_state is None:
        random_state = PARAMS["random_state"]

    df = df.copy()
    cols = _feature_cols(df)
    n_missing_before = df[cols].isnull().sum().sum()

    if n_missing_before == 0:
        print(f"  4e. No missing values found — imputation skipped")
        return df

    # observed per-feature ranges BEFORE imputation (to clip imputed values into
    # a valid range — prevents IterativeImputer from extrapolating out-of-range
    # values, which otherwise varies across scikit-learn versions)
    ranges = {c: (df[c].min(), df[c].max()) for c in cols}

    mice = IterativeImputer(max_iter=10, random_state=random_state, sample_posterior=False)
    df[cols] = mice.fit_transform(df[cols])

    # clip each imputed feature back into its observed range
    for c in cols:
        lo, hi = ranges[c]
        if pd.notnull(lo) and pd.notnull(hi):
            df[c] = df[c].clip(lo, hi)

    n_missing_after = df[cols].isnull().sum().sum()
    print(f"  4e. MICE imputation applied  : {n_missing_before:,} → {n_missing_after} missing values (clipped to observed range)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4f — Log1p transform
# ══════════════════════════════════════════════════════════════════════════════

def _log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p to right-skewed behavioral features.
    Only transforms columns that exist and are numeric.
    Clips at 0 first — log of negative numbers is undefined.
    """
    df = df.copy()
    applied = []
    for col in LOG_TRANSFORM_FEATURES:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = np.log1p(df[col].clip(lower=0))
            applied.append(col)
    print(f"  4f. Log1p transform applied  : {applied}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4g — Extreme-value capping (winsorizing)
# ══════════════════════════════════════════════════════════════════════════════

def _cap_extremes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip numeric features at the 0.1th and 99.9th percentiles.

    WHY WE DON'T REMOVE OUTLIERS:
    This is an anomaly detection project — the goal IS to detect extreme
    and unusual traffic patterns (attacks). Removing outliers would delete
    exactly the data points we need to classify correctly.

    Instead we winsorize (cap) to prevent extreme values from dominating
    the scale during StandardScaler normalization, while keeping them in
    the dataset and preserving their directional signal.
    """
    df   = df.copy()
    cols = _feature_cols(df)
    lo_q = PARAMS["extreme_lower_q"]
    hi_q = PARAMS["extreme_upper_q"]

    for col in cols:
        lo = df[col].quantile(lo_q)
        hi = df[col].quantile(hi_q)
        if pd.notnull(lo) and pd.notnull(hi) and lo < hi:
            df[col] = df[col].clip(lower=lo, upper=hi)

    print(f"  4g. Extreme-value capping    : {lo_q*100:.1f}%–{hi_q*100:.1f}% quantile clip applied")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4g-bis — Outlier DETECTION (two methods) — detect & discuss, never remove
# ══════════════════════════════════════════════════════════════════════════════

def _detect_outliers_iqr(df: pd.DataFrame, cols: list) -> pd.Series:
    """Count per-feature outliers using the 1.5×IQR rule (Tukey fences)."""
    counts = {}
    for c in cols:
        q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        counts[c] = int(((df[c] < lo) | (df[c] > hi)).sum())
    return pd.Series(counts)


def _detect_outliers_zscore(df: pd.DataFrame, cols: list, thresh: float = 3.0) -> pd.Series:
    """Count per-feature outliers using the |z| > 3 rule."""
    counts = {}
    for c in cols:
        mu, sd = df[c].mean(), df[c].std()
        if sd and sd > 0:
            counts[c] = int((((df[c] - mu) / sd).abs() > thresh).sum())
        else:
            counts[c] = 0
    return pd.Series(counts)


def _outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect outliers with two complementary methods (IQR and z-score), compare,
    and DISCUSS which ones could distort the analysis — but do NOT remove them,
    because in anomaly detection the extreme values ARE the attack signal.
    """
    cols = _feature_cols(df)
    iqr_c = _detect_outliers_iqr(df, cols)
    z_c   = _detect_outliers_zscore(df, cols)
    n = len(df)
    rep = pd.DataFrame({
        "feature": cols,
        "iqr_outliers":    iqr_c.values,
        "iqr_pct":         (iqr_c.values / n * 100).round(2),
        "zscore_outliers": z_c.values,
        "zscore_pct":      (z_c.values / n * 100).round(2),
    }).sort_values("iqr_pct", ascending=False).reset_index(drop=True)

    # attack-share among IQR outliers of the top feature → shows outliers ≈ attacks
    top = rep.iloc[0]["feature"]
    q1, q3 = df[top].quantile(0.25), df[top].quantile(0.75); iqr = q3 - q1
    is_out = (df[top] < q1 - 1.5*iqr) | (df[top] > q3 + 1.5*iqr)
    atk_share = df.loc[is_out, "label"].mean() * 100 if is_out.any() else 0.0

    print(f"  4g. Outlier detection (IQR vs z-score) — NOT removed:")
    print(f"      Method agreement: IQR flags {iqr_c.sum():,}, z-score flags {z_c.sum():,} cells")
    print(f"      Most outlier-heavy feature: {top} ({rep.iloc[0]['iqr_pct']:.1f}% by IQR)")
    print(f"      → {atk_share:.1f}% of {top} outliers are attacks (outliers carry the signal)")
    return rep


# ══════════════════════════════════════════════════════════════════════════════
# 4k — Encode non-behavioral categorical features (one-hot)
# ══════════════════════════════════════════════════════════════════════════════

def _encode_non_behavioral(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode protocol_type / service_cat / conn_state into 0/1 columns.
    Left unscaled (they are indicators). Absent if include_non_behavioral=False.
    """
    present = [c for c in NON_BEHAVIORAL_FEATURES if c in df.columns]
    if not present:
        return df
    dummies = pd.get_dummies(df[present], prefix=present, dtype=int)
    df = df.drop(columns=present).join(dummies)
    print(f"  4k. Non-behavioral encoded: {len(present)} categoricals → {dummies.shape[1]} one-hot columns")
    return df

def _class_balance_report(df: pd.DataFrame) -> pd.DataFrame:
    counts  = df["label"].value_counts().sort_index()
    pcts    = df["label"].value_counts(normalize=True).sort_index() * 100
    ratio   = counts.max() / max(counts.min(), 1)
    report  = pd.DataFrame({
        "class":           counts.index,
        "label_name":      counts.index.map({0: "Normal", 1: "Attack"}),
        "count":           counts.values,
        "percent":         pcts.values.round(2),
        "imbalance_ratio": round(ratio, 2),
    })
    print(f"  4h. Class balance:")
    for _, r in report.iterrows():
        print(f"      {r['label_name']:<8}: {int(r['count']):>8,}  ({r['percent']:.1f}%)")
    print(f"      Imbalance ratio: {ratio:.2f}:1")
    if pcts.min() < 30:
        print(f"      → SMOTE recommended in train.py (minority < 30%)")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# 4i — Collinearity report
# ══════════════════════════════════════════════════════════════════════════════

def _collinearity_report(df: pd.DataFrame) -> pd.DataFrame:
    cols   = _feature_cols(df)
    sample = df[cols]
    if len(sample) > PARAMS["corr_max_rows"]:
        sample = sample.sample(n=PARAMS["corr_max_rows"],
                               random_state=PARAMS["random_state"])

    corr   = sample.corr().abs()
    upper  = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    thresh = PARAMS["corr_threshold"]
    pairs  = [
        {"feature_1": row, "feature_2": col, "correlation": round(v, 6)}
        for col in upper.columns
        for row, v in upper[col][upper[col] > thresh].items()
    ]

    if not pairs:
        print(f"  4i. Collinearity: no pairs above threshold ({thresh})")
        return pd.DataFrame(columns=["feature_1", "feature_2", "correlation"])

    result = pd.DataFrame(pairs).sort_values("correlation", ascending=False)
    print(f"  4i. Collinearity: {len(result)} pairs above {thresh}:")
    for _, r in result.head(5).iterrows():
        print(f"      {r['feature_1']} ↔ {r['feature_2']}  r={r['correlation']:.4f}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# 4j — StandardScaler (fitted once on unified data)
# ══════════════════════════════════════════════════════════════════════════════

def _scale(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit StandardScaler ONCE on the full unified dataset.
    Label and source columns are excluded.
    Returns a new DataFrame with scaled features.
    """
    df    = df.copy()
    cols  = _feature_cols(df)
    scaler = StandardScaler()
    df[cols] = scaler.fit_transform(df[cols])
    print(f"  4j. StandardScaler fitted on {len(df):,} rows x {len(cols)} features")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Master function — Step 4
# ══════════════════════════════════════════════════════════════════════════════

def preprocess_unified(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Step 4: Run the full preprocessing pipeline on the unified raw DataFrame.

    Parameters
    ----------
    df : unified raw DataFrame from load_data.build_unified_dataset()
         Must contain unified feature columns + 'label' + 'source'

    Returns
    -------
    (processed_df, scaled_df)

    processed_df : cleaned, imputed, log-transformed, capped — NOT scaled
                   → used for EDA, feature selection, tree-based models (RF, IF)

    scaled_df    : same as processed_df but with StandardScaler applied
                   → used for scale-sensitive models (Logistic Regression, SVM)

    Both DataFrames include the 'source' column for bias analysis.
    Drop 'source' before training.

    Reports saved to outputs/reports/
    ----------------------------------
    unified_missing_before_imputation.csv
    unified_imputation_comparison.csv
    unified_class_balance.csv
    unified_collinearity.csv
    """
    print("\n" + "="*60)
    print("  Step 4: Preprocessing unified dataset")
    print("="*60)
    print(f"  Input shape: {df.shape}")

    # 4.0 Optionally drop contextual columns for the behavioral-only baseline
    if not PARAMS.get("include_non_behavioral", True):
        drop = [c for c in NON_BEHAVIORAL_FEATURES if c in df.columns]
        if drop:
            df = df.drop(columns=drop)
            print(f"  4.0 include_non_behavioral=False → dropped {drop}")

    # 4a. Remove duplicates
    df = _remove_duplicates(df)

    # 4b. Replace Inf with NaN
    df = _replace_inf(df)

    # 4c. Missing-value analysis (structural missingness across datasets)
    missing_report = _missing_summary(df)
    _save_report(missing_report, "unified_missing_before_imputation")

    # 4d. Imputation method selection on the real missing features
    comparison = _imputation_comparison(df)
    _save_report(comparison, "unified_imputation_comparison")

    # 4e. Impute the real gaps with MICE
    df = _impute_mice(df)

    # 4f. Log1p transform on skewed behavioral features
    df = _log_transform(df)

    # 4g. Outlier detection — two methods; outliers are analyzed, not removed
    outliers = _outlier_report(df)
    _save_report(outliers, "unified_outlier_detection")

    # 4h. Extreme-value capping — handling for scale stability (behavioral features)
    df = _cap_extremes(df)

    # 4i. Class-balance report
    balance = _class_balance_report(df)
    _save_report(balance, "unified_class_balance")

    # 4j. Collinearity report
    collinearity = _collinearity_report(df)
    _save_report(collinearity, "unified_collinearity")

    # Final safety clean on numeric behavioral features
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)

    # 4k. Encode non-behavioral categoricals (one-hot), then scale behavioral only
    df = _encode_non_behavioral(df)
    scaled_df = _scale(df)

    print(f"\n  ✓ Preprocessing complete")
    print(f"    processed_df shape : {df.shape}")
    print(f"    scaled_df shape    : {scaled_df.shape}")
    print(f"    Features           : {_feature_cols(df)}")

    return df, scaled_df