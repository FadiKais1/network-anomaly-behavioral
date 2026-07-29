"""
data_quality_checks.py
================
Checks data quality and potential bias sources that could make model
performance look better than it really is.

Six checks implemented
----------------------
1. Class imbalance          — attack vs normal ratio per dataset
2. Duplicate ratio          — exact duplicate rows before/after dedup
3. Dataset source bias      — row dominance + attack rate across merged sources
4. Feature leakage risk     — features suspiciously correlated with the label
5. Train/test distribution  — KS statistic per feature to catch split issues
6. Low-variance features    — constant or near-constant features

Usage
-----
    from src.analysis.data_quality_checks import run_all_bias_checks

    run_all_bias_checks(
        df=nsl_processed,
        dataset_name="nsl_kdd",
        label_col="label",
    )
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy import stats

from src.config import REPORTS_DIR, FIGURES_DIR, PARAMS


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_dirs() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save_report(df: pd.DataFrame, name: str) -> None:
    _ensure_dirs()
    path = REPORTS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"    ✓ Saved report : {path}")


def _save_figure(fig: plt.Figure, name: str) -> None:
    _ensure_dirs()
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=PARAMS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓ Saved figure : {path}")


def _numeric_features(df: pd.DataFrame, label_col: str) -> list:
    """Return numeric feature column names, excluding the label."""
    return (
        df.drop(columns=[label_col], errors="ignore")
        .select_dtypes(include=[np.number])
        .columns.tolist()
    )


# ══════════════════════════════════════════════════════════════════════════════
# Check 1 — Class Imbalance
# ══════════════════════════════════════════════════════════════════════════════

def check_class_imbalance(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    smote_threshold: float = 0.30,
) -> pd.DataFrame:
    """
    Analyse the balance between normal (0) and attack (1) classes.

    Outputs
    -------
    - {dataset_name}_class_imbalance.csv   — counts, percentages, imbalance ratio
    - {dataset_name}_class_imbalance.png   — bar chart with annotation

    Parameters
    ----------
    smote_threshold : float
        If the minority class percentage falls below this value, the report
        flags SMOTE as recommended. Default 0.30 (30 %).
    """
    print(f"\n  [1] Class Imbalance — {dataset_name}")

    counts   = df[label_col].value_counts().sort_index()
    percents = df[label_col].value_counts(normalize=True).sort_index() * 100
    total    = len(df)

    minority_pct = percents.min()
    majority_pct = percents.max()
    imbalance_ratio = counts.max() / max(counts.min(), 1)

    report = pd.DataFrame({
        "class":           counts.index,
        "label":           counts.index.map({0: "Normal", 1: "Attack"}),
        "count":           counts.values,
        "percent":         percents.values.round(2),
        "imbalance_ratio": [round(imbalance_ratio, 2)] * len(counts),
        "smote_recommended": [minority_pct < smote_threshold * 100] * len(counts),
    })

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"    Total rows      : {total:,}")
    for _, row in report.iterrows():
        print(f"    {row['label']:<8} (class {int(row['class'])}) : "
              f"{int(row['count']):>8,}  ({row['percent']:.1f} %)")
    print(f"    Imbalance ratio : {imbalance_ratio:.2f}:1")
    if minority_pct < smote_threshold * 100:
        print(f"    ⚠ Minority class below {smote_threshold*100:.0f} % "
              f"→ SMOTE recommended in train.py")
    else:
        print(f"    ✓ Class balance acceptable (minority > {smote_threshold*100:.0f} %)")

    _save_report(report, f"{dataset_name}_class_imbalance")

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#3D52A0", "#C0392B"]
    bars = ax.bar(
        ["Normal (0)", "Attack (1)"],
        counts.values,
        color=colors,
        width=0.5,
        edgecolor="white",
    )
    for bar, pct in zip(bars, percents.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + total * 0.005,
            f"{pct:.1f} %",
            ha="center", va="bottom", fontsize=11, fontweight="bold",
        )
    ax.set_title(f"{dataset_name}: Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Records")
    ax.set_xlabel("Class")
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{int(x):,}")
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_figure(fig, f"{dataset_name}_class_imbalance")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# Check 2 — Duplicate Ratio
# ══════════════════════════════════════════════════════════════════════════════

def check_duplicate_ratio(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    """
    Report exact duplicate rows before and after deduplication.

    Duplicates inflate metrics because the model may see the same row in
    both train and test sets, making it look more accurate than it is.

    Outputs
    -------
    - {dataset_name}_duplicate_report.csv
    """
    print(f"\n  [2] Duplicate Ratio — {dataset_name}")

    n_before   = len(df_before)
    n_after    = len(df_after)
    n_removed  = n_before - n_after
    pct_removed = (n_removed / max(n_before, 1)) * 100

    report = pd.DataFrame([{
        "dataset":          dataset_name,
        "rows_before_dedup":n_before,
        "rows_after_dedup": n_after,
        "duplicates_removed": n_removed,
        "duplicate_percent":  round(pct_removed, 4),
        "risk_level":         (
            "High"   if pct_removed > 10 else
            "Medium" if pct_removed > 2  else
            "Low"
        ),
    }])

    print(f"    Rows before dedup : {n_before:,}")
    print(f"    Rows after dedup  : {n_after:,}")
    print(f"    Duplicates removed: {n_removed:,}  ({pct_removed:.2f} %)")
    risk = report["risk_level"].iloc[0]
    icon = "⚠" if risk in ("High", "Medium") else "✓"
    print(f"    {icon} Risk level : {risk}")

    _save_report(report, f"{dataset_name}_duplicate_report")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# Check 3 — Dataset Source Bias (merged dataset only)
# ══════════════════════════════════════════════════════════════════════════════

def check_source_bias(
    merged_df: pd.DataFrame,
    label_col: str = "label",
    source_col: str = "source",
) -> pd.DataFrame:
    """
    Check whether any single dataset dominates the merged dataset and
    whether attack rates differ significantly across sources.

    A model trained on a heavily imbalanced source mix may learn the
    style of one dataset rather than genuine attack patterns.

    Outputs
    -------
    - merged_source_bias.csv
    - merged_source_bias.png  — grouped bar chart (row count + attack rate)
    """
    print(f"\n  [3] Dataset Source Bias — merged dataset")

    if source_col not in merged_df.columns:
        print(f"    ⚠ '{source_col}' column not found. Skipping source bias check.")
        return pd.DataFrame()

    groups = merged_df.groupby(source_col)
    total  = len(merged_df)

    rows = []
    for source, grp in groups:
        n         = len(grp)
        pct_total = n / total * 100
        attack_rate = grp[label_col].mean() * 100
        rows.append({
            "source":           source,
            "row_count":        n,
            "pct_of_merged":    round(pct_total, 2),
            "attack_rate_pct":  round(attack_rate, 2),
            "dominance_flag":   pct_total > 50,
        })

    report = pd.DataFrame(rows).sort_values("row_count", ascending=False)

    print(f"    {'Source':<12} {'Rows':>8}  {'% of merged':>12}  {'Attack rate':>12}")
    print(f"    {'-'*50}")
    for _, r in report.iterrows():
        flag = " ⚠ DOMINATES" if r["dominance_flag"] else ""
        print(f"    {r['source']:<12} {int(r['row_count']):>8,}  "
              f"{r['pct_of_merged']:>11.1f}%  "
              f"{r['attack_rate_pct']:>11.1f}%{flag}")

    _save_report(report, "merged_source_bias")

    # ── Figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    sources = report["source"].tolist()
    colors  = ["#3D52A0", "#028090", "#6B21A8"][:len(sources)]

    # Left: row count
    axes[0].bar(sources, report["row_count"].values, color=colors, edgecolor="white")
    axes[0].set_title("Row Count per Source", fontweight="bold")
    axes[0].set_ylabel("Number of Records")
    axes[0].yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{int(x):,}")
    )
    axes[0].spines[["top", "right"]].set_visible(False)

    # Right: attack rate
    axes[1].bar(sources, report["attack_rate_pct"].values, color=colors, edgecolor="white")
    axes[1].set_title("Attack Rate per Source (%)", fontweight="bold")
    axes[1].set_ylabel("Attack Rate (%)")
    axes[1].set_ylim(0, 100)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Merged Dataset: Source Bias Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_figure(fig, "merged_source_bias")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# Check 4 — Feature Leakage Risk
# ══════════════════════════════════════════════════════════════════════════════

def check_leakage_risk(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    corr_threshold: float = 0.95,
    known_metadata: list = None,
    max_rows: int = 100_000,
) -> pd.DataFrame:
    """
    Flag features that are suspiciously correlated with the label.

    A feature with |correlation| > 0.95 with the label almost certainly
    encodes the label itself, either directly or through leakage from a
    derived column.

    Also flags any known metadata columns that were passed in
    (e.g. 'difficulty' in NSL-KDD).

    Outputs
    -------
    - {dataset_name}_leakage_risk.csv
    """
    print(f"\n  [4] Feature Leakage Risk — {dataset_name}")

    if known_metadata is None:
        known_metadata = []

    numeric_cols = _numeric_features(df, label_col)

    sample_df = df[numeric_cols + [label_col]].copy()
    if len(sample_df) > max_rows:
        sample_df = sample_df.sample(n=max_rows, random_state=PARAMS["random_state"])

    # Remove constant columns before correlation
    non_const = sample_df.columns[sample_df.nunique() > 1]
    sample_df = sample_df[non_const]

    if label_col not in sample_df.columns:
        print(f"    ⚠ Label column removed as constant. Skipping leakage check.")
        return pd.DataFrame()

    correlations = (
        sample_df.corr(numeric_only=True)[label_col]
        .drop(label_col, errors="ignore")
        .abs()
        .sort_values(ascending=False)
    )

    rows = []
    for feat, corr_val in correlations.items():
        is_metadata = feat in known_metadata
        is_high_corr = corr_val > corr_threshold
        risk = (
            "High — likely leakage" if is_high_corr or is_metadata else
            "Medium — review"       if corr_val > 0.80 else
            "Low"
        )
        rows.append({
            "feature":          feat,
            "abs_corr_label":   round(float(corr_val), 6),
            "above_threshold":  is_high_corr,
            "known_metadata":   is_metadata,
            "risk_level":       risk,
        })

    report = pd.DataFrame(rows)
    high_risk = report[report["above_threshold"] | report["known_metadata"]]

    if high_risk.empty:
        print(f"    ✓ No high-leakage features found (threshold: {corr_threshold})")
    else:
        print(f"    ⚠ {len(high_risk)} high-risk features found:")
        for _, r in high_risk.iterrows():
            print(f"      {r['feature']:<35} corr={r['abs_corr_label']:.4f}  {r['risk_level']}")

    _save_report(report, f"{dataset_name}_leakage_risk")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# Check 5 — Train/Test Distribution Similarity
# ══════════════════════════════════════════════════════════════════════════════

def check_train_test_distribution(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    dataset_name: str,
    ks_threshold: float = 0.10,
    top_n: int = 15,
) -> pd.DataFrame:
    """
    Run a Kolmogorov-Smirnov (KS) test on each feature between the train
    and test splits.

    A high KS statistic means the feature's distribution shifted between
    train and test — which can happen with temporal data or bad splits.

    Outputs
    -------
    - {dataset_name}_train_test_distribution.csv
    - {dataset_name}_train_test_ks.png  — bar chart of top KS statistics
    """
    print(f"\n  [5] Train/Test Distribution — {dataset_name}")

    common_cols = [c for c in X_train.columns if c in X_test.columns]
    numeric_cols = (
        X_train[common_cols]
        .select_dtypes(include=[np.number])
        .columns.tolist()
    )

    rows = []
    for col in numeric_cols:
        tr = X_train[col].dropna().values
        te = X_test[col].dropna().values
        if len(tr) < 5 or len(te) < 5:
            continue
        ks_stat, p_val = stats.ks_2samp(tr, te)
        rows.append({
            "feature":      col,
            "ks_statistic": round(float(ks_stat), 6),
            "p_value":      round(float(p_val),   6),
            "flag":         ks_stat > ks_threshold,
        })

    if not rows:
        print("    ⚠ No numeric features to compare. Skipping.")
        return pd.DataFrame()

    report = pd.DataFrame(rows).sort_values("ks_statistic", ascending=False)
    flagged = report[report["flag"]]

    print(f"    Features tested : {len(report)}")
    print(f"    KS threshold    : {ks_threshold}")
    if flagged.empty:
        print(f"    ✓ All features have similar train/test distributions")
    else:
        print(f"    ⚠ {len(flagged)} features with KS > {ks_threshold}:")
        for _, r in flagged.head(5).iterrows():
            print(f"      {r['feature']:<35} KS={r['ks_statistic']:.4f}  p={r['p_value']:.4f}")

    _save_report(report, f"{dataset_name}_train_test_distribution")

    # ── Figure ────────────────────────────────────────────────────────────────
    top = report.head(top_n)
    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = ["#C0392B" if f else "#3D52A0" for f in top["flag"]]
    ax.barh(top["feature"], top["ks_statistic"], color=bar_colors, edgecolor="white")
    ax.axvline(x=ks_threshold, color="orange", linestyle="--",
               linewidth=1.5, label=f"Threshold ({ks_threshold})")
    ax.set_title(f"{dataset_name}: Train/Test KS Statistic (top {top_n})",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("KS Statistic (higher = more drift)")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save_figure(fig, f"{dataset_name}_train_test_ks")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# Check 6 — Low-Variance Features
# ══════════════════════════════════════════════════════════════════════════════

def check_low_variance(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    variance_threshold: float = 0.01,
) -> pd.DataFrame:
    """
    Identify constant and near-constant features.

    Zero-variance features carry no information. Near-zero-variance features
    may only take one value for 99 %+ of rows — they are unlikely to help
    models distinguish attacks from normal traffic.

    Outputs
    -------
    - {dataset_name}_low_variance.csv
    """
    print(f"\n  [6] Low-Variance Features — {dataset_name}")

    numeric_cols = _numeric_features(df, label_col)
    feature_df   = df[numeric_cols].copy()

    rows = []
    for col in numeric_cols:
        col_var     = float(feature_df[col].var())
        n_unique    = int(feature_df[col].nunique())
        is_constant = n_unique <= 1
        is_low_var  = col_var < variance_threshold and not is_constant
        rows.append({
            "feature":       col,
            "variance":      round(col_var, 8),
            "unique_values": n_unique,
            "is_constant":   is_constant,
            "is_low_variance": is_low_var,
            "recommendation": (
                "Drop — zero variance"  if is_constant else
                "Review — low variance" if is_low_var  else
                "Keep"
            ),
        })

    report = pd.DataFrame(rows).sort_values("variance")
    to_drop = report[report["is_constant"] | report["is_low_variance"]]

    print(f"    Features checked : {len(report)}")
    print(f"    Variance threshold: {variance_threshold}")
    print(f"    Constant features : {report['is_constant'].sum()}")
    print(f"    Low-var features  : {report['is_low_variance'].sum()}")

    if to_drop.empty:
        print(f"    ✓ No problematic low-variance features found")
    else:
        print(f"    ⚠ {len(to_drop)} features flagged for review:")
        for _, r in to_drop.head(8).iterrows():
            print(f"      {r['feature']:<35} var={r['variance']:.6f}  "
                  f"unique={r['unique_values']}  → {r['recommendation']}")

    _save_report(report, f"{dataset_name}_low_variance")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# Master runner
# ══════════════════════════════════════════════════════════════════════════════

def run_all_bias_checks(
    df: pd.DataFrame,
    dataset_name: str,
    label_col: str,
    df_before_dedup: pd.DataFrame = None,
    X_train: pd.DataFrame = None,
    X_test: pd.DataFrame = None,
    known_metadata_cols: list = None,
    merged_df: pd.DataFrame = None,
) -> dict:
    """
    Run all applicable bias checks for a dataset and return a summary dict.

    Parameters
    ----------
    df               : processed DataFrame (after preprocessing)
    dataset_name     : used in report filenames
    label_col        : binary label column name
    df_before_dedup  : raw DataFrame before duplicate removal (for check 2)
    X_train, X_test  : feature matrices after train/test split (for check 5)
    known_metadata_cols : columns known to be metadata/leakage candidates
    merged_df        : merged dataset with 'source' column (for check 3)

    Returns
    -------
    dict of {check_name: report_DataFrame}
    """
    print("\n" + "="*60)
    print(f"  Bias Analysis — {dataset_name}")
    print("="*60)

    results = {}

    # 1. Class imbalance — always run
    results["class_imbalance"] = check_class_imbalance(
        df=df,
        label_col=label_col,
        dataset_name=dataset_name,
    )

    # 2. Duplicate ratio — run if before-dedup snapshot provided
    if df_before_dedup is not None:
        results["duplicate_ratio"] = check_duplicate_ratio(
            df_before=df_before_dedup,
            df_after=df,
            dataset_name=dataset_name,
        )
    else:
        print(f"\n  [2] Duplicate Ratio — skipped (df_before_dedup not provided)")

    # 3. Source bias — run on merged dataset if provided
    if merged_df is not None:
        results["source_bias"] = check_source_bias(
            merged_df=merged_df,
            label_col=label_col,
        )
    else:
        print(f"\n  [3] Source Bias     — skipped (merged_df not provided)")

    # 4. Leakage risk — always run
    results["leakage_risk"] = check_leakage_risk(
        df=df,
        label_col=label_col,
        dataset_name=dataset_name,
        corr_threshold=PARAMS.get("corr_threshold", 0.95),
        known_metadata=known_metadata_cols or [],
    )

    # 5. Train/test distribution — run if splits provided
    if X_train is not None and X_test is not None:
        results["train_test_dist"] = check_train_test_distribution(
            X_train=X_train,
            X_test=X_test,
            dataset_name=dataset_name,
        )
    else:
        print(f"\n  [5] Train/Test Dist — skipped (X_train/X_test not provided)")

    # 6. Low variance — always run
    results["low_variance"] = check_low_variance(
        df=df,
        label_col=label_col,
        dataset_name=dataset_name,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Bias Analysis Complete — {dataset_name}")
    print(f"  Reports saved to: {REPORTS_DIR}")
    print(f"  Figures saved to: {FIGURES_DIR}")
    print(f"{'='*60}\n")

    return results