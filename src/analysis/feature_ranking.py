"""
feature_ranking.py
====================
Feature selection on the unified processed dataset.

Methods
-------
1. Mutual Information (MI)          — primary method
2. Random Forest importance         — optional second method
3. MI vs RF comparison plot         — side-by-side ranking comparison
4. Cumulative MI score plot         — how many features capture 90% of info

Key fix vs old version
----------------------
- Excludes 'source' column (tracking tag, not a feature)
- All magic numbers come from PARAMS (config.py)
- Works on the unified dataset (one call, not per-dataset)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from src.config import REPORTS_DIR, FIGURES_DIR, PARAMS
try:
    from src.data.load_datasets import UNIFIED_FEATURES, NON_BEHAVIORAL_FEATURES
except ImportError:
    from load_data import UNIFIED_FEATURES, NON_BEHAVIORAL_FEATURES

PALETTE = {"primary": "#3D52A0", "secondary": "#028090", "accent": "#C0392B"}


def _ensure_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, filename):
    _ensure_dirs()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=PARAMS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Figure saved: {path.name}")


def get_feature_columns(df: pd.DataFrame, label_col: str) -> list:
    """
    Return feature columns only.
    Excludes label, source, and any non-numeric columns.
    """
    exclude = {label_col, "source"}
    return [c for c in df.columns if c not in exclude]


def get_feature_groups(df: pd.DataFrame, label_col: str = "label") -> dict:
    """
    Split the feature columns into the three groups used for the
    behavioral-vs-non-behavioral comparison:

        behavioral      the 13 original behavioral features
        non_behavioral  the one-hot columns from protocol/service/state
        combined        all features together

    A column is non-behavioral if it starts with one of the
    NON_BEHAVIORAL_FEATURES prefixes (e.g. 'service_cat_web').
    """
    feats = get_feature_columns(df, label_col)
    # protocol_type is treated as BEHAVIORAL (per lecturer guidance); only the
    # service and connection-state one-hots remain non-behavioral (identity).
    nb_prefixes = ["service_cat", "conn_state"]
    nb = [c for c in feats
          if any(c == p or c.startswith(p + "_") for p in nb_prefixes)]
    beh = [c for c in feats if c not in nb]
    return {"behavioral": beh, "non_behavioral": nb, "combined": feats}


def prepare_feature_selection_data(
    df: pd.DataFrame, label_col: str
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare X and y for feature selection.
    - Keeps numeric features only
    - Removes constant columns
    - Replaces inf / fills residual NaN with median
    """
    df = df.copy().replace([np.inf, -np.inf], np.nan)

    y = df[label_col].astype(int)
    X = df[get_feature_columns(df, label_col)].select_dtypes(include=[np.number])

    # Drop constant columns
    X = X[X.columns[X.nunique(dropna=True) > 1]]

    # Fill residual NaN
    X = X.fillna(X.median(numeric_only=True))

    return X, y


def sample_data(
    X: pd.DataFrame,
    y: pd.Series,
    max_rows: int = None,
    random_state: int = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Stratified sample to keep runtime practical."""
    if max_rows is None:
        max_rows = PARAMS["fs_max_rows"]
    if random_state is None:
        random_state = PARAMS["random_state"]
    if len(X) <= max_rows:
        return X, y
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_s, _, y_s, _ = train_test_split(
        X, y, train_size=max_rows,
        stratify=stratify, random_state=random_state,
    )
    return X_s, y_s


# ══════════════════════════════════════════════════════════════════════════════
# Plots
# ══════════════════════════════════════════════════════════════════════════════

def _plot_feature_scores(scores_df: pd.DataFrame, score_col: str,
                          dataset_name: str, top_k: int, filename: str,
                          color: str) -> None:
    top = scores_df.head(top_k).copy()
    if top.empty:
        return
    fig, ax = plt.subplots(figsize=(9, max(4, top_k * 0.4)))
    ax.barh(top["feature"][::-1], top[score_col][::-1],
            color=color, edgecolor="white")
    ax.set_title(f"{dataset_name}: Top {top_k} Features — "
                 f"{score_col.replace('_', ' ').title()}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel(score_col.replace("_", " ").title())
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, filename)


def plot_cumulative_mi(scores_df: pd.DataFrame, dataset_name: str) -> None:
    """
    Cumulative MI score plot.
    Shows how many features are needed to capture 90% of total
    mutual information — helps justify top_k selection.
    """
    total  = scores_df["mutual_information_score"].sum()
    cumsum = scores_df["mutual_information_score"].cumsum() / total * 100
    n_90   = (cumsum < 90).sum() + 1

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, len(cumsum) + 1), cumsum.values,
            color=PALETTE["primary"], lw=2, marker="o", markersize=4)
    ax.axhline(90, color=PALETTE["accent"], linestyle="--",
               lw=1.5, label="90% threshold")
    ax.axvline(n_90, color=PALETTE["accent"], linestyle=":",
               lw=1.5, label=f"{n_90} features needed")
    ax.fill_between(range(1, n_90 + 1),
                    cumsum.values[:n_90], alpha=0.1,
                    color=PALETTE["primary"])
    ax.set_title(f"{dataset_name}: Cumulative Mutual Information Score",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Features (ranked by MI)")
    ax.set_ylabel("Cumulative MI (%)")
    ax.set_xlim(1, len(cumsum))
    ax.set_ylim(0, 105)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, f"{dataset_name}_cumulative_mi.png")


def plot_mi_vs_rf_comparison(mi_df: pd.DataFrame, rf_df: pd.DataFrame,
                               dataset_name: str, top_k: int) -> None:
    """
    Side-by-side ranked bar charts: MI scores vs RF importance.
    Shows whether both methods agree on the most important features.
    Agreement = more confidence in the selection.
    """
    mi_top = mi_df.head(top_k).copy()
    rf_top = rf_df.head(top_k).copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, max(5, top_k * 0.45)))
    fig.suptitle(f"{dataset_name}: MI vs RF Feature Importance Comparison",
                 fontsize=13, fontweight="bold")

    axes[0].barh(mi_top["feature"][::-1],
                 mi_top["mutual_information_score"][::-1],
                 color=PALETTE["primary"], edgecolor="white")
    axes[0].set_title("Mutual Information Score", fontweight="bold")
    axes[0].set_xlabel("MI Score")
    axes[0].spines[["top", "right"]].set_visible(False)

    axes[1].barh(rf_top["feature"][::-1],
                 rf_top["random_forest_importance"][::-1],
                 color=PALETTE["secondary"], edgecolor="white")
    axes[1].set_title("Random Forest Importance", fontweight="bold")
    axes[1].set_xlabel("Importance Score")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, f"{dataset_name}_mi_vs_rf_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# Feature selection functions
# ══════════════════════════════════════════════════════════════════════════════

def select_features_mutual_information(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    random_state: int = None,
) -> tuple[list, pd.DataFrame]:
    """
    Select top features using Mutual Information.

    MI captures non-linear relationships between features and the label —
    important because attack patterns are rarely linearly separable.
    Applied to the unified dataset so one consistent ranking is produced.

    Returns
    -------
    (selected_features, feature_scores_df)
    """
    _ensure_dirs()
    if top_k       is None: top_k       = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows    = PARAMS["fs_max_rows"]
    if random_state is None: random_state = PARAMS["random_state"]

    print(f"\n  Mutual Information feature selection — {dataset_name}")

    X, y = prepare_feature_selection_data(df, label_col)
    X_s, y_s = sample_data(X, y, max_rows=max_rows, random_state=random_state)

    print(f"  Data shape for MI: {X_s.shape}")
    print(f"  Class distribution: {y_s.value_counts().to_dict()}")

    scores = mutual_info_classif(X_s, y_s, random_state=random_state)

    scores_df = (
        pd.DataFrame({"feature": X_s.columns, "mutual_information_score": scores})
        .sort_values("mutual_information_score", ascending=False)
        .reset_index(drop=True)
    )

    selected = scores_df.head(top_k)["feature"].tolist()

    # Save reports
    mi_path  = REPORTS_DIR / f"{dataset_name}_selected_features_mutual_info.csv"
    sel_path = REPORTS_DIR / f"{dataset_name}_top_{top_k}_features.csv"
    scores_df.to_csv(mi_path, index=False)
    pd.DataFrame({"selected_feature": selected}).to_csv(sel_path, index=False)
    print(f"  ✓ MI scores saved   : {mi_path.name}")
    print(f"  ✓ Selected features : {sel_path.name}")

    # Plots
    _plot_feature_scores(scores_df, "mutual_information_score",
                         dataset_name, top_k,
                         f"{dataset_name}_selected_features_mi.png",
                         PALETTE["primary"])
    plot_cumulative_mi(scores_df, dataset_name)

    print(f"\n  Top {top_k} features by MI:")
    for i, (feat, score) in enumerate(
        zip(scores_df["feature"].head(top_k),
            scores_df["mutual_information_score"].head(top_k)), 1
    ):
        bar = "█" * int(score / scores_df["mutual_information_score"].max() * 30)
        print(f"    {i:2}. {feat:<20} {score:.4f}  {bar}")

    return selected, scores_df


def select_features_random_forest_importance(
    df: pd.DataFrame,
    label_col: str,
    dataset_name: str,
    top_k: int = None,
    max_rows: int = None,
    random_state: int = None,
    mi_scores_df: pd.DataFrame = None,
) -> tuple[list, pd.DataFrame]:
    """
    Optional second method: Random Forest feature importance.
    If mi_scores_df is provided, also plots MI vs RF comparison.
    """
    _ensure_dirs()
    if top_k       is None: top_k       = PARAMS["fs_top_k"]
    if max_rows     is None: max_rows    = PARAMS["fs_max_rows"]
    if random_state is None: random_state = PARAMS["random_state"]

    print(f"\n  Random Forest feature importance — {dataset_name}")

    X, y = prepare_feature_selection_data(df, label_col)
    X_s, y_s = sample_data(X, y, max_rows=max_rows, random_state=random_state)

    model = RandomForestClassifier(
        n_estimators=100, max_depth=15,
        class_weight="balanced",
        random_state=random_state, n_jobs=-1,
    )
    model.fit(X_s, y_s)

    scores_df = (
        pd.DataFrame({
            "feature": X_s.columns,
            "random_forest_importance": model.feature_importances_,
        })
        .sort_values("random_forest_importance", ascending=False)
        .reset_index(drop=True)
    )

    selected = scores_df.head(top_k)["feature"].tolist()

    # Save
    rf_path  = REPORTS_DIR / f"{dataset_name}_selected_features_random_forest.csv"
    sel_path = REPORTS_DIR / f"{dataset_name}_top_{top_k}_features_random_forest.csv"
    scores_df.to_csv(rf_path, index=False)
    pd.DataFrame({"selected_feature": selected}).to_csv(sel_path, index=False)
    print(f"  ✓ RF scores saved   : {rf_path.name}")

    # Plots
    _plot_feature_scores(scores_df, "random_forest_importance",
                         dataset_name, top_k,
                         f"{dataset_name}_selected_features_rf.png",
                         PALETTE["secondary"])

    if mi_scores_df is not None:
        plot_mi_vs_rf_comparison(mi_scores_df, scores_df, dataset_name, top_k)

    print(f"\n  Top {top_k} features by RF importance:")
    for i, (feat, score) in enumerate(
        zip(scores_df["feature"].head(top_k),
            scores_df["random_forest_importance"].head(top_k)), 1
    ):
        bar = "█" * int(score / scores_df["random_forest_importance"].max() * 30)
        print(f"    {i:2}. {feat:<20} {score:.4f}  {bar}")

    return selected, scores_df