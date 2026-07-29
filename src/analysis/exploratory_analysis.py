"""
exploratory_analysis.py
======
Exploratory Data Analysis for the unified behavioral network traffic dataset.

All plots operate on the ONE unified processed DataFrame produced by
preprocess.py — not on three separate datasets.

EDA plots implemented (11 total)
---------------------------------
 1. plot_class_distribution      — attack vs normal counts + imbalance ratio
 2. plot_source_distribution     — row breakdown by dataset origin
 3. plot_feature_distributions   — per-feature histogram split by class
 4. plot_attack_vs_normal        — side-by-side boxplots for every feature
 5. plot_correlation_heatmap     — feature × feature + label correlation matrix
 6. plot_correlation_with_label  — ranked bar chart: which features predict label best
 7. plot_pairplot                — scatter matrix of top correlated features
 8. plot_missing_values_report   — from preprocessing report CSV
 9. plot_imputation_comparison   — 4-method MAE/RMSE comparison from report CSV
10. plot_collinearity_report     — high-correlation pairs from report CSV
11. plot_source_feature_means    — radar/bar chart: how each dataset differs behaviorally

Why these plots?
----------------
- Plots 1-2: understand what we have (class balance, dataset mix)
- Plots 3-4: understand how features behave differently for attacks vs normal
- Plots 5-7: understand feature relationships and redundancy
- Plots 8-10: document preprocessing decisions with visual evidence
- Plot 11:   justify the merge — show behavioral similarity across datasets
"""

import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — no plt.show() needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from src.config import FIGURES_DIR, REPORTS_DIR, PARAMS

# ── Colour palette (matches presentation theme) ───────────────────────────────
PALETTE = {
    "normal":  "#3D52A0",   # indigo
    "attack":  "#C0392B",   # red
    "neutral": "#6B7FD7",   # violet
    "source":  ["#3D52A0", "#028090", "#6B21A8"],   # nsl / cicids / unsw
}

# ── Style ──────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.05)


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> None:
    _ensure_dirs()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=PARAMS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Figure saved: {path.name}")


def _sample(df: pd.DataFrame, max_rows: int = None) -> pd.DataFrame:
    if max_rows is None:
        max_rows = PARAMS["plot_max_rows"]
    if len(df) > max_rows:
        return df.sample(n=max_rows, random_state=PARAMS["random_state"])
    return df


def _read_report(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / f"{name}.csv"
    if not path.exists():
        print(f"  ⚠ Report not found: {path.name}")
        return None
    return pd.read_csv(path)


def _feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in ("label", "source")]


def _make_safe(text: str) -> str:
    text = str(text).strip()
    text = re.sub(r"[^\w]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_").lower()


# ══════════════════════════════════════════════════════════════════════════════
# Plot 1 — Class distribution
# ══════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(df: pd.DataFrame) -> None:
    """
    Bar chart showing normal vs attack counts and the imbalance ratio.
    Annotates each bar with count and percentage.
    Includes a note if SMOTE is recommended.
    """
    counts = df["label"].value_counts().sort_index()
    labels = ["Normal (0)", "Attack (1)"]
    total  = len(df)
    ratio  = counts.max() / max(counts.min(), 1)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values,
                  color=[PALETTE["normal"], PALETTE["attack"]],
                  width=0.45, edgecolor="white", linewidth=1.5)

    for bar, cnt in zip(bars, counts.values):
        pct = cnt / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.005,
                f"{cnt:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Unified Dataset — Class Distribution", fontsize=14, fontweight="bold", pad=15)
    ax.set_ylabel("Number of Records")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.spines[["top", "right"]].set_visible(False)

    note = f"Imbalance ratio  {ratio:.1f}:1"
    if counts.min() / total < 0.30:
        note += "  →  SMOTE applied in training"
    ax.text(0.5, -0.13, note, transform=ax.transAxes,
            ha="center", fontsize=10, color="#555555", style="italic")

    _save(fig, "01_class_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 2 — Source distribution
# ══════════════════════════════════════════════════════════════════════════════

def plot_source_distribution(df: pd.DataFrame) -> None:
    """
    Two-panel chart:
    Left  — row count per source dataset
    Right — attack rate per source dataset
    Shows how well each dataset contributes to the unified set.
    """
    if "source" not in df.columns:
        print("  ⚠ 'source' column missing — skipping source distribution plot")
        return

    sources = df.groupby("source")
    names   = list(sources.groups.keys())
    counts  = [len(g) for _, g in sources]
    rates   = [g["label"].mean() * 100 for _, g in sources]
    colors  = PALETTE["source"][:len(names)]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Unified Dataset — Source Breakdown", fontsize=14,
                 fontweight="bold", y=1.02)

    # Row counts
    b1 = axes[0].bar(names, counts, color=colors, edgecolor="white")
    axes[0].set_title("Rows per Source Dataset")
    axes[0].set_ylabel("Number of Records")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, cnt in zip(b1, counts):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + max(counts)*0.01,
                     f"{cnt:,}", ha="center", fontweight="bold", fontsize=10)

    # Attack rates
    b2 = axes[1].bar(names, rates, color=colors, edgecolor="white")
    axes[1].set_title("Attack Rate per Source Dataset (%)")
    axes[1].set_ylabel("Attack Rate (%)")
    axes[1].set_ylim(0, 100)
    axes[1].axhline(df["label"].mean()*100, color="gray", linestyle="--",
                    linewidth=1.2, label=f"Overall ({df['label'].mean()*100:.1f}%)")
    axes[1].legend(fontsize=9)
    for bar, rate in zip(b2, rates):
        axes[1].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1,
                     f"{rate:.1f}%", ha="center", fontweight="bold", fontsize=10)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "02_source_distribution.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 3 — Feature distributions (histogram per feature, coloured by class)
# ══════════════════════════════════════════════════════════════════════════════

def plot_feature_distributions(df: pd.DataFrame) -> None:
    """
    Grid of histograms — one panel per feature.
    Normal and attack traffic overlaid in different colours.
    Shows WHERE the distributions separate (key for feasibility).
    """
    feats  = _feature_cols(df)
    sample = _sample(df)
    normal = sample[sample["label"] == 0]
    attack = sample[sample["label"] == 1]

    n_cols = 3
    n_rows = (len(feats) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(feats):
        ax = axes[i]
        ax.hist(normal[feat].dropna(), bins=40, alpha=0.55,
                color=PALETTE["normal"], label="Normal", density=True)
        ax.hist(attack[feat].dropna(), bins=40, alpha=0.55,
                color=PALETTE["attack"], label="Attack", density=True)
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_xlabel("Value (log-transformed)")
        ax.set_ylabel("Density")
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.legend(fontsize=8)

    # Hide unused panels
    for j in range(len(feats), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions: Normal vs Attack Traffic",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "03_feature_distributions.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 4 — Attack vs Normal boxplots
# ══════════════════════════════════════════════════════════════════════════════

def plot_attack_vs_normal_boxplots(df: pd.DataFrame) -> None:
    """
    Side-by-side boxplots for every feature, split by class.
    Boxplots show median, IQR, and spread — easier to compare than histograms
    when distributions are heavily skewed.
    """
    feats  = _feature_cols(df)
    sample = _sample(df)
    melted = sample[feats + ["label"]].melt(id_vars="label",
                                             var_name="feature",
                                             value_name="value")
    melted["Class"] = melted["label"].map({0: "Normal", 1: "Attack"})

    n_cols = 3
    n_rows = (len(feats) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 3.5 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(feats):
        ax = axes[i]
        feat_data = melted[melted["feature"] == feat]
        sns.boxplot(data=feat_data, x="Class", y="value", ax=ax,
                    palette={"Normal": PALETTE["normal"],
                             "Attack": PALETTE["attack"]},
                    width=0.45, linewidth=1.2,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
        ax.set_title(feat, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Value")
        ax.spines[["top", "right"]].set_visible(False)

    for j in range(len(feats), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Attack vs Normal — Feature Boxplots",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "04_attack_vs_normal_boxplots.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 5 — Correlation heatmap
# ══════════════════════════════════════════════════════════════════════════════

def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Full correlation matrix: all features + label.
    Colour-coded: red = positive, blue = negative.
    Reveals collinear feature pairs and which features correlate with label.
    """
    cols   = _feature_cols(df) + ["label"]
    sample = _sample(df)[cols]
    corr   = sample.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # show lower triangle only
    sns.heatmap(corr, mask=mask, ax=ax,
                cmap="coolwarm", center=0, vmin=-1, vmax=1,
                annot=True, fmt=".2f", annot_kws={"size": 8},
                linewidths=0.5, linecolor="#EEEEEE",
                cbar_kws={"shrink": 0.75})
    ax.set_title("Feature Correlation Matrix (including label)",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    _save(fig, "05_correlation_heatmap.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 6 — Correlation with label (ranked)
# ══════════════════════════════════════════════════════════════════════════════

def plot_correlation_with_label(df: pd.DataFrame,
                                 label_col: str = "label",
                                 top_n: int = None) -> None:
    """
    Horizontal bar chart: features ranked by absolute Pearson correlation
    with the label. Bars coloured by positive/negative direction.
    Key feasibility plot — shows which behavioral features predict attacks.
    """
    if top_n is None:
        top_n = PARAMS["plot_top_n"]

    cols   = _feature_cols(df)
    sample = _sample(df)
    corrs  = (sample[cols + [label_col]]
              .corr(numeric_only=True)[label_col]
              .drop(label_col)
              .dropna()
              .sort_values(key=abs, ascending=False)
              .head(top_n))

    colors = [PALETTE["attack"] if v > 0 else PALETTE["normal"]
              for v in corrs.values]

    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(corrs.index[::-1], corrs.values[::-1],
                   color=colors[::-1], edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Top {top_n} Features by Correlation with Label",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Pearson Correlation with Label")
    ax.spines[["top", "right"]].set_visible(False)

    patches = [
        mpatches.Patch(color=PALETTE["attack"], label="Positive (→ Attack)"),
        mpatches.Patch(color=PALETTE["normal"], label="Negative (→ Normal)"),
    ]
    ax.legend(handles=patches, fontsize=9, loc="lower right")
    plt.tight_layout()
    _save(fig, "06_correlation_with_label.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 7 — Pairplot (scatter matrix of top features)
# ══════════════════════════════════════════════════════════════════════════════

def plot_pairplot(df: pd.DataFrame, top_n: int = 5) -> None:
    """
    Scatter matrix of the top N features most correlated with label.
    Diagonal shows KDE per class. Off-diagonal shows scatter.
    Reveals non-linear separability between normal and attack traffic.
    """
    cols   = _feature_cols(df)
    sample = _sample(df, max_rows=5_000)   # pairplot is expensive

    corrs  = (sample[cols + ["label"]]
              .corr(numeric_only=True)["label"]
              .drop("label").abs()
              .sort_values(ascending=False))
    top_feats = corrs.head(top_n).index.tolist()

    plot_df = sample[top_feats + ["label"]].copy()
    plot_df["Class"] = plot_df["label"].map({0: "Normal", 1: "Attack"})

    grid = sns.pairplot(
        plot_df.drop(columns=["label"]),
        hue="Class",
        palette={"Normal": PALETTE["normal"], "Attack": PALETTE["attack"]},
        plot_kws={"alpha": 0.25, "s": 8},
        diag_kind="kde",
        corner=True,
    )
    grid.figure.suptitle(
        f"Pairplot — Top {top_n} Features by Label Correlation",
        fontsize=13, fontweight="bold", y=1.01,
    )
    _save(grid.figure, "07_pairplot_top_features.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 8 — Missing values report (from preprocessing CSV)
# ══════════════════════════════════════════════════════════════════════════════

def plot_missing_values_report(dataset_name: str = "unified",
                                top_n: int = None) -> None:
    """
    Bar chart of features with missing values before imputation.
    Reads from the preprocessing report saved by preprocess.py.
    If no missing values exist the chart shows a clean-data confirmation.
    """
    if top_n is None:
        top_n = PARAMS["plot_top_n"]

    df = _read_report(f"{dataset_name}_missing_before_imputation")
    if df is None:
        return

    has_missing = df[df["missing_count"] > 0]

    fig, ax = plt.subplots(figsize=(9, 5))

    if has_missing.empty:
        ax.text(0.5, 0.5,
                "No missing values detected\nin the unified dataset.",
                ha="center", va="center", fontsize=14,
                color=PALETTE["normal"], fontweight="bold",
                transform=ax.transAxes)
        ax.set_title("Missing Values — Before Imputation",
                     fontsize=13, fontweight="bold")
        ax.axis("off")
    else:
        plot_df = has_missing.sort_values("missing_percent", ascending=False).head(top_n)
        ax.barh(plot_df["feature"], plot_df["missing_percent"],
                color=PALETTE["attack"], edgecolor="white")
        ax.set_title("Missing Values Before Imputation (top features)",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Missing Percent (%)")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "08_missing_values_report.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 9 — Imputation comparison (from preprocessing CSV)
# ══════════════════════════════════════════════════════════════════════════════

def plot_imputation_comparison(dataset_name: str = "unified") -> None:
    """
    Grouped bar chart: MAE and RMSE for each of the 4 imputation methods.
    Shows why MICE was chosen over Mean/Median/KNN.
    Reads from the preprocessing report saved by preprocess.py.
    """
    df = _read_report(f"{dataset_name}_imputation_comparison")
    if df is None:
        return

    if not {"method", "metric", "value"}.issubset(df.columns):
        print("  ⚠ Imputation comparison report has unexpected format")
        return

    pivot = df.pivot(index="method", columns="metric", values="value")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("Imputation Method Comparison (5% MCAR experiment)",
                 fontsize=13, fontweight="bold")

    method_colors = {
        "Mean":    "#E67E22",
        "Median":  "#F1C40F",
        "KNN (k=5)": PALETTE["neutral"],
        "MICE":    PALETTE["normal"],
    }

    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        if metric not in pivot.columns:
            continue
        col_data = pivot[metric].sort_values(ascending=True)
        colors   = [method_colors.get(m, "#AAAAAA") for m in col_data.index]
        bars     = ax.bar(col_data.index, col_data.values,
                          color=colors, edgecolor="white")
        ax.set_title(f"{metric} — lower is better", fontweight="bold")
        ax.set_ylabel(metric)
        ax.spines[["top", "right"]].set_visible(False)
        # Annotate best
        best_idx = col_data.values.argmin()
        bars[best_idx].set_edgecolor("black")
        bars[best_idx].set_linewidth(2)
        ax.text(best_idx, col_data.values[best_idx] * 1.01,
                "Best ✓", ha="center", fontsize=9, fontweight="bold")

    plt.tight_layout()
    _save(fig, "09_imputation_comparison.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 10 — Collinearity report (from preprocessing CSV)
# ══════════════════════════════════════════════════════════════════════════════

def plot_collinearity_report(dataset_name: str = "unified",
                              top_n: int = None) -> None:
    """
    Horizontal bar chart of highly correlated feature pairs.
    Reads from the preprocessing report saved by preprocess.py.
    Used to justify which features are redundant.
    """
    if top_n is None:
        top_n = PARAMS["plot_top_n"]

    df = _read_report(f"{dataset_name}_collinearity")
    if df is None:
        return

    fig, ax = plt.subplots(figsize=(9, 5))

    if df.empty:
        ax.text(0.5, 0.5,
                "No highly correlated feature pairs\nfound above threshold.",
                ha="center", va="center", fontsize=13,
                color=PALETTE["normal"], fontweight="bold",
                transform=ax.transAxes)
        ax.set_title("Collinearity — High-Correlation Feature Pairs",
                     fontsize=13, fontweight="bold")
        ax.axis("off")
    else:
        plot_df = df.sort_values("correlation", ascending=False).head(top_n).copy()
        plot_df["pair"] = (plot_df["feature_1"].astype(str)
                           + "  ↔  "
                           + plot_df["feature_2"].astype(str))
        ax.barh(plot_df["pair"][::-1], plot_df["correlation"][::-1],
                color=PALETTE["attack"], edgecolor="white")
        ax.axvline(0.90, color="orange", linestyle="--",
                   linewidth=1.5, label="Threshold (0.90)")
        ax.set_title("Highly Correlated Feature Pairs",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Absolute Pearson Correlation")
        ax.set_xlim(0, 1)
        ax.legend(fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "10_collinearity_report.png")


# ══════════════════════════════════════════════════════════════════════════════
# Plot 11 — Source feature means (behavioral comparison across datasets)
# ══════════════════════════════════════════════════════════════════════════════

def plot_source_feature_means(df: pd.DataFrame) -> None:
    """
    Grouped bar chart: mean value of each feature per source dataset.
    Normalised to [0,1] so all features are on the same scale.

    This is the key justification plot for the merge:
    - If all three datasets show similar behavioral patterns → merge is valid
    - If one dataset is completely different → flag it as a bias risk

    Separate panels for normal and attack traffic to show whether datasets
    agree on what 'normal' looks like vs what 'attack' looks like.
    """
    if "source" not in df.columns:
        print("  ⚠ 'source' column missing — skipping source feature means plot")
        return

    feats   = _feature_cols(df)
    sources = sorted(df["source"].unique())
    colors  = PALETTE["source"][:len(sources)]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Behavioral Feature Means by Source Dataset",
                 fontsize=14, fontweight="bold")

    for ax, cls, cls_name in zip(axes, [0, 1], ["Normal Traffic", "Attack Traffic"]):
        sub = df[df["label"] == cls]
        means = {}
        for src in sources:
            src_df = sub[sub["source"] == src][feats]
            # Min-max normalise each feature across all sources for comparability
            global_min = sub[feats].min()
            global_max = sub[feats].max()
            denom = (global_max - global_min).replace(0, 1)
            norm  = (src_df - global_min) / denom
            means[src] = norm.mean()

        means_df = pd.DataFrame(means).T   # sources × features

        x     = np.arange(len(feats))
        width = 0.25
        for i, (src, color) in enumerate(zip(sources, colors)):
            ax.bar(x + i * width, means_df.loc[src].values,
                   width=width, label=src, color=color,
                   alpha=0.85, edgecolor="white")

        ax.set_title(cls_name, fontsize=12, fontweight="bold")
        ax.set_xticks(x + width)
        ax.set_xticklabels(feats, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Normalised Mean Value")
        ax.set_ylim(0, 1.1)
        ax.legend(title="Source", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, "11_source_feature_means.png")


# ══════════════════════════════════════════════════════════════════════════════
# Master runner
# ══════════════════════════════════════════════════════════════════════════════

def run_all_eda(df: pd.DataFrame) -> None:
    """
    Run all 11 EDA plots on the unified processed DataFrame.

    Parameters
    ----------
    df : unified processed DataFrame (output of preprocess_unified())
         Must contain unified feature columns + 'label' + 'source'

    All figures saved to outputs/figures/ with numeric prefix for ordering.
    """
    print("\n" + "="*60)
    print("  EDA — Unified Behavioral Network Dataset")
    print(f"  Dataset shape: {df.shape}")
    print("="*60)

    print("\n  [1/11] Class distribution...")
    plot_class_distribution(df)

    print("  [2/11] Source distribution...")
    plot_source_distribution(df)

    print("  [3/11] Feature distributions (normal vs attack)...")
    plot_feature_distributions(df)

    print("  [4/11] Attack vs normal boxplots...")
    plot_attack_vs_normal_boxplots(df)

    print("  [5/11] Correlation heatmap...")
    plot_correlation_heatmap(df)

    print("  [6/11] Correlation with label...")
    plot_correlation_with_label(df)

    print("  [7/11] Pairplot (top features)...")
    plot_pairplot(df)

    print("  [8/11] Missing values report...")
    plot_missing_values_report()

    print("  [9/11] Imputation comparison...")
    plot_imputation_comparison()

    print("  [10/11] Collinearity report...")
    plot_collinearity_report()

    print("  [11/11] Source feature means...")
    plot_source_feature_means(df)

    print(f"\n  ✓ All 11 EDA plots saved to: {FIGURES_DIR}")


# ── Legacy aliases (keeps main.py calls working) ──────────────────────────────

def plot_label_distribution(df, *args, **kwargs):
    """Legacy alias → plot_class_distribution."""
    plot_class_distribution(df)


def plot_feature_distribution(df, column, title="", **kwargs):
    """Legacy alias — single feature distribution split by class."""
    if column not in df.columns:
        print(f"  \u26a0 Column '{column}' not found")
        return
    sample = _sample(df)
    normal = sample[sample["label"] == 0][column].dropna()
    attack = sample[sample["label"] == 1][column].dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(normal, bins=40, alpha=0.55, color=PALETTE["normal"], label="Normal", density=True)
    ax.hist(attack, bins=40, alpha=0.55, color=PALETTE["attack"], label="Attack", density=True)
    ax.set_title(title or column, fontsize=12, fontweight="bold")
    ax.set_xlabel(column)
    ax.set_ylabel("Density")
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, f"{_make_safe(column)}_distribution.png")


def plot_missing_values_report(dataset_name="unified",
                                stage="before_imputation", top_n=None):
    """Plot missing values from preprocessing report CSV."""
    if top_n is None:
        top_n = PARAMS["plot_top_n"]
    df = _read_report(f"{dataset_name}_missing_before_imputation")
    if df is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    has_missing = df[df["missing_count"] > 0] if "missing_count" in df.columns else pd.DataFrame()
    if has_missing.empty:
        ax.text(0.5, 0.5, "No missing values detected.",
                ha="center", va="center", fontsize=14,
                color=PALETTE["normal"], fontweight="bold", transform=ax.transAxes)
        ax.set_title("Missing Values — Before Imputation", fontsize=13, fontweight="bold")
        ax.axis("off")
    else:
        plot_df = has_missing.sort_values("missing_percent", ascending=False).head(top_n)
        ax.barh(plot_df["feature"], plot_df["missing_percent"],
                color=PALETTE["attack"], edgecolor="white")
        ax.set_title("Missing Values Before Imputation", fontsize=13, fontweight="bold")
        ax.set_xlabel("Missing Percent (%)")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, "08_missing_values_report.png")


def plot_imputation_experiment_report(dataset_name="unified"):
    """Legacy alias → plot_imputation_comparison."""
    plot_imputation_comparison(dataset_name)


def plot_outlier_summary_report(*args, **kwargs):
    """No-op: outliers are NOT removed in anomaly detection."""
    print("  \u2139 Outlier removal skipped — extreme values = attack signal")


def plot_high_correlation_pairs_report(dataset_name="unified", top_n=None):
    """Legacy alias → plot_collinearity_report."""
    if top_n is None:
        top_n = PARAMS["plot_top_n"]
    plot_collinearity_report(dataset_name, top_n)