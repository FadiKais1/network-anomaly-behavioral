"""
evaluation.py
===========
Model evaluation — metrics, reports, and visualisations.

Functions
---------
calculate_false_positive_rate  — FPR = FP / (FP + TN)
evaluate_predictions           — all 5 metrics in one dict
save_metrics_report            — train/test CSV
save_classification_report     — sklearn report as CSV
plot_confusion_matrix          — annotated heatmap
plot_roc_curve                 — ROC + AUC score
plot_precision_recall_curve    — PR curve (better for imbalanced data)
plot_metrics_comparison        — bar chart comparing IF vs RF
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc, precision_recall_curve, average_precision_score,
)

from src.config import REPORTS_DIR, FIGURES_DIR, PARAMS

PALETTE = {"normal": "#3D52A0", "attack": "#C0392B", "neutral": "#6B7FD7"}


def _ensure_dirs():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig, filename):
    _ensure_dirs()
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=PARAMS["figure_dpi"], bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Figure saved: {path.name}")


# ══════════════════════════════════════════════════════════════════════════════
# Core metrics
# ══════════════════════════════════════════════════════════════════════════════

def calculate_false_positive_rate(y_true, y_pred) -> float:
    """
    FPR = FP / (FP + TN)
    Central metric for this project: reducing false alarms is the
    core objective of the research question.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = cm[0, 0], cm[0, 1]
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0


def evaluate_predictions(y_true, y_pred) -> dict:
    """Return all 5 classification metrics as a dict."""
    return {
        "accuracy":            accuracy_score(y_true, y_pred),
        "precision":           precision_score(y_true, y_pred, zero_division=0),
        "recall":              recall_score(y_true, y_pred, zero_division=0),
        "f1_score":            f1_score(y_true, y_pred, zero_division=0),
        "false_positive_rate": calculate_false_positive_rate(y_true, y_pred),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Reports
# ══════════════════════════════════════════════════════════════════════════════

def save_metrics_report(train_metrics, test_metrics,
                         dataset_name, model_name,
                         best_params=None) -> pd.DataFrame:
    """Save train/test metrics to CSV."""
    _ensure_dirs()
    rows = []
    for split, metrics in [("train", train_metrics), ("test", test_metrics)]:
        row = {"dataset": dataset_name, "model": model_name,
               "split": split, **metrics}
        if best_params:
            row["best_params"] = str(best_params)
        rows.append(row)
    df = pd.DataFrame(rows)
    path = REPORTS_DIR / f"{dataset_name}_{model_name}_results.csv"
    df.to_csv(path, index=False)
    print(f"  ✓ Metrics report saved: {path.name}")
    return df


def save_classification_report(y_true, y_pred,
                                 dataset_name, model_name) -> pd.DataFrame:
    """Save sklearn classification report as CSV."""
    _ensure_dirs()
    report = classification_report(
        y_true, y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        output_dict=True,
        zero_division=0,
    )
    df = pd.DataFrame(report).transpose()
    path = REPORTS_DIR / f"{dataset_name}_{model_name}_classification_report.csv"
    df.to_csv(path)
    print(f"  ✓ Classification report saved: {path.name}")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# Visualisations
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(y_true, y_pred,
                           dataset_name, model_name) -> None:
    """
    Annotated confusion matrix heatmap.
    Shows TN, FP, FN, TP with counts and row-normalised percentages.
    """
    _ensure_dirs()
    cm  = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    labels = np.array([
        [f"{cm[i,j]:,}\n({cm_pct[i,j]:.1f}%)" for j in range(2)]
        for i in range(2)
    ])

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"],
                linewidths=1, linecolor="white",
                cbar_kws={"shrink": 0.75}, ax=ax)
    ax.set_title(f"{model_name.replace('_',' ').title()} — Confusion Matrix",
                 fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{dataset_name}_{model_name}_confusion_matrix.png")


def plot_roc_curve(y_true, y_scores,
                    dataset_name, model_name) -> None:
    """
    ROC curve with AUC score.
    y_scores : predicted probabilities for class 1 (attack).
               For Isolation Forest use the negative anomaly score.
    """
    _ensure_dirs()
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc      = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=PALETTE["attack"], lw=2,
            label=f"ROC curve (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1.2,
            linestyle="--", label="Random classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color=PALETTE["attack"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall)", fontweight="bold")
    ax.set_title(f"{model_name.replace('_',' ').title()} — ROC Curve",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, f"{dataset_name}_{model_name}_roc_curve.png")


def plot_precision_recall_curve(y_true, y_scores,
                                  dataset_name, model_name) -> None:
    """
    Precision-Recall curve with Average Precision score.
    Better than ROC for imbalanced datasets because it focuses on
    the minority (attack) class performance.
    """
    _ensure_dirs()
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color=PALETTE["normal"], lw=2,
            label=f"PR curve (AP = {ap:.3f})")
    ax.axhline(baseline, color="gray", lw=1.2, linestyle="--",
               label=f"Baseline (attack rate = {baseline:.2f})")
    ax.fill_between(recall, precision, alpha=0.08, color=PALETTE["normal"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title(f"{model_name.replace('_',' ').title()} — Precision-Recall Curve",
                 fontsize=12, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, f"{dataset_name}_{model_name}_pr_curve.png")


def plot_metrics_comparison(dataset_name: str,
                              model_names: list = None) -> None:
    """
    Side-by-side bar chart comparing all metrics across models.
    Makes IF vs RF comparison visual and easy to read.
    Reads from saved results CSV files.
    """
    if model_names is None:
        model_names = ["isolation_forest", "random_forest"]

    rows = []
    for mn in model_names:
        path = REPORTS_DIR / f"{dataset_name}_{mn}_results.csv"
        if not path.exists():
            print(f"  ⚠ Results not found for {mn}")
            continue
        df = pd.read_csv(path)
        test_row = df[df["split"] == "test"]
        if test_row.empty:
            continue
        row = test_row.iloc[0].to_dict()
        row["model_label"] = mn.replace("_", " ").title()
        rows.append(row)

    if not rows:
        print("  ⚠ No model results found for comparison")
        return

    metrics = ["accuracy", "precision", "recall", "f1_score", "false_positive_rate"]
    labels  = ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]
    colors  = ["#3D52A0", "#028090", "#6B21A8", "#C0392B", "#E67E22"]

    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 5))
    fig.suptitle(f"Model Comparison — Test Set Metrics",
                 fontsize=13, fontweight="bold")

    for ax, metric, label, color in zip(axes, metrics, labels, colors):
        vals = [r.get(metric, 0) * 100 for r in rows]
        mods = [r["model_label"] for r in rows]
        bars = ax.bar(mods, vals, color=color, alpha=0.85, edgecolor="white")
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.set_ylim(0, 110)
        ax.set_ylabel("%")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 1,
                    f"{val:.1f}%", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    _save(fig, f"{dataset_name}_model_comparison.png")