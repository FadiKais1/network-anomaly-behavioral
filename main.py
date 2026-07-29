"""
main.py
=======
Entry point for the full anomaly detection pipeline.

Correct pipeline order
----------------------
Step 1  Load all three raw datasets              (load_data.py)
Step 2  Align columns to unified feature names   (load_data.py)
Step 3  Concatenate into ONE raw unified dataset (load_data.py)
Step 4  Preprocess the unified dataset ONCE      (preprocess.py)
Step 5  EDA on the unified dataset               (eda.py)
Step 6  Feature selection on unified dataset     (run_feature_selection.py)
Step 7  Train / evaluate on unified dataset      (run_model.py)

Usage
-----
    python main.py --stage preprocess   # Steps 1-4
    python main.py --stage eda          # Step 5
    python main.py --stage bias         # data quality checks
    python main.py --stage all          # everything in order
"""

import argparse
import pandas as pd

from src.config import PATHS, create_project_folders
from src.data.load_datasets import load_and_build_unified
from src.data.preprocessing import preprocess_unified
from src.analysis.exploratory_analysis import run_all_eda
from src.analysis.data_quality_checks import run_all_bias_checks


# ══════════════════════════════════════════════════════════════════════════════
# Stage 1: Steps 1-4 — Load, align, merge, preprocess
# ══════════════════════════════════════════════════════════════════════════════

def run_preprocessing() -> None:
    """
    Steps 1-4:
    Load raw datasets → align to unified features → concatenate →
    preprocess once → save processed and scaled CSV files.
    """
    print("\n" + "="*60)
    print("STAGE: Preprocessing (Steps 1-4)")
    print("="*60)

    # Steps 1-3: load and build unified raw dataset
    unified_raw = load_and_build_unified()
    unified_raw.to_csv("data/processed/merged_raw.csv", index=False) 

    # Step 4: preprocess unified dataset ONCE
    processed_df, scaled_df = preprocess_unified(unified_raw)

    # Save outputs
    processed_df.to_csv(PATHS["merged"],        index=False)
    scaled_df.to_csv(PATHS["merged_scaled"],    index=False)

    # Save the behavioral / non-behavioral / combined feature groups so that
    # the experiment scripts can reuse the exact same split.
    import json
    from src.analysis.feature_ranking import get_feature_groups
    groups = get_feature_groups(processed_df)
    with open(PATHS["processed"] / "feature_groups.json", "w") as fh:
        json.dump(groups, fh, indent=2)

    print(f"\n  ✓ Saved processed dataset : {PATHS['merged']}")
    print(f"  ✓ Saved scaled dataset    : {PATHS['merged_scaled']}")
    print(f"  ✓ Saved feature groups    : {PATHS['processed'] / 'feature_groups.json'}")
    print(f"\n  Shape   : {processed_df.shape}")
    print(f"  Columns : {processed_df.columns.tolist()}")


# ══════════════════════════════════════════════════════════════════════════════
# Stage 2: Step 5 — EDA
# ══════════════════════════════════════════════════════════════════════════════

def run_eda() -> None:
    """
    Step 5: Generate all 11 EDA plots from the unified processed dataset.
    Must be run after preprocessing.
    """
    print("\n" + "="*60)
    print("STAGE: EDA (Step 5)")
    print("="*60)

    if not PATHS["merged"].exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PATHS['merged']}\n"
            "Run preprocessing first:\n"
            "  python main.py --stage preprocess"
        )

    df = pd.read_csv(PATHS["merged"])
    print(f"  Loaded unified processed dataset: {df.shape}")

    # Run all 11 EDA plots in one call
    run_all_eda(df)

    print(f"\n  ✓ EDA complete. Figures saved to: {PATHS['figures']}")


# ══════════════════════════════════════════════════════════════════════════════
# Stage 3: Bias analysis
# ══════════════════════════════════════════════════════════════════════════════

def run_bias() -> None:
    """
    Run all 6 bias and data quality checks on the unified processed dataset.
    Must be run after preprocessing.
    """
    print("\n" + "="*60)
    print("STAGE: Bias & Data Quality Analysis")
    print("="*60)

    if not PATHS["merged"].exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PATHS['merged']}\n"
            "Run preprocessing first:\n"
            "  python main.py --stage preprocess"
        )

    df = pd.read_csv(PATHS["merged"])
    print(f"  Loaded unified processed dataset: {df.shape}")

    run_all_bias_checks(
        df=df,
        dataset_name="unified",
        label_col="label",
        merged_df=df,
    )

    print(f"\n  ✓ Bias analysis complete. Reports saved to: {PATHS['reports']}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Network Anomaly Detection Pipeline",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        choices=["preprocess", "eda", "bias", "all"],
        default="all",
        help=(
            "preprocess  Steps 1-4: load, align, merge, preprocess\n"
            "eda         Step 5: all 11 EDA plots on unified dataset\n"
            "bias        Data quality and bias checks\n"
            "all         Run everything in order"
        ),
    )
    args = parser.parse_args()

    create_project_folders()

    if args.stage == "preprocess":
        run_preprocessing()
    elif args.stage == "eda":
        run_eda()
    elif args.stage == "bias":
        run_bias()
    elif args.stage == "all":
        run_preprocessing()
        run_eda()
        run_bias()


if __name__ == "__main__":
    main()