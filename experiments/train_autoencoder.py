"""Train the unsupervised autoencoder anomaly detector (behavioral & combined)."""
import sys, json; sys.path.insert(0, ".")
import pandas as pd
from src.models.autoencoder import train_autoencoder

dfs = pd.read_csv("data/processed/merged_scaled.csv")  # scaled features for the AE
groups = json.load(open("data/processed/feature_groups.json"))
for g in ["behavioral", "combined"]:
    m = train_autoencoder(dfs, groups[g], dataset_name=f"ae_{g}")
    print(f"{g}: F1={m['f1_score']*100:.1f}%  FPR={m['false_positive_rate']*100:.2f}%")
