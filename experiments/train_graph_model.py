"""Train the GraphSAGE GNN on the k-NN similarity graph (behavioral & combined)."""
import sys, json; sys.path.insert(0, ".")
import pandas as pd
from src.models.graph_neural_network import train_gnn

df = pd.read_csv("data/processed/merged_processed.csv")
groups = json.load(open("data/processed/feature_groups.json"))
for g in ["behavioral", "combined"]:
    m = train_gnn(df, groups[g], dataset_name=f"gnn_{g}", sample_n=40000, k=10, epochs=200)
    print(f"{g}: F1={m['f1_score']*100:.1f}%  FPR={m['false_positive_rate']*100:.2f}%")
