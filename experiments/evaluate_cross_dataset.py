"""Leave-one-dataset-out cross-dataset generalization test (report Sec. IX).

Trains on two source datasets and tests on the held-out third to measure true
cross-network transfer (as opposed to the in-distribution random-split score).
"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from src.models.evaluation import evaluate_predictions

df = pd.read_csv("data/processed/merged_processed.csv")
groups = json.load(open("data/processed/feature_groups.json"))

def lodo(cols, tag):
    print(f"\n=== LODO: {tag} ===")
    for held in ["nsl", "cicids", "unsw"]:
        tr, te = df[df.source != held], df[df.source == held]
        m = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                          subsample=0.9, eval_metric="logloss", n_jobs=-1, random_state=42)
        m.fit(tr[cols].fillna(0), tr.label)
        met = evaluate_predictions(te.label, m.predict(te[cols].fillna(0)))
        print(f"  held-out {held:<7} F1={met['f1_score']*100:5.1f}%  FPR={met['false_positive_rate']*100:5.1f}%")

lodo(groups["behavioral"], "behavioral")
lodo(groups["combined"], "combined")
