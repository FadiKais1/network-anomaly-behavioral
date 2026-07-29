"""Run the full three-way comparison (3 groups x 4 models) and collect results."""
import sys, json, time, traceback
sys.path.insert(0, ".")
import pandas as pd
from src.config import REPORTS_DIR
from src.models.classifiers import (train_isolation_forest, train_naive_bayes,
                       train_random_forest, train_xgboost)

df = pd.read_csv("data/processed/merged_processed.csv")
groups = json.load(open("data/processed/feature_groups.json"))
MODELS = [("isolation_forest", train_isolation_forest),
          ("naive_bayes",      train_naive_bayes),
          ("random_forest",    train_random_forest),
          ("xgboost",          train_xgboost)]

rows = []
done = set()
import os
if os.path.exists("data/processed/threeway_results.csv"):
    prev = pd.read_csv("data/processed/threeway_results.csv")
    rows = prev.to_dict("records")
    done = {(r["group"], r["model"]) for r in rows}
    print(f"Resuming — {len(done)} pairs already done, skipping them.")

t0 = time.time()
for gname in ["behavioral", "non_behavioral", "combined"]:
    feats = groups[gname]; k = len(feats)
    pd.DataFrame({"selected_feature": feats}).to_csv(
        REPORTS_DIR / f"{gname}_top_{k}_features.csv", index=False)
    for mname, fn in MODELS:
        if (gname, mname) in done:
            continue
        try:
            print(f"\n>>> {gname} / {mname}", flush=True)
            _, res = fn(df, label_col="label", dataset_name=gname, top_k=k)
            test = res[res["split"] == "test"].iloc[0]
            rows.append({"group": gname, "model": mname,
                         "accuracy": test["accuracy"], "precision": test["precision"],
                         "recall": test["recall"], "f1": test["f1_score"],
                         "fpr": test["false_positive_rate"]})
            pd.DataFrame(rows).to_csv("data/processed/threeway_results.csv", index=False)
        except Exception as e:
            print(f"!! {gname}/{mname} FAILED: {e}\n{traceback.format_exc()}", flush=True)

pd.DataFrame(rows).to_csv("data/processed/threeway_results.csv", index=False)
open("data/processed/THREEWAY_DONE", "w").write(f"done in {time.time()-t0:.0f}s\n")
print(f"\nALL DONE in {time.time()-t0:.0f}s", flush=True)
