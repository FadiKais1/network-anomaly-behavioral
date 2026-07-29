"""TreeSHAP feature-importance analysis on the combined XGBoost model (report Sec. VII)."""
import sys, json, joblib; sys.path.insert(0, ".")
import numpy as np, pandas as pd, shap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/merged_processed.csv")
feats = json.load(open("data/processed/feature_groups.json"))["combined"]
nb = set(json.load(open("data/processed/feature_groups.json"))["non_behavioral"])
model = joblib.load("outputs/models/combined_xgboost.joblib")

X = df[feats].sample(n=3000, random_state=42).fillna(0)
sv = shap.TreeExplainer(model).shap_values(X)
if isinstance(sv, list): sv = sv[1]
imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)}) \
        .sort_values("mean_abs_shap", ascending=False)
beh = imp[~imp.feature.isin(nb)].mean_abs_shap.sum()
tot = imp.mean_abs_shap.sum()
print(f"Behavioral share of SHAP mass: {beh/tot*100:.1f}%")
imp.to_csv("outputs/reports/combined_xgboost_shap_importance.csv", index=False)
shap.summary_plot(sv, X, plot_type="bar", max_display=15, show=False)
plt.tight_layout(); plt.savefig("outputs/figures/combined_xgboost_shap_bar.png", dpi=200, bbox_inches="tight")
