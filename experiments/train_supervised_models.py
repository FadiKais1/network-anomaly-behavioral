"""Train and evaluate the supervised classifiers (Naive Bayes, Random Forest,
XGBoost) on the behavioral, non-behavioral, and combined feature sets.

For each combination the script fits the full pipeline on the training split,
tunes the decision threshold on out-of-fold training probabilities, scores once
on the untouched test set, and records a cross-validated F1. Results are written
to data/processed/supervised_results.csv.
"""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from src.models.modeling_pipeline import (build_estimator, tune_threshold,
                                  metrics_at_threshold)

RANDOM_STATE = 42
SAMPLE = 50_000            # stratified subsample for tractability on one CPU

NUMERIC = ["duration","src_bytes","dst_bytes","src_pkts","dst_pkts","src_mean_pkt",
           "dst_mean_pkt","serror_rate","same_srv_rate","diff_srv_rate","iat_mean",
           "dst_host_count","dst_srv_rate","iat_std","rerror_rate","byte_rate","packet_rate"]
LOG    = ["duration","src_bytes","dst_bytes","src_pkts","dst_pkts","src_mean_pkt",
          "dst_mean_pkt","iat_mean","iat_std","dst_host_count","byte_rate","packet_rate"]
CATS_BEH = ["protocol_type"]
CATS_NB  = ["service_cat","conn_state"]

FEATURE_SETS = {
    "behavioral":     (NUMERIC,          CATS_BEH),
    "non_behavioral": ([],               CATS_NB),
    "combined":       (NUMERIC,          CATS_BEH + CATS_NB),
}

def load():
    df = pd.read_csv("data/processed/merged_raw.csv")
    if SAMPLE and len(df) > SAMPLE:
        df, _ = train_test_split(df, train_size=SAMPLE, stratify=df["label"],
                                 random_state=RANDOM_STATE)
    return df.reset_index(drop=True)

def make_clf(name):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=100, max_depth=18,
                                      class_weight="balanced", n_jobs=-1,
                                      random_state=RANDOM_STATE), True
    if name == "xgboost":
        return XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                             subsample=0.9, eval_metric="logloss", n_jobs=-1,
                             random_state=RANDOM_STATE), True
    if name == "naive_bayes":
        return GaussianNB(), True
    raise ValueError(name)

def main():
    df = load()
    y = df["label"].values
    Xtr_df, Xte_df, ytr, yte = train_test_split(
        df, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Split: train={len(Xtr_df):,}  test={len(Xte_df):,}  "
          f"(attack {y.mean()*100:.1f}%)")

    rows = []
    for fs, (num, cats) in FEATURE_SETS.items():
        for name in ["naive_bayes", "random_forest", "xgboost"]:
            t0 = time.time()
            clf, proba = make_clf(name)
            est = build_estimator(num, cats, LOG, clf, use_smote=True)

            # threshold tuned on TRAIN via out-of-fold probabilities
            thr, cv_f1 = tune_threshold(est, Xtr_df, ytr, n_folds=3,
                                        random_state=RANDOM_STATE)
            # fit on full train, score once on untouched test at tuned threshold
            est.fit(Xtr_df, ytr)
            p_test = est.predict_proba(Xte_df)[:, 1]
            m = metrics_at_threshold(yte, p_test, thr)

            # leakage-free CV F1 (whole pipeline rebuilt inside each fold)
            cvkf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
            cvf1 = cross_val_score(est, Xtr_df, ytr, cv=cvkf, scoring="f1", n_jobs=-1)

            rows.append({"feature_set": fs, "model": name,
                         "f1": m["f1"], "fpr": m["fpr"], "precision": m["precision"],
                         "recall": m["recall"], "threshold": thr,
                         "cv_f1_mean": cvf1.mean(), "cv_f1_std": cvf1.std()})
            print(f"  {fs:<15}{name:<15} F1={m['f1']*100:5.1f}  FPR={m['fpr']*100:5.2f}  "
                  f"thr={thr:.2f}  CV={cvf1.mean()*100:5.1f}±{cvf1.std()*100:.1f}  "
                  f"({time.time()-t0:.0f}s)")

    pd.DataFrame(rows).to_csv("data/processed/supervised_results.csv", index=False)
    print("\nsaved -> data/processed/supervised_results.csv")

if __name__ == "__main__":
    main()
