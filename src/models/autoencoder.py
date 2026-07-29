"""
autoencoder.py
==============
Unsupervised deep anomaly detector (realized future work).

A neural autoencoder is trained to RECONSTRUCT only NORMAL traffic. Attack
flows, being unlike the normal patterns it learned, reconstruct poorly, so the
per-flow reconstruction error is used as an anomaly score. A decision threshold
is calibrated on the training split (maximizing F1) and applied to the test
set. This is the standard deep approach to novel/zero-day anomaly detection and
complements the supervised classifiers and the GNN.

Implemented with sklearn's MLPRegressor (a bottleneck network fit X->X), so no
GPU / heavy DL dependency is required.
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from src.config import PARAMS, REPORTS_DIR
from src.models.evaluation import evaluate_predictions


def train_autoencoder(df_scaled, feature_list, dataset_name="autoencoder",
                      label_col="label", sample_n=40_000, random_state=None):
    if random_state is None:
        random_state = PARAMS["random_state"]

    y_all = df_scaled[label_col].astype(int)
    if len(df_scaled) > sample_n:
        d, _ = train_test_split(df_scaled, train_size=sample_n,
                                stratify=y_all, random_state=random_state)
    else:
        d = df_scaled
    X = np.nan_to_num(d[feature_list].to_numpy(np.float32))
    y = d[label_col].astype(int).to_numpy()

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=random_state)
    # train ONLY on normal rows (unsupervised)
    Xtr_norm = Xtr[ytr == 0]

    print(f"\n{'='*60}\n  Autoencoder (unsupervised) — {dataset_name}\n{'='*60}")
    print(f"  train-normal rows: {len(Xtr_norm):,}  features: {len(feature_list)}")

    ae = MLPRegressor(hidden_layer_sizes=(32, 16, 32), activation="relu",
                      solver="adam", max_iter=120, random_state=random_state,
                      early_stopping=True, n_iter_no_change=8)
    ae.fit(Xtr_norm, Xtr_norm)

    def recon_err(M):
        return ((ae.predict(M) - M) ** 2).mean(1)

    err_tr, err_te = recon_err(Xtr), recon_err(Xte)

    # calibrate threshold on train to maximize F1
    best_t, best_f1 = None, -1
    for q in np.linspace(50, 99.5, 60):
        t = np.percentile(err_tr, q)
        f1 = evaluate_predictions(ytr, (err_tr > t).astype(int))["f1_score"]
        if f1 > best_f1:
            best_f1, best_t = f1, t

    pred = (err_te > best_t).astype(int)
    metrics = evaluate_predictions(yte, pred)
    print(f"  threshold @ recon-error {best_t:.4f}")
    print("  test metrics:", {k: round(v, 4) for k, v in metrics.items()})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "autoencoder", "dataset": dataset_name, **metrics}]).to_csv(
        REPORTS_DIR / f"{dataset_name}_autoencoder_results.csv", index=False)
    return metrics
