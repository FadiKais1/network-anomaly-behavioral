"""
graph_neural_network.py
======
Advanced exploratory model (realized future work): a Graph Neural Network
applied to a k-NN SIMILARITY graph of network flows.

Why a similarity graph (not a host/IP graph)?
---------------------------------------------
This project deliberately removes IPs, ports, and identities (behavioral
design), and the three datasets are separate networks with incompatible IP
spaces — so a classic host-graph GNN (E-GraphSAGE) does not apply. Instead
each FLOW is a node, its behavioral (+non-behavioral) vector is the node
feature, and edges connect each flow to its k most similar flows in feature
space. The GNN asks: does relational structure among similar flows add
anything beyond classifying each flow independently (RF / XGBoost)?

Implementation note
-------------------
A 2-layer graph convolutional network with mean-normalized neighbourhood
aggregation, implemented directly in NumPy/SciPy (manual forward + backprop,
Adam, class-weighted cross-entropy). No GPU / heavy DL dependency — runs
full-batch on one CPU over a stratified sample.
"""
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split

from src.config import PARAMS, REPORTS_DIR
from src.models.evaluation import evaluate_predictions


def build_knn_edges(X, k=10):
    """Symmetric k-NN similarity edges (self excluded). Returns 2 x E int array."""
    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(X)
    _, idx = nbrs.kneighbors(X)
    src = np.repeat(np.arange(X.shape[0]), k)
    dst = idx[:, 1:].reshape(-1)
    ei = np.vstack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    return np.unique(ei, axis=1)


def normalized_adjacency(edge_index, n):
    """Row-mean-normalized sparse adjacency (CSR) with self-loops."""
    sl = np.vstack([np.arange(n), np.arange(n)])
    ei = np.unique(np.concatenate([edge_index, sl], axis=1), axis=1)
    A = sp.coo_matrix((np.ones(ei.shape[1], np.float32), (ei[0], ei[1])), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    Dinv = sp.diags(1.0 / np.maximum(deg, 1e-9))
    return (Dinv @ A).tocsr()


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class _Adam:
    def __init__(self, params, lr=0.01):
        self.p = params; self.lr = lr
        self.m = [np.zeros_like(v) for v in params]
        self.v = [np.zeros_like(v) for v in params]
        self.t = 0
    def step(self, grads):
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * (g * g)
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def train_gnn(df, feature_list, dataset_name="gnn", label_col="label",
              sample_n=40_000, k=10, hidden=64, epochs=200, lr=0.01, random_state=None):
    if random_state is None:
        random_state = PARAMS["random_state"]
    rng = np.random.default_rng(random_state)

    y_all = df[label_col].astype(int)
    if len(df) > sample_n:
        df_s, _ = train_test_split(df, train_size=sample_n, stratify=y_all, random_state=random_state)
    else:
        df_s = df
    df_s = df_s.reset_index(drop=True)

    X = np.nan_to_num(df_s[feature_list].to_numpy(np.float32))
    # standardize node features (helps GCN)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    y = df_s[label_col].astype(int).to_numpy()
    n, F = X.shape

    print(f"\n{'='*60}\n  GCN (k-NN similarity graph) — {dataset_name}\n{'='*60}")
    print(f"  nodes={n:,}  features={F}  k={k}  attack={y.mean()*100:.1f}%")

    t = time.time()
    A = normalized_adjacency(build_knn_edges(X, k=k), n)
    AT = A.T.tocsr()
    AX = A @ X
    print(f"  graph built ({A.nnz:,} nnz) in {time.time()-t:.0f}s")

    tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=random_state)
    ytr = y[tr]
    cnt = np.bincount(ytr, minlength=2).astype(np.float32)
    cw = cnt.sum() / (2 * cnt)                      # class weights (imbalance)

    # params
    W1 = (rng.standard_normal((F, hidden)) * np.sqrt(2.0 / F)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.standard_normal((hidden, 2)) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    opt = _Adam([W1, b1, W2, b2], lr=lr)

    onehot = np.zeros((n, 2), np.float32); onehot[np.arange(n), y] = 1.0
    sample_w = cw[y]                                # per-node weight

    t = time.time()
    for ep in range(1, epochs + 1):
        P = AX @ W1 + b1
        H = np.maximum(P, 0)
        AH = A @ H
        logits = AH @ W2 + b2
        probs = _softmax(logits)

        d = (probs - onehot)
        d = d * sample_w[:, None]
        dmask = np.zeros_like(d); dmask[tr] = d[tr] / len(tr)

        dW2 = AH.T @ dmask
        db2 = dmask.sum(0)
        dAH = dmask @ W2.T
        dH = AT @ dAH
        dP = dH * (P > 0)
        dW1 = AX.T @ dP
        db1 = dP.sum(0)
        opt.step([dW1, db1, dW2, db2])

        if ep == 1 or ep % 50 == 0:
            acc = (probs[te].argmax(1) == y[te]).mean()
            print(f"  epoch {ep:3}  test_acc {acc*100:.2f}%")
    print(f"  trained {epochs} epochs in {time.time()-t:.0f}s")

    pred = probs.argmax(1)
    metrics = evaluate_predictions(y[te], pred[te])
    print("  test metrics:", {kk: round(v, 4) for kk, v in metrics.items()})
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"model": "gcn_graph", "dataset": dataset_name, **metrics}]).to_csv(
        REPORTS_DIR / f"{dataset_name}_gnn_results.csv", index=False)
    return metrics
