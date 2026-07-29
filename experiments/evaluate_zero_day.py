"""Unseen-attack (zero-day) evaluation on NSL-KDD (report Sec. VIII / SQ2).

Trains on KDDTrain+ and measures recall on the 17 attack types that appear
ONLY in KDDTest+ (never seen during training).
"""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from src.data.load_datasets import _group_service, _group_state, _collapse_proto
from src.models.evaluation import evaluate_predictions

COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land","wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised","root_shell","su_attempted","num_root","num_file_creations","num_shells","num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count","srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate","same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count","dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate","dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate","dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate","label","difficulty"]
BEH = {"duration":"duration","src_bytes":"src_bytes","dst_bytes":"dst_bytes","src_pkts":"count","dst_pkts":"srv_count","src_mean_pkt":"src_bytes","dst_mean_pkt":"dst_bytes","serror_rate":"serror_rate","same_srv_rate":"same_srv_rate","diff_srv_rate":"diff_srv_rate","dst_host_count":"dst_host_count","dst_srv_rate":"dst_host_same_srv_rate"}
LOG = ["duration","src_bytes","dst_bytes","src_pkts","dst_pkts","src_mean_pkt","dst_mean_pkt","dst_host_count"]

def build(path):
    d = pd.read_csv(path, header=None, names=COLS)
    X = pd.DataFrame({u: pd.to_numeric(d[c], errors="coerce") for u, c in BEH.items()})
    for f in LOG: X[f] = np.log1p(X[f].clip(lower=0))
    X["protocol_type"] = d.protocol_type.map(_collapse_proto)
    X["service_cat"]   = d.service.map(_group_service)
    X["conn_state"]    = d.flag.map(_group_state)
    return X, (d.label != "normal").astype(int), d.label.values

Xtr, ytr, _        = build("data/raw/KDDTrain+.txt")
Xte, yte, lbl_te   = build("data/raw/KDDTest+.txt")
train_types = set(pd.read_csv("data/raw/KDDTrain+.txt", header=None, names=COLS).label.unique()) - {"normal"}
novel = np.array([(l != "normal") and (l not in train_types) for l in lbl_te])

cat = ["protocol_type", "service_cat", "conn_state"]
Xtr_e = pd.get_dummies(Xtr, columns=cat, dtype=int)
Xte_e = pd.get_dummies(Xte, columns=cat, dtype=int).reindex(columns=Xtr_e.columns, fill_value=0)
rf = RandomForestClassifier(n_estimators=150, max_depth=25, class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(Xtr_e, ytr)
pred = rf.predict(Xte_e)
print(f"Overall F1: {evaluate_predictions(yte, pred)['f1_score']*100:.1f}%")
print(f"Novel-attack recall (unseen types): {pred[novel].mean()*100:.1f}%")
