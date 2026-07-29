"""
load_datasets.py
============
Responsible for loading raw datasets and aligning them into a single
unified raw DataFrame ready for preprocessing.

Pipeline (this module only)
---------------------------
Step 1 — Load each raw dataset from disk
Step 2 — Align columns to unified behavioral feature names
Step 3 — Concatenate into ONE DataFrame with a 'source' tracking column

IMPORTANT: No preprocessing happens here.
All imputation, scaling, encoding, transforms happen in preprocess.py
on the unified DataFrame AFTER merging.

Unified feature vocabulary (13 behavioral features)
----------------------------------------------------
Feature           NSL-KDD col              CICIDS col                     UNSW col
---------------   --------------------     ---------------------------    ---------------
duration          duration                 Flow Duration                  dur
src_bytes         src_bytes                Total Length of Fwd Packets    sbytes
dst_bytes         dst_bytes                Total Length of Bwd Packets    dbytes
src_pkts          count                    Total Fwd Packets              Spkts
dst_pkts          srv_count                Total Backward Packets         Dpkts
src_mean_pkt      src_bytes (proxy)        Fwd Packet Length Mean         smeansz
dst_mean_pkt      dst_bytes (proxy)        Bwd Packet Length Mean         dmeansz
serror_rate       serror_rate              — (filled 0)                   — (filled 0)
same_srv_rate     same_srv_rate            — (filled 0)                   ct_srv_src
diff_srv_rate     diff_srv_rate            — (filled 0)                   ct_srv_dst
iat_mean          — (filled 0)             Flow IAT Mean                  Sintpkt
dst_host_count    dst_host_count           — (filled 0)                   ct_dst_ltm
dst_srv_rate      dst_host_same_srv_rate   — (filled 0)                   ct_dst_src_ltm

Features marked '— (filled 0)' are not available in that dataset.
The 'source' column tracks origin for bias analysis — dropped before training.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from src.config import PATHS, PARAMS


# ── Raw dataset paths ──────────────────────────────────────────────────────────
NSL_KDD_PATH  = PATHS["nsl_raw"]
CICIDS_DIR    = PATHS["cicids_raw"]
UNSW_DIR      = PATHS["unsw_raw"]
UNSW_FEAT_CSV = PATHS["unsw_features"]

# ── NSL-KDD 43-column schema ───────────────────────────────────────────────────
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

# ── UNSW-NB15 49-column schema ─────────────────────────────────────────────────
UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto",
    "state", "dur", "sbytes", "dbytes", "sttl", "dttl",
    "sloss", "dloss", "service", "Sload", "Dload",
    "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb",
    "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "Sjit", "Djit", "Stime", "Ltime",
    "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat",
    "is_sm_ips_ports", "ct_state_ttl", "ct_flw_http_mthd",
    "is_ftp_login", "ct_ftp_cmd",
    "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
    "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "attack_cat", "label",
]

# ── Unified feature map ────────────────────────────────────────────────────────
FEATURE_MAP = {
    "duration":       {"nsl": "duration",               "cicids": "Flow Duration",                 "unsw": "dur"},
    "src_bytes":      {"nsl": "src_bytes",              "cicids": "Total Length of Fwd Packets",   "unsw": "sbytes"},
    "dst_bytes":      {"nsl": "dst_bytes",              "cicids": "Total Length of Bwd Packets",   "unsw": "dbytes"},
    "src_pkts":       {"nsl": "count",                  "cicids": "Total Fwd Packets",             "unsw": "Spkts"},
    "dst_pkts":       {"nsl": "srv_count",              "cicids": "Total Backward Packets",        "unsw": "Dpkts"},
    "src_mean_pkt":   {"nsl": "src_bytes",              "cicids": "Fwd Packet Length Mean",        "unsw": "smeansz"},
    "dst_mean_pkt":   {"nsl": "dst_bytes",              "cicids": "Bwd Packet Length Mean",        "unsw": "dmeansz"},
    "serror_rate":    {"nsl": "serror_rate",            "cicids": None,                            "unsw": None},
    "same_srv_rate":  {"nsl": "same_srv_rate",          "cicids": None,                            "unsw": "ct_srv_src"},
    "diff_srv_rate":  {"nsl": "diff_srv_rate",          "cicids": None,                            "unsw": "ct_srv_dst"},
    "iat_mean":       {"nsl": None,                     "cicids": "Flow IAT Mean",                 "unsw": "Sintpkt"},
    "dst_host_count": {"nsl": "dst_host_count",         "cicids": None,                            "unsw": "ct_dst_ltm"},
    "dst_srv_rate":   {"nsl": "dst_host_same_srv_rate", "cicids": None,                            "unsw": "ct_dst_src_ltm"},
    "iat_std":        {"nsl": None,                     "cicids": "Flow IAT Std",                  "unsw": "Sjit"},
    "rerror_rate":    {"nsl": "rerror_rate",            "cicids": None,                            "unsw": None},
}

UNIFIED_FEATURES     = list(FEATURE_MAP.keys())
# Derived behavioral rate features (computed post-alignment from native rate
# columns where available, else bytes/packets per second). Present in all three
# datasets, so they add signal with no extra missingness.
DERIVED_FEATURES     = ["byte_rate", "packet_rate"]
BEHAVIORAL_FEATURES  = UNIFIED_FEATURES + DERIVED_FEATURES
LOG_TRANSFORM_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts",
    "src_mean_pkt", "dst_mean_pkt", "iat_mean", "iat_std", "dst_host_count",
    "byte_rate", "packet_rate",
]

# ── Non-behavioral (contextual) features ─────────────────────────────────────
# These describe the connection's IDENTITY (protocol, service, state) rather than
# its behavior. They serve as a COMPARISON BASELINE against the 13 behavioral
# features (SQ1). Extracted per-dataset (not via FEATURE_MAP) because each source
# encodes them differently. Kept categorical here; encoded in preprocess.py.
#
#   protocol_type  NSL protocol_type · UNSW proto · CICIDS "unknown" (no column)
#   service_cat    NSL service (grouped) · UNSW service (grouped) · CICIDS from port
#   conn_state     NSL flag (grouped) · UNSW state (grouped) · CICIDS "unknown"
NON_BEHAVIORAL_FEATURES = ["protocol_type", "service_cat", "conn_state"]

# Well-known destination ports → service category (used for CICIDS, which has no
# service column, only Destination Port).
_PORT_TO_SERVICE = {
    80: "web", 443: "web", 8080: "web", 8443: "web",
    53: "dns", 25: "mail", 587: "mail", 465: "mail",
    110: "mail", 143: "mail", 993: "mail", 995: "mail",
    22: "ssh", 23: "remote", 3389: "remote",
    21: "ftp", 20: "ftp", 67: "dhcp", 68: "dhcp",
    123: "ntp", 161: "snmp",
}


def _port_to_service(port) -> str:
    try:
        return _PORT_TO_SERVICE.get(int(port), "other")
    except (ValueError, TypeError):
        return "other"


def _group_service(s) -> str:
    """Collapse the many raw service names into a shared cross-dataset vocabulary."""
    s = str(s).lower().strip()
    if s in ("http", "https", "http_443", "www", "http_2784", "http_8001"): return "web"
    if s in ("smtp", "pop_3", "pop3", "imap", "imap4"):                     return "mail"
    if s in ("domain", "domain_u", "dns"):                                   return "dns"
    if s in ("ftp", "ftp_data", "ftp-data"):                                 return "ftp"
    if s in ("ssh",):                                                        return "ssh"
    if s in ("telnet", "remote_job", "rlogin"):                             return "remote"
    if s in ("dhcp", "bootp"):                                               return "dhcp"
    if s in ("-", "none", "", "nan"):                                        return "unknown"
    return "other"


def _group_state(s) -> str:
    """Map NSL flag + UNSW state into one shared connection-state vocabulary."""
    s = str(s).upper().strip()
    if s in ("SF", "FIN", "CON", "EST"):                       return "established"
    if s in ("S0", "S1", "S2", "S3", "REQ", "ACC", "INT"):     return "incomplete"
    if s in ("REJ", "RSTO", "RSTR", "RSTOS0", "RSTRH", "RST", "CLO"): return "reset"
    return "other"


def _collapse_proto(p) -> str:
    p = str(p).lower().strip()
    return p if p in ("tcp", "udp", "icmp") else "other"


def _extract_non_behavioral(df: pd.DataFrame, ds_key: str) -> dict:
    """
    Extract the 3 non-behavioral features for one raw dataset.
    Returns a dict of column_name -> array, aligned to df's rows.
    """
    n = len(df)
    if ds_key == "nsl":
        return {
            "protocol_type": df["protocol_type"].map(_collapse_proto).values,
            "service_cat":   df["service"].map(_group_service).values,
            "conn_state":    df["flag"].map(_group_state).values,
        }
    if ds_key == "unsw":
        return {
            "protocol_type": df["proto"].map(_collapse_proto).values,
            "service_cat":   df["service"].map(_group_service).values,
            "conn_state":    df["state"].map(_group_state).values,
        }
    if ds_key == "cicids":
        port_col = next((c for c in df.columns if c.strip().lower() == "destination port"), None)
        svc = df[port_col].map(_port_to_service).values if port_col else np.full(n, "other")
        return {
            "protocol_type": np.full(n, "unknown"),   # CICIDS has no protocol column
            "service_cat":   svc,
            "conn_state":    np.full(n, "unknown"),    # CICIDS has no state column
        }
    return {f: np.full(n, "unknown") for f in NON_BEHAVIORAL_FEATURES}


def _safe_div(num, den):
    # floor the denominator at 1 so zero-duration flows yield a finite rate
    # (instantaneous flows -> high intensity) rather than a missing value
    den = np.maximum(np.asarray(den, dtype=float), 1.0)
    return np.asarray(num, dtype=float) / den


def _extract_extra_behavioral(df: pd.DataFrame, ds_key: str) -> dict:
    """
    Derived behavioral features present in all three datasets:
      byte_rate   bytes per second   (traffic intensity)
      packet_rate packets per second
    Uses each dataset's native rate column where available, else derives it
    from bytes/packets and duration (per second). Also derives CICIDS
    rerror_rate from RST flags so rerror_rate is present in >=2 datasets.
    """
    n = len(df)
    out = {}
    if ds_key == "nsl":
        dur = pd.to_numeric(df["duration"], errors="coerce")
        out["byte_rate"]   = _safe_div(pd.to_numeric(df["src_bytes"], errors="coerce")
                                       + pd.to_numeric(df["dst_bytes"], errors="coerce"), dur)
        out["packet_rate"] = _safe_div(pd.to_numeric(df["count"], errors="coerce")
                                       + pd.to_numeric(df["srv_count"], errors="coerce"), dur)
    elif ds_key == "unsw":
        dur = pd.to_numeric(df["dur"], errors="coerce")
        out["byte_rate"]   = pd.to_numeric(df["Sload"], errors="coerce").values / 8.0  # bits→bytes
        out["packet_rate"] = _safe_div(pd.to_numeric(df["Spkts"], errors="coerce")
                                       + pd.to_numeric(df["Dpkts"], errors="coerce"), dur)
    elif ds_key == "cicids":
        cols = {c.strip(): c for c in df.columns}
        out["byte_rate"]   = pd.to_numeric(df[cols.get("Flow Bytes/s", cols.get("Flow Bytes/s"))], errors="coerce").values
        out["packet_rate"] = pd.to_numeric(df[cols.get("Flow Packets/s")], errors="coerce").values
        # derive rerror_rate from RST flag count / total packets
        if "RST Flag Count" in cols:
            tot = (pd.to_numeric(df[cols.get("Total Fwd Packets")], errors="coerce")
                   + pd.to_numeric(df[cols.get("Total Backward Packets")], errors="coerce"))
            out["rerror_rate"] = np.clip(_safe_div(pd.to_numeric(df[cols["RST Flag Count"]], errors="coerce"), tot), 0, 1)
    else:
        out["byte_rate"] = np.full(n, np.nan)
        out["packet_rate"] = np.full(n, np.nan)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 — Raw loaders
# ══════════════════════════════════════════════════════════════════════════════

def load_nsl_kdd() -> pd.DataFrame:
    if not NSL_KDD_PATH.exists():
        raise FileNotFoundError(f"NSL-KDD not found: {NSL_KDD_PATH}")
    df = pd.read_csv(NSL_KDD_PATH, header=None, low_memory=False)
    if df.shape[1] == 43:
        df.columns = NSL_KDD_COLUMNS
    print(f"  NSL-KDD raw    → {df.shape[0]:>8,} rows x {df.shape[1]} cols")
    return df


def load_cicids() -> pd.DataFrame:
    if not CICIDS_DIR.exists():
        raise FileNotFoundError(f"CICIDS2017 folder not found: {CICIDS_DIR}")
    csv_files = sorted(CICIDS_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files in {CICIDS_DIR}")
    dfs = []
    for f in csv_files:
        try:
            tmp = pd.read_csv(f, encoding="utf-8", low_memory=False)
            tmp.columns = tmp.columns.str.strip()
            dfs.append(tmp)
            print(f"    {f.name}: {tmp.shape[0]:,} rows")
        except Exception as e:
            print(f"    WARN: could not load {f.name}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    print(f"  CICIDS2017 raw → {df.shape[0]:>8,} rows x {df.shape[1]} cols")
    return df


def load_unsw_nb15() -> pd.DataFrame:
    if not UNSW_DIR.exists():
        raise FileNotFoundError(f"UNSW-NB15 folder not found: {UNSW_DIR}")
    col_names   = _read_unsw_column_names()
    data_files  = sorted(UNSW_DIR.glob("UNSW-NB15_*.csv"))
    if not data_files:
        raise FileNotFoundError(f"No UNSW-NB15_*.csv in {UNSW_DIR}")
    dfs = []
    for f in data_files:
        try:
            tmp = pd.read_csv(f, header=None, names=col_names,
                              encoding="utf-8", low_memory=False,
                              on_bad_lines="skip")
            dfs.append(tmp)
            print(f"    {f.name}: {tmp.shape[0]:,} rows")
        except Exception as e:
            print(f"    WARN: could not load {f.name}: {e}")
    df = pd.concat(dfs, ignore_index=True)
    id_cols = ["srcip", "dstip", "sport", "dsport", "Stime", "Ltime"]
    df = df.drop(columns=[c for c in id_cols if c in df.columns])
    if "Label" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"Label": "label"})
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    print(f"  UNSW-NB15 raw  → {df.shape[0]:>8,} rows x {df.shape[1]} cols")
    return df


def _read_unsw_column_names() -> list:
    if not UNSW_FEAT_CSV.exists():
        print("  WARN: UNSW features CSV missing — using hardcoded schema")
        return UNSW_COLUMNS
    try:
        feat_df = pd.read_csv(UNSW_FEAT_CSV, encoding="latin-1")
        feat_df.columns = feat_df.columns.str.strip().str.lower()
        name_col = next((c for c in feat_df.columns if "name" in c), None)
        if name_col and len(feat_df) >= 49:
            return feat_df[name_col].str.strip().tolist()
    except Exception as e:
        print(f"  WARN: could not parse features file: {e}")
    return UNSW_COLUMNS


# ══════════════════════════════════════════════════════════════════════════════
# Steps 2 + 3 — Align and concatenate
# ══════════════════════════════════════════════════════════════════════════════

def _align_one(df, ds_key, label_col, normal_label, max_rows, random_state):
    """Align one raw dataset to unified columns and encode label."""
    # Binary label
    if normal_label is not None:
        binary = df[label_col].apply(
            lambda x: 0 if str(x).strip().lower() == str(normal_label).lower() else 1
        )
    else:
        binary = pd.to_numeric(df[label_col], errors="coerce").fillna(0).astype(int)

    # Extract unified features
    unified = {}
    for uname, col_map in FEATURE_MAP.items():
        orig = col_map.get(ds_key)
        if orig is not None and orig in df.columns:
            unified[uname] = pd.to_numeric(df[orig], errors="coerce").values
        else:
            unified[uname] = np.nan   # feature absent in this dataset → missing,
                                      # imputed later in preprocess (not zero-filled)

    out = pd.DataFrame(unified)

    # Non-behavioral features (protocol_type, service_cat, conn_state)
    for col, vals in _extract_non_behavioral(df, ds_key).items():
        out[col] = vals

    # Extra derived behavioral features (byte_rate, packet_rate, cicids rerror_rate)
    for col, vals in _extract_extra_behavioral(df, ds_key).items():
        out[col] = vals

    out["label"]  = binary.values
    out["source"] = ds_key

    # Stratified sample if too large
    if len(out) > max_rows:
        from sklearn.model_selection import train_test_split
        stratify = out["label"] if out["label"].nunique() > 1 \
            and out["label"].value_counts().min() >= 2 else None
        out, _ = train_test_split(out, train_size=max_rows,
                                   stratify=stratify, random_state=random_state)
        out = out.reset_index(drop=True)

    rate = out["label"].mean() * 100
    print(f"  {ds_key:<8} → {len(out):>7,} rows  attack rate: {rate:.1f}%")
    return out


def build_unified_dataset(
    nsl_raw:    pd.DataFrame,
    cicids_raw: pd.DataFrame,
    unsw_raw:   pd.DataFrame,
    max_rows_per_dataset: int = None,
    random_state: int = None,
) -> pd.DataFrame:
    """
    Steps 2+3: Align all three raw datasets to the unified feature
    vocabulary and concatenate into ONE DataFrame.

    Output columns
    --------------
    duration, src_bytes, dst_bytes, src_pkts, dst_pkts,
    src_mean_pkt, dst_mean_pkt, serror_rate, same_srv_rate,
    diff_srv_rate, iat_mean, dst_host_count, dst_srv_rate,
    label, source

    This is the input to preprocess_unified() in preprocess.py.
    It is still RAW — no imputation, scaling, or transforms applied.
    """
    if max_rows_per_dataset is None:
        max_rows_per_dataset = PARAMS["merge_max_rows"]
    if random_state is None:
        random_state = PARAMS["random_state"]

    print("\n" + "="*60)
    print("  Steps 2+3: Aligning and merging raw datasets")
    print("="*60)

    configs = [
        (nsl_raw,    "nsl",    "label", "normal"),
        (cicids_raw, "cicids", "Label", "BENIGN"),
        (unsw_raw,   "unsw",   "label", None),
    ]

    slices = [
        _align_one(df, key, lcol, nlabel, max_rows_per_dataset, random_state)
        for df, key, lcol, nlabel in configs
    ]

    unified = pd.concat(slices, ignore_index=True)
    unified = unified.sample(frac=1, random_state=random_state).reset_index(drop=True)

    n      = len(unified)
    rate   = unified["label"].mean() * 100
    print(f"\n  Unified raw shape    : {unified.shape}")
    print(f"  Overall attack rate  : {rate:.1f}%")
    print(f"  Source breakdown     :")
    for src, g in unified.groupby("source"):
        print(f"    {src:<8} {len(g):>7,} rows ({len(g)/n*100:.1f}%)")
    print(f"\n  Ready for preprocess_unified() in preprocess.py")

    return unified


def load_and_build_unified(
    max_rows_per_dataset: int = None,
    random_state: int = None,
) -> pd.DataFrame:
    """
    One-call convenience wrapper: load all three raw datasets
    and return the unified raw DataFrame.

    This is what main.py calls.
    Returns the input for preprocess_unified().
    """
    print("\n" + "="*60)
    print("  Step 1: Loading raw datasets")
    print("="*60)

    nsl_raw    = load_nsl_kdd()
    cicids_raw = load_cicids()
    unsw_raw   = load_unsw_nb15()

    return build_unified_dataset(
        nsl_raw, cicids_raw, unsw_raw,
        max_rows_per_dataset=max_rows_per_dataset,
        random_state=random_state,
    )