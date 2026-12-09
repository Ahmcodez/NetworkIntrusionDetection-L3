"""Module 1: load NSL-KDD, split without leakage, fit and save preprocessors.

Run:  python -m src.data_pipeline
"""
import hashlib
import json
import urllib.request

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline

from src.utils import ROOT, load_config

COLUMNS = """duration protocol_type service flag src_bytes dst_bytes land wrong_fragment
urgent hot num_failed_logins logged_in num_compromised root_shell su_attempted num_root
num_file_creations num_shells num_access_files num_outbound_cmds is_host_login
is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate srv_rerror_rate
same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count
dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate
dst_host_srv_diff_host_rate dst_host_serror_rate dst_host_srv_serror_rate
dst_host_rerror_rate dst_host_srv_rerror_rate label difficulty""".split()

CATEGORICAL = ["protocol_type", "service", "flag"]
# Very skewed count features: log(1+x) reduces the effect of huge values.
SKEWED = ["duration", "src_bytes", "dst_bytes", "hot", "num_compromised",
          "num_root", "num_file_creations", "count", "srv_count"]

# Individual attack names -> the 4 standard attack families.
ATTACK_FAMILY = {
    "DoS": "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb worm",
    "Probe": "satan ipsweep nmap portsweep mscan saint",
    "R2L": "guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock "
           "xsnoop snmpguess snmpgetattack httptunnel sendmail named",
    "U2R": "buffer_overflow loadmodule rootkit perl sqlattack xterm ps",
}
LABEL_TO_FAMILY = {name: fam for fam, names in ATTACK_FAMILY.items() for name in names.split()}
LABEL_TO_FAMILY["normal"] = "Normal"


def download_if_missing(cfg):
    for key in ("train_file", "test_file"):
        path = ROOT / cfg["data"][key]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(cfg["data"]["url_base"] + path.name.replace("+", "%2B"), path)


def read_file(path, classes):
    df = pd.read_csv(path, header=None, names=COLUMNS)
    family = df["label"].map(LABEL_TO_FAMILY)
    if family.isna().any():
        raise ValueError(f"Unknown labels: {df.loc[family.isna(), 'label'].unique()}")
    y = family.map({c: i for i, c in enumerate(classes)}).to_numpy()
    # 'difficulty' is dataset metadata, not a network feature, so it is dropped.
    X = df.drop(columns=["label", "difficulty"])
    return X, y


def load_raw(cfg):
    download_if_missing(cfg)
    classes = cfg["split_classes"]
    return (*read_file(ROOT / cfg["data"]["train_file"], classes),
            *read_file(ROOT / cfg["data"]["test_file"], classes))


def make_split(y_train_full, cfg):
    idx = np.arange(len(y_train_full))
    train_idx, val_idx = train_test_split(
        idx, test_size=cfg["data"]["val_ratio"], stratify=y_train_full,
        random_state=cfg["seed"])
    return np.sort(train_idx), np.sort(val_idx)


def build_preprocessor(columns):
    numeric = [c for c in columns if c not in CATEGORICAL + SKEWED
               and c != "num_outbound_cmds"]       # always 0: carries no information
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("skewed", log_scale, SKEWED),
        ("numeric", StandardScaler(), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(cfg=None, save=False):
    """Return dict of arrays. save=True fits and stores; save=False reloads the saved artifacts."""
    cfg = cfg or load_config()
    out = ROOT / cfg["paths"]["preprocessors"]
    X_full, y_full, X_test, y_test = load_raw(cfg)

    if save:
        out.mkdir(parents=True, exist_ok=True)
        train_idx, val_idx = make_split(y_full, cfg)
        pre = build_preprocessor(X_full.columns)
        pre.fit(X_full.iloc[train_idx])                    # TRAIN ONLY: no leakage
        joblib.dump(pre, out / "scaler.pkl")
        np.savez(out / "split_indices.npz", train=train_idx, val=val_idx,
                 test=np.arange(len(y_test)))
        (out / "class_map.json").write_text(
            json.dumps({i: c for i, c in enumerate(cfg["split_classes"])}, indent=2))
    else:
        pre = joblib.load(out / "scaler.pkl")
        s = np.load(out / "split_indices.npz")
        train_idx, val_idx = s["train"], s["val"]

    def tx(frame):
        return pre.transform(frame).astype("float32")

    data = {
        "X_train": tx(X_full.iloc[train_idx]), "y_train": y_full[train_idx],
        "X_val": tx(X_full.iloc[val_idx]), "y_val": y_full[val_idx],
        "X_test": tx(X_test), "y_test": y_test,
    }

    if save:
        classes = cfg["split_classes"]
        counts = {split: {c: int((data[f"y_{split}"] == i).sum()) for i, c in enumerate(classes)}
                  for split in ("train", "val", "test")}
        rows = X_full.apply(tuple, axis=1)
        test_rows = X_test.apply(tuple, axis=1)
        report = {
            "seed": cfg["seed"],
            "n_features_after_encoding": int(data["X_train"].shape[1]),
            "class_counts": counts,
            "train_val_index_overlap": int(len(np.intersect1d(train_idx, val_idx))),
            "test_rows_also_in_train": int(test_rows.isin(set(rows.iloc[train_idx])).sum()),
            "val_rows_also_in_train": int(rows.iloc[val_idx].isin(set(rows.iloc[train_idx])).sum()),
            "sha256": {k: sha256(ROOT / cfg["data"][k]) for k in ("train_file", "test_file")},
        }
        (out / "split_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    return data


if __name__ == "__main__":
    d = prepare(save=True)
    print({k: v.shape for k, v in d.items()})
