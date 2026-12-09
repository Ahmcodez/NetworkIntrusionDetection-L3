"""One-off helper (offline, uses the dataset): saves the small files inference.py needs.

Writes to saved_models/preprocessors/: columns.json, feature_names.json, shap_background.npy
Writes to samples/: unseen_samples.csv (raw KDDTest+ rows, one per class)
Run:  python -m src.make_inference_assets
"""
import json

import joblib
import numpy as np
import pandas as pd

from src.data_pipeline import COLUMNS, LABEL_TO_FAMILY, load_raw, prepare
from src.utils import ROOT, load_config


def main():
    cfg = load_config()
    out = ROOT / cfg["paths"]["preprocessors"]
    pre = joblib.load(out / "scaler.pkl")
    raw_cols = [c for c in COLUMNS if c not in ("label", "difficulty")]
    (out / "columns.json").write_text(json.dumps(raw_cols))
    # names in the same order the ColumnTransformer outputs: skewed, numeric, one-hot categories
    skewed, numeric, categorical = (list(t[2]) for t in pre.transformers_[:3])
    names = skewed + numeric + list(pre.named_transformers_["category"].get_feature_names_out(categorical))
    (out / "feature_names.json").write_text(json.dumps(names))

    data = prepare(cfg)
    rng = np.random.default_rng(cfg["seed"])
    bg = data["X_train"][rng.choice(len(data["X_train"]), 50, replace=False)]
    np.save(out / "shap_background.npy", bg)

    _, _, X_test, y_test = load_raw(cfg)
    raw = pd.read_csv(ROOT / cfg["data"]["test_file"], header=None, names=COLUMNS)
    pick = [int(np.flatnonzero(y_test == i)[1]) for i in range(len(cfg["split_classes"]))]
    sample = raw.iloc[pick].drop(columns="difficulty").rename(columns={"label": "true_label"})
    (ROOT / "samples").mkdir(exist_ok=True)
    sample.to_csv(ROOT / "samples" / "unseen_samples.csv", index=False)
    print(sample[["protocol_type", "service", "true_label"]], len(names), bg.shape)


if __name__ == "__main__":
    main()
