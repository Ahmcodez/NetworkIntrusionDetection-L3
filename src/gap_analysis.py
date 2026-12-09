"""Failure analysis: recall on attack types seen in training vs never seen.

Run:  python -m src.gap_analysis
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.data_pipeline import COLUMNS, prepare
from src.utils import ROOT, load_config


def main():
    cfg = load_config()
    data = prepare(cfg)
    train = pd.read_csv(ROOT / cfg["data"]["train_file"], header=None, names=COLUMNS)
    test = pd.read_csv(ROOT / cfg["data"]["test_file"], header=None, names=COLUMNS)
    idx = np.load(ROOT / cfg["paths"]["preprocessors"] / "split_indices.npz")["train"]
    known = set(train.iloc[idx]["label"])
    attack = (test["label"] != "normal").to_numpy()
    seen = attack & test["label"].isin(known).to_numpy()
    unseen = attack & ~test["label"].isin(known).to_numpy()

    manifest = json.loads((ROOT / cfg["paths"]["manifest"]).read_text())
    rows = []
    for name, info in manifest.items():
        model = tf.keras.models.load_model(ROOT / cfg["paths"]["baselines"] / info["filename"])
        flagged = model.predict(data["X_test"], batch_size=512, verbose=0).argmax(1) != 0
        rows.append({"model": name,
                     "seen_attack_rows": int(seen.sum()), "seen_detection": flagged[seen].mean(),
                     "unseen_attack_rows": int(unseen.sum()), "unseen_detection": flagged[unseen].mean()})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(ROOT / cfg["paths"]["experiments"] / "seen_vs_unseen.csv", index=False)
    print(out.to_string(index=False))

    pre = joblib.load(ROOT / cfg["paths"]["preprocessors"] / "scaler.pkl")
    row = test.drop(columns=["label", "difficulty"]).iloc[[0]]
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        pre.transform(row)
        times.append(time.perf_counter() - t0)
    print(f"preprocessing one record: {np.median(times) * 1000:.2f} ms")
    print("test R2L/U2R names:",
          test.loc[data["y_test"] >= 3, "label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
