"""Live viva demo: reload all 4 saved checkpoints and classify test samples (no training).

Run:  python -m src.verify_weights
"""
import json

import numpy as np
import tensorflow as tf

from src.data_pipeline import prepare
from src.utils import ROOT, load_config


def main():
    cfg = load_config()
    data = prepare(cfg)                      # loads the SAVED scaler and indices
    classes = cfg["split_classes"]
    manifest = json.loads((ROOT / cfg["paths"]["manifest"]).read_text())
    # one test sample of every class
    sample = [int(np.flatnonzero(data["y_test"] == i)[0]) for i in range(len(classes))]
    for name, info in manifest.items():
        path = ROOT / cfg["paths"]["baselines"] / info["filename"]
        model = tf.keras.models.load_model(path)
        assert model.count_params() == info["params"], "manifest mismatch"
        pred = model.predict(data["X_test"], batch_size=512, verbose=0).argmax(1)
        print(f"\n{name}: loaded {info['filename']} | params={info['params']:,} | "
              f"test accuracy={(pred == data['y_test']).mean():.4f}")
        for i in sample:
            print(f"   row {i:5d}  true={classes[data['y_test'][i]]:7s} predicted={classes[pred[i]]}")


if __name__ == "__main__":
    main()
