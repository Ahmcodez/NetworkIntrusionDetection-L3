"""Supplementary: repeat full model (A) and no-SE (B) with other seeds to see if gaps exceed noise.

Run:  python -m src.seed_check      (weights go to a temp folder, nothing saved is overwritten)
"""
import copy
import tempfile
from pathlib import Path

import pandas as pd
import tensorflow as tf

from src.data_pipeline import prepare
from src.metrics import classification_metrics
from src.train_proposed import train_variant
from src.utils import ROOT, load_config


def main(seeds=(1, 2)):
    cfg0 = load_config()
    data = prepare(cfg0)
    tmp = Path(tempfile.mkdtemp())
    rows = []
    for s in seeds:
        cfg = copy.deepcopy(cfg0)
        cfg["seed"] = s
        for name, kw in (("A_full", {}), ("B_no_SE", {"use_se": False})):
            path = tmp / f"{name}_{s}.keras"
            train_variant(f"seedcheck_{name}_{s}", data, cfg, path, **kw)
            m = tf.keras.models.load_model(path, compile=False)
            r = classification_metrics(data["y_test"], m.predict(data["X_test"], verbose=0), cfg["split_classes"])
            rows.append({"variant": name, "seed": s, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                         "recall_U2R": r["recall_U2R"], "false_alarm_rate": r["false_alarm_rate"]})
    df = pd.DataFrame(rows)
    df.round(4).to_csv(ROOT / "experiments" / "seed_check.csv", index=False)
    print(df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
