"""Module 2: train all 4 baselines under identical conditions and save the best weights.

Run:  python -m src.baselines.train_baselines            (all models)
      python -m src.baselines.train_baselines dnn        (one model)
"""
import json
import sys
import time

import pandas as pd
import tensorflow as tf

from src.baselines import cnn_bilstm, dnn, lstm, resnet1d
from src.data_pipeline import prepare
from src.utils import ROOT, load_config, set_seed

MODELS = {
    "dnn": ("baseline_1_best.keras", dnn.build),
    "lstm": ("baseline_2_best.keras", lstm.build),
    "cnn_bilstm": ("baseline_3_best.keras", cnn_bilstm.build),
    "resnet1d": ("baseline_4_best.keras", resnet1d.build),
}


def train_one(name, data, cfg):
    filename, build = MODELS[name]
    set_seed(cfg["seed"])
    t = cfg["train"]
    n_features, n_classes = data["X_train"].shape[1], len(cfg["split_classes"])

    model = build(n_features, n_classes)
    model.compile(optimizer=tf.keras.optimizers.Adam(t["learning_rate"]),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    path = ROOT / cfg["paths"]["baselines"] / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["patience"]),
        tf.keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True),
    ]
    start = time.time()
    history = model.fit(data["X_train"], data["y_train"],
                        validation_data=(data["X_val"], data["y_val"]),
                        epochs=t["max_epochs"], batch_size=t["batch_size"],
                        callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60

    exp = ROOT / cfg["paths"]["experiments"]
    exp.mkdir(exist_ok=True)
    hist = pd.DataFrame(history.history)
    hist.index += 1
    hist.to_csv(exp / f"history_{name}.csv", index_label="epoch")
    best = int(hist["val_loss"].idxmin())
    return {
        "model": name, "filename": filename, "framework": f"TensorFlow {tf.__version__}",
        "params": int(model.count_params()),
        "size_mb": round(path.stat().st_size / 1e6, 3),
        "best_val_epoch": best, "epochs_run": len(hist),
        "best_val_loss": round(float(hist.loc[best, "val_loss"]), 5),
        "best_val_accuracy": round(float(hist.loc[best, "val_accuracy"]), 5),
        "train_minutes": round(minutes, 2),
    }


def main(names):
    cfg = load_config()
    data = prepare(cfg)
    manifest_path = ROOT / cfg["paths"]["manifest"]
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in names:
        print(f"\n===== Training {name} =====", flush=True)
        manifest[name] = train_one(name, data, cfg)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(manifest[name], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(MODELS))
