"""Module 4: train the proposed model (and any ablation variant) under fixed conditions.

Run:  python -m src.train_proposed
Model selection uses VALIDATION macro-F1 only; the test set is never touched here.
"""
import json
import time

import pandas as pd
import tensorflow as tf
from sklearn.metrics import f1_score

from src import proposed_model as pm
from src.data_pipeline import prepare
from src.utils import ROOT, load_config, set_seed


class BestMacroF1(tf.keras.callbacks.Callback):
    """Save best weights by validation macro-F1; stop when it stops improving."""

    def __init__(self, X, y, path, patience):
        super().__init__()
        self.X, self.y, self.path, self.patience = X, y, path, patience
        self.best, self.best_epoch, self.wait = -1, 0, 0

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.X, batch_size=1024, verbose=0).argmax(1)
        f1 = f1_score(self.y, pred, average="macro")
        logs["val_macro_f1"] = f1
        if f1 > self.best:
            self.best, self.best_epoch, self.wait = f1, epoch + 1, 0
            self.model.save(self.path)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.model.stop_training = True


def train_variant(name, data, cfg, path, use_se=True, use_res=True, focal=True):
    p = cfg["proposed"]
    set_seed(cfg["seed"])
    n_classes = len(cfg["split_classes"])
    model = pm.build(data["X_train"].shape[1], n_classes, cfg, use_se, use_res)
    loss = (pm.ClassBalancedFocalLoss(pm.class_balanced_alpha(data["y_train"], n_classes, p["cb_beta"]),
                                      p["focal_gamma"])
            if focal else "sparse_categorical_crossentropy")
    model.compile(tf.keras.optimizers.Adam(p["learning_rate"]), loss=loss, metrics=["accuracy"])
    path.parent.mkdir(parents=True, exist_ok=True)
    cb = BestMacroF1(data["X_val"], data["y_val"], str(path), p["patience"])
    t0 = time.time()
    h = model.fit(data["X_train"], data["y_train"], validation_data=(data["X_val"], data["y_val"]),
                  epochs=p["max_epochs"], batch_size=p["batch_size"], callbacks=[cb], verbose=2)
    hist = pd.DataFrame(h.history)
    hist.index += 1
    hist.to_csv(ROOT / cfg["paths"]["experiments"] / f"history_{name}.csv", index_label="epoch")
    saved = ROOT / "saved_models"
    fname = str(path.relative_to(saved)) if saved in path.parents else str(path)
    return {"model": name, "filename": fname,
            "framework": f"TensorFlow {tf.__version__}", "params": int(model.count_params()),
            "size_mb": round(path.stat().st_size / 1e6, 3), "best_val_epoch": cb.best_epoch,
            "epochs_run": len(hist), "best_val_macro_f1": round(cb.best, 5),
            "train_minutes": round((time.time() - t0) / 60, 2)}


def main():
    cfg = load_config()
    data = prepare(cfg)
    path = ROOT / cfg["proposed"]["proposed_dir"] / "best_model.keras"
    info = train_variant("proposed", data, cfg, path)
    mp = ROOT / cfg["paths"]["manifest"]
    man = json.loads(mp.read_text())
    man["proposed"] = info
    mp.write_text(json.dumps(man, indent=2))
    print(info)


if __name__ == "__main__":
    main()
