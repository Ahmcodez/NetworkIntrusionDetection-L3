"""Module 3: shared multi-metric evaluation (reused in Lab 4).

Run:  python -m src.metrics
Reloads the 4 saved checkpoints and evaluates them on the held-out test set.
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.preprocessing import label_binarize

from src.data_pipeline import prepare
from src.utils import ROOT, load_config


def classification_metrics(y_true, prob, classes):
    """All classification metrics from true labels and predicted probabilities."""
    labels = list(range(len(classes)))
    pred = prob.argmax(1)
    onehot = label_binarize(y_true, classes=labels)
    out = {"accuracy": accuracy_score(y_true, pred)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, pred, labels=labels, average=avg, zero_division=0)
        out.update({f"{avg}_precision": p, f"{avg}_recall": r, f"{avg}_f1": f})
    out["roc_auc_macro"] = roc_auc_score(onehot, prob, average="macro")
    out["pr_auc_macro"] = average_precision_score(onehot, prob, average="macro")

    _, recall, f1, _ = precision_recall_fscore_support(
        y_true, pred, labels=labels, zero_division=0)
    for i, c in enumerate(classes):
        out[f"recall_{c}"] = recall[i]
        out[f"f1_{c}"] = f1[i]

    # IDS view: attack vs normal (Normal is class 0).
    attack, flagged = y_true != 0, pred != 0
    out["detection_rate"] = flagged[attack].mean()
    out["false_alarm_rate"] = flagged[~attack].mean()
    return out


def latency_ms(model, X, batch_size, repeats):
    """Median model-only inference time per sample (ms), after warm-up."""
    fn = tf.function(lambda x: model(x, training=False))
    batch = tf.constant(X[:batch_size])
    for _ in range(5):
        fn(batch).numpy()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(batch).numpy()
        times.append(time.perf_counter() - t0)
    return float(np.median(times)) * 1000 / batch_size


def plot_confusion(cm, classes, title, path):
    share = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=7, color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_learning_curves(names, exp):
    fig, axes = plt.subplots(2, len(names), figsize=(3.2 * len(names), 5))
    for col, name in enumerate(names):
        h = pd.read_csv(exp / f"history_{name}.csv")
        for row, metric in enumerate(("loss", "accuracy")):
            ax = axes[row, col]
            ax.plot(h["epoch"], h[metric], label="train")
            ax.plot(h["epoch"], h[f"val_{metric}"], label="validation", linestyle="--")
            ax.set_title(f"{name}: {metric}", fontsize=10)
            ax.set_xlabel("epoch", fontsize=8)
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(exp / "learning_curves.png", dpi=200)
    plt.close(fig)


def main():
    cfg = load_config()
    data = prepare(cfg)
    classes = cfg["split_classes"]
    exp = ROOT / cfg["paths"]["experiments"]
    manifest = json.loads((ROOT / cfg["paths"]["manifest"]).read_text())
    rows = []
    for name, info in manifest.items():
        model = tf.keras.models.load_model(ROOT / cfg["paths"]["baselines"] / info["filename"])
        prob = model.predict(data["X_test"], batch_size=512, verbose=0)
        m = classification_metrics(data["y_test"], prob, classes)
        val_prob = model.predict(data["X_val"], batch_size=512, verbose=0)
        val = classification_metrics(data["y_val"], val_prob, classes)
        m.update({"val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
                  "params_millions": info["params"] / 1e6, "size_mb": info["size_mb"],
                  "latency_ms_single": latency_ms(model, data["X_test"], 1, 200),
                  "latency_ms_batch256": latency_ms(model, data["X_test"], 256, 30)})
        rows.append({"model": name, **m})
        cm = confusion_matrix(data["y_test"], prob.argmax(1), labels=range(len(classes)))
        plot_confusion(cm, classes, f"{name} (test)", exp / f"confusion_{name}.png")
    table = pd.DataFrame(rows).set_index("model").round(5)
    table.to_csv(exp / "lab3_baselines_table.csv")
    plot_learning_curves(list(manifest), exp)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
