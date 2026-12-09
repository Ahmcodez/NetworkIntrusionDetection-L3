"""Module 6: master comparison (4 baselines + proposed), curves, and failure-case audit.

Uses the SAME src/metrics.py functions and the SAME locked test set as Lab 3.
Run:  python -m src.compare
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

from src.data_pipeline import COLUMNS, prepare
from src.metrics import classification_metrics, latency_ms, plot_confusion
from src.utils import ROOT, load_config

SHOW = {"dnn": "DNN", "lstm": "LSTM", "cnn_bilstm": "CNN-BiLSTM", "resnet1d": "ResNet-1D",
        "proposed": "SE-ResMLP-IDS (ours)"}


def main():
    cfg = load_config()
    data = prepare(cfg)
    classes = cfg["split_classes"]
    exp = ROOT / cfg["paths"]["experiments"]
    man = json.loads((ROOT / cfg["paths"]["manifest"]).read_text())
    rows, probs = [], {}
    for name, info in man.items():
        model = tf.keras.models.load_model(ROOT / "saved_models" / (
            "baselines/" + info["filename"] if name != "proposed" else info["filename"]), compile=False)
        prob = model.predict(data["X_test"], batch_size=512, verbose=0)
        probs[name] = prob
        m = classification_metrics(data["y_test"], prob, classes)
        m.update({"params_millions": info["params"] / 1e6,
                  "latency_ms_single": latency_ms(model, data["X_test"], 1, 200),
                  "latency_ms_batch256": latency_ms(model, data["X_test"], 256, 30)})
        rows.append({"model": name, **m})
    table = pd.DataFrame(rows).set_index("model").round(5)
    table.to_csv(exp / "lab4_master_comparison.csv")
    print(table.T.to_string())

    # ROC and PR curves (micro-average over the 5 classes)
    onehot = label_binarize(data["y_test"], classes=range(len(classes)))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for name, prob in probs.items():
        fpr, tpr, _ = roc_curve(onehot.ravel(), prob.ravel())
        pr, rc, _ = precision_recall_curve(onehot.ravel(), prob.ravel())
        lw = 2.2 if name == "proposed" else 1.1
        ax[0].plot(fpr, tpr, lw=lw, label=SHOW[name])
        ax[1].plot(rc, pr, lw=lw, label=SHOW[name])
    ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (micro-average)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (micro-average)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(exp / "lab4_roc_pr.png", dpi=200)
    plt.close(fig)

    cm = confusion_matrix(data["y_test"], probs["proposed"].argmax(1), labels=range(len(classes)))
    plot_confusion(cm, classes, "SE-ResMLP-IDS (test)", exp / "confusion_proposed.png")

    # failure audit: confident wrong predictions, one per kind of error
    test = pd.read_csv(ROOT / cfg["data"]["test_file"], header=None, names=COLUMNS)
    prob = probs["proposed"]
    pred, conf = prob.argmax(1), prob.max(1)
    wrong = pd.DataFrame({"row": np.arange(len(pred)), "true": data["y_test"], "pred": pred, "conf": conf,
                          "attack": test["label"]})
    wrong = wrong[wrong.true != wrong.pred]
    cases = []
    for t, p in [(4, 0), (3, 0), (1, 0), (2, 0), (0, 2)]:   # U2R->Normal, R2L->Normal, DoS->Normal, Probe->Normal, Normal->Probe
        c = wrong[(wrong.true == t) & (wrong.pred == p)].sort_values("conf", ascending=False).iloc[0]
        r = test.iloc[int(c.row)]
        cases.append({"test_row": int(c.row), "true_class": classes[t], "attack_name": r["label"],
                      "predicted": classes[p], "confidence": round(float(c.conf), 3),
                      "in_train_names": bool(r["label"] in set(pd.read_csv(ROOT / cfg["data"]["train_file"],
                                             header=None, names=COLUMNS)["label"])),
                      "service": r["service"], "flag": r["flag"], "src_bytes": r["src_bytes"],
                      "count": r["count"], "serror_rate": r["serror_rate"], "logged_in": r["logged_in"],
                      "same_srv_rate": r["same_srv_rate"], "dst_host_srv_count": r["dst_host_srv_count"]})
    pd.DataFrame(cases).to_csv(exp / "failure_cases.csv", index=False)
    print(pd.DataFrame(cases).T.to_string())
    # context for root causes: how many test rows of each wrong attack name exist and how often missed
    for a in {c["attack_name"] for c in cases}:
        s = test["label"] == a
        print(a, "rows:", int(s.sum()), "missed-as-normal:", int(((pred == 0) & s.to_numpy()).sum()))


if __name__ == "__main__":
    main()
