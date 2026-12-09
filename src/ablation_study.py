"""Module 5: ablation study. Same split, seed, optimizer, epochs; one factor removed per variant.

Run:  python -m src.ablation_study
A = full model (reloaded from saved_models/proposed), B = w/o SE attention,
C = w/o residual skips, D = w/o focal loss (plain cross-entropy).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

from src import proposed_model as pm
from src.data_pipeline import prepare
from src.metrics import classification_metrics
from src.train_proposed import train_variant
from src.utils import ROOT, load_config

VARIANTS = {
    "A_full": {},
    "B_no_SE": {"use_se": False},
    "C_no_residual": {"use_res": False},
    "D_no_focal_loss": {"focal": False},
}
KEYS = ["accuracy", "macro_f1", "weighted_f1", "macro_recall", "roc_auc_macro", "pr_auc_macro",
        "recall_R2L", "recall_U2R", "detection_rate", "false_alarm_rate"]


def main():
    cfg = load_config()
    data = prepare(cfg)
    classes = cfg["split_classes"]
    abl = ROOT / cfg["proposed"]["ablation_dir"]
    rows, info = [], {}
    for name, kw in VARIANTS.items():
        if name == "A_full":
            path = ROOT / cfg["proposed"]["proposed_dir"] / "best_model.keras"
        else:
            path = abl / f"{name}.keras"
            info[name] = train_variant(name, data, cfg, path, **kw)
        model = tf.keras.models.load_model(path, compile=False)
        prob = model.predict(data["X_test"], batch_size=512, verbose=0)
        m = classification_metrics(data["y_test"], prob, classes)
        rows.append({"variant": name, **{k: m[k] for k in KEYS}, "params": model.count_params()})
    t = pd.DataFrame(rows).set_index("variant")
    delta = t[KEYS] - t.loc["A_full", KEYS]
    out = t.join(delta.add_prefix("delta_"))
    out.round(5).to_csv(ROOT / cfg["paths"]["experiments"] / "lab4_ablation_table.csv")
    (abl / "ablation_runs.json").write_text(json.dumps(info, indent=2))

    d = delta.loc[[v for v in VARIANTS if v != "A_full"], ["macro_f1", "accuracy", "recall_R2L", "recall_U2R", "pr_auc_macro"]]
    ax = d.plot.bar(figsize=(7, 3.6))
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("change vs full model (Δ)")
    ax.set_title("Ablation: effect of removing each component (test set)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(ROOT / cfg["paths"]["experiments"] / "ablation_delta.png", dpi=200)
    print(out.round(4).T.to_string())


if __name__ == "__main__":
    main()
