"""Module 6: standalone inference engine. Loads ONLY saved weights and saved preprocessors.

No training code, no dataset loading. Works both ways:
    python src/inference.py
    python -m src.inference
    python src/inference.py path/to/raw_rows.csv      (41 raw NSL-KDD columns)
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "saved_models" / "preprocessors"
MODEL = ROOT / "saved_models" / "proposed" / "best_model.keras"


class ModelPredictor:
    def __init__(self, model_path=MODEL, pre_dir=PRE):
        # compile=False: the custom training loss is not needed for prediction
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.pre = joblib.load(pre_dir / "scaler.pkl")
        self.classes = {int(k): v for k, v in json.loads((pre_dir / "class_map.json").read_text()).items()}
        self.columns = json.loads((pre_dir / "columns.json").read_text())
        self.feature_names = json.loads((pre_dir / "feature_names.json").read_text())
        self.background = np.load(pre_dir / "shap_background.npy")
        self._explainer = None
        self.predict(pd.DataFrame([dict.fromkeys(self.columns, 0)]).assign(
            protocol_type="tcp", service="http", flag="SF"), explain=False)   # warm-up

    def _to_frame(self, raw):
        df = pd.DataFrame([raw]) if isinstance(raw, dict) else pd.DataFrame(raw)
        missing = [c for c in self.columns if c not in df.columns]
        if missing:
            raise ValueError(f"raw input is missing columns: {missing}")
        return df[self.columns]

    def predict(self, raw_input, explain=True, n_top=8):
        """raw_input: dict or one-row DataFrame with the 41 raw NSL-KDD features."""
        df = self._to_frame(raw_input)
        t0 = time.perf_counter()
        x = self.pre.transform(df).astype("float32")
        prob = self.model(x, training=False).numpy()[0]
        latency = (time.perf_counter() - t0) * 1000          # preprocessing + model, no explanation
        k = int(prob.argmax())
        result = {"prediction": self.classes[k], "confidence": float(prob[k]),
                  "latency_ms": round(latency, 3),
                  "probabilities": {self.classes[i]: float(p) for i, p in enumerate(prob)}}
        if explain:
            result["explanation"] = self.explain(x, k, n_top)
        return result

    def explain(self, x, class_index, n_top=8):
        """SHAP values (KernelExplainer) for the predicted class, top features by |value|."""
        import shap
        f = lambda z: self.model(z.astype("float32"), training=False).numpy()[:, class_index]
        explainer = shap.KernelExplainer(f, self.background)
        sv = np.asarray(explainer.shap_values(x, nsamples=300, silent=True)).reshape(-1)
        order = np.argsort(-np.abs(sv))[:n_top]
        return {"explained_class": self.classes[class_index],
                "top_features": [{"feature": self.feature_names[i], "shap_value": round(float(sv[i]), 4),
                                  "value_scaled": round(float(x[0, i]), 3)} for i in order]}

    @staticmethod
    def plot_explanation(result, path):
        feats = result["explanation"]["top_features"][::-1]
        colors = ["tab:red" if f["shap_value"] > 0 else "tab:blue" for f in feats]
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        ax.barh([f["feature"] for f in feats], [f["shap_value"] for f in feats], color=colors)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel(f"SHAP value (push toward {result['explanation']['explained_class']})")
        ax.set_title(f"Prediction: {result['prediction']} ({result['confidence']:.1%})", fontsize=10)
        fig.tight_layout()
        fig.savefig(path, dpi=200)
        plt.close(fig)


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "samples" / "unseen_samples.csv"
    rows = pd.read_csv(src)
    predictor = ModelPredictor()
    out_dir = ROOT / "experiments"
    for i in range(len(rows)):
        row = rows.iloc[[i]]
        res = predictor.predict(row)
        truth = row["true_label"].iloc[0] if "true_label" in row else "?"
        print(f"\nsample {i}: true={truth}  predicted={res['prediction']}  "
              f"confidence={res['confidence']:.3f}  latency={res['latency_ms']} ms")
        for f in res["explanation"]["top_features"][:5]:
            print(f"    {f['feature']:32s} SHAP {f['shap_value']:+.4f}")
        predictor.plot_explanation(res, out_dir / f"shap_sample_{i}_{res['prediction']}.png")


if __name__ == "__main__":
    main()
