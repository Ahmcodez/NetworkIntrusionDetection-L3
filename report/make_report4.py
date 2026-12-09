"""Builds the Lab 4 PDF report from saved experiment files."""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "experiments"
m = pd.read_csv(E / "lab4_master_comparison.csv").set_index("model")
ab = pd.read_csv(E / "lab4_ablation_table.csv").set_index("variant")
sd = pd.read_csv(E / "seed_check.csv")
fc = pd.read_csv(E / "failure_cases.csv")

S = getSampleStyleSheet()
S["BodyText"].fontSize, S["BodyText"].leading = 10, 13.2
cell = S["BodyText"].clone("cell", fontSize=8.2, leading=10)
story = []
S["Heading3"].keepWithNext = 1
H = lambda t: story.append(Paragraph(t, S["Heading3"]))
P = lambda t: story.append(Paragraph(t, S["BodyText"]))


def T(rows, widths, bold_rows=()):
    t = Table([[Paragraph(str(c), cell) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe5f1")),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fde9d9")))
    t.setStyle(st)
    story.extend([Spacer(1, 3), t, Spacer(1, 5)])


def img(name, w, h):
    story.append(Image(str(E / name), width=w, height=h))


story.append(Paragraph("Lab 4: Proposed SE-ResMLP-IDS, Ablation and Unified Comparison", S["Title"]))
P("AIC380, COMSATS Attock, Fall 2026. Project: Network Intrusion Detection (NSL-KDD, TensorFlow). "
  "Group members and registration numbers: ______________________")

H("1. Proposed architecture and why (Task 1)")
P("The Lab 3 gap analysis showed (1) minority-class collapse on R2L and U2R, (2) weak detection of attack types "
  "absent from training and (3) recurrent baselines that are slow and unstable on feature vectors with no time order. "
  "<b>SE-ResMLP-IDS</b> is a purely dense network (input (B,121), output (B,5), 151,909 parameters) with three deliberate enhancements:")
P("<b>E1. Class-Balanced Focal Loss</b> (gap 1): FL = -&#945;<sub>c</sub>(1-p<sub>t</sub>)<sup>2</sup> log p<sub>t</sub>, with &#945;<sub>c</sub> from the "
  "effective number of samples (&#946;=0.999), so rare classes and hard examples carry more weight. "
  "<b>E2. Squeeze-and-Excitation recalibration</b> (gap 2): a learned 0-1 gate per feature channel inside each block. "
  "<b>E3. Residual skip paths with BatchNorm</b> (gap 3 and training stability). No recurrent layers are used (latency).")
img("architecture_diagram.png", 500, 195)
P("Figure 1. Layer-by-layer architecture with tensor shapes (B = batch size).")
P("Training: Adam (0.001), batch 256, at most 40 epochs, seed 42, same train/validation/test split as Lab 3. The checkpoint "
  "is chosen by <b>validation macro-F1</b> (early stopping, patience 8); the test set is not used for any choice. "
  "Note that the baselines were selected by validation loss and used no class weighting, so the selection rule differs.")

H("2. Master comparison on the identical KDDTest+ set (Task 3)")
names = ["dnn", "lstm", "cnn_bilstm", "resnet1d", "proposed"]
label = {"dnn": "DNN [2]", "lstm": "LSTM [3]", "cnn_bilstm": "CNN-BiLSTM [4]", "resnet1d": "ResNet-1D [5]",
         "proposed": "SE-ResMLP-IDS (ours)"}
cat = ["Baseline 1", "Baseline 2", "Baseline 3", "Baseline 4", "Proposed (Ours)"]
rows = [["Category", "Model / 2024-26 ref", "Params(M)", "Acc", "Precision (macro)", "Recall (macro)", "Macro-F1",
         "ROC-AUC / PR-AUC", "Latency ms"]]
for c, n in zip(cat, names):
    r = m.loc[n]
    rows.append([c, label[n], f"{r.params_millions:.3f}", f"{r.accuracy:.4f}", f"{r.macro_precision:.4f}",
                 f"{r.macro_recall:.4f}", f"{r.macro_f1:.4f}", f"{r.roc_auc_macro:.3f} / {r.pr_auc_macro:.3f}",
                 f"{r.latency_ms_single:.2f}"])
T(rows, [58, 92, 46, 38, 56, 48, 54, 72, 50], bold_rows=(5,))
P("Latency = model-only, one sample, median on a 2-core CPU. All baseline numbers are the Lab 3 checkpoints, re-evaluated here.")
rows = [["Model", "Recall R2L", "Recall U2R", "Detection rate", "False alarm rate", "Weighted F1"]]
for n in names:
    r = m.loc[n]
    rows.append([label[n], f"{r.recall_R2L:.3f}", f"{r.recall_U2R:.3f}", f"{r.detection_rate:.3f}",
                 f"{r.false_alarm_rate:.3f}", f"{r.weighted_f1:.3f}"])
T(rows, [120, 70, 70, 75, 80, 70], bold_rows=(5,))
P("<b>Reading the table honestly.</b> The proposed model has the best macro-F1, macro recall, PR-AUC and U2R recall (0.537 vs "
  "0.269 for the best baseline), and 2.7x lower single-sample latency than ResNet-1D. It does <b>not</b> win on accuracy "
  "(0.780 vs 0.793 for ResNet-1D), ROC-AUC (lowest of the five), R2L recall or false alarm rate. Its advantage is therefore a better "
  "balance across classes, mainly on the rarest attack, not a uniform win. All numbers come from a single training seed (see Section 3).")
story.append(Table([[Image(str(E / "lab4_roc_pr.png"), 330, 140), Image(str(E / "confusion_proposed.png"), 170, 148)]]))
P("Figure 2. Micro-average ROC and PR curves for all five models; confusion matrix of the proposed model.")

H("3. Ablation study (Task 2)")
P("Same split, seed, optimizer and epochs; one factor removed per variant. Weights: saved_models/ablations/. "
  "A is the saved proposed model; B removes SE attention; C removes residual skips; D replaces focal loss by plain cross-entropy.")
rows = [["Variant", "Macro-F1", "&#916;", "Accuracy", "&#916;", "Recall R2L", "Recall U2R", "PR-AUC", "False alarm"]]
for v, r in ab.iterrows():
    rows.append([v, f"{r.macro_f1:.4f}", f"{r.delta_macro_f1:+.4f}", f"{r.accuracy:.4f}", f"{r.delta_accuracy:+.4f}",
                 f"{r.recall_R2L:.3f}", f"{r.recall_U2R:.3f}", f"{r.pr_auc_macro:.3f}", f"{r.false_alarm_rate:.3f}"])
T(rows, [90, 52, 46, 52, 46, 52, 52, 48, 55])
img("ablation_delta.png", 400, 206)
P("Figure 3. Change in test metrics when a component is removed (negative = component helped).")
a = sd[sd.variant == "A_full"].macro_f1.tolist() + [ab.loc["A_full", "macro_f1"]]
b = sd[sd.variant == "B_no_SE"].macro_f1.tolist() + [ab.loc["B_no_SE", "macro_f1"]]
au = sd[sd.variant == "A_full"].recall_U2R.tolist() + [ab.loc["A_full", "recall_U2R"]]
bu = sd[sd.variant == "B_no_SE"].recall_U2R.tolist() + [ab.loc["B_no_SE", "recall_U2R"]]
mean = lambda x: sum(x) / len(x)
P(f"<b>Seed check (seeds 42, 1, 2; supplementary).</b> Full model macro-F1: {a[2]:.3f}, {a[0]:.3f}, {a[1]:.3f} (mean {mean(a):.3f}); "
  f"without SE: {b[2]:.3f}, {b[0]:.3f}, {b[1]:.3f} (mean {mean(b):.3f}). U2R recall: full mean {mean(au):.3f}, without SE mean {mean(bu):.3f}. "
  "<b>Findings:</b> (D) the focal loss is the clearly useful component: removing it lowers macro-F1 by 0.070 and U2R recall from 0.537 to 0.239. "
  "(B) the SE block shows <b>no measurable benefit</b>: differences are inside seed-to-seed variation (about 0.05 macro-F1), and the variant "
  "without it is equal or slightly better on average. (C) removing residual skips lowers macro-F1 by 0.081 for seed 42 but raises recall and "
  "ROC-AUC, so its effect is mixed and was not repeated over seeds. We therefore claim E1 as a validated contribution, and E2 and E3 only as "
  "design choices whose benefit was not demonstrated. The seed 42 model was kept because it was fixed before the seed check; "
  "its macro-F1 is higher than the other two seeds, so 0.676 should be read as the upper end of the range.")

H("4. Five failure cases of the proposed model (Task 3)")
causes = [
    "Attack name 'ps' never appears in KDDTrain+. The record (successful ftp login, one connection, no SYN errors, no root or shell "
    "counts) looks like an ordinary session in the 41 features, so the model is confidently wrong.",
    "'xsnoop' is absent from training (4 test rows, all missed). Same pattern: an ordinary-looking telnet login with count 1 and "
    "same_srv_rate 1. R2L attacks are mostly content-level, which these features hardly capture.",
    "'processtable' is a DoS type absent from training (658 of 685 test rows predicted Normal). The model learned DoS as high-volume "
    "SYN-error floods (neptune, smurf); this one has only two connections and no error rates.",
    "'mscan' is a Probe type absent from training (434 of 996 rows missed). A single RSTO connection with count 1 does not show the "
    "high-count, low-same-service pattern of the training probes (ipsweep, portsweep, nmap, satan).",
    "False alarm: a labelled normal connection with count 143, same_srv_rate 0.01 and RSTR flag matches the port-scan pattern the "
    "model learned for Probe, so a legitimate burst of reset connections is flagged.",
]
rows = [["#", "True (attack name)", "Predicted (conf.)", "Key features", "Root cause"]]
for i, (r, c) in enumerate(zip(fc.itertuples(), causes), 1):
    rows.append([i, f"{r.true_class} ({r.attack_name}), row {r.test_row}", f"{r.predicted} ({r.confidence:.2f})",
                 f"{r.service}, flag {r.flag}, count {r.count}, same_srv {r.same_srv_rate}", c])
T(rows, [14, 78, 58, 95, 270])
P("Four of the five errors are attack names absent from training, so they cannot be fixed by loss weighting alone; "
  "they point to the need for anomaly-style detection or training on more varied attacks.")

H("5. Weight archiving, explainability and inference (Task 4)")
P("The best proposed weights are stored in saved_models/proposed/best_model.keras (1.99 MB) and registered in "
  "saved_models/weights_manifest.json; ablation weights are in saved_models/ablations/. <b>src/inference.py</b> defines "
  "<b>ModelPredictor</b>, which loads only the saved model and saved_models/preprocessors/ (scaler, class map, column list, "
  "50-row SHAP background). It contains no training code and never reads the dataset. "
  "<font face='Courier'>predict(raw_input)</font> takes the 41 raw NSL-KDD fields and returns prediction, confidence, "
  "latency_ms (preprocessing + model, about 18 ms with the scikit-learn pipeline; the model alone is 0.43 ms) and an explanation: "
  "the top SHAP features (KernelExplainer, 300 samples) for the predicted class.")
story.append(Table([[Image(str(E / "shap_sample_4_U2R.png"), 250, 154), Image(str(E / "shap_sample_1_DoS.png"), 250, 154)]]))
P("Figure 4. SHAP explanations for two unseen test records. Left: a U2R record (ps) predicted U2R; num_file_creations and num_shells push "
  "toward U2R. Right: a DoS record (neptune) predicted DoS. SHAP shows what the model used, not a causal proof.")

H("6. Limitations")
P("Single saved model (seed 42) and single-seed baselines; test accuracy is far below published 98-99% figures because KDDTest+ contains "
  "unseen attacks and a different class mix, and those papers use different protocols. 506 test rows are duplicated in training "
  "(Lab 3). SE and residual benefits are not demonstrated. SHAP values use a small background and are approximate.")

H("References")
for r in [
    "[1] Thirimanne et al., Deep neural network based real-time intrusion detection system, SN Computer Science 3(2), 2022 (base paper).",
    "[2] Sayegh et al., Optimal intrusion detection for imbalanced data using Bagging with a DNN optimized by flower pollination, PeerJ Computer Science 11:e2745, 2025.",
    "[3] Dash et al., An optimized LSTM-based deep learning model for anomaly network intrusion detection, Scientific Reports 15:1554, 2025.",
    "[4] Udurume, Shakhov, Koo, Comparative analysis of deep CNN-BiLSTM and machine learning methods in intrusion detection systems, Applied Sciences 14(16):6967, 2024.",
    "[5] Farhan et al., Enhancing network security: an IDS using residual network-based CNN, Cluster Computing 28:251, 2025."]:
    P(r)

SimpleDocTemplate(str(ROOT / "report/Lab4_Report.pdf"), pagesize=A4, leftMargin=40, rightMargin=40,
                  topMargin=40, bottomMargin=40).build(story)
