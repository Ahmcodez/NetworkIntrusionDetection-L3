"""Builds the Lab 3 PDF report from the saved experiment files."""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "experiments"
res = pd.read_csv(E / "lab3_baselines_table.csv").set_index("model")
seen = pd.read_csv(E / "seen_vs_unseen.csv").set_index("model")
man = json.loads((ROOT / "saved_models/weights_manifest.json").read_text())
split = json.loads((ROOT / "saved_models/preprocessors/split_report.json").read_text())
names = ["dnn", "lstm", "cnn_bilstm", "resnet1d"]
title = ["DNN", "LSTM", "CNN-BiLSTM", "ResNet-1D"]

S = getSampleStyleSheet()
S["BodyText"].fontSize, S["BodyText"].leading = 9.5, 12.5
cell = S["BodyText"].clone("cell", fontSize=7.8, leading=9.5)
story = []
H = lambda t: story.append(Paragraph(t, S["Heading2"]))
P = lambda t: story.append(Paragraph(t, S["BodyText"]))


def T(rows, widths):
    t = Table([[Paragraph(str(c), cell) for c in r] for r in rows], colWidths=widths, repeatRows=1)
    t.setStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dbe5f1"))])
    story.extend([Spacer(1, 4), t, Spacer(1, 6)])


story.append(Paragraph("Network Intrusion Detection System: Lab 3 Baselines", S["Title"]))
P("AIC380 Artificial Neural Networks &amp; Deep Learning, COMSATS Attock, Fall 2026. "
  "Group members and registration numbers: ______________________")

H("1. Problem specification")
P("Each network connection record is classified as Normal, DoS, Probe, R2L or U2R. Dataset: NSL-KDD. "
  "Framework: TensorFlow/Keras. <b>Input tensor:</b> (batch, 121), reshaped to (batch, 121, 1) for the "
  "LSTM, CNN-BiLSTM and ResNet-1D. <b>Output:</b> (batch, 5) softmax probabilities. "
  "<b>Loss:</b> sparse categorical cross-entropy, L = -(1/N) &#931; log p(true class).")
P("<b>Base paper:</b> Thirimanne et al. (2022) [1] use a DNN on 28 NSL-KDD features inside a real-time "
  "pipeline and report 81% test accuracy, 96% precision, 70% recall and 81% F1. It predates 2024, so it is "
  "not counted among the four recent papers. This work uses its DNN idea but is not a replication: the "
  "features, classes and layer sizes differ, and no live packet capture is built.")

H("2. Literature survey (2024-2026)")
T([["Paper", "Dataset", "Architecture", "Metrics reported", "Our baseline"],
   ["Sayegh et al., PeerJ Comput. Sci., 2025 [2]", "NSL-KDD, UNSW-NB15, CIC-IDS2017, BoT-IoT",
    "DNN (64-32-16), flower pollination optimiser, bagging", "Acc 99.59, P 99.27, R 99.90, F1 99.58 (NSL-KDD)", "DNN"],
   ["Dash et al., Sci. Rep., 2025 [3]", "NSL-KDD, CICIDS, BoT-IoT",
    "LSTM tuned by PSO, JAYA, Salp Swarm", "Accuracy, precision, recall, F-score, TPR, FPR, ROC", "LSTM"],
   ["Udurume et al., Appl. Sci. (MDPI), 2024 [4]", "NSL-KDD, UNSW-NB15", "CNN-BiLSTM",
    "Binary NSL-KDD: Acc 99.78, P 99.58, R 99.72, F1 99.73; also FAR", "CNN-BiLSTM"],
   ["Farhan et al., Cluster Comput. (Springer), 2025 [5]", "NSL-KDD", "Residual CNN",
    "Accuracy 98.94 binary, 98.92 multiclass", "ResNet-1D"]],
  [105, 80, 105, 130, 60])
P("Our baselines follow these architecture families with our own layer sizes and without their optimisers "
  "or ensembles. Published figures are not directly comparable with our test results, because evaluation "
  "protocols differ; our validation accuracy (random split of KDDTrain+) is far higher than our KDDTest+ accuracy.")

H("3. Data pipeline and split verification")
P("KDDTrain+ is split 80/20 into train and validation, stratified by class, seed 42. The official KDDTest+ "
  "file is the locked test set. protocol_type, service and flag are one-hot encoded; nine skewed counts use "
  "log(1+x); numeric features are standardised; the constant num_outbound_cmds and the difficulty column are "
  "removed. The encoder and scaler are fitted on the training split only and saved with the split indices.")
c = split["class_counts"]
classes = list(c["train"])
T([["Split", *classes, "Total"]] + [[s, *c[s].values(), sum(c[s].values())] for s in ("train", "val", "test")],
  [70] + [62] * 6)
P(f"Train/validation index overlap: {split['train_val_index_overlap']}. Rows with identical 41 features also "
  f"found in train: {split['val_rows_also_in_train']} validation, {split['test_rows_also_in_train']} test "
  "(a property of the files; they were kept so the official test set stays unchanged).")

H("4. Baselines and training")
P("All models: same split, Adam (0.001), batch 256, at most 30 epochs, early stopping (patience 5 on "
  "validation loss), best checkpoint saved. No class weighting or resampling. Some runs reached the 30-epoch cap.")
T([["Model", "Structure", "Parameters", "Size (MB)", "Best epoch / run"]] +
  [[t, s, f"{man[n]['params']:,}", man[n]["size_mb"], f"{man[n]['best_val_epoch']} / {man[n]['epochs_run']}"]
   for n, t, s in zip(names, title, ["Dense 128-64-32, dropout 0.3", "LSTM 64, Dense 32",
                                    "Conv1D 32, 64; BiLSTM 32; Dense 32",
                                    "2 residual blocks (32, 64), Dense 64"])],
  [75, 180, 70, 60, 80])
story.append(Image(str(E / "learning_curves.png"), width=500, height=250))
P("Figure 1. Training and validation curves. The LSTM is unstable, with a loss spike near epoch 25; "
  "its checkpoint from before the spike is the one saved.")

H("5. Multi-metric comparison on KDDTest+")


def rows(keys):
    return [[label, *[f"{res.loc[n, k]:.{d}f}" for n in names]] for label, k, d in keys]


T([["Metric", *title]] + rows([
    ("Accuracy", "accuracy", 4), ("Macro precision", "macro_precision", 4), ("Macro recall", "macro_recall", 4),
    ("Macro F1", "macro_f1", 4), ("Weighted precision", "weighted_precision", 4),
    ("Weighted recall", "weighted_recall", 4), ("Weighted F1", "weighted_f1", 4),
    ("ROC-AUC (macro)", "roc_auc_macro", 4), ("PR-AUC (macro)", "pr_auc_macro", 4),
    *[(f"Recall {k}", f"recall_{k}", 4) for k in classes],
    ("Detection rate (attack vs normal)", "detection_rate", 4), ("False alarm rate", "false_alarm_rate", 4),
    ("Validation accuracy", "val_accuracy", 4), ("Validation macro F1", "val_macro_f1", 4),
    ("Parameters (M)", "params_millions", 4), ("Latency, 1 sample (ms)", "latency_ms_single", 2),
    ("Latency per sample, batch 256 (ms)", "latency_ms_batch256", 4)]), [165, 80, 80, 80, 80])
P("Latency is model inference only, median on a 2-core CPU. It excludes feature extraction and "
  "preprocessing (about 6 ms for a single record with the scikit-learn pipeline).")
grid = [[Image(str(E / f"confusion_{a}.png"), 220, 191), Image(str(E / f"confusion_{b}.png"), 220, 191)]
        for a, b in (names[:2], names[2:])]
story.append(Table(grid))
P("Figure 2. Test confusion matrices (counts and row percentages).")

H("6. Gap analysis")
P("<b>No single winner.</b> ResNet-1D has the best accuracy, weighted F1 and ROC-AUC; CNN-BiLSTM has the best "
  "macro F1, PR-AUC, detection rate and lowest false alarm rate; DNN is the fastest.")
P("<b>1. Minority-class collapse.</b> Train has only 796 R2L and 42 U2R records out of 100,778. R2L recall is "
  "13-27% and U2R recall 0-27%; the LSTM detects no U2R at all. Most missed R2L records are predicted Normal.")
T([["Attack detection", *title],
   ["Types seen in training (9,083 rows)", *[f"{seen.loc[n, 'seen_detection']:.1%}" for n in names]],
   ["Types never seen (3,750 rows)", *[f"{seen.loc[n, 'unseen_detection']:.1%}" for n in names]]],
  [165, 80, 80, 80, 80])
P("<b>2. Poor generalisation to new attacks.</b> Detection falls sharply on attack names absent from training.")
P("<b>3. Validation-test gap.</b> Validation accuracy is 98.7-99.9% but test accuracy is 77-79%. The test set "
  "has a different class mix (for example far more R2L) and new attack types, so validation overstates performance.")
P("<b>4. Sequence models on tabular data.</b> The 121 features have no time order, so recurrence adds cost "
  "without a natural meaning. The LSTM is the slowest and least stable.")
P("<b>Plan for Lab 4 (not yet tested):</b> a lightweight residual MLP with class-weighted or focal loss "
  "(for gap 1), feature selection and stronger regularisation or an autoencoder anomaly score (gaps 2 and 3), "
  "and no recurrent layers (gap 4). Choose settings on validation data only, keeping KDDTest+ for final reporting.")

H("References")
for r in [
    "[1] S. P. Thirimanne, L. Jayawardana, L. Yasakethu, P. Liyanaarachchi, C. Hewage, \"Deep neural network based "
    "real-time intrusion detection system,\" SN Computer Science, 3(2), 2022. doi:10.1007/s42979-022-01031-1",
    "[2] Sayegh et al., \"Optimal intrusion detection for imbalanced data using Bagging method with deep neural "
    "network optimized by flower pollination algorithm,\" PeerJ Computer Science, 11:e2745, 2025. doi:10.7717/peerj-cs.2745",
    "[3] N. Dash et al., \"An optimized LSTM-based deep learning model for anomaly network intrusion detection,\" "
    "Scientific Reports, 15:1554, 2025. doi:10.1038/s41598-025-85248-z",
    "[4] M. Udurume, V. Shakhov, I. Koo, \"Comparative analysis of deep convolutional neural network-bidirectional "
    "LSTM and machine learning methods in intrusion detection systems,\" Applied Sciences, 14(16):6967, 2024. "
    "doi:10.3390/app14166967",
    "[5] S. Farhan et al., \"Enhancing network security: an intrusion detection system using residual network-based "
    "convolutional neural network,\" Cluster Computing, 28:251, 2025. doi:10.1007/s10586-025-05156-9"]:
    P(r)

SimpleDocTemplate(str(ROOT / "report/Lab3_Report.pdf"), pagesize=A4, leftMargin=42, rightMargin=42,
                  topMargin=36, bottomMargin=36).build(story)
