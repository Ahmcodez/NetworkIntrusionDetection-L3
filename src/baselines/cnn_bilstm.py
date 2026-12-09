"""Baseline 3: CNN + BiLSTM hybrid (family used by Udurume et al. 2024)."""
from tensorflow.keras import layers, models


def build(n_features, n_classes):
    return models.Sequential([
        layers.Input((n_features,)),
        layers.Reshape((n_features, 1)),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Bidirectional(layers.LSTM(32)),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="cnn_bilstm")
