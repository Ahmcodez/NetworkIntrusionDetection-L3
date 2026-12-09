"""Baseline 2: LSTM (family used by Dash et al. 2025). Features are read as a sequence."""
from tensorflow.keras import layers, models


def build(n_features, n_classes):
    return models.Sequential([
        layers.Input((n_features,)),
        layers.Reshape((n_features, 1)),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="lstm")
