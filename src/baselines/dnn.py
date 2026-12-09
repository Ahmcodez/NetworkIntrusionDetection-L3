"""Baseline 1: fully connected DNN (idea from Thirimanne et al. 2022; Sayegh et al. 2025)."""
from tensorflow.keras import layers, models


def build(n_features, n_classes):
    return models.Sequential([
        layers.Input((n_features,)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ], name="dnn")
