"""Baseline 4: residual 1D-CNN (idea from Farhan et al. 2025)."""
from tensorflow.keras import layers, models


def residual_block(x, filters):
    shortcut = x
    y = layers.Conv1D(filters, 3, padding="same", use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Conv1D(filters, 3, padding="same", use_bias=False)(y)
    y = layers.BatchNormalization()(y)
    if shortcut.shape[-1] != filters:                 # match channel count before adding
        shortcut = layers.Conv1D(filters, 1, padding="same")(shortcut)
    return layers.ReLU()(layers.Add()([shortcut, y]))


def build(n_features, n_classes):
    inp = layers.Input((n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    x = residual_block(x, 32)
    x = layers.MaxPooling1D(2)(x)
    x = residual_block(x, 64)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="resnet1d")
