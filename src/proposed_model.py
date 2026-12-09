"""Module 4: proposed architecture SE-ResMLP-IDS.

Gap -> enhancement
  minority-class collapse (R2L/U2R) -> Class-Balanced Focal Loss
  weak generalisation / noisy features -> Squeeze-and-Excitation feature recalibration
  unstable deep training                -> residual skip paths + BatchNorm
  LSTM latency / no time order          -> purely dense, no recurrent layers
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


@tf.keras.utils.register_keras_serializable(package="nids")
class ClassBalancedFocalLoss(tf.keras.losses.Loss):
    """FL = -alpha_c (1-p_c)^gamma log p_c, alpha from effective number of samples."""

    def __init__(self, alpha, gamma=2.0, name="cb_focal", **kw):
        super().__init__(name=name, **kw)
        self.alpha, self.gamma = list(map(float, alpha)), float(gamma)

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        p = tf.clip_by_value(y_pred, 1e-7, 1.0)
        onehot = tf.one_hot(y_true, tf.shape(p)[-1])
        pt = tf.reduce_sum(p * onehot, -1)
        a = tf.gather(tf.constant(self.alpha, tf.float32), y_true)
        return -a * tf.pow(1.0 - pt, self.gamma) * tf.math.log(pt)

    def get_config(self):
        return {**super().get_config(), "alpha": self.alpha, "gamma": self.gamma}


def class_balanced_alpha(y, n_classes, beta=0.999):
    counts = np.bincount(y, minlength=n_classes).astype("float64")
    w = (1 - beta) / (1 - beta ** counts)
    return w / w.sum() * n_classes


def se_block(x, ratio):
    """Squeeze-and-Excitation for vectors: learn a 0-1 gate per feature channel."""
    d = x.shape[-1]
    g = layers.Dense(max(d // ratio, 8), activation="relu")(x)
    g = layers.Dense(d, activation="sigmoid")(g)
    return layers.Multiply()([x, g])


def block(x, width, cfg, use_se, use_res):
    y = layers.Dense(width)(x)
    y = layers.BatchNormalization()(y)
    y = layers.ReLU()(y)
    y = layers.Dropout(cfg["dropout"])(y)
    y = layers.Dense(width)(y)
    y = layers.BatchNormalization()(y)
    if use_se:
        y = se_block(y, cfg["se_ratio"])
    if use_res:
        y = layers.Add()([x, y])
    return layers.ReLU()(y)


def build(n_features, n_classes, cfg, use_se=True, use_res=True):
    p = cfg["proposed"]
    inp = layers.Input((n_features,), name="features")                    # (B, 121)
    x = layers.Dense(p["width"])(inp)                                     # (B, 128)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    for _ in range(p["blocks"]):                                          # (B, 128) each
        x = block(x, p["width"], p, use_se, use_res)
    x = layers.Dense(64, activation="relu")(x)                            # (B, 64)
    x = layers.Dropout(p["dropout"])(x)
    out = layers.Dense(n_classes, activation="softmax")(x)                # (B, 5)
    return models.Model(inp, out, name="se_resmlp_ids")
