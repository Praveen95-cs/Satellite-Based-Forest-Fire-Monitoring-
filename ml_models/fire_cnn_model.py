from __future__ import annotations

"""
CNN-based satellite fire detection model.

This module defines a lightweight convolutional neural network using TensorFlow
and utilities for:
  - image preprocessing
  - fire probability prediction
  - Grad-CAM heatmap generation for interpretability

The intent is to serve as a research scaffold; you can plug in your own
training pipeline and dataset of satellite image chips labeled with fire/no-fire.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras import layers
from tensorflow.keras.models import load_model


DEFAULT_INPUT_SHAPE = (128, 128, 3)


def build_fire_cnn(input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE) -> Model:
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same", name="last_conv")(x)
    x = layers.MaxPool2D()(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="fire_probability")(x)

    model = Model(inputs=inputs, outputs=outputs, name="fire_cnn")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def preprocess_image(img_bgr: np.ndarray, target_size: Tuple[int, int] = (128, 128)) -> np.ndarray:
    """
    Resize and normalize a BGR image into a float32 tensor in [0,1].
    """
    img_resized = cv2.resize(img_bgr, target_size, interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_norm = img_rgb.astype("float32") / 255.0
    return np.expand_dims(img_norm, axis=0)  # (1, H, W, 3)


def predict_fire_probability(model: Model, img_tensor: np.ndarray) -> float:
    """
    Predict fire probability for a preprocessed image tensor of shape (1,H,W,3).
    """
    prob = model.predict(img_tensor, verbose=0)[0][0]
    return float(prob)


def grad_cam(
    model: Model,
    img_tensor: np.ndarray,
    conv_layer_name: str = "last_conv",
) -> np.ndarray:
    """
    Compute a Grad-CAM heatmap for the positive class (fire).

    Returns a 2D heatmap in [0,1] with the same spatial resolution as the
    specified convolutional layer.
    """
    grad_model = Model(
        inputs=model.inputs, outputs=[model.get_layer(conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) > 0:
        heatmap /= np.max(heatmap)
    return heatmap.numpy()


def overlay_heatmap_on_image(
    original_bgr: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on top of an original BGR image.
    """
    heatmap_resized = cv2.resize(heatmap, (original_bgr.shape[1], original_bgr.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(heatmap_color, alpha, original_bgr, 1 - alpha, 0)
    return overlay


@dataclass
class FireCNNArtifacts:
    model: Model

    @classmethod
    def load(cls, path: Path) -> "FireCNNArtifacts":
        model = load_model(path)
        return cls(model=model)


__all__ = [
    "build_fire_cnn",
    "preprocess_image",
    "predict_fire_probability",
    "grad_cam",
    "overlay_heatmap_on_image",
    "FireCNNArtifacts",
]

