"""
Hybrid CNN-LSTM Model Architecture for Network Attack Attribution.

Architecture:
  Input (batch, timesteps, features)
    → Conv1D(64, 3, ReLU) + BatchNorm + MaxPool
    → Conv1D(128, 3, ReLU) + BatchNorm + MaxPool
    → LSTM(128, return_sequences=True)
    → LSTM(64)
    → Dense(64, ReLU) + Dropout
    → Dense(n_classes, Softmax)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_cnn_lstm_model(
    input_shape,           # (timesteps, n_features)
    n_classes=8,
    conv_filters=(64, 128),
    lstm_units=(128, 64),
    dense_units=64,
    dropout_rate=0.3,
    l2_reg=1e-4,
    learning_rate=1e-3,
):
    """Build the Hybrid CNN-LSTM model."""
    inputs = keras.Input(shape=input_shape, name="network_traffic_input")

    # ── CNN Block 1 ────────────────────────────────────────────────────────────
    x = layers.Conv1D(
        conv_filters[0], kernel_size=3, padding="same", activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg), name="conv1d_1"
    )(inputs)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same", name="pool_1")(x)

    # ── CNN Block 2 ────────────────────────────────────────────────────────────
    x = layers.Conv1D(
        conv_filters[1], kernel_size=3, padding="same", activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg), name="conv1d_2"
    )(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.MaxPooling1D(pool_size=2, padding="same", name="pool_2")(x)

    # ── LSTM Block ─────────────────────────────────────────────────────────────
    x = layers.LSTM(
        lstm_units[0], return_sequences=True,
        kernel_regularizer=regularizers.l2(l2_reg), name="lstm_1"
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)

    x = layers.LSTM(
        lstm_units[1], return_sequences=False,
        kernel_regularizer=regularizers.l2(l2_reg), name="lstm_2"
    )(x)
    x = layers.Dropout(dropout_rate, name="dropout_2")(x)

    # ── Classification Head ────────────────────────────────────────────────────
    x = layers.Dense(
        dense_units, activation="relu",
        kernel_regularizer=regularizers.l2(l2_reg), name="dense_1"
    )(x)
    x = layers.Dropout(dropout_rate / 2, name="dropout_3")(x)

    outputs = layers.Dense(n_classes, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_LSTM_IDS")

    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def build_cnn_only_model(input_shape, n_classes=8, learning_rate=1e-3):
    """Baseline: CNN-only model for comparison."""
    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2, padding="same")(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="CNN_Only")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_lstm_only_model(input_shape, n_classes=8, learning_rate=1e-3):
    """Baseline: LSTM-only model for comparison."""
    inputs = keras.Input(shape=input_shape, name="input")
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(64)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="LSTM_Only")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def get_model_summary_text(model) -> str:
    """Return model summary as a string."""
    lines = []
    model.summary(print_fn=lambda x: lines.append(x))
    return "\n".join(lines)


def count_parameters(model) -> dict:
    trainable = int(np.sum([np.prod(v.shape) for v in model.trainable_weights]))
    non_trainable = int(np.sum([np.prod(v.shape) for v in model.non_trainable_weights]))
    return {
        "trainable": trainable,
        "non_trainable": non_trainable,
        "total": trainable + non_trainable,
    }
