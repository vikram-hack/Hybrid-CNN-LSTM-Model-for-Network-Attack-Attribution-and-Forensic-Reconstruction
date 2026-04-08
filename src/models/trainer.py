"""
Model Training Pipeline with callbacks and history tracking.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import os
import json
import time


class StreamlitProgressCallback(keras.callbacks.Callback):
    """Custom Keras callback that writes training progress to a shared dict."""

    def __init__(self, progress_store: dict, total_epochs: int):
        super().__init__()
        self.progress_store = progress_store
        self.total_epochs = total_epochs
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()
        self.progress_store["status"] = "training"
        self.progress_store["epoch"] = 0
        self.progress_store["history"] = {
            "loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []
        }

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.progress_store["epoch"] = epoch + 1
        self.progress_store["progress"] = (epoch + 1) / self.total_epochs
        self.progress_store["elapsed"] = time.time() - self.start_time

        for key in ["loss", "accuracy", "val_loss", "val_accuracy"]:
            if key in logs:
                self.progress_store["history"][key].append(float(logs[key]))

        self.progress_store["current_metrics"] = {
            "loss": float(logs.get("loss", 0)),
            "accuracy": float(logs.get("accuracy", 0)),
            "val_loss": float(logs.get("val_loss", 0)),
            "val_accuracy": float(logs.get("val_accuracy", 0)),
        }

    def on_train_end(self, logs=None):
        self.progress_store["status"] = "completed"


def train_model(
    model,
    X_train, y_train,
    X_val, y_val,
    epochs=30,
    batch_size=256,
    progress_store=None,
    model_save_path="models/cnn_lstm_model.keras",
    class_weight=None,
):
    """
    Train the model with callbacks.

    Parameters
    ----------
    progress_store : dict  - Shared dict for real-time progress updates (Streamlit)
    """
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=0
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=model_save_path, monitor="val_accuracy",
            save_best_only=True, verbose=0
        ),
    ]

    if progress_store is not None:
        callbacks.append(StreamlitProgressCallback(progress_store, epochs))

    # Compute class weights if not provided
    if class_weight is None:
        classes, counts = np.unique(y_train, return_counts=True)
        total = len(y_train)
        class_weight = {int(c): total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0,
    )

    return history


def save_training_history(history, path="models/training_history.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hist_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(path, "w") as f:
        json.dump(hist_dict, f, indent=2)


def load_training_history(path="models/training_history.json"):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
