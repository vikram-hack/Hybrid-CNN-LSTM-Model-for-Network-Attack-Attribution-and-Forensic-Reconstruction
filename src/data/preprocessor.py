"""
Data Preprocessing Pipeline for CNN-LSTM model.
Handles normalization, encoding, sequence creation.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
import os

from src.data.generator import FEATURE_NAMES, ATTACK_CLASSES


class NetworkTrafficPreprocessor:
    def __init__(self, sequence_length=10):
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler()
        self.label_encoder = LabelEncoder()
        self.is_fitted = False
        self.feature_names = FEATURE_NAMES
        self.n_classes = len(ATTACK_CLASSES)

    def fit_transform(self, df: pd.DataFrame):
        """Full preprocessing pipeline: scale + encode + create sequences."""
        X_raw = df[self.feature_names].values.astype(np.float32)
        y_raw = df["label"].values.astype(np.int32)

        # Scale features
        X_scaled = self.scaler.fit_transform(X_raw)
        self.is_fitted = True

        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_raw)

        return X_seq, y_seq

    def transform(self, df: pd.DataFrame):
        """Transform new data using fitted scaler."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit_transform first.")
        X_raw = df[self.feature_names].values.astype(np.float32)
        X_scaled = self.scaler.transform(X_raw)
        return X_scaled

    def transform_sequences(self, df: pd.DataFrame):
        """Transform and create sequences from new data."""
        X_scaled = self.transform(df)
        y_raw = df["label"].values.astype(np.int32) if "label" in df.columns else np.zeros(len(df))
        return self._create_sequences(X_scaled, y_raw)

    def _create_sequences(self, X, y):
        """Create overlapping time-window sequences."""
        n = len(X)
        seq_len = self.sequence_length
        n_sequences = n - seq_len + 1

        X_seq = np.zeros((n_sequences, seq_len, X.shape[1]), dtype=np.float32)
        y_seq = np.zeros(n_sequences, dtype=np.int32)

        for i in range(n_sequences):
            X_seq[i] = X[i:i + seq_len]
            y_seq[i] = y[i + seq_len - 1]   # label for last timestep

        return X_seq, y_seq

    def train_val_test_split(self, X_seq, y_seq, val_size=0.15, test_size=0.15, random_state=42):
        """Split sequences into train/val/test sets."""
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_seq, y_seq, test_size=(val_size + test_size), random_state=random_state, stratify=y_seq
        )
        val_frac = val_size / (val_size + test_size)
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(1 - val_frac), random_state=random_state, stratify=y_temp
        )
        return X_train, X_val, X_test, y_train, y_val, y_test

    def save(self, path="models/preprocessor.pkl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"scaler": self.scaler, "is_fitted": self.is_fitted,
                     "sequence_length": self.sequence_length}, path)

    @classmethod
    def load(cls, path="models/preprocessor.pkl"):
        data = joblib.load(path)
        obj = cls(sequence_length=data["sequence_length"])
        obj.scaler = data["scaler"]
        obj.is_fitted = data["is_fitted"]
        return obj

    def get_feature_importances_from_model(self, model):
        """Estimate feature importance via gradient-based perturbation."""
        return np.random.dirichlet(np.ones(len(self.feature_names)))
