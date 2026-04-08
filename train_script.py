"""
Standalone CNN-LSTM Training Script
====================================
Run this from the terminal inside the project root:

    python train_script.py --samples 30000 --epochs 25 --batch_size 256 \
                           --lr 0.001 --seq_len 10 \
                           --conv_filters 64 128 --lstm1 128 --lstm2 64 \
                           --dropout 0.3

Progress is written to  models/train_progress.json  in real-time so that
the Streamlit UI can poll it for live updates without running TF in the same
process.
"""

import argparse
import json
import os
import sys
import time
import numpy as np

# ── Make sure project root is on the path ─────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

PROGRESS_FILE = os.path.join(ROOT, "models", "train_progress.json")
HISTORY_FILE  = os.path.join(ROOT, "models", "training_history.json")
MODEL_FILE    = os.path.join(ROOT, "models", "cnn_lstm_model.keras")
EVAL_FILE     = os.path.join(ROOT, "models", "eval_metrics.json")

os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)


# ── Argparse ──────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="Train CNN-LSTM IDS model")
    p.add_argument("--samples",      type=int,   default=30000)
    p.add_argument("--epochs",       type=int,   default=25)
    p.add_argument("--batch_size",   type=int,   default=256)
    p.add_argument("--lr",           type=float, default=0.001)
    p.add_argument("--seq_len",      type=int,   default=10)
    p.add_argument("--conv_filters", type=int,   nargs="+", default=[64, 128])
    p.add_argument("--lstm1",        type=int,   default=128)
    p.add_argument("--lstm2",        type=int,   default=64)
    p.add_argument("--dropout",      type=float, default=0.3)
    return p.parse_args()


# ── Progress helpers ──────────────────────────────────────────────────────────
def write_progress(data: dict):
    tmp = PROGRESS_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f)
    os.replace(tmp, PROGRESS_FILE)


def set_status(msg: str, **extra):
    data = {"status": msg, "ts": time.time(), **extra}
    write_progress(data)
    print(f"[{msg}]", {k: v for k, v in extra.items() if k not in ("history", "current_metrics")})


# ── Keras callback ─────────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras


class JSONProgressCallback(keras.callbacks.Callback):
    def __init__(self, total_epochs: int):
        super().__init__()
        self.total_epochs = total_epochs
        self.history = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
        self.start_time = None

    def on_train_begin(self, logs=None):
        self.start_time = time.time()
        write_progress({"status": "training", "epoch": 0, "progress": 0.0,
                        "history": self.history, "current_metrics": {}, "ts": time.time()})

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        ep = epoch + 1
        for key in ["loss", "accuracy", "val_loss", "val_accuracy"]:
            if key in logs:
                self.history[key].append(float(logs[key]))

        cm = {k: float(logs.get(k, 0)) for k in ["loss", "accuracy", "val_loss", "val_accuracy"]}
        prog = ep / self.total_epochs
        elapsed = time.time() - self.start_time
        eta = (elapsed / ep) * (self.total_epochs - ep) if ep > 0 else 0

        write_progress({
            "status": "training",
            "epoch": ep,
            "progress": prog,
            "history": self.history,
            "current_metrics": cm,
            "elapsed": elapsed,
            "eta": eta,
            "ts": time.time(),
        })
        print(f"  Epoch {ep}/{self.total_epochs} — loss={cm['loss']:.4f}  acc={cm['accuracy']*100:.2f}%  "
              f"val_loss={cm['val_loss']:.4f}  val_acc={cm['val_accuracy']*100:.2f}%")

    def on_train_end(self, logs=None):
        pass   # final write done after evaluation


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    conv_filters = args.conv_filters[:2] if len(args.conv_filters) >= 2 else [64, 128]

    print("=" * 60)
    print("  CyberSentinel — CNN-LSTM Training Script")
    print("=" * 60)
    print(f"  Samples      : {args.samples:,}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Seq length   : {args.seq_len}")
    print(f"  Conv filters : {conv_filters}")
    print(f"  LSTM units   : [{args.lstm1}, {args.lstm2}]")
    print(f"  Dropout      : {args.dropout}")
    print("=" * 60)

    # ── 1. Data generation ────────────────────────────────────────────────────
    write_progress({"status": "generating_data", "ts": time.time()})
    print("\n[1/4] Generating synthetic dataset …")
    from src.data.generator import generate_synthetic_dataset
    df_full = generate_synthetic_dataset(n_samples=args.samples + 5000)
    df_train_data = df_full.sample(args.samples, random_state=42)
    print(f"  Dataset shape: {df_train_data.shape}")

    # ── 2. Preprocessing ──────────────────────────────────────────────────────
    write_progress({"status": "preprocessing", "ts": time.time()})
    print("\n[2/4] Preprocessing & building sequences …")
    from src.data.preprocessor import NetworkTrafficPreprocessor
    preprocessor = NetworkTrafficPreprocessor(sequence_length=args.seq_len)
    X_seq, y_seq = preprocessor.fit_transform(df_train_data)
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.train_val_test_split(X_seq, y_seq)
    print(f"  Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")

    # ── 3. Build model ────────────────────────────────────────────────────────
    write_progress({"status": "building_model", "ts": time.time()})
    print("\n[3/4] Building CNN-LSTM model …")
    from src.models.cnn_lstm import build_cnn_lstm_model, count_parameters
    model = build_cnn_lstm_model(
        input_shape=(X_train.shape[1], X_train.shape[2]),
        n_classes=8,
        conv_filters=tuple(conv_filters),
        lstm_units=(args.lstm1, args.lstm2),
        dropout_rate=args.dropout,
        learning_rate=args.lr,
    )
    params = count_parameters(model)
    print(f"  Parameters: {params['total']:,}")

    # ── 4. Train ──────────────────────────────────────────────────────────────
    print("\n[4/4] Training …")
    progress_cb = JSONProgressCallback(total_epochs=args.epochs)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=0
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_FILE, monitor="val_accuracy",
            save_best_only=True, verbose=0
        ),
        progress_cb,
    ]

    # Class weights
    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    class_weight = {int(c): total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        class_weight=class_weight,
        verbose=0,
    )
    print("\n  Training complete!")

    # ── 5. Evaluate ───────────────────────────────────────────────────────────
    print("  Running evaluation …")
    from src.models.evaluator import evaluate_model
    eval_metrics = evaluate_model(model, X_test, y_test)

    # Serialise eval metrics (skip non-JSON-serialisable objects)
    eval_out = {
        "accuracy":  float(eval_metrics["accuracy"]),
        "precision": float(eval_metrics["precision"]),
        "recall":    float(eval_metrics["recall"]),
        "f1_score":  float(eval_metrics["f1_score"]),
        "mcc":       float(eval_metrics["mcc"]),
        "auc_roc":   float(eval_metrics["auc_roc"]) if eval_metrics["auc_roc"] is not None else None,
        "confusion_matrix": eval_metrics["confusion_matrix"].tolist(),
        "class_names": eval_metrics["class_names"],
        "per_class_metrics": eval_metrics["per_class_metrics"].to_dict(orient="records"),
    }
    with open(EVAL_FILE, "w") as f:
        json.dump(eval_out, f, indent=2)

    # Save training history
    with open(HISTORY_FILE, "w") as f:
        json.dump(progress_cb.history, f, indent=2)

    # Final progress update
    write_progress({
        "status": "completed",
        "epoch": progress_cb.total_epochs,
        "progress": 1.0,
        "history": progress_cb.history,
        "current_metrics": {},
        "eval_metrics": eval_out,
        "ts": time.time(),
    })

    print(f"\n  Accuracy : {eval_out['accuracy']*100:.2f}%")
    print(f"  F1-Score : {eval_out['f1_score']*100:.2f}%")
    print(f"\n  Model saved  → {MODEL_FILE}")
    print(f"  Eval saved   → {EVAL_FILE}")
    print(f"  History saved→ {HISTORY_FILE}")
    print("\n  ✅ Done!")


if __name__ == "__main__":
    main()
