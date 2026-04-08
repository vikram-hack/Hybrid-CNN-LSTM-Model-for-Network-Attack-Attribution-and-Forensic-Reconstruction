"""
Page 3 — 🧠 Model Training
Train the Hybrid CNN-LSTM model in the TERMINAL (train_script.py),
and monitor live progress here via a shared JSON progress file.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
import os
import sys
import subprocess
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models.evaluator import get_baseline_comparison
from src.utils.helpers import (
    make_training_curves, make_confusion_matrix_chart,
    make_per_class_bar, CHART_LAYOUT
)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT          = os.path.join(os.path.dirname(__file__), "..")
PROGRESS_FILE = os.path.join(ROOT, "models", "train_progress.json")
HISTORY_FILE  = os.path.join(ROOT, "models", "training_history.json")
EVAL_FILE     = os.path.join(ROOT, "models", "eval_metrics.json")
TRAIN_SCRIPT  = os.path.join(ROOT, "train_script.py")

st.set_page_config(page_title="Model Training — CyberSentinel", page_icon="🧠", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;background:#0f172a!important;color:#f1f5f9!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMetric"]{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;}
[data-testid="stMetricValue"]{color:#f1f5f9!important;font-weight:700!important;}
[data-testid="stMetricLabel"]{color:#94a3b8!important;}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
[data-testid="stExpander"]{background:#1e293b;border:1px solid #334155;border-radius:10px;}
.terminal-box{background:#0f172a;border:1px solid #6366f1;border-radius:10px;padding:16px 20px;
              font-family:'JetBrains Mono',monospace;font-size:13px;color:#22c55e;line-height:1.8;}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;gap:16px;margin-bottom:24px;">
  <div style="font-size:36px;">🧠</div>
  <div>
    <h1 style="margin:0;font-size:28px;font-weight:800;color:#f1f5f9;">Model Training</h1>
    <p style="margin:0;color:#94a3b8;font-size:14px;">Configure hyperparameters → copy the command → run in your terminal → watch live progress here</p>
  </div>
</div>""", unsafe_allow_html=True)

# ── Sidebar: Hyperparameters ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Hyperparameters")
    n_samples       = st.slider("Training Samples",    5000, 50000, 30000, step=5000)
    epochs          = st.slider("Max Epochs",          5, 50, 25, step=5)
    batch_size      = st.select_slider("Batch Size",   [64,128,256,512], value=256)
    learning_rate   = st.select_slider("Learning Rate", [0.0001,0.0005,0.001,0.005], value=0.001)
    sequence_length = st.slider("Sequence Length",     5, 20, 10, step=5)
    conv_filters    = st.multiselect("Conv Filters",   [32,64,128,256], default=[64,128])
    lstm_units_1    = st.slider("LSTM Units (layer 1)",32, 256, 128, step=32)
    lstm_units_2    = st.slider("LSTM Units (layer 2)",16, 128, 64, step=16)
    dropout_rate    = st.slider("Dropout Rate",        0.1, 0.5, 0.3, step=0.05)

    if len(conv_filters) < 2:
        conv_filters = [64, 128]

# ── Helper: read progress JSON safely ──────────────────────────────────────────
def read_progress() -> dict:
    try:
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def read_eval() -> dict:
    try:
        if os.path.exists(EVAL_FILE):
            with open(EVAL_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return {}

def read_history() -> dict:
    try:
        if os.path.exists(HISTORY_FILE):
            with open(HISTORY_FILE) as f:
                return json.load(f)
    except Exception:
        pass
    return {}

# ── Build CLI command string ────────────────────────────────────────────────────
cf_str = " ".join(str(f) for f in conv_filters[:2])
cmd = (
    f"python train_script.py "
    f"--samples {n_samples} "
    f"--epochs {epochs} "
    f"--batch_size {batch_size} "
    f"--lr {learning_rate} "
    f"--seq_len {sequence_length} "
    f"--conv_filters {cf_str} "
    f"--lstm1 {lstm_units_1} "
    f"--lstm2 {lstm_units_2} "
    f"--dropout {dropout_rate:.2f}"
)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🚀 Train Model", "📈 Training Curves", "📊 Evaluation", "📋 Model Comparison"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1: Train Model
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns([2, 1], gap="medium")

    with col1:
        st.markdown("#### Model Architecture")
        arch_html = f"""
        <div style="background:#1e293b;border:1px solid #334155;border-radius:10px;padding:20px;font-family:'JetBrains Mono',monospace;font-size:13px;color:#94a3b8;line-height:1.8;">
          <div style="color:#6366f1;font-weight:700;">Input Layer</div>
          <div>  → Shape: (batch, <span style="color:#22c55e">{sequence_length}</span> timesteps, <span style="color:#22c55e">41</span> features)</div>
          <div style="color:#6366f1;font-weight:700;margin-top:8px;">CNN Block 1</div>
          <div>  → Conv1D(<span style="color:#f59e0b">{conv_filters[0]}</span> filters, kernel=3, ReLU)</div>
          <div>  → BatchNormalization + MaxPooling1D</div>
          <div style="color:#6366f1;font-weight:700;margin-top:8px;">CNN Block 2</div>
          <div>  → Conv1D(<span style="color:#f59e0b">{conv_filters[1]}</span> filters, kernel=3, ReLU)</div>
          <div>  → BatchNormalization + MaxPooling1D</div>
          <div style="color:#6366f1;font-weight:700;margin-top:8px;">LSTM Block</div>
          <div>  → LSTM(<span style="color:#f59e0b">{lstm_units_1}</span>, return_sequences=True) + Dropout({dropout_rate})</div>
          <div>  → LSTM(<span style="color:#f59e0b">{lstm_units_2}</span>) + Dropout({dropout_rate})</div>
          <div style="color:#6366f1;font-weight:700;margin-top:8px;">Output Head</div>
          <div>  → Dense(64, ReLU) + Dropout</div>
          <div>  → Dense(<span style="color:#22c55e">8</span>, Softmax) → Attack Classification</div>
          <div style="margin-top:12px;color:#475569;">Optimizer: Adam | LR: {learning_rate} | Loss: Sparse Categorical CE</div>
        </div>
        """
        st.markdown(arch_html, unsafe_allow_html=True)

    with col2:
        st.markdown("#### Training Config")
        for k, v in [("Samples", f"{n_samples:,}"), ("Epochs", epochs),
                     ("Batch Size", batch_size), ("Seq Length", sequence_length),
                     ("Dropout", dropout_rate), ("Classes", 8)]:
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;padding:8px 12px;
                        border-bottom:1px solid #334155;">
              <span style="color:#94a3b8;font-size:13px;">{k}</span>
              <span style="color:#f1f5f9;font-weight:600;font-size:13px;">{v}</span>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # ── Step 1: Copy command ────────────────────────────────────────────────────
    st.markdown("#### 🖥️ Step 1: Run this command in your terminal")
    st.markdown("""
    <div style="background:#0f172a;border:1px solid #6366f1;border-radius:10px;padding:16px 20px;margin-bottom:4px;">
      <span style="color:#94a3b8;font-size:11px;letter-spacing:1px;">TERMINAL COMMAND</span>
    </div>
    """, unsafe_allow_html=True)
    st.code(cmd, language="bash")
    st.caption("💡 Open a **new** terminal in the project folder and paste the command above. Training progress will appear below automatically.")

    st.divider()

    # ── Step 2: Live monitoring ─────────────────────────────────────────────────
    st.markdown("#### 📡 Step 2: Monitor Live Training Progress")

    prog_data = read_progress()
    status    = prog_data.get("status", "idle")

    # Refresh button
    col_refresh, col_reset = st.columns([1, 5])
    with col_refresh:
        auto_refresh = st.toggle("Auto-refresh (2 s)", value=False, key="auto_refresh")
    with col_reset:
        if st.button("🔄 Manual Refresh", key="manual_refresh"):
            st.rerun()

    if auto_refresh:
        time.sleep(2)
        st.rerun()

    # Status banner
    STATUS_COLORS = {
        "idle":           ("#334155", "#94a3b8",  "⏳ Waiting — run the command in your terminal to start training"),
        "generating_data":("#1e3a5f", "#60a5fa",  "📦 Generating synthetic dataset…"),
        "preprocessing":  ("#1e3a5f", "#60a5fa",  "⚙️ Preprocessing & building sequences…"),
        "building_model": ("#1e3a5f", "#60a5fa",  "🏗️ Building CNN-LSTM model…"),
        "training":       ("#1a2e1a", "#22c55e",  "🔄 Training in progress…"),
        "completed":      ("#0f2d1a", "#4ade80",  "✅ Training complete!"),
        "error":          ("#2d0f0f", "#f87171",  "❌ Error during training"),
    }

    bg, fg, label = STATUS_COLORS.get(status, STATUS_COLORS["idle"])
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {fg};border-radius:10px;
                padding:14px 20px;margin-bottom:16px;display:flex;align-items:center;gap:12px;">
      <span style="color:{fg};font-size:15px;font-weight:600;">{label}</span>
    </div>
    """, unsafe_allow_html=True)

    # Progress bar + metrics
    if status in ("training", "completed"):
        prog  = prog_data.get("progress", 0.0)
        ep    = prog_data.get("epoch", 0)
        hist  = prog_data.get("history", {})
        cm    = prog_data.get("current_metrics", {})

        st.progress(min(float(prog), 1.0), text=f"Epoch {ep} / {epochs}")

        if cm:
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1: st.metric("Train Loss",  f"{cm.get('loss',0):.4f}")
            with mc2: st.metric("Train Acc",   f"{cm.get('accuracy',0)*100:.2f}%")
            with mc3: st.metric("Val Loss",    f"{cm.get('val_loss',0):.4f}")
            with mc4: st.metric("Val Acc",     f"{cm.get('val_accuracy',0)*100:.2f}%")

        if len(hist.get("loss", [])) > 1:
            fig_live = make_training_curves(hist)
            st.plotly_chart(fig_live, use_container_width=True, key="live_curve")

    # If just completed — load results into session state
    if status == "completed" and not st.session_state.get("model_trained"):
        eval_from_file = prog_data.get("eval_metrics") or read_eval()
        hist_from_file = prog_data.get("history") or read_history()
        if eval_from_file:
            # Restore numpy arrays for charts
            import numpy as _np
            import pandas as _pd
            eval_from_file["confusion_matrix"] = _np.array(eval_from_file["confusion_matrix"])
            eval_from_file["per_class_metrics"] = _pd.DataFrame(eval_from_file.get("per_class_metrics", []))
            st.session_state["eval_metrics"]      = eval_from_file
            st.session_state["training_history"]  = hist_from_file
            st.session_state["model_trained"]     = True
            st.success("✅ Results loaded — check the Evaluation tab!")

    if status == "completed" and st.session_state.get("model_trained"):
        st.success("✅ Model trained successfully. See **Evaluation** and **Training Curves** tabs for results.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2: Training Curves
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    hist = st.session_state.get("training_history") or read_history()
    if hist and len(hist.get("loss", [])) > 0:
        st.plotly_chart(make_training_curves(hist), use_container_width=True, key="hist_curves")
        col1, col2 = st.columns(2)
        with col1:
            if "val_loss" in hist:
                best_epoch = int(np.argmin(hist["val_loss"])) + 1
                st.metric("Best Val Loss Epoch", best_epoch)
        with col2:
            if "val_accuracy" in hist:
                best_acc = max(hist["val_accuracy"])
                st.metric("Best Val Accuracy", f"{best_acc*100:.2f}%")
    else:
        st.info("⏳ Train the model first to see training curves.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3: Evaluation
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    m = st.session_state.get("eval_metrics")
    if not m:
        # Try loading from file
        raw = read_eval()
        if raw:
            import numpy as _np2
            import pandas as _pd2
            raw["confusion_matrix"] = _np2.array(raw["confusion_matrix"])
            raw["per_class_metrics"] = _pd2.DataFrame(raw.get("per_class_metrics", []))
            m = raw
            st.session_state["eval_metrics"] = m

    if m:
        c1,c2,c3,c4,c5,c6 = st.columns(6)
        with c1: st.metric("Accuracy",  f"{m['accuracy']*100:.2f}%")
        with c2: st.metric("Precision", f"{m['precision']*100:.2f}%")
        with c3: st.metric("Recall",    f"{m['recall']*100:.2f}%")
        with c4: st.metric("F1-Score",  f"{m['f1_score']*100:.2f}%")
        with c5: st.metric("AUC-ROC",   f"{(m['auc_roc'] or 0)*100:.2f}%")
        with c6: st.metric("MCC",       f"{m['mcc']:.4f}")

        st.divider()
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            fig_cm = make_confusion_matrix_chart(m["confusion_matrix"], m["class_names"])
            st.plotly_chart(fig_cm, use_container_width=True, key="cm_chart")
        with col2:
            fig_pc = make_per_class_bar(m["per_class_metrics"])
            st.plotly_chart(fig_pc, use_container_width=True, key="per_class")

        st.markdown("#### Per-Class Detailed Report")
        st.dataframe(m["per_class_metrics"].style.format(
            {c: "{:.4f}" for c in m["per_class_metrics"].select_dtypes("number").columns}
        ), use_container_width=True)
    else:
        st.info("⏳ Train the model first to see evaluation metrics.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4: Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("#### 📊 Model Comparison — Hybrid CNN-LSTM vs Baselines")
    baseline_df = get_baseline_comparison()

    def highlight_best(df):
        styles = pd.DataFrame("", index=df.index, columns=df.columns)
        styles.iloc[0] = "background-color: rgba(99,102,241,0.2); font-weight: bold;"
        return styles

    st.dataframe(
        baseline_df.style.apply(highlight_best, axis=None).format(
            {col: "{:.4f}" for col in baseline_df.columns if col != "Model"}
        ),
        use_container_width=True, height=280,
    )

    fig_comp = go.Figure()
    metrics_to_show = ["Accuracy", "Precision", "Recall", "F1-Score"]
    colors = ["#6366f1", "#22c55e", "#f59e0b", "#ec4899"]
    for metric, color in zip(metrics_to_show, colors):
        fig_comp.add_trace(go.Bar(
            name=metric, x=baseline_df["Model"], y=baseline_df[metric],
            marker_color=color,
            text=[f"{v:.3f}" for v in baseline_df[metric]],
            textposition="outside",
        ))
    fig_comp.update_layout(
        barmode="group", height=420,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        template="plotly_dark", font=dict(family="Inter"),
        margin=dict(l=20,r=20,t=30,b=80),
        xaxis=dict(tickangle=-20),
        yaxis=dict(range=[0.7, 1.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_comp, use_container_width=True, key="comparison_bar")
