"""
Hybrid CNN–LSTM Network Attack Attribution System
Main Streamlit Application Entry Point
"""

import streamlit as st
import sys
import os

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

st.set_page_config(
    page_title="CyberSentinel — CNN-LSTM IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "**CyberSentinel** — Hybrid CNN-LSTM Network Attack Attribution & Forensic Reconstruction System",
    },
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

:root {
  --bg-primary:    #0f172a;
  --bg-secondary:  #1e293b;
  --bg-card:       #1e293b;
  --border:        #334155;
  --accent:        #6366f1;
  --accent-light:  #818cf8;
  --success:       #22c55e;
  --warning:       #f59e0b;
  --danger:        #ef4444;
  --text-primary:  #f1f5f9;
  --text-muted:    #94a3b8;
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif !important;
  background-color: var(--bg-primary) !important;
  color: var(--text-primary) !important;
}

/* Hide Streamlit default elements */
#MainMenu, footer { visibility: hidden; }
.stDeployButton { display: none; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: var(--bg-secondary) !important;
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown { color: var(--text-muted) !important; }

/* Sidebar nav links */
[data-testid="stSidebarNavLink"] {
  border-radius: 8px;
  transition: all 0.2s ease;
}
[data-testid="stSidebarNavLink"]:hover {
  background: rgba(99,102,241,0.15) !important;
}
[data-testid="stSidebarNavLink"][aria-selected="true"] {
  background: rgba(99,102,241,0.25) !important;
  border-left: 3px solid var(--accent);
}

/* Metric cards */
[data-testid="stMetric"] {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px;
  transition: border-color 0.2s;
}
[data-testid="stMetric"]:hover { border-color: var(--accent); }
[data-testid="stMetricValue"]  { color: var(--text-primary) !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"]  { color: var(--text-muted) !important; }

/* Buttons */
.stButton > button {
  background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  transition: all 0.2s ease !important;
  box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important;
}
.stButton > button:hover {
  transform: translateY(-1px) !important;
  box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
}

/* Download button */
.stDownloadButton > button {
  background: linear-gradient(135deg, #059669, #10b981) !important;
  color: white !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 15px rgba(16,185,129,0.3) !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
  border-radius: 8px;
  border: 1px solid var(--border);
}

/* Progress bar */
.stProgress > div > div {
  background: linear-gradient(90deg, #6366f1, #8b5cf6) !important;
}

/* Select boxes, inputs */
.stSelectbox select,
.stTextInput input,
.stNumberInput input {
  background: var(--bg-secondary) !important;
  border-color: var(--border) !important;
  color: var(--text-primary) !important;
  border-radius: 8px !important;
}

/* Expanders */
[data-testid="stExpander"] {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px;
}

/* Tabs */
[data-testid="stTabs"] button[role="tab"] {
  color: var(--text-muted) !important;
  font-weight: 500;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
  color: var(--accent-light) !important;
  border-bottom-color: var(--accent) !important;
}

/* Alerts */
.stAlert { border-radius: 10px !important; }

/* Custom card class */
.cyber-card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 20px;
  margin-bottom: 16px;
  transition: border-color 0.2s, box-shadow 0.2s;
}
.cyber-card:hover {
  border-color: var(--accent);
  box-shadow: 0 0 20px rgba(99,102,241,0.1);
}

.threat-badge {
  display: inline-block;
  padding: 3px 10px;
  border-radius: 20px;
  font-size: 12px;
  font-weight: 600;
}
.badge-critical { background: rgba(239,68,68,0.2); color: #ef4444; }
.badge-high     { background: rgba(249,115,22,0.2); color: #f97316; }
.badge-medium   { background: rgba(234,179,8,0.2);  color: #eab308; }
.badge-low      { background: rgba(34,197,94,0.2);  color: #22c55e; }

.mono { font-family: 'JetBrains Mono', monospace; font-size: 13px; }

/* Pulse animation */
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 5px rgba(99,102,241,0.3); }
    50%       { box-shadow: 0 0 20px rgba(99,102,241,0.7); }
}
.pulse { animation: pulse-glow 2s infinite; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar branding ────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 20px 0 10px;">
      <div style="font-size:48px;">🛡️</div>
      <div style="font-size:20px; font-weight:700; color:#f1f5f9; letter-spacing:1px;">CyberSentinel</div>
      <div style="font-size:11px; color:#6366f1; font-weight:600; letter-spacing:2px;">CNN-LSTM IDS PLATFORM</div>
    </div>
    <hr style="border-color:#334155; margin: 10px 0 20px;">
    """, unsafe_allow_html=True)

    # Model status indicator
    model_trained = st.session_state.get("model_trained", False)
    status_color = "#22c55e" if model_trained else "#f59e0b"
    status_text  = "Model Ready" if model_trained else "Model Not Trained"
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:8px; padding:8px 12px;
                background:rgba(0,0,0,0.3); border-radius:8px; border:1px solid #334155; margin-bottom:16px;">
      <div style="width:10px;height:10px;border-radius:50%;background:{status_color};
                  box-shadow:0 0 6px {status_color};"></div>
      <span style="font-size:13px; color:{status_color}; font-weight:600;">{status_text}</span>
    </div>
    """, unsafe_allow_html=True)

    if model_trained and "eval_metrics" in st.session_state:
        m = st.session_state["eval_metrics"]
        acc = m.get("accuracy", 0)
        st.markdown(f"""
        <div style="padding:8px 12px; background:rgba(99,102,241,0.1); border-radius:8px;
                    border:1px solid rgba(99,102,241,0.3); margin-bottom:16px;">
          <div style="font-size:11px; color:#94a3b8;">Live Accuracy</div>
          <div style="font-size:22px; font-weight:700; color:#6366f1;">{acc*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:20px;">
      <div style="font-size:10px; color:#475569; font-weight:600; letter-spacing:1px; margin-bottom:8px;">NAVIGATION</div>
    </div>
    """, unsafe_allow_html=True)

# ── Landing page ────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 60px 20px 40px;">
  <div style="font-size:72px; margin-bottom:16px;">🛡️</div>
  <h1 style="font-size:42px; font-weight:800; background:linear-gradient(135deg,#6366f1,#a78bfa,#22d3ee);
             -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:8px;">
    CyberSentinel
  </h1>
  <p style="font-size:18px; color:#94a3b8; max-width:600px; margin:0 auto 32px;">
    Hybrid CNN–LSTM Network Attack Attribution & Forensic Reconstruction System
  </p>
  <div style="display:flex; gap:16px; justify-content:center; flex-wrap:wrap; margin-bottom:40px;">
    <span style="background:rgba(99,102,241,0.2); color:#818cf8; padding:6px 16px; border-radius:20px; font-size:13px; font-weight:600;">
      🧠 Deep Learning
    </span>
    <span style="background:rgba(34,197,94,0.2); color:#86efac; padding:6px 16px; border-radius:20px; font-size:13px; font-weight:600;">
      ⚡ Real-Time Detection
    </span>
    <span style="background:rgba(245,158,11,0.2); color:#fcd34d; padding:6px 16px; border-radius:20px; font-size:13px; font-weight:600;">
      🔬 Forensic Analysis
    </span>
    <span style="background:rgba(239,68,68,0.2); color:#fca5a5; padding:6px 16px; border-radius:20px; font-size:13px; font-weight:600;">
      🎯 Attack Attribution
    </span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Feature cards ───────────────────────────────────────────────────────────────
cols = st.columns(3, gap="medium")
features = [
    ("📊", "Dashboard",        "Real-time monitoring with live threat metrics, attack distribution charts, and system health indicators."),
    ("🗂️", "Data Explorer",    "Explore the synthetic network traffic dataset with feature analysis, PCA clustering, and statistical insights."),
    ("🧠", "Model Training",   "Configure and train the Hybrid CNN-LSTM model with live progress tracking and performance comparison."),
    ("🔍", "Live Detection",   "Upload traffic logs or stream synthetic data for real-time attack classification with confidence scores."),
    ("🔬", "Forensic Analysis","Reconstruct attack timelines with MITRE ATT&CK kill chain mapping and propagation graph visualization."),
    ("📄", "Attribution Report","Identify attack sources, map to threat actors, and generate comprehensive PDF forensic reports."),
]
for i, (icon, title, desc) in enumerate(features):
    with cols[i % 3]:
        st.markdown(f"""
        <div class="cyber-card" style="text-align:center; min-height:180px;">
          <div style="font-size:36px; margin-bottom:12px;">{icon}</div>
          <div style="font-size:16px; font-weight:700; color:#f1f5f9; margin-bottom:8px;">{title}</div>
          <div style="font-size:13px; color:#94a3b8; line-height:1.5;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

# ── Quick start banner ──────────────────────────────────────────────────────────
st.markdown("""
<div style="background:linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.15));
            border:1px solid rgba(99,102,241,0.3); border-radius:12px; padding:24px; margin-top:32px; text-align:center;">
  <div style="font-size:16px; font-weight:700; color:#818cf8; margin-bottom:8px;">🚀 Quick Start</div>
  <div style="font-size:14px; color:#94a3b8;">
    Navigate to <strong style="color:#f1f5f9;">🧠 Model Training</strong> to train the CNN-LSTM model, 
    then explore <strong style="color:#f1f5f9;">🔍 Live Detection</strong> and 
    <strong style="color:#f1f5f9;">🔬 Forensic Analysis</strong> for full threat investigation.
  </div>
</div>

<div style="text-align:center; margin-top:40px; color:#475569; font-size:12px;">
  Powered by TensorFlow · Streamlit · MITRE ATT&CK Framework · NSL-KDD Inspired Dataset
</div>
""", unsafe_allow_html=True)
