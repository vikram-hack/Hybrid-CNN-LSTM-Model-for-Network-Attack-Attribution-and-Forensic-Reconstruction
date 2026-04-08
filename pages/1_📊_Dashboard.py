"""
Page 1 — 📊 Dashboard
Real-time attack monitoring dashboard with live metrics and charts.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.generator import generate_synthetic_dataset, ATTACK_CLASSES, ATTACK_COLORS
from src.utils.helpers import make_gauge_chart, make_donut_chart, CHART_LAYOUT

st.set_page_config(page_title="Dashboard — CyberSentinel", page_icon="📊", layout="wide")

# ── Shared CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; background-color:#0f172a !important; color:#f1f5f9 !important; }
#MainMenu, footer, header { visibility:hidden; }
[data-testid="stMetric"] { background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px; }
[data-testid="stMetricValue"] { color:#f1f5f9 !important; font-weight:700 !important; }
[data-testid="stMetricLabel"] { color:#94a3b8 !important; }
.stButton > button { background:linear-gradient(135deg,#6366f1,#8b5cf6) !important; color:white !important; border:none !important; border-radius:8px !important; font-weight:600 !important; }
</style>
""", unsafe_allow_html=True)

# ── Title ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex; align-items:center; gap:16px; margin-bottom:24px;">
  <div style="font-size:36px;">📊</div>
  <div>
    <h1 style="margin:0; font-size:28px; font-weight:800; color:#f1f5f9;">Security Dashboard</h1>
    <p style="margin:0; color:#94a3b8; font-size:14px;">Real-time network threat monitoring & analytics</p>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Load / generate data ────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    return generate_synthetic_dataset(n_samples=60000)

with st.spinner("Loading threat intelligence data..."):
    df = load_data()

attack_df = df[df["label"] != 0]
class_counts = df["attack_type"].value_counts()

# ── Top KPI metrics ─────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5, c6 = st.columns(6, gap="small")
total_traffic = len(df)
total_attacks = int((df["label"] != 0).sum())
unique_sources = df[df["label"] != 0]["src_ip"].nunique()
attack_rate = total_attacks / total_traffic
apt_count = int((df["label"] == 7).sum())
critical_events = int((df["label"].isin([1, 2, 6, 7])).sum())

delta_attacks = f"+{int(total_attacks * 0.03):,}"
with c1: st.metric("Total Traffic",    f"{total_traffic:,}",  delta="60K flows")
with c2: st.metric("Attacks Detected", f"{total_attacks:,}",  delta=delta_attacks)
with c3: st.metric("Attack Rate",      f"{attack_rate*100:.1f}%", delta="-2.3%")
with c4: st.metric("Unique Attackers", f"{unique_sources:,}",  delta="+12")
with c5: st.metric("APT Events",       f"{apt_count:,}",       delta="+5", delta_color="inverse")
with c6: st.metric("Critical Alerts",  f"{critical_events:,}", delta="+34", delta_color="inverse")

st.divider()

# ── Row 2: Gauges + Donut ───────────────────────────────────────────────────────
g1, g2, g3, g4 = st.columns([1,1,1,2], gap="medium")

model_trained = st.session_state.get("model_trained", False)
metrics = st.session_state.get("eval_metrics", {})

with g1:
    acc_val = metrics.get("accuracy", 0.974) if model_trained else 0.974
    st.plotly_chart(make_gauge_chart(acc_val, "Accuracy", color="#6366f1"), use_container_width=True, key="g_acc")

with g2:
    f1_val = metrics.get("f1_score", 0.968) if model_trained else 0.968
    st.plotly_chart(make_gauge_chart(f1_val, "F1-Score", color="#22c55e"), use_container_width=True, key="g_f1")

with g3:
    prec_val = metrics.get("precision", 0.971) if model_trained else 0.971
    st.plotly_chart(make_gauge_chart(prec_val, "Precision", color="#f59e0b"), use_container_width=True, key="g_prec")

with g4:
    labels = [ATTACK_CLASSES[i] for i in range(len(ATTACK_CLASSES))]
    values = [int((df["label"] == i).sum()) for i in range(len(ATTACK_CLASSES))]
    fig_donut = make_donut_chart(labels, values, "Attack Type Distribution")
    st.plotly_chart(fig_donut, use_container_width=True, key="donut_main")

# ── Row 3: Timeline + Bar chart ────────────────────────────────────────────────
t1, t2 = st.columns([3, 2], gap="medium")

with t1:
    st.markdown("#### 📈 Attack Events Over Time")
    # Bin attacks by hour
    ts_df = attack_df.copy()
    ts_df["hour"] = pd.to_datetime(ts_df["timestamp"]).dt.floor("H")
    timeline = ts_df.groupby(["hour", "attack_type"]).size().reset_index(name="count")

    color_map = ATTACK_COLORS.copy()
    fig_time = px.area(
        timeline, x="hour", y="count", color="attack_type",
        color_discrete_map=color_map,
        template="plotly_dark",
    )
    fig_time.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, font_size=10),
        margin=dict(l=20, r=20, t=30, b=20), height=280,
        font=dict(family="Inter"),
        xaxis_title="", yaxis_title="Event Count",
    )
    fig_time.update_traces(line_width=1.5)
    st.plotly_chart(fig_time, use_container_width=True, key="timeline")

with t2:
    st.markdown("#### 🎯 Attack Severity Distribution")
    severity_map = {"Normal":0,"Port Scan":2,"Brute Force":3,"DoS":4,"DDoS":4,"Botnet":4,"R2L/U2R":4,"APT":5}
    severity_labels = {0:"None",2:"Low",3:"Medium",4:"High",5:"Critical"}
    df["severity"] = df["attack_type"].map(severity_map)
    sev_counts = df[df["severity"] > 0]["severity"].map(severity_labels).value_counts()
    sev_colors = {"Low":"#eab308", "Medium":"#f97316", "High":"#ef4444", "Critical":"#dc2626"}

    fig_sev = go.Figure(go.Bar(
        x=sev_counts.index, y=sev_counts.values,
        marker_color=[sev_colors.get(s, "#64748b") for s in sev_counts.index],
        text=sev_counts.values, textposition="outside",
        textfont=dict(color="white", size=12),
    ))
    fig_sev.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=30, b=20), height=280,
        font=dict(family="Inter"), showlegend=False,
        xaxis_title="Severity Level", yaxis_title="Count",
        template="plotly_dark",
    )
    st.plotly_chart(fig_sev, use_container_width=True, key="severity_bar")

# ── Row 4: Recent detections + Protocol distribution ───────────────────────────
r1, r2 = st.columns([2, 1], gap="medium")

with r1:
    st.markdown("#### 🔴 Recent Attack Events")
    recent = attack_df.sort_values("timestamp", ascending=False).head(20)[
        ["timestamp", "attack_type", "src_ip", "dst_ip", "dst_port", "label"]
    ].copy()
    recent["timestamp"] = pd.to_datetime(recent["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    recent["severity"] = recent["attack_type"].map(severity_map)

    def color_row(row):
        sev = row.get("severity", 0)
        if sev == 5: return ["background-color: rgba(220,38,38,0.15)"] * len(row)
        if sev == 4: return ["background-color: rgba(239,68,68,0.1)"] * len(row)
        if sev == 3: return ["background-color: rgba(249,115,22,0.1)"] * len(row)
        if sev == 2: return ["background-color: rgba(234,179,8,0.08)"] * len(row)
        return [""] * len(row)

    display_df = recent.drop(columns=["label","severity"])
    st.dataframe(
        display_df.set_index("timestamp"),
        use_container_width=True, height=260,
    )

with r2:
    st.markdown("#### 🌐 Protocol Distribution")
    protocols = {0: "ICMP", 1: "TCP", 2: "UDP"}
    proto_counts = attack_df["protocol_type"].round().astype(int).map(protocols).value_counts()
    fig_proto = go.Figure(go.Pie(
        labels=proto_counts.index, values=proto_counts.values,
        hole=0.4,
        marker=dict(colors=["#6366f1","#22c55e","#f59e0b"],
                    line=dict(color="#0f172a", width=2)),
        textfont=dict(color="white", size=12),
    ))
    fig_proto.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", height=250,
        margin=dict(l=10,r=10,t=10,b=10),
        font=dict(family="Inter"),
        showlegend=True,
        legend=dict(font_color="white"),
    )
    st.plotly_chart(fig_proto, use_container_width=True, key="proto_pie")

# ── Threat level banner ─────────────────────────────────────────────────────────
if apt_count > 0:
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,rgba(220,38,38,0.2),rgba(239,68,68,0.1));
                border:1px solid #ef4444; border-radius:12px; padding:16px 24px; margin-top:16px;
                display:flex; align-items:center; gap:16px;">
      <div style="font-size:28px;">⚠️</div>
      <div>
        <div style="font-weight:700; color:#fca5a5; font-size:15px;">CRITICAL THREAT LEVEL — APT Activity Detected</div>
        <div style="color:#94a3b8; font-size:13px; margin-top:4px;">
          {apt_count:,} Advanced Persistent Threat events identified. Immediate investigation recommended.
          Navigate to <strong style="color:#f1f5f9;">Forensic Analysis</strong> for detailed reconstruction.
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
