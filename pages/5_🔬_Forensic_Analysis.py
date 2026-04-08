"""
Page 5 — 🔬 Forensic Analysis
Attack timeline reconstruction with MITRE ATT&CK kill chain mapping.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import math, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.forensics.reconstructor import (
    reconstruct_attack_timeline, get_kill_chain_summary,
    get_attack_graph_data, KILL_CHAIN_PHASES, ATTACK_TECHNIQUES
)
from src.data.generator import ATTACK_COLORS

st.set_page_config(page_title="Forensic Analysis — CyberSentinel", page_icon="🔬", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;background:#0f172a!important;color:#f1f5f9!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMetric"]{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;}
[data-testid="stMetricValue"]{color:#f1f5f9!important;font-weight:700!important;}
[data-testid="stMetricLabel"]{color:#94a3b8!important;}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;gap:16px;margin-bottom:24px;">
  <div style="font-size:36px;">🔬</div>
  <div>
    <h1 style="margin:0;font-size:28px;font-weight:800;color:#f1f5f9;">Forensic Analysis</h1>
    <p style="margin:0;color:#94a3b8;font-size:14px;">Attack timeline reconstruction · MITRE ATT&CK Kill Chain · Propagation Graph</p>
  </div>
</div>""", unsafe_allow_html=True)

PHASE_COLORS = {
    "Reconnaissance":"#eab308","Weaponization":"#f97316","Delivery":"#ef4444",
    "Exploitation":"#dc2626","Installation":"#a855f7","Command & Control":"#6366f1",
    "Actions on Objectives":"#ec4899","Exfiltration":"#06b6d4",
}

events     = reconstruct_attack_timeline(None)
kill_chain = get_kill_chain_summary(events)
graph_data = get_attack_graph_data(events)
events_df  = pd.DataFrame(events)

c1,c2,c3,c4,c5 = st.columns(5, gap="small")
with c1: st.metric("Total Events",     len(events))
with c2: st.metric("Unique Attackers", events_df["src_ip"].nunique())
with c3: st.metric("Victims",          events_df["dst_ip"].nunique())
with c4: st.metric("Phases Detected",  events_df["phase"].nunique())
with c5: st.metric("Avg Confidence",   f"{events_df['confidence'].mean()*100:.1f}%")
st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📅 Timeline", "⛓️ Kill Chain", "🌐 Attack Graph", "🧪 Techniques", "📋 Event Log"
])

# ── Timeline ──────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### 📅 Attack Event Gantt Timeline")
    gantt_rows = [{"Task":ev["phase"],
                   "Start":ev["timestamp"],
                   "Finish":ev["timestamp"]+pd.Timedelta(minutes=2),
                   "Attack":ev["attack_type"]} for ev in events]
    gantt_df = pd.DataFrame(gantt_rows)
    fig_gantt = px.timeline(gantt_df, x_start="Start", x_end="Finish",
                             y="Task", color="Attack",
                             color_discrete_map=ATTACK_COLORS, template="plotly_dark")
    fig_gantt.update_yaxes(categoryorder="array", categoryarray=KILL_CHAIN_PHASES[::-1])
    fig_gantt.update_layout(
        height=430, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    bgcolor="rgba(0,0,0,0)", font_color="white"),
    )
    st.plotly_chart(fig_gantt, use_container_width=True, key="gantt")

    st.markdown("#### 🔥 Event Density Heatmap")
    events_df["minute"] = events_df["timestamp"].dt.floor("5min")
    heat = events_df.groupby(["minute","phase"]).size().reset_index(name="count")
    pivot = heat.pivot(index="phase", columns="minute", values="count").fillna(0)
    if not pivot.empty:
        fig_heat = go.Figure(go.Heatmap(
            z=pivot.values,
            x=[str(c)[-8:-3] for c in pivot.columns],
            y=pivot.index, colorscale="Inferno", showscale=True,
        ))
        fig_heat.update_layout(
            height=280, template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter",size=11),
        )
        st.plotly_chart(fig_heat, use_container_width=True, key="heat_phase")

# ── Kill Chain ────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### ⛓️ MITRE ATT&CK Kill Chain Progress")
    active_phases = set(events_df["phase"].tolist())
    cols_kc = st.columns(len(KILL_CHAIN_PHASES), gap="small")
    for phase, col in zip(KILL_CHAIN_PHASES, cols_kc):
        is_active = phase in active_phases
        color = PHASE_COLORS.get(phase, "#64748b")
        count_ph = int(events_df[events_df["phase"]==phase].shape[0]) if is_active else 0
        with col:
            st.markdown(f"""
            <div style="text-align:center;padding:12px 6px;border-radius:10px;
                        background:{'rgba(99,102,241,0.15)' if is_active else '#1e293b'};
                        border:2px solid {color if is_active else '#334155'};">
              <div style="font-size:18px;">{'🔴' if is_active else '⚪'}</div>
              <div style="font-size:9px;font-weight:700;color:{color if is_active else '#64748b'};margin-top:4px;">{phase}</div>
              <div style="font-size:11px;color:#94a3b8;margin-top:2px;">{count_ph} events</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    if not kill_chain.empty:
        st.markdown("#### Kill Chain Summary")
        disp = kill_chain[["phase","count","avg_confidence","attack_types"]].copy()
        disp["avg_confidence"] = disp["avg_confidence"].apply(lambda x: f"{x*100:.1f}%")
        disp.columns = ["Phase","Events","Avg Confidence","Attack Types"]
        st.dataframe(disp.set_index("Phase"), use_container_width=True, height=280)

    # Sankey
    phases_present = [p for p in KILL_CHAIN_PHASES if p in active_phases]
    if len(phases_present) >= 2:
        srcs = list(range(len(phases_present)-1))
        tgts = list(range(1, len(phases_present)))
        vals = [int(events_df[events_df["phase"]==phases_present[i]].shape[0]) for i in srcs]
        fig_sankey = go.Figure(go.Sankey(
            node=dict(pad=15, thickness=20,
                      label=phases_present,
                      color=[PHASE_COLORS.get(p,"#64748b") for p in phases_present]),
            link=dict(source=srcs, target=tgts, value=vals,
                      color=["rgba(99,102,241,0.3)"]*len(srcs)),
        ))
        fig_sankey.update_layout(
            height=300, template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20,r=20,t=20,b=20),
            font=dict(family="Inter", color="white"),
        )
        st.plotly_chart(fig_sankey, use_container_width=True, key="sankey")

# ── Attack Graph ───────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### 🌐 Attack Propagation Network Graph")
    nodes = graph_data["nodes"]; edges = graph_data["edges"]
    if nodes and edges:
        n_nodes = len(nodes)
        pos = {}
        for i, node in enumerate(nodes):
            angle = 2*math.pi*i/n_nodes
            r = 1.5 if node["type"]=="attacker" else 0.6
            pos[node["id"]] = (r*math.cos(angle), r*math.sin(angle))

        ex, ey = [], []
        for e in edges:
            x0,y0 = pos.get(e["src"],(0,0)); x1,y1 = pos.get(e["dst"],(0,0))
            ex += [x0,x1,None]; ey += [y0,y1,None]

        fig_g = go.Figure()
        fig_g.add_trace(go.Scatter(x=ex, y=ey, mode="lines",
                                    line=dict(color="#334155",width=1.5), hoverinfo="none", name=""))
        fig_g.add_trace(go.Scatter(
            x=[pos[n["id"]][0] for n in nodes],
            y=[pos[n["id"]][1] for n in nodes],
            mode="markers+text",
            marker=dict(color=["#ef4444" if n["type"]=="attacker" else "#6366f1" for n in nodes],
                        size=[20+n["count"]*2 for n in nodes],
                        line=dict(color="#0f172a",width=2)),
            text=[n["id"] for n in nodes], textposition="top center",
            textfont=dict(size=10,color="white"), name="",
        ))
        fig_g.update_layout(
            height=480, template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10,r=10,t=20,b=10), showlegend=False,
            xaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
            yaxis=dict(showgrid=False,zeroline=False,showticklabels=False),
        )
        st.plotly_chart(fig_g, use_container_width=True, key="att_graph")
        st.caption("🔴 Red = Attacker IPs  |  🔵 Blue = Victim IPs  |  Node size = event count")

        pairs = pd.DataFrame(edges)[["src","dst","attack","phase"]].drop_duplicates()
        pairs.columns = ["Source IP","Destination IP","Attack Type","Phase"]
        st.dataframe(pairs, use_container_width=True, height=250)

# ── Techniques ────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("#### 🧪 MITRE ATT&CK Technique Frequency")
    tech_counts = events_df["technique"].value_counts().reset_index()
    tech_counts.columns = ["Technique","Count"]
    fig_tech = go.Figure(go.Bar(
        x=tech_counts["Count"], y=tech_counts["Technique"],
        orientation="h",
        marker=dict(color=tech_counts["Count"], colorscale="Plasma", showscale=False),
        text=tech_counts["Count"], textposition="outside",
        textfont=dict(color="white"),
    ))
    fig_tech.update_layout(
        height=max(300, len(tech_counts)*30), template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=40,t=20,b=20), font=dict(family="Inter",size=11),
    )
    st.plotly_chart(fig_tech, use_container_width=True, key="tech_bar")

    for phase in KILL_CHAIN_PHASES:
        if phase in active_phases:
            techs = ATTACK_TECHNIQUES.get(phase, [])
            n_ph  = int(events_df[events_df["phase"]==phase].shape[0])
            color = PHASE_COLORS.get(phase,"#6366f1")
            with st.expander(f"**{phase}** — {n_ph} events"):
                for tech in techs:
                    st.markdown(f"""
                    <div style="background:#1e293b;border:1px solid #334155;border-radius:8px;
                                padding:10px 14px;margin-bottom:6px;display:flex;align-items:center;gap:10px;">
                      <div style="width:8px;height:8px;border-radius:50%;background:{color};flex-shrink:0;"></div>
                      <span style="font-family:'JetBrains Mono',monospace;font-size:13px;color:#e2e8f0;">{tech}</span>
                    </div>""", unsafe_allow_html=True)

# ── Event Log ─────────────────────────────────────────────────────────────────
with tab5:
    st.markdown("#### 📋 Full Forensic Event Log")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        fa = st.multiselect("Attack Type", events_df["attack_type"].unique().tolist(),
                             default=events_df["attack_type"].unique().tolist(), key="fl_atk")
    with fc2:
        fp = st.multiselect("Phase", events_df["phase"].unique().tolist(),
                             default=events_df["phase"].unique().tolist(), key="fl_ph")
    with fc3:
        mc = st.slider("Min Confidence", 0.0, 1.0, 0.0, 0.05, key="fl_conf")

    filtered = events_df[
        events_df["attack_type"].isin(fa) &
        events_df["phase"].isin(fp) &
        (events_df["confidence"] >= mc)
    ].copy()
    filtered["timestamp"] = filtered["timestamp"].dt.strftime("%H:%M:%S")
    filtered["confidence"] = filtered["confidence"].apply(lambda x: f"{x:.3f}")
    disp_cols = ["timestamp","attack_type","phase","technique","src_ip","dst_ip","confidence","severity_label"]
    st.dataframe(filtered[disp_cols].set_index("timestamp"), use_container_width=True, height=380)
    st.download_button("⬇️ Export Event Log (CSV)", data=filtered.to_csv(index=False),
                        file_name="forensic_event_log.csv", mime="text/csv", key="dl_ev")

    st.session_state["forensic_events"]    = events
    st.session_state["kill_chain_summary"] = kill_chain
