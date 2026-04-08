"""
Page 6 — 📄 Attribution Report
Attack source attribution, geo-mapping, threat actors, and PDF report generation.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.forensics.attribution import attribute_attack_sources, _generate_demo_attribution
from src.forensics.reconstructor import reconstruct_attack_timeline, get_kill_chain_summary
from src.utils.helpers import generate_pdf_report

st.set_page_config(page_title="Attribution Report — CyberSentinel", page_icon="📄", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;background:#0f172a!important;color:#f1f5f9!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMetric"]{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;}
[data-testid="stMetricValue"]{color:#f1f5f9!important;font-weight:700!important;}
[data-testid="stMetricLabel"]{color:#94a3b8!important;}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
.stDownloadButton>button{background:linear-gradient(135deg,#059669,#10b981)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
.attr-card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:18px;margin-bottom:12px;transition:border-color 0.2s;}
.attr-card:hover{border-color:#6366f1;}
.conf-bar-bg{background:#334155;border-radius:4px;height:8px;overflow:hidden;margin-top:6px;}
.conf-bar-fill{height:100%;border-radius:4px;background:linear-gradient(90deg,#6366f1,#22c55e);}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;gap:16px;margin-bottom:24px;">
  <div style="font-size:36px;">📄</div>
  <div>
    <h1 style="margin:0;font-size:28px;font-weight:800;color:#f1f5f9;">Attribution Report</h1>
    <p style="margin:0;color:#94a3b8;font-size:14px;">Source attribution · Threat actor mapping · Evidence chain · PDF export</p>
  </div>
</div>""", unsafe_allow_html=True)

# ── Load data ──────────────────────────────────────────────────────────────────
events    = st.session_state.get("forensic_events", reconstruct_attack_timeline(None))
kill_chain = st.session_state.get("kill_chain_summary", get_kill_chain_summary(events))
attr_df   = attribute_attack_sources(events)
metrics   = st.session_state.get("eval_metrics", {})

# ── KPI Row ────────────────────────────────────────────────────────────────────
c1,c2,c3,c4,c5 = st.columns(5, gap="small")
with c1: st.metric("Source IPs Identified",  len(attr_df))
with c2: st.metric("Threat Actors",  attr_df["threat_actor"].nunique())
with c3: st.metric("Countries",      attr_df["country"].nunique())
with c4: st.metric("Total IOCs",     int(attr_df["ioc_count"].sum()))
with c5: st.metric("Avg Attribution", f"{attr_df['attribution_conf'].mean()*100:.1f}%")
st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Attribution Cards", "🗺️ Geo Map", "📊 Threat Analysis", "📥 PDF Report"
])

# ── Attribution Cards ─────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### 🎯 Attacker Attribution Analysis")
    SEVERITY_COLORS = {5:"#dc2626",4:"#ef4444",3:"#f97316",2:"#eab308",1:"#22c55e",0:"#64748b"}

    for _, row in attr_df.iterrows():
        conf_pct  = int(row["attribution_conf"] * 100)
        sev_color = SEVERITY_COLORS.get(row["severity"], "#64748b")

        col1, col2 = st.columns([2, 1], gap="medium")
        with col1:
            st.markdown(f"""
            <div class="attr-card">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:12px;">
                <div>
                  <span style="font-size:20px;">{row['flag']}</span>
                  <span style="font-family:'JetBrains Mono',monospace;font-size:16px;
                               font-weight:700;color:#f1f5f9;margin-left:8px;">{row['src_ip']}</span>
                  <span style="color:#94a3b8;font-size:13px;margin-left:8px;">({row['country']})</span>
                </div>
                <span style="background:{sev_color}22;color:{sev_color};padding:3px 10px;
                             border-radius:12px;font-size:11px;font-weight:700;">
                  {'CRITICAL' if row['severity']==5 else 'HIGH' if row['severity']==4 else 'MEDIUM' if row['severity']==3 else 'LOW'}
                </span>
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px;">
                <div><span style="color:#64748b;font-size:11px;">THREAT ACTOR</span>
                     <div style="color:#a78bfa;font-weight:600;font-size:13px;">{row['threat_actor']}</div></div>
                <div><span style="color:#64748b;font-size:11px;">ASN</span>
                     <div style="color:#e2e8f0;font-size:13px;font-family:'JetBrains Mono',monospace;">{row['asn']}</div></div>
                <div><span style="color:#64748b;font-size:11px;">ATTACK TYPES</span>
                     <div style="color:#e2e8f0;font-size:13px;">{row['attack_types']}</div></div>
                <div><span style="color:#64748b;font-size:11px;">EVENTS / IOCs</span>
                     <div style="color:#e2e8f0;font-size:13px;">{row['event_count']} events · {row['ioc_count']} IOCs</div></div>
              </div>
              <div style="margin-bottom:8px;">
                <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                  <span style="color:#64748b;font-size:11px;">ATTRIBUTION CONFIDENCE</span>
                  <span style="color:#6366f1;font-weight:700;font-size:13px;">{conf_pct}%</span>
                </div>
                <div class="conf-bar-bg">
                  <div class="conf-bar-fill" style="width:{conf_pct}%;"></div>
                </div>
              </div>
              <div style="margin-top:10px;border-top:1px solid #334155;padding-top:10px;">
                <div style="color:#64748b;font-size:10px;font-weight:700;margin-bottom:6px;">EVIDENCE</div>
                {''.join(f'<div style="font-size:11px;color:#94a3b8;margin-bottom:3px;">• {ev}</div>' for ev in (row['evidence'] if isinstance(row['evidence'],list) else [row['evidence']])[:2])}
              </div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            # Mini confidence gauge
            fig_mini = go.Figure(go.Indicator(
                mode="gauge+number",
                value=conf_pct,
                number={"suffix":"%","font":{"size":20,"color":"white"}},
                gauge={
                    "axis":{"range":[0,100],"tickcolor":"#64748b"},
                    "bar":{"color":"#6366f1"},
                    "bgcolor":"#1e293b",
                    "borderwidth":1,"bordercolor":"#334155",
                    "steps":[{"range":[0,50],"color":"#1e293b"},
                              {"range":[50,75],"color":"#0f172a"},
                              {"range":[75,100],"color":"#0f172a"}],
                },
            ))
            fig_mini.update_layout(height=160,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10,r=10,t=10,b=10),
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_mini, use_container_width=True, key=f"mini_{row['src_ip']}")
            st.markdown(f"<div style='text-align:center;color:#94a3b8;font-size:11px;margin-top:-10px;'>{row['ttps_matched']} TTPs matched</div>", unsafe_allow_html=True)

# ── Geo Map ────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### 🗺️ Attacker Geographic Distribution")
    fig_map = go.Figure()
    for _, row in attr_df.iterrows():
        conf = row["attribution_conf"]
        fig_map.add_trace(go.Scattergeo(
            lat=[row["lat"]], lon=[row["lon"]],
            mode="markers+text",
            marker=dict(
                size=12 + conf*20,
                color="#ef4444",
                opacity=0.8,
                symbol="circle",
                line=dict(color="#fca5a5", width=1.5),
            ),
            text=[f"{row['flag']} {row['src_ip']}"],
            textposition="top center",
            textfont=dict(size=10, color="white"),
            hovertemplate=(
                f"<b>{row['src_ip']}</b><br>"
                f"Country: {row['country']}<br>"
                f"Threat Actor: {row['threat_actor']}<br>"
                f"Confidence: {conf*100:.1f}%<br>"
                f"Events: {row['event_count']}<extra></extra>"
            ),
            name=row["src_ip"],
            showlegend=False,
        ))

    fig_map.update_layout(
        geo=dict(
            showland=True, landcolor="#1e293b",
            showocean=True, oceancolor="#0f172a",
            showcountries=True, countrycolor="#334155",
            showcoastlines=True, coastlinecolor="#475569",
            showframe=False,
            bgcolor="#0f172a",
            projection_type="natural earth",
        ),
        height=480, paper_bgcolor="#0f172a",
        margin=dict(l=0,r=0,t=0,b=0),
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_map, use_container_width=True, key="geo_map")

    # Country distribution bar
    country_counts = attr_df.groupby("country").agg(
        sources=("src_ip","count"), events=("event_count","sum")
    ).reset_index().sort_values("events", ascending=False)
    fig_c = go.Figure(go.Bar(
        x=country_counts["country"], y=country_counts["events"],
        marker_color="#6366f1",
        text=country_counts["events"], textposition="outside",
        textfont=dict(color="white"),
    ))
    fig_c.update_layout(
        height=280, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter"),
        xaxis_title="Country", yaxis_title="Total Events", showlegend=False,
    )
    st.plotly_chart(fig_c, use_container_width=True, key="country_bar")

# ── Threat Analysis ────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### 📊 Threat Actor Analysis")
    actor_df = attr_df.groupby("threat_actor").agg(
        sources   =("src_ip","count"),
        total_events=("event_count","sum"),
        avg_conf  =("attribution_conf","mean"),
        countries =("country", lambda x: ", ".join(set(x))),
        iocs      =("ioc_count","sum"),
    ).reset_index().sort_values("total_events", ascending=False)

    for _, row in actor_df.iterrows():
        c1,c2,c3,c4 = st.columns([3,1,1,1], gap="small")
        with c1: st.markdown(f"**{row['threat_actor']}** — {row['countries']}")
        with c2: st.metric("Events",   int(row["total_events"]))
        with c3: st.metric("Sources",  int(row["sources"]))
        with c4: st.metric("Conf",     f"{row['avg_conf']*100:.0f}%")
        st.divider()

    # Attribution confidence scatter
    fig_scatter = px.scatter(
        attr_df, x="event_count", y="attribution_conf",
        color="country", size="ioc_count",
        hover_data=["src_ip","threat_actor","attack_types"],
        template="plotly_dark",
        labels={"event_count":"Event Count","attribution_conf":"Attribution Confidence"},
    )
    fig_scatter.update_layout(
        height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter"),
        yaxis=dict(tickformat=".0%"),
        legend=dict(font_color="white"),
    )
    st.plotly_chart(fig_scatter, use_container_width=True, key="attr_scatter")

    # Full table
    st.markdown("#### 📋 Full Attribution Table")
    disp = attr_df[["flag","src_ip","country","threat_actor","attack_types",
                     "attribution_conf","event_count","ioc_count","ttps_matched"]].copy()
    disp["attribution_conf"] = disp["attribution_conf"].apply(lambda x: f"{x*100:.1f}%")
    disp.columns = ["Flag","IP","Country","Threat Actor","Attack Types","Confidence","Events","IOCs","TTPs"]
    st.dataframe(disp.set_index("IP"), use_container_width=True, height=280)

# ── PDF Report ─────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("#### 📥 Generate Forensic PDF Report")
    st.markdown("""
    <div style="background:linear-gradient(135deg,rgba(99,102,241,0.1),rgba(139,92,246,0.1));
                border:1px solid rgba(99,102,241,0.3);border-radius:12px;padding:20px;margin-bottom:20px;">
      <div style="font-weight:700;color:#818cf8;margin-bottom:8px;">📋 Report Contents</div>
      <div style="color:#94a3b8;font-size:13px;line-height:1.8;">
        ✅ Executive Summary &nbsp;·&nbsp;
        ✅ Model Performance Metrics &nbsp;·&nbsp;
        ✅ Attack Source Attribution &nbsp;·&nbsp;
        ✅ MITRE ATT&CK Kill Chain Analysis &nbsp;·&nbsp;
        ✅ Security Recommendations &nbsp;·&nbsp;
        ✅ Legal Disclaimer
      </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        report_title = st.text_input("Report Title", "Network Intrusion Forensic Report", key="rpt_title")
        include_exec = st.checkbox("Executive Summary", value=True, key="inc_exec")
        include_metrics = st.checkbox("Model Metrics",  value=True, key="inc_met")
    with col2:
        analyst_name = st.text_input("Analyst Name", "Security Analyst", key="analyst")
        include_attr  = st.checkbox("Attribution Details", value=True, key="inc_attr")
        include_recs  = st.checkbox("Recommendations",     value=True, key="inc_recs")

    if st.button("🔄 Generate PDF Report", use_container_width=True, key="gen_pdf"):
        with st.spinner("Generating comprehensive forensic report..."):
            try:
                pdf_bytes = generate_pdf_report(
                    model_metrics=metrics,
                    attribution_df=attr_df,
                    timeline_events=events,
                    kill_chain_summary=kill_chain,
                )
                st.success("✅ Report generated successfully!")
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_bytes,
                    file_name="forensic_attribution_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="dl_pdf",
                )
            except Exception as e:
                st.error(f"❌ PDF generation error: {e}")
                st.info("Make sure `fpdf2` is installed: `pip install fpdf2`")

    # CSV export
    st.markdown("---")
    st.markdown("#### 📊 Export Data")
    col1, col2 = st.columns(2, gap="small")
    with col1:
        st.download_button(
            "⬇️ Export Attribution Data (CSV)",
            data=attr_df.drop(columns=["evidence"], errors="ignore").to_csv(index=False),
            file_name="attribution_data.csv",
            mime="text/csv",
            key="dl_attr_csv",
            use_container_width=True,
        )
    with col2:
        events_export = pd.DataFrame(events)
        if "timestamp" in events_export.columns:
            events_export["timestamp"] = events_export["timestamp"].astype(str)
        st.download_button(
            "⬇️ Export Event Timeline (CSV)",
            data=events_export.to_csv(index=False),
            file_name="attack_timeline.csv",
            mime="text/csv",
            key="dl_timeline_csv",
            use_container_width=True,
        )
