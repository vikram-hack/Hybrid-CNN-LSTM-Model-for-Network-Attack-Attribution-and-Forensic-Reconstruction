"""
Page 2 — 🗂️ Data Explorer
Explore the synthetic NSL-KDD inspired dataset with visualizations.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.data.generator import generate_synthetic_dataset, ATTACK_CLASSES, ATTACK_COLORS, FEATURE_NAMES
from src.utils.helpers import make_feature_importance_chart, CHART_LAYOUT

st.set_page_config(page_title="Data Explorer — CyberSentinel", page_icon="🗂️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif!important;background:#0f172a!important;color:#f1f5f9!important;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stMetric"]{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;}
[data-testid="stMetricValue"]{color:#f1f5f9!important;font-weight:700!important;}
[data-testid="stMetricLabel"]{color:#94a3b8!important;}
.stButton>button{background:linear-gradient(135deg,#6366f1,#8b5cf6)!important;color:white!important;border:none!important;border-radius:8px!important;font-weight:600!important;}
</style>""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;gap:16px;margin-bottom:24px;">
  <div style="font-size:36px;">🗂️</div>
  <div>
    <h1 style="margin:0;font-size:28px;font-weight:800;color:#f1f5f9;">Data Explorer</h1>
    <p style="margin:0;color:#94a3b8;font-size:14px;">NSL-KDD Inspired Synthetic Network Traffic Dataset</p>
  </div>
</div>""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    return generate_synthetic_dataset(n_samples=60000)

with st.spinner("Generating dataset..."):
    df = load_data()

# ── Dataset overview metrics ────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5, gap="small")
with c1: st.metric("Total Samples",  f"{len(df):,}")
with c2: st.metric("Features",       f"{len(FEATURE_NAMES)}")
with c3: st.metric("Attack Classes", f"{len(ATTACK_CLASSES)}")
with c4: st.metric("Attack Samples", f"{int((df['label']!=0).sum()):,}")
with c5: st.metric("Normal Samples", f"{int((df['label']==0).sum()):,}")

st.divider()

# ── Tabs ────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Class Distribution", "🔬 Feature Analysis", "🧩 PCA Visualization",
    "🔥 Correlation Matrix", "📋 Sample Records"
])

# ── Tab 1: Class distribution ──────────────────────────────────────────────────
with tab1:
    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown("#### Class Sample Counts")
        cc = df["attack_type"].value_counts().reset_index()
        cc.columns = ["Attack Type", "Count"]
        cc["Percentage"] = (cc["Count"] / len(df) * 100).round(2)
        cc["Color"] = cc["Attack Type"].map(ATTACK_COLORS)

        fig_bar = go.Figure(go.Bar(
            x=cc["Count"], y=cc["Attack Type"],
            orientation="h",
            marker=dict(color=cc["Color"].tolist(), line=dict(color="#0f172a", width=1)),
            text=[f"{c:,} ({p:.1f}%)" for c,p in zip(cc["Count"],cc["Percentage"])],
            textposition="outside", textfont=dict(color="white", size=11),
        ))
        fig_bar.update_layout(
            height=350, xaxis_title="Samples",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20,r=60,t=20,b=20), template="plotly_dark",
            font=dict(family="Inter"), showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True, key="class_bar")

    with col2:
        st.markdown("#### Class Balance Analysis")
        fig_treemap = px.treemap(
            cc, path=["Attack Type"], values="Count",
            color="Attack Type",
            color_discrete_map=ATTACK_COLORS,
        )
        fig_treemap.update_layout(
            height=350,
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=5,r=5,t=20,b=5),
            font=dict(family="Inter", color="white"),
        )
        fig_treemap.update_traces(textfont=dict(size=14, color="white"))
        st.plotly_chart(fig_treemap, use_container_width=True, key="treemap")

    st.markdown("#### Dataset Statistics by Class")
    stats_df = df.groupby("attack_type")[FEATURE_NAMES[:10]].agg(["mean","std"]).round(3)
    st.dataframe(stats_df, use_container_width=True, height=250)

# ── Tab 2: Feature Analysis ────────────────────────────────────────────────────
with tab2:
    col1, col2 = st.columns([1,1], gap="medium")

    with col1:
        st.markdown("#### Feature Distributions")
        selected_feat = st.selectbox("Select Feature", FEATURE_NAMES, key="feat_sel")
        selected_attacks = st.multiselect(
            "Filter by Attack Type",
            options=list(ATTACK_CLASSES.values()),
            default=["Normal", "DoS", "APT"],
            key="feat_attacks",
        )
        filtered = df[df["attack_type"].isin(selected_attacks)]

        fig_violin = go.Figure()
        for attack in selected_attacks:
            subset = filtered[filtered["attack_type"] == attack][selected_feat]
            fig_violin.add_trace(go.Violin(
                y=subset, name=attack,
                line_color=ATTACK_COLORS.get(attack, "#64748b"),
                fillcolor=ATTACK_COLORS.get(attack, "#64748b").replace(")", ",0.2)").replace("rgb","rgba") if "rgb" in ATTACK_COLORS.get(attack,"") else ATTACK_COLORS.get(attack,"#64748b") + "33",
                meanline_visible=True, box_visible=True,
            ))
        fig_violin.update_layout(
            title=f"Distribution: {selected_feat}",
            violingroupgap=0.1, violingap=0.05,
            height=380, template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20,r=20,t=40,b=20), font=dict(family="Inter"),
        )
        st.plotly_chart(fig_violin, use_container_width=True, key="violin")

    with col2:
        st.markdown("#### Feature Importance (Variance-based)")
        variances = df[FEATURE_NAMES].var().values
        variances = variances / variances.sum()
        fig_imp = make_feature_importance_chart(FEATURE_NAMES, variances, top_n=20)
        st.plotly_chart(fig_imp, use_container_width=True, key="feat_imp")

    # Box plot comparison
    st.markdown("#### Feature Box-Plot Comparison Across Classes")
    feat2 = st.selectbox("Feature for comparison", FEATURE_NAMES, index=4, key="feat2")
    fig_box = px.box(
        df.sample(5000, random_state=42), x="attack_type", y=feat2,
        color="attack_type", color_discrete_map=ATTACK_COLORS,
        template="plotly_dark",
    )
    fig_box.update_layout(
        height=350, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter"), showlegend=False,
        xaxis_title="", yaxis_title=feat2,
    )
    st.plotly_chart(fig_box, use_container_width=True, key="boxplot")

# ── Tab 3: PCA Visualization ───────────────────────────────────────────────────
with tab3:
    st.markdown("#### 3D PCA Cluster Visualization")
    st.info("PCA reduces 41 network features to 3 principal components for visualization. Each point is a network flow, colored by attack class.")

    n_pca = st.slider("Samples for PCA", 1000, 10000, 3000, step=500, key="pca_n")

    @st.cache_data(show_spinner=False)
    def compute_pca(n):
        sample = df.sample(n, random_state=42)
        X = sample[FEATURE_NAMES].values
        X_scaled = StandardScaler().fit_transform(X)
        pca = PCA(n_components=3, random_state=42)
        components = pca.fit_transform(X_scaled)
        result = pd.DataFrame(components, columns=["PC1","PC2","PC3"])
        result["attack_type"] = sample["attack_type"].values
        explained = pca.explained_variance_ratio_
        return result, explained

    with st.spinner("Computing PCA..."):
        pca_df, explained = compute_pca(n_pca)

    col1, col2 = st.columns([3,1])
    with col1:
        fig_3d = px.scatter_3d(
            pca_df, x="PC1", y="PC2", z="PC3",
            color="attack_type", color_discrete_map=ATTACK_COLORS,
            opacity=0.7, size_max=4,
            template="plotly_dark",
        )
        fig_3d.update_traces(marker=dict(size=3))
        fig_3d.update_layout(
            height=500, paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=0,r=0,t=20,b=0), font=dict(family="Inter"),
            legend=dict(font=dict(color="white")),
            scene=dict(
                xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155"),
                yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155"),
                zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="#334155"),
            )
        )
        st.plotly_chart(fig_3d, use_container_width=True, key="pca_3d")

    with col2:
        st.markdown("**Variance Explained**")
        for i, (var, label) in enumerate(zip(explained, ["PC1","PC2","PC3"]), 1):
            st.metric(f"Principal Component {i}", f"{var*100:.1f}%")
        st.metric("Total Explained", f"{sum(explained)*100:.1f}%")

# ── Tab 4: Correlation Matrix ──────────────────────────────────────────────────
with tab4:
    st.markdown("#### Feature Correlation Heatmap")
    n_feats = st.slider("Number of features", 10, 41, 20, key="corr_n")
    top_feats = FEATURE_NAMES[:n_feats]

    @st.cache_data(show_spinner=False)
    def compute_corr(feats):
        return df[feats].corr().round(3)

    corr = compute_corr(tuple(top_feats))

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale="RdBu", zmid=0,
        text=corr.values.round(2),
        texttemplate="%{text}",
        textfont=dict(size=9),
        showscale=True,
        hovertemplate="X: %{x}<br>Y: %{y}<br>Corr: %{z:.3f}<extra></extra>",
    ))
    fig_corr.update_layout(
        height=600, template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20,r=20,t=20,b=20), font=dict(family="Inter",size=10),
    )
    st.plotly_chart(fig_corr, use_container_width=True, key="corr_heat")

# ── Tab 5: Sample Records ──────────────────────────────────────────────────────
with tab5:
    st.markdown("#### Interactive Sample Records")
    col1, col2 = st.columns([1,2])
    with col1:
        filter_class = st.multiselect(
            "Filter by Class", list(ATTACK_CLASSES.values()),
            default=list(ATTACK_CLASSES.values()), key="sample_filter"
        )
        n_rows = st.slider("Rows to show", 10, 200, 50, key="sample_n")

    filtered_df = df[df["attack_type"].isin(filter_class)].sample(min(n_rows, len(df)), random_state=1)
    display_cols = ["timestamp","attack_type","src_ip","dst_ip","dst_port","src_bytes","dst_bytes",
                    "duration","count","serror_rate","rerror_rate"]
    st.dataframe(filtered_df[display_cols].reset_index(drop=True), use_container_width=True, height=400)

    csv_data = filtered_df.to_csv(index=False)
    st.download_button(
        "⬇️ Download Sample as CSV",
        data=csv_data,
        file_name="network_traffic_sample.csv",
        mime="text/csv",
        key="dl_csv",
    )
