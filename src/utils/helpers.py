"""
Shared utility helpers: PDF generation, chart helpers, session state management.
"""

import io
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
from src.data.generator import ATTACK_CLASSES, ATTACK_COLORS


# ─── Plotly chart helpers ───────────────────────────────────────────────────────

DARK_TEMPLATE = "plotly_dark"
FONT_FAMILY = "Inter, sans-serif"

CHART_LAYOUT = dict(
    template=DARK_TEMPLATE,
    font=dict(family=FONT_FAMILY, size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=40, b=20),
)


def make_gauge_chart(value: float, title: str, max_val: float = 1.0, color: str = "#6366f1"):
    """Return a Plotly gauge chart for a single metric."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 28, "color": "white"}},
        delta={"reference": 90, "increasing": {"color": "#22c55e"}, "decreasing": {"color": "#ef4444"}},
        title={"text": title, "font": {"size": 14, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#64748b"},
            "bar": {"color": color},
            "bgcolor": "#1e293b",
            "borderwidth": 1,
            "bordercolor": "#334155",
            "steps": [
                {"range": [0, 60],  "color": "#1e293b"},
                {"range": [60, 80], "color": "#0f172a"},
                {"range": [80, 100],"color": "#0f172a"},
            ],
            "threshold": {
                "line": {"color": "#f59e0b", "width": 2},
                "thickness": 0.75,
                "value": 90,
            },
        },
    ))
    fig.update_layout(height=200, **CHART_LAYOUT)
    return fig


def make_donut_chart(labels: list, values: list, title: str = ""):
    """Return a Plotly donut chart."""
    colors = [ATTACK_COLORS.get(l, "#64748b") for l in labels]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color="#0f172a", width=2)),
        textinfo="label+percent",
        textfont=dict(size=11, color="white"),
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#94a3b8")),
        showlegend=False, height=300, **CHART_LAYOUT
    )
    return fig


def make_confusion_matrix_chart(cm: np.ndarray, class_names: list):
    """Return a Plotly heatmap for the confusion matrix."""
    # Normalize
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig = go.Figure(go.Heatmap(
        z=cm_norm,
        x=class_names,
        y=class_names,
        text=cm,
        texttemplate="%{text}",
        colorscale="Viridis",
        showscale=True,
        hovertemplate="Predicted: %{x}<br>Actual: %{y}<br>Count: %{text}<extra></extra>",
    ))
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        height=450,
        **CHART_LAYOUT,
    )
    return fig


def make_training_curves(history: dict):
    """Return a Plotly figure with loss and accuracy curves."""
    epochs = list(range(1, len(history.get("loss", [])) + 1))

    fig = go.Figure()
    if "loss" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["loss"], mode="lines+markers",
                                 name="Train Loss", line=dict(color="#6366f1", width=2)))
    if "val_loss" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["val_loss"], mode="lines+markers",
                                 name="Val Loss", line=dict(color="#a78bfa", width=2, dash="dash")))
    if "accuracy" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["accuracy"], mode="lines+markers",
                                 name="Train Acc", line=dict(color="#22c55e", width=2),
                                 yaxis="y2"))
    if "val_accuracy" in history:
        fig.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], mode="lines+markers",
                                 name="Val Acc", line=dict(color="#86efac", width=2, dash="dash"),
                                 yaxis="y2"))

    fig.update_layout(
        title="Training Curves",
        xaxis_title="Epoch",
        yaxis=dict(title="Loss", side="left"),
        yaxis2=dict(title="Accuracy", side="right", overlaying="y", range=[0, 1]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=380,
        **CHART_LAYOUT,
    )
    return fig


def make_feature_importance_chart(feature_names: list, importances: np.ndarray, top_n: int = 20):
    """Horizontal bar chart of feature importances."""
    idx = np.argsort(importances)[-top_n:]
    fig = go.Figure(go.Bar(
        x=importances[idx],
        y=[feature_names[i] for i in idx],
        orientation="h",
        marker=dict(
            color=importances[idx],
            colorscale="Viridis",
            showscale=False,
        ),
    ))
    fig.update_layout(
        title=f"Top {top_n} Feature Importances",
        xaxis_title="Importance Score",
        height=max(300, top_n * 22),
        **CHART_LAYOUT,
    )
    return fig


def make_per_class_bar(per_class_df: pd.DataFrame):
    """Grouped bar chart: precision / recall / F1 per attack class."""
    fig = go.Figure()
    colors = {"precision": "#6366f1", "recall": "#22c55e", "f1": "#f59e0b"}
    for metric in ["precision", "recall", "f1"]:
        if metric in per_class_df.columns:
            fig.add_trace(go.Bar(
                name=metric.capitalize(),
                x=per_class_df["class"],
                y=per_class_df[metric],
                marker_color=colors[metric],
            ))
    fig.update_layout(
        barmode="group",
        title="Per-Class Metrics",
        yaxis=dict(range=[0, 1.05]),
        height=380,
        **CHART_LAYOUT,
    )
    return fig


# ─── PDF Report Generation ──────────────────────────────────────────────────────

def _pdf_safe(text: str) -> str:
    """Strip characters outside Latin-1 range (e.g. emoji, flag sequences) for Helvetica PDF font."""
    import unicodedata
    # Replace flag emoji sequences (regional indicator pairs) with country code in brackets
    result = []
    i = 0
    s = str(text)
    while i < len(s):
        cp = ord(s[i])
        # Regional indicator symbols: U+1F1E6–U+1F1FF (flags are pairs)
        if 0x1F1E6 <= cp <= 0x1F1FF:
            # Grab up to 2 regional indicators and convert to ASCII letters
            letters = []
            while i < len(s) and 0x1F1E6 <= ord(s[i]) <= 0x1F1FF:
                letters.append(chr(ord(s[i]) - 0x1F1E6 + ord('A')))
                i += 1
            result.append(f"[{''.join(letters)}]")
        elif cp > 255:
            # Replace any other non-Latin-1 char with '?'
            result.append('?')
            i += 1
        else:
            result.append(s[i])
            i += 1
    return ''.join(result)


def generate_pdf_report(
    model_metrics: dict,
    attribution_df: pd.DataFrame,
    timeline_events: list,
    kill_chain_summary: pd.DataFrame,
) -> bytes:
    """Generate a comprehensive PDF forensic report and return as bytes."""
    from fpdf import FPDF  # lazy import — only needed when generating a PDF

    class ForensicReport(FPDF):
        def header(self):
            self.set_fill_color(15, 23, 42)
            self.rect(0, 0, 210, 297, "F")
            self.set_font("Helvetica", "B", 16)
            self.set_text_color(99, 102, 241)
            self.cell(0, 12, "FORENSIC ANALYSIS REPORT", ln=True, align="C")
            self.set_font("Helvetica", "", 9)
            self.set_text_color(148, 163, 184)
            self.cell(0, 6, f"Hybrid CNN-LSTM Network Attack Attribution System | Generated: {datetime.now():%Y-%m-%d %H:%M:%S}", ln=True, align="C")
            self.ln(4)
            self.set_draw_color(99, 102, 241)
            self.set_line_width(0.5)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(4)

        def footer(self):
            self.set_y(-15)
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(100, 116, 139)
            self.cell(0, 10, f"Page {self.page_no()} | CONFIDENTIAL - For Authorized Personnel Only", align="C")

        def section_title(self, title: str):
            self.ln(4)
            self.set_font("Helvetica", "B", 12)
            self.set_text_color(99, 102, 241)
            self.cell(0, 8, _pdf_safe(title), ln=True)
            self.set_draw_color(51, 65, 85)
            self.line(10, self.get_y(), 200, self.get_y())
            self.ln(3)

        def body_text(self, text: str):
            self.set_font("Helvetica", "", 10)
            self.set_text_color(226, 232, 240)
            self.multi_cell(0, 6, _pdf_safe(text))
            self.ln(2)

        def kv_row(self, key: str, value: str, highlight: bool = False):
            # Two-column row: key (55mm) | value (130mm)
            y_start = self.get_y()
            self.set_font("Helvetica", "B", 9)
            self.set_text_color(148, 163, 184)
            self.set_xy(10, y_start)
            self.multi_cell(55, 6, _pdf_safe(key + ":"), border=0)
            y_after_key = self.get_y()
            self.set_font("Helvetica", "", 9)
            if highlight:
                self.set_text_color(34, 197, 94)
            else:
                self.set_text_color(226, 232, 240)
            self.set_xy(65, y_start)
            self.multi_cell(130, 6, _pdf_safe(str(value)), border=0)
            y_after_val = self.get_y()
            self.set_y(max(y_after_key, y_after_val))


    pdf = ForensicReport(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Executive Summary ──────────────────────────────────────────────────────
    pdf.section_title("1. Executive Summary")
    total_events = len(timeline_events)
    unique_attackers = attribution_df["src_ip"].nunique() if not attribution_df.empty else 0
    pdf.body_text(
        f"This report presents the findings of an automated network intrusion investigation conducted "
        f"using the Hybrid CNN-LSTM deep learning model. A total of {total_events} malicious events were identified "
        f"originating from {unique_attackers} unique source IP addresses. The investigation covers multi-stage "
        f"attack sequences including Reconnaissance, Exploitation, and Exfiltration phases consistent with "
        f"Advanced Persistent Threat (APT) tradecraft."
    )

    # ── Model Performance ──────────────────────────────────────────────────────
    pdf.section_title("2. Model Performance Metrics")
    if model_metrics:
        metrics = [
            ("Accuracy",   f"{model_metrics.get('accuracy', 0):.4f}"),
            ("Precision",  f"{model_metrics.get('precision', 0):.4f}"),
            ("Recall",     f"{model_metrics.get('recall', 0):.4f}"),
            ("F1-Score",   f"{model_metrics.get('f1_score', 0):.4f}"),
            ("AUC-ROC",    f"{model_metrics.get('auc_roc', 0) or 0:.4f}"),
            ("MCC",        f"{model_metrics.get('mcc', 0):.4f}"),
        ]
        for k, v in metrics:
            pdf.kv_row(k, v)
    else:
        pdf.body_text("Model not yet trained. Run training from the Model Training page.")

    # ── Attack Attribution ─────────────────────────────────────────────────────
    pdf.section_title("3. Attack Source Attribution")
    if not attribution_df.empty:
        for _, row in attribution_df.iterrows():
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(99, 102, 241)
            pdf.cell(0, 7, _pdf_safe(f"  {row['flag']}  {row['src_ip']} - {row['country']}"), ln=True)
            pdf.kv_row("  Threat Actor",     row.get("threat_actor", "Unknown"))
            pdf.kv_row("  Attribution Conf", f"{row.get('attribution_conf', 0)*100:.1f}%", highlight=True)
            pdf.kv_row("  ASN",             row.get("asn", "Unknown"))
            pdf.kv_row("  Attack Types",    row.get("attack_types", "Unknown"))
            pdf.kv_row("  Events Detected", str(row.get("event_count", 0)))
            pdf.kv_row("  IOC Count",       str(row.get("ioc_count", 0)))
            evidences = row.get("evidence", [])
            if evidences:
                pdf.set_font("Helvetica", "I", 8)
                pdf.set_text_color(148, 163, 184)
                for ev in evidences[:2]:
                    pdf.multi_cell(0, 5, _pdf_safe(f"    * {ev}"))
            pdf.ln(3)

    # ── Kill Chain Summary ─────────────────────────────────────────────────────
    pdf.section_title("4. MITRE ATT&CK Kill Chain Analysis")
    if not kill_chain_summary.empty:
        for _, row in kill_chain_summary.iterrows():
            pdf.kv_row(f"  {row['phase']}", f"{int(row['count'])} events | Avg conf: {row['avg_confidence']:.2f}")
    else:
        pdf.body_text("No kill chain data available.")

    # ── Recommendations ────────────────────────────────────────────────────────
    pdf.section_title("5. Recommendations")
    recommendations = [
        "Immediately block all identified malicious source IPs at network perimeter.",
        "Enable geo-blocking for identified high-risk countries at firewall level.",
        "Rotate all credentials on systems contacted during the brute force phase.",
        "Conduct memory forensics on compromised endpoints identified during APT phase.",
        "Review and harden SSH/RDP access - implement MFA and key-based auth only.",
        "Deploy network segmentation to isolate critical assets from internet-facing systems.",
        "Submit identified IOCs to threat intelligence platforms (MISP, OpenCTI).",
        "Schedule 72-hour enhanced monitoring for all identified victim IP ranges.",
    ]
    for i, rec in enumerate(recommendations, 1):
        pdf.body_text(f"{i}. {rec}")

    # ── Disclaimer ─────────────────────────────────────────────────────────────
    pdf.section_title("6. Disclaimer")
    pdf.body_text(
        "This report was generated automatically by the Hybrid CNN-LSTM Network Attack Attribution System. "
        "All findings are probabilistic and subject to analyst review. Attribution confidence scores represent "
        "model certainty and not legal evidence. This document is CONFIDENTIAL and intended for authorized "
        "security personnel only."
    )

    return pdf.output(dest="S").encode("latin-1")
