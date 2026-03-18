"""
app.py
======
Main Streamlit dashboard for the AI System Anomaly Detector.
Visualises anomaly detection results with interactive Plotly charts.
"""

import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Local imports (pipeline modules) ──────────────────────────────────────────
from log_parser import LogParser
from features import FeatureExtractor
from model_train import ModelTrainer

# ── Configuration ──────────────────────────────────────────────────────────────
CONFIG = {
    "results_path": os.path.join("data", "results.csv"),
    "parsed_logs_path": os.path.join("data", "parsed_logs.csv"),
    "features_path": os.path.join("data", "features.csv"),
    "labels_path": os.path.join("data", "anomaly_label.csv"),
    "metrics_path": os.path.join("data", "metrics_summary.json"),
    "model_path": os.path.join("model", "isolation_forest.pkl"),
    "feature_columns": [
        "log_count", "error_count", "warn_count", "info_count",
        "unique_components", "duration_sec", "avg_time_gap", "error_ratio",
    ],
}

# ── Startup Banner ─────────────────────────────────────────────────────────────
BANNER = """
╔══════════════════════════════════════════════════╗
║        🔍 AI SYSTEM ANOMALY DETECTOR 🔍          ║
║   Real-time ML-powered log anomaly detection     ║
╚══════════════════════════════════════════════════╝
"""
print(BANNER)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI System Anomaly Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Cached Data Loaders ───────────────────────────────────────────────────────
@st.cache_data
def load_results(path):
    """Load the results CSV with anomaly scores and predictions."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data
def load_parsed_logs(path):
    """Load the parsed logs CSV."""
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return pd.DataFrame()


@st.cache_data
def load_metrics(path):
    """Load evaluation metrics JSON."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def auto_run_pipeline():
    """
    Automatically run the full pipeline if model files are missing.
    Uses sample data to generate everything from scratch.
    """
    if os.path.exists(CONFIG["model_path"]) and os.path.exists(CONFIG["results_path"]):
        return  # Everything already exists

    with st.spinner("🔄 First run — generating sample data and training model..."):
        progress = st.progress(0, text="Generating sample data...")

        # Step 1: Generate sample data
        from generate_sample import generate_sample_data
        generate_sample_data()
        progress.progress(25, text="Parsing logs...")

        # Step 2: Parse logs
        parser = LogParser()
        parser.parse()
        parser.save()
        progress.progress(50, text="Extracting features...")

        # Step 3: Extract features
        extractor = FeatureExtractor()
        extractor.extract()
        extractor.save()
        progress.progress(75, text="Training Isolation Forest...")

        # Step 4: Train model
        trainer = ModelTrainer()
        trainer.load_features()
        trainer.train()
        trainer.evaluate_with_labels()
        trainer.save()
        progress.progress(90, text="Running evaluation...")

        # Step 5: Evaluate
        try:
            from evaluate import run_evaluation
            run_evaluation()
        except Exception:
            pass  # Evaluation is optional for dashboard

        progress.progress(100, text="✅ Pipeline complete!")
        st.cache_data.clear()


def run_pipeline_on_upload(uploaded_file, contamination):
    """
    Run the full pipeline on an uploaded log file.

    Args:
        uploaded_file: Streamlit UploadedFile object.
        contamination: Anomaly contamination parameter for Isolation Forest.

    Returns:
        pd.DataFrame with results.
    """
    # Save uploaded file temporarily
    temp_path = os.path.join("data", "uploaded_log.log")
    os.makedirs("data", exist_ok=True)
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    with st.spinner("🔄 Processing uploaded log file..."):
        progress = st.progress(0, text="Parsing uploaded log...")

        # Parse
        parser = LogParser(temp_path)
        df_parsed = parser.parse()
        parser.save()
        progress.progress(33, text="Extracting features...")

        if df_parsed.empty:
            st.error("❌ Could not parse any log entries from the uploaded file.")
            return pd.DataFrame()

        # Feature extraction
        extractor = FeatureExtractor()
        df_features = extractor.extract()
        extractor.save()
        progress.progress(66, text="Running anomaly detection...")

        if df_features.empty:
            st.error("❌ No features could be extracted.")
            return pd.DataFrame()

        # Train & predict
        trainer = ModelTrainer(contamination=contamination)
        trainer.load_features()
        trainer.train()
        trainer.evaluate_with_labels()
        trainer.save()
        progress.progress(100, text="✅ Done!")

    st.cache_data.clear()
    return load_results(CONFIG["results_path"])


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("# 🔍 Anomaly Detector")
    st.markdown(
        "AI-powered system log anomaly detection using "
        "**Isolation Forest** & **LSTM Autoencoder**."
    )
    st.markdown("---")

    # File uploader
    uploaded_file = st.file_uploader(
        "📂 Upload a log file",
        type=["log", "txt"],
        help="Upload an HDFS-style .log or .txt file for analysis.",
    )

    # Contamination slider
    contamination = st.slider(
        "🎚️ Anomaly Sensitivity (contamination)",
        min_value=0.01,
        max_value=0.30,
        value=0.10,
        step=0.01,
        help="Expected proportion of anomalies in the data. Higher = more anomalies flagged.",
    )

    # Model selector
    model_type = st.selectbox(
        "🧠 Model Type",
        ["Isolation Forest", "LSTM Autoencoder"],
        help="Primary model for anomaly detection.",
    )

    # Run button
    run_btn = st.button("🚀 Run Detection on Uploaded File", use_container_width=True)

    st.markdown("---")

    # Show raw logs checkbox
    show_raw = st.checkbox("📋 Show Raw Log Table", value=False)

    st.markdown("---")

    # About section
    with st.expander("ℹ️ About"):
        st.markdown(
            """
            **AI System Anomaly Detector** analyses server/HDFS logs
            to identify anomalous sessions using machine learning.

            **Models:**
            - 🌲 Isolation Forest — unsupervised tree-based anomaly detection
            - 🧠 LSTM Autoencoder — sequence reconstruction-based detection

            **Stack:** Python · Streamlit · scikit-learn · PyTorch · Plotly

            Built for B.Tech Project.
            """
        )


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PAGE
# ══════════════════════════════════════════════════════════════════════════════

# Auto-run pipeline if needed
auto_run_pipeline()

# Handle uploaded file
if uploaded_file and run_btn:
    results_df = run_pipeline_on_upload(uploaded_file, contamination)
else:
    results_df = load_results(CONFIG["results_path"])

# ── If still no data, show a helpful message ──────────────────────────────────
if results_df.empty:
    st.warning("⚠️ No results available. Upload a log file or wait for the pipeline to complete.")
    st.stop()

# ── Derive metrics ────────────────────────────────────────────────────────────
total_sessions = len(results_df)
n_anomalies = int((results_df["is_anomaly"] == -1).sum())
n_normal = total_sessions - n_anomalies
anomaly_pct = n_anomalies / total_sessions * 100 if total_sessions > 0 else 0
metrics = load_metrics(CONFIG["metrics_path"])
f1_val = metrics.get("f1", None)

# ── ALERT BANNER ──────────────────────────────────────────────────────────────
st.markdown("## 🔍 AI System Anomaly Detector")

if n_anomalies > 0:
    st.error(
        f"⚠️ ALERT: **{n_anomalies}** anomalous sessions detected! "
        f"Immediate investigation recommended."
    )
else:
    st.success("✅ All systems normal. No anomalies detected.")

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 1 — KPI METRICS
# ══════════════════════════════════════════════════════════════════════════════
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📊 Total Sessions", total_sessions)

with col2:
    st.metric("🚨 Anomalies Detected", n_anomalies, delta=f"{anomaly_pct:.1f}%", delta_color="inverse")

with col3:
    st.metric("✅ Normal Sessions", n_normal)

with col4:
    if f1_val is not None:
        st.metric("🎯 Model F1 Score", f"{f1_val:.4f}")
    else:
        st.metric("🎯 Model F1 Score", "N/A")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 2 — ANOMALY TIMELINE CHART
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📈 Session Anomaly Scores — Decision Boundary View")

results_df["label_text"] = results_df["is_anomaly"].apply(
    lambda x: "Anomaly" if x == -1 else "Normal"
)
results_df["session_index"] = range(len(results_df))

color_map = {"Anomaly": "#e74c3c", "Normal": "#2ecc71"}

fig_timeline = px.scatter(
    results_df,
    x="session_index",
    y="anomaly_score",
    color="label_text",
    color_discrete_map=color_map,
    hover_data=["block_id", "log_count", "error_count"],
    labels={
        "session_index": "Session Index",
        "anomaly_score": "Anomaly Score",
        "label_text": "Classification",
    },
)

fig_timeline.add_hline(
    y=0, line_dash="dash", line_color="#f39c12", line_width=2,
    annotation_text="Decision Boundary",
    annotation_position="top left",
    annotation_font_color="#f39c12",
)

fig_timeline.update_layout(
    template="plotly_dark",
    plot_bgcolor="#0e1117",
    paper_bgcolor="#0e1117",
    height=450,
    margin=dict(l=20, r=20, t=40, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)

st.plotly_chart(fig_timeline, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 3 — ERROR DISTRIBUTION + PIE CHART
# ══════════════════════════════════════════════════════════════════════════════
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📊 Error Count Distribution: Normal vs Anomalous")

    fig_bar = px.histogram(
        results_df,
        x="error_count",
        color="label_text",
        color_discrete_map=color_map,
        barmode="overlay",
        nbins=30,
        labels={"error_count": "Error Count", "label_text": "Classification"},
    )
    fig_bar.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_right:
    st.subheader("🥧 Session Classification Split")

    pie_data = pd.DataFrame({
        "Category": ["Normal", "Anomaly"],
        "Count": [n_normal, n_anomalies],
    })
    fig_pie = px.pie(
        pie_data,
        names="Category",
        values="Count",
        color="Category",
        color_discrete_map={"Normal": "#2ecc71", "Anomaly": "#e74c3c"},
        hole=0.4,
    )
    fig_pie.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 4 — ANOMALY DETAILS TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("🚨 Flagged Anomalous Sessions")

anomaly_df = results_df[results_df["is_anomaly"] == -1].copy()

if anomaly_df.empty:
    st.info("No anomalous sessions found with current sensitivity settings.")
else:
    display_cols = [
        "block_id", "log_count", "error_count", "warn_count",
        "duration_sec", "anomaly_score",
    ]
    # Only show columns that exist
    display_cols = [c for c in display_cols if c in anomaly_df.columns]
    anomaly_display = anomaly_df[display_cols].sort_values("anomaly_score", ascending=True)
    anomaly_display = anomaly_display.reset_index(drop=True)

    st.dataframe(
        anomaly_display.style.background_gradient(
            subset=["anomaly_score"], cmap="RdYlGn", vmin=anomaly_display["anomaly_score"].min(),
            vmax=0,
        ).format({"anomaly_score": "{:.4f}", "duration_sec": "{:.1f}"}),
        use_container_width=True,
        height=min(400, 35 * len(anomaly_display) + 38),
    )

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 5 — FEATURE CORRELATION HEATMAP
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("🔥 Feature Correlation Matrix")

available_features = [c for c in CONFIG["feature_columns"] if c in results_df.columns]
if available_features:
    corr_matrix = results_df[available_features].corr()

    fig_heatmap = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns.tolist(),
        y=corr_matrix.columns.tolist(),
        colorscale="RdBu_r",
        zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text}",
        textfont={"size": 10},
    ))
    fig_heatmap.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0e1117",
        paper_bgcolor="#0e1117",
        height=500,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis=dict(tickangle=45),
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)
else:
    st.info("Feature columns not available for correlation analysis.")

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  ROW 6 — RAW LOG TABLE (conditional)
# ══════════════════════════════════════════════════════════════════════════════
if show_raw:
    st.subheader("📋 Raw Parsed Logs")

    parsed_df = load_parsed_logs(CONFIG["parsed_logs_path"])
    if parsed_df.empty:
        st.info("Parsed logs not available. Run the pipeline first.")
    else:
        # Filter by level
        levels = ["ALL"] + sorted(parsed_df["level"].unique().tolist())
        selected_level = st.selectbox("Filter by log level:", levels)

        if selected_level != "ALL":
            parsed_df = parsed_df[parsed_df["level"] == selected_level]

        st.dataframe(parsed_df, use_container_width=True, height=400)

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "🔍 AI System Anomaly Detector • Built with Streamlit + scikit-learn + Plotly"
    "</div>",
    unsafe_allow_html=True,
)
