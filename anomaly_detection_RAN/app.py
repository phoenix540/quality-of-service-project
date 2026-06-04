"""
app.py – Streamlit UI for LTE Anomaly Detection.
Provides three tabs: 1. Train, 2. Detect anomalies, 3. Visualize results.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
import requests
import os
import config
from groq import Groq
from data_utils import generate_fake_data, load_csv_data, preprocess, save_scaler
from dataset import LTEWindowDataset
from model import build_model
from trainer import train_model
from detector import compute_scores, compute_threshold, detect_anomalies, score_to_timeline
from detector import run_full_pipeline

# ─── STREAMLIT CONFIG ─────────────────────────────────────────────────────────

st.set_page_config(
    page_title="LTE Anomaly Detection",
    page_icon="📡",
    layout="wide",
)

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

st.title("📡 LTE Network QoS - Anomaly Detection")
st.markdown("""
This app detects anomalies in 4G LTE radio KPIs using a **PatchTST Autoencoder**.
It trains on normal data and identifies anomalies based on high reconstruction error (MSE).
""")

# Setup device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data(use_fake: bool = False, uploaded_files = None) -> pd.DataFrame:
    """Loads fake dataset or reads uploaded CSVs."""
    if use_fake:
        return generate_fake_data(n_rows=3000, anomaly_fraction=0.03)
    else:
        if not uploaded_files:
            st.error("No CSV files uploaded.")
            st.stop()
            
        dfs = []
        for file in uploaded_files:
            try:
                tmp = pd.read_csv(file)
                operator = file.name[0] if file.name else "A"
                tmp["operator"] = operator
                tmp["source_file"] = file.name
                tmp["mobility_type"] = "car"
                dfs.append(tmp)
            except Exception as exc:
                st.warning(f"Could not load {file.name}: {exc}")
                
        if not dfs:
            st.error("Could not read any valid data from uploaded files.")
            st.stop()
            
        return pd.concat(dfs, ignore_index=True)
    
def generate_telecom_prompt(score, threshold, top_features, kpi_values):
    prompt = f"""
    You are an expert Telecommunications Network Engineer AI.
    An anomaly has been detected in a 4G LTE cell.
    
    Diagnostic Data:
    - Anomaly Score (MSE): {score:.4f} (Threshold: {threshold:.4f})
    - Top features contributing to the anomaly: {', '.join(top_features)}
    - Current KPI Values: {kpi_values}
    
    Please provide a brief, professional technical report explaining:
    1. What these specific KPIs mean in an LTE network.
    2. The potential root causes of this failure.
    3. Recommended immediate troubleshooting steps.
    """
    return prompt

def get_llm_report(prompt, provider="ollama"):
    if provider == "ollama":
        url = "http://localhost:11434/api/generate"
        payload = {"model": "llama3", "prompt": prompt, "stream": False}
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json()["response"]
        except Exception as e:
            return f"Error connecting to local Ollama: {e}"
    elif provider == "groq":
        try:
            # Using the global GROQ_API_KEY defined at the top of the file
            client = Groq(api_key=GROQ_API_KEY)
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            return f"Error connecting to Groq API: {e}"

# ─── TABS ─────────────────────────────────────────────────────────────────────

tab_train, tab_detect, tab_vis = st.tabs(["🏋️ Train Model", "🔍 Detect Anomalies", "📊 Visualize KPIs"])


# ==============================================================================
# TAB 1: TRAIN
# ==============================================================================
with tab_train:
    st.header("Model Training")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Data Source")
        data_source_train = st.radio("Select data source", ["Fake Data (Auto-gen)", "Upload CSV Files"], key="train_data_radio")
        uploaded_files_train = None
        if data_source_train == "Upload CSV Files":
            uploaded_files_train = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True, key="train_uploader")
            
        st.subheader("Hyperparameters")
        epochs = st.number_input("Epochs", min_value=1, max_value=200, value=config.EPOCHS)
        batch_size = st.number_input("Batch Size", min_value=8, max_value=128, value=config.BATCH_SIZE)
        patience = st.number_input("Early Stopping Patience", min_value=3, max_value=30, value=config.PATIENCE)
    
    with col2:
        st.subheader("Action")
        if st.button("🚀 Start Training", type="primary"):
            use_fake = (data_source_train == "Fake Data (Auto-gen)")
            
            with st.spinner("Loading data..."):
                df_train = load_data(use_fake=use_fake, uploaded_files=uploaded_files_train)
                st.success(f"Data loaded: {len(df_train):,} rows.")
            
            with st.spinner("Preprocessing & building datasets..."):
                # Preprocess & Scale
                data_array, scaler, feat_names = preprocess(df_train, fit_scaler=True)
                save_scaler(scaler, config.SCALER_PATH)
                
                # Split (Sequential)
                n_total = len(data_array)
                split_idx = int(n_total * (1 - config.VAL_SPLIT))
                train_data = data_array[:split_idx]
                val_data   = data_array[split_idx:]
                
                train_dataset = LTEWindowDataset(train_data, config.WINDOW_SIZE, config.STRIDE)
                val_dataset   = LTEWindowDataset(val_data,   config.WINDOW_SIZE, config.STRIDE)

                train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
                val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

                st.info(f"Train/Val windows: {len(train_dataset)} / {len(val_dataset)}")
                
                if len(val_dataset) == 0:
                    st.error("Validation dataset is too small! Increase the number of rows or reduce WINDOW_SIZE/VAL_SPLIT.")
                    st.stop()
            
            with st.spinner(f"Training on {device} (Epochs: {epochs})..."):
                # Overwrite config temporarily
                config.EPOCHS = epochs
                config.BATCH_SIZE = batch_size
                config.PATIENCE = patience
                
                model = build_model().to(device)
                
                train_losses, val_losses = train_model(
                    model, train_loader, val_loader, device=device, cfg=config
                )
                
            st.success("Training Complete! Best model saved.")
            
            # Plot Loss Curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=train_losses, mode='lines', name='Train Loss'))
            fig.add_trace(go.Scatter(y=val_losses, mode='lines', name='Val Loss'))
            fig.update_layout(title="Training & Validation Loss (MSE)", xaxis_title="Epoch", yaxis_title="Loss")
            st.plotly_chart(fig, width='stretch')


# ==============================================================================
# TAB 2: DETECT
# ==============================================================================
with tab_detect:
    st.header("Anomaly Detection Inference")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        data_source_detect = st.radio("Select data for inference", ["Fake Data", "Upload CSV Files"], key="detect_data_radio")
        uploaded_files_detect = None
        if data_source_detect == "Upload CSV Files":
            uploaded_files_detect = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True, key="detect_uploader")
            
        threshold_pct = st.slider(
            "Anomaly Threshold (Percentile)", 
            min_value=50.0, max_value=99.9, value=float(config.ANOMALY_THRESHOLD_PERCENTILE), step=0.1
        )
    
    with col2:
        st.markdown("<br><br>", unsafe_allow_html=True)
        if st.button("🔎 Run Detection Pipeline", type="primary"):
            
            if not os.path.exists(config.MODEL_PATH):
                st.error("Model file not found! Please run Training first.")
                st.stop()
            if not os.path.exists(config.SCALER_PATH):
                st.error("Scaler file not found! Please run Training first.")
                st.stop()
                
            use_fake = (data_source_detect == "Fake Data")
            
            with st.spinner("Loading data..."):
                df_infer = load_data(use_fake=use_fake, uploaded_files=uploaded_files_detect)
            
            with st.spinner("Running Inference Pipeline..."):
                try:
                    pipeline_results = run_full_pipeline(
                        df_infer, config.MODEL_PATH, config.SCALER_PATH, device, threshold_pct=threshold_pct
                    )
                    st.session_state["results"] = pipeline_results # Cache results for tab 3
                except Exception as e:
                    st.error(f"Inference error: {e}")
                    st.stop()
            
            df_res = pipeline_results["df_results"]
            threshold = pipeline_results["threshold"]
            
            n_anomalies = df_res["Is_Anomaly"].sum()
            n_total = len(df_res)
            
            # Metrics
            st.success("Detection Complete!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Rows Eval", f"{n_total:,}")
            m2.metric("Anomalies Found", f"{n_anomalies:,}")
            m3.metric("Anomaly %", f"{(n_anomalies/n_total)*100:.2f}%")
            
            # Scatter Plot: Anomaly Scores
            fig_scores = px.scatter(
                df_res, x=df_res.index, y="Anomaly_Score", color="Is_Anomaly",
                color_discrete_map={False: 'blue', True: 'red'},
                title=f"Anomaly Scores Timeline (Threshold = {threshold:.5f})"
            )
            fig_scores.add_hline(y=threshold, line_dash="dash", line_color="orange")
            st.plotly_chart(fig_scores, width='stretch')
            
            # Data Table Preview
            st.subheader("Anomaly Filtered Data Preview")
            st.dataframe(df_res[df_res["Is_Anomaly"] == True].head(50))


# ==============================================================================
# TAB 3: VISUALIZE
# ==============================================================================

with tab_vis:
    st.header("KPI Visualization & Analysis")
    st.markdown("Run Detection in the **Detect tab** first to populate this section.")
    
    if "results" in st.session_state:
        res = st.session_state["results"]
        df_vis = res["df_results"]
        
        # Make sure 'threshold' is grabbed safely with a fallback just in case
        threshold = res.get("threshold", 0.0) 
        
        # 1. KPI Distribution selector
        kpi_to_plot = st.selectbox("Select KPI to inspect", config.KPI_COLUMNS)
        
        if kpi_to_plot in df_vis.columns:
            # Timeline of KPI Colored by Anomaly
            fig_kpi = px.scatter(
                df_vis, x=df_vis.index, y=kpi_to_plot, color="Is_Anomaly",
                color_discrete_map={False: 'lightgray', True: 'red'},
                title=f"{kpi_to_plot} over Time (Anomalies in Red)"
            )
            st.plotly_chart(fig_kpi, width='stretch')
            st.divider()
            
            # 2. Generative AI Reporting Section
            st.subheader("🤖 Generative AI Incident Report")
            
            anomalies = df_vis[df_vis["Is_Anomaly"] == True]
            
            if not anomalies.empty:
                selected_idx = st.selectbox(
                    "Select an anomalous data point (Index) to investigate:", 
                    anomalies.index
                )
                
                llm_provider = st.radio("Select LLM Engine:", ("Ollama (Local)", "Groq (Cloud)"), horizontal=True)
                provider_key = "ollama" if "Ollama" in llm_provider else "groq"

                if st.button("Generate Root Cause Report"):
                    with st.spinner(f"Generating technical report using {llm_provider}..."):
                        
                        row_data = df_vis.loc[selected_idx]
                        score = row_data.get("Anomaly_Score", 0)
                        
                        kpi_dict = {col: row_data[col] for col in config.KPI_COLUMNS if col in row_data}
                        top_features = ["RSRP", "RSRQ", "CQI"] # Update if dynamic extraction is added
                        
                        prompt = generate_telecom_prompt(score, threshold, top_features, kpi_dict)
                        report = get_llm_report(prompt, provider=provider_key)
                        
                        st.markdown("### Incident Analysis")
                        st.info(report)
            else:
                st.success("Network looks healthy! No anomalies detected to report on.")
                
    else:
        st.info("No results to visualize. Go to 'Detect Anomalies' tab and run the pipeline.")