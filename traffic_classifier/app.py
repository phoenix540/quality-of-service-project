import streamlit as st
import pandas as pd
import plotly.express as px
import time
from engine_manager import EngineManager

# --- UI Config & Custom CSS ---
st.set_page_config(page_title="QoSBuddy 2026", layout="wide")
st.markdown("""
    <style>
    .stApp { background: #0e1117; color: white; }
    .glass-card {
        background: rgba(255, 255, 255, 0.05);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px; padding: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 1. RENDER UI IMMEDIATELY ---
st.sidebar.title("📡 QoSBuddy Control")
iface = st.sidebar.text_input("Interface Name", value="Wi-Fi")

# --- 2. RESILIENT INITIALIZATION ---
if "manager" not in st.session_state:
    try:
        st.session_state.manager = EngineManager()
    except Exception as e:
        st.error(f"Failed to initialize Engine: {e}")
        st.stop()

# Start Button
if st.sidebar.button("🚀 Start Monitoring"):
    st.session_state.manager.start_capture(iface=iface)
    st.sidebar.success("Engine Started!")

st.title("Network Traffic Dashboard")

# --- 3. DATA PROCESSING ---
data = st.session_state.manager.get_data()
df = pd.DataFrame(data)

# Pre-process IP addresses for Topology Mapping
if not df.empty:
    try:
        df[['src_endpoint', 'dst_endpoint']] = df['connection'].str.split(' → ', expand=True)
        df['src_ip'] = df['src_endpoint'].str.split(':').str[0]
    except Exception:
        df['src_ip'] = "Unknown"

# --- 4. ADVANCED DASHBOARD TABS ---
tab_predict, tab_live, tab_hist = st.tabs([
    "🧬 Topology & Confidence", 
    "🌊 Telemetry Stream", 
    "📜 Raw Ledger"
])

if df.empty:
    st.info("Waiting for traffic... (Ensure you are running as Admin and clicked 'Start Monitoring')")
else:
    with tab_predict:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### Flow Volume by Source & Class (Log Scale)")
            
            # 1. Aggregate the data so we don't draw overlapping bars
            agg_df = df.groupby(['src_ip', 'prediction', 'proto'])['bytes'].sum().reset_index()
            
            # 2. ADVANCED CHART: Log-Scaled Horizontal Bar
            fig_bar = px.bar(
                agg_df, 
                x="bytes", 
                y="src_ip", 
                color="prediction", 
                facet_col="proto", # Automatically creates separate panels for TCP vs UDP
                orientation="h",
                log_x=True, # THE MAGIC FIX: Makes tiny "mice" flows visible next to "elephants"
                text_auto='.2s' # Automatically adds K/M/G labels to the bars
            )
            
            # 3. Clean up the styling for the dark theme
            fig_bar.update_layout(
                xaxis_title="Total Bytes (Log10)",
                yaxis_title="Source IP",
                margin=dict(t=20, l=10, r=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)"
            )
            # Remove the background grid lines for a cleaner look
            fig_bar.update_xaxes(showgrid=False) 
            fig_bar.update_yaxes(showgrid=False)
            
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col2:
            st.markdown("##### Model Certainty (Small Multiples)")
            
            # UPGRADED CHART: Faceted Histograms
            fig_hist = px.histogram(
                df, 
                x="confidence", 
                color="prediction",
                facet_row="prediction", # This creates the separate rows
                nbins=25, # Groups the scores into 25 neat buckets
                opacity=0.85
            )
            
            # Professional Data Science Styling
            fig_hist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False, # We don't need a legend since the rows are labeled
                height=500,
                margin=dict(t=20, l=10, r=20, b=10)
            )
            
            # Clean up the axes to make it look like a modern dashboard
            fig_hist.update_yaxes(showticklabels=False, title="", showgrid=False)
            fig_hist.update_xaxes(title="Confidence Score (0.0 to 1.0)", showgrid=True, gridcolor="rgba(255,255,255,0.1)")
            
            # Strip the ugly "prediction=" text from the row labels
            fig_hist.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))

            st.plotly_chart(fig_hist, use_container_width=True)

    with tab_live:
        st.markdown("##### Multi-Variate Telemetry")
        # Advanced Chart: Bubble Scatter Map
        fig_scatter = px.scatter(
            df.tail(50), x="timestamp", y="growth", size="bytes", 
            color="prediction", hover_name="connection", size_max=40, template="plotly_dark"
        )
        fig_scatter.update_layout(
            yaxis_title="Throughput Growth (KB/s)", xaxis_title="Local Time",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tab_hist:
        # Re-order columns to look clean
        clean_cols = ['timestamp', 'src_endpoint', 'dst_endpoint', 'proto', 'prediction', 'confidence', 'growth', 'bytes']
        available_cols = [c for c in clean_cols if c in df.columns]
        
        display_df = df[available_cols].copy()

        # 1. Create a function to color-code the traffic classes
        def color_prediction(val):
            colors = {
                'Browsing': 'color: #3498db; font-weight: bold;',    # Blue
                'FileTransfer': 'color: #e67e22; font-weight: bold;', # Orange
                'P2P': 'color: #e74c3c; font-weight: bold;',          # Red
                'Streaming': 'color: #9b59b6; font-weight: bold;',    # Purple
                'VoIP': 'color: #2ecc71; font-weight: bold;'          # Green
            }
            return colors.get(val, '') # Returns empty string if class isn't in dict

        # Apply the color styling to the dataframe
        styled_df = display_df.style.map(color_prediction, subset=['prediction'])

        # 2. Render the Dataframe with Progress Bars and Number Formatting
        st.dataframe(
            styled_df,
            use_container_width=True,
            hide_index=True, # Hides the ugly 0, 1, 2, 3 row numbers
            column_config={
                "confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    help="XGBoost Prediction Certainty",
                    format="%.2f",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "growth": st.column_config.NumberColumn(
                    "Growth (KB/s)",
                    format="%.4f" # Trims to 4 decimal places
                ),
                "bytes": st.column_config.NumberColumn(
                    "Total Bytes",
                    format="%d"
                )
            }
        )

# --- 5. AUTOMATIC REFRESH ---
# This block replaces your manual refresh button. 
# It checks if the sniffer is running, and if it is, it updates the page every 2 seconds.
col1, col2 = st.columns([1, 5])
with col1:
    if st.button("🔄 Force Refresh"):
        st.rerun()

if st.session_state.manager.thread and st.session_state.manager.thread.is_alive():
    time.sleep(2)
    st.rerun()