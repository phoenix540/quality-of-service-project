"""
app.py - Unified Network Intelligence Suite
"""

import sys
import os
import ctypes
import shutil
import importlib.util
import contextlib
import time
from dotenv import load_dotenv
from streamlit_autorefresh import st_autorefresh
from streamlit_option_menu import option_menu
load_dotenv()

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import requests
from datetime import datetime, timedelta

# --- PATHS ---
ROOT   = os.path.dirname(os.path.abspath(__file__))
TC_DIR = os.path.join(ROOT, "traffic_classifier")
AD_DIR = os.path.join(ROOT, "anomaly_detection_RAN")
FC_DIR = os.path.join(ROOT, "forecast")
IQ_DIR = os.path.join(ROOT, "Insight-QOS")

# --- DOCKER SERVICE URLs ---
PROMETHEUS_URL = "http://localhost:9090"
QOS_URL        = "http://localhost:8000"
REPORT_URL     = "http://localhost:8001"
CLASSIFIER_URL = "http://localhost:8002"
RAN_URL        = "http://localhost:8003"


# --- MONITORING HELPERS ---

def fetch(url, timeout=5):
    try:
        r = requests.get(url, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def prom_instant(query):
    try:
        r = requests.get(f"{PROMETHEUS_URL}/api/v1/query", params={"query": query}, timeout=5)
        data = r.json()
        if data["status"] == "success":
            return data["data"]["result"]
    except Exception:
        pass
    return []


def prom_range(query, minutes=60, step="60s"):
    end   = datetime.utcnow()
    start = end - timedelta(minutes=minutes)
    try:
        r = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={"query": query, "start": start.isoformat()+"Z",
                    "end": end.isoformat()+"Z", "step": step},
            timeout=10,
        )
        data = r.json()
        if data["status"] == "success":
            return data["data"]["result"]
    except Exception:
        pass
    return []


def ts_chart(results, title, unit="", label_key="instance"):
    fig = go.Figure()
    for series in results:
        label  = series["metric"].get(label_key, str(series["metric"]))
        times  = [datetime.utcfromtimestamp(float(v[0])) for v in series["values"]]
        values = [float(v[1]) for v in series["values"]]
        fig.add_trace(go.Scatter(x=times, y=values, name=label, mode="lines"))
    fig.update_layout(title=title, xaxis_title="Time (UTC)", yaxis_title=unit,
                      height=300, margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", y=-0.3),
                      paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG,
                      font_color=_FONT_COLOR)
    return fig


def risk_icon(score):
    if score < 0.3: return "\U0001f7e2"
    if score < 0.6: return "\U0001f7e1"
    return "\U0001f534"


def activity_icon(activity):
    icons = {"4K Streaming": "\U0001f534", "HD Streaming": "\U0001f7e0",
             "Gaming": "\U0001f7e3", "Video Call": "\U0001f535",
             "Browsing": "\U0001f7e2", "Idle": "âš«"}
    return icons.get(activity, "âšª") + " " + (activity or "Unknown")


def fmt_breach(val):
    if val == -2:               return "Improving"
    if val is None or val == -1: return "Stable"
    return f"{val:.0f} min"


# --- ML SUB-PROJECT HELPERS ---

def _load_module(alias, filepath):
    spec = importlib.util.spec_from_file_location(alias, filepath)
    if spec is None:
        raise ImportError(f"Cannot find module at: {filepath}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_path_first(directory):
    if directory in sys.path:
        sys.path.remove(directory)
    sys.path.insert(0, directory)


def _evict_config():
    for key in list(sys.modules.keys()):
        if key == "config" or key.startswith("config."):
            del sys.modules[key]


@contextlib.contextmanager
def _change_dir(directory):
    old = os.getcwd()
    os.chdir(directory)
    try:
        yield
    finally:
        os.chdir(old)


# --- PAGE CONFIG ---

st.set_page_config(page_title="InsightQOSAI", page_icon="\U0001f6f0ï¸", layout="wide")

# --- AUTH ---

_USERNAME   = os.environ.get("APP_USERNAME", "admin")
_PASSWORD   = os.environ.get("APP_PASSWORD", "insightqos2026")
_AUTH_TOKEN = __import__('hashlib').sha256(f"{_USERNAME}{_PASSWORD}insightqosai".encode()).hexdigest()[:16]

if "authenticated" not in st.session_state:
    st.session_state.authenticated = st.query_params.get("token") == _AUTH_TOKEN

if not st.session_state.authenticated:
    st.markdown("<style>.stApp{background:#0e1117;}</style>", unsafe_allow_html=True)
    st.markdown(
        '<div style="display:flex;justify-content:center;margin-bottom:16px;">'
        '<img src="data:image/png;base64,{b64}" width="300"></div>'.replace(
            "{b64}", __import__('base64').b64encode(
                open(os.path.join(ROOT, 'assets/logo.png'), 'rb').read()).decode()),
        unsafe_allow_html=True)
    _, col, _ = st.columns([1.5, 2, 1.5])
    with col:
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", placeholder="Enter password", type="password")
        if st.button("Sign In", use_container_width=True, type="primary"):
            if username == _USERNAME and password == _PASSWORD:
                st.session_state.authenticated = True
                st.query_params["token"] = _AUTH_TOKEN
                st.rerun()
            else:
                st.error("Invalid username or password.")
    st.stop()

# --- THEME ---

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

_DARK = st.session_state.dark_mode

_DARK_CSS = """<style>
.stApp, .stApp > div, .main, .block-container { background:#0e1117 !important; color:#ffffff !important; }
section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div { background:#141920 !important; }
div[data-testid="stMetricValue"] { color:#ffffff !important; }
div[data-testid="stMetricLabel"] { color:#aaaaaa !important; }
</style>"""

_LIGHT_CSS = """<style>
.stApp, .stApp > div, .main, .block-container { background:#f4f6fb !important; }

/* Sidebar â€” target every possible child */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div > div,
section[data-testid="stSidebar"] > div > div > div,
[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
.css-1d391kg, .css-1lcbmhc, .css-17eq0hr {
    background:#ffffff !important;
    border-right:1px solid #e0e0e0 !important;
}

/* option_menu container inside sidebar */
section[data-testid="stSidebar"] nav,
section[data-testid="stSidebar"] ul,
section[data-testid="stSidebar"] li { background:#ffffff !important; }

/* All text to dark */
.stApp p, .stApp span, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp label, .stApp div, .stApp li, .stApp td, .stApp th,
[data-testid="stMarkdownContainer"] * { color:#1a1a2e !important; }

/* Metrics */
div[data-testid="stMetricValue"] { color:#1a1a2e !important; }
div[data-testid="stMetricLabel"] { color:#555555 !important; }

/* Inputs */
input, textarea, select { background:#ffffff !important; color:#1a1a2e !important; border:1px solid #ccc !important; }

/* Expanders & containers */
div[data-testid="stExpander"], div[data-testid="stExpanderContent"] { background:#ffffff !important; border:1px solid #e0e0e0 !important; }

/* Tables & dataframes */
div[data-testid="stDataFrame"], .stDataFrame { background:#ffffff !important; }
div[data-testid="stDataFrame"] * { color:#1a1a2e !important; }

/* Tabs */
button[data-baseweb="tab"] { color:#1a1a2e !important; }
div[data-baseweb="tab-highlight"] { background:#3498db !important; }

/* Plotly charts background */
.js-plotly-plot .plotly, .js-plotly-plot .plotly .bg { fill:#ffffff !important; }
.plot-container { background:#ffffff !important; }

/* Info/success/warning/error boxes */
div[data-testid="stAlert"] { color:#1a1a2e !important; }
</style>"""

st.markdown(_DARK_CSS if _DARK else _LIGHT_CSS, unsafe_allow_html=True)

# Plotly layout defaults based on theme
import plotly.io as pio
_PLOTLY_THEME = "plotly_dark" if _DARK else "plotly_white"
_PAPER_BG     = "rgba(0,0,0,0)" if _DARK else "#ffffff"
_PLOT_BG      = "rgba(0,0,0,0)" if _DARK else "#f8f9fa"
_FONT_COLOR   = "#ffffff"       if _DARK else "#1a1a2e"
pio.templates.default = _PLOTLY_THEME

# --- SIDEBAR ---

_NAV_BG      = "#141920" if _DARK else "#ffffff"
_NAV_TEXT    = "#c8d0e0" if _DARK else "#4a5568"
_NAV_SEL_BG  = "#1e3a5f" if _DARK else "#dbeafe"
_NAV_SEL_TXT = "#60a5fa" if _DARK else "#1e40af"
_SEC_COLOR   = "#4a5568" if _DARK else "#9ca3af"

with st.sidebar:
    # Logo + header
    _logo_b64_s = __import__('base64').b64encode(open(os.path.join(ROOT, 'assets/logo.png'), 'rb').read()).decode()
    st.markdown(f"""
    <div style="text-align:center; padding:16px 0 8px 0;">
        <img src="data:image/png;base64,{_logo_b64_s}" width="140" style="margin:auto;">
        <div style="font-size:0.7rem; color:{_SEC_COLOR}; margin-top:6px;">
            {datetime.now().strftime('%H:%M:%S')} &nbsp;Â·&nbsp; InsightQOSAI
        </div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f"<hr style='margin:8px 0; border-color:{'rgba(255,255,255,0.1)' if _DARK else '#e5e7eb'}'>", unsafe_allow_html=True)

    # Theme toggle
    _theme_toggle = st.toggle("Light mode", value=not _DARK)
    if _theme_toggle == _DARK:
        st.session_state.dark_mode = not _theme_toggle
        st.rerun()

    st.markdown(f"<hr style='margin:8px 0; border-color:{'rgba(255,255,255,0.1)' if _DARK else '#e5e7eb'}'>", unsafe_allow_html=True)

    # Section label â€” Monitoring
    st.markdown(f"<p style='font-size:0.65rem;font-weight:700;letter-spacing:0.1em;color:{_SEC_COLOR};text-transform:uppercase;margin:4px 12px 2px 12px;'>Monitoring</p>", unsafe_allow_html=True)

    _page = option_menu(
        menu_title=None,
        options=["Home", "Overview", "Wi-Fi Devices", "Network Quality",
                 "QoS & Forecasting", "System Resources", "AI Report", "RAN Monitor",
                 "--- AI Analysis ---",
                 "Traffic Classifier", "Anomaly Detection", "Forecast", "Insight-QoS"],
        icons=["house-fill", "bar-chart-fill", "wifi", "activity",
               "lightning-fill", "pc-display", "robot", "broadcast",
               "three-dots",
               "search", "bug-fill", "graph-up-arrow", "lightbulb-fill"],
        default_index=0,
        styles={
            "container":         {"padding": "0", "background-color": "transparent"},
            "icon":              {"color": "#3b82f6", "font-size": "13px"},
            "nav-link":          {
                "font-size": "13px", "text-align": "left",
                "margin": "1px 0", "padding": "7px 14px",
                "border-radius": "8px", "color": _NAV_TEXT,
                "font-weight": "400",
            },
            "nav-link-selected": {
                "background-color": _NAV_SEL_BG,
                "color": _NAV_SEL_TXT,
                "font-weight": "600",
                "border-radius": "8px",
            },
            "separator": {"margin": "4px 0"},
        },
    )

    # Treat separator as non-navigable â€” if selected, default to Home
    if _page == "--- AI Analysis ---":
        _page = "Home"

    st.markdown(f"<hr style='margin:8px 0; border-color:{'rgba(255,255,255,0.1)' if _DARK else '#e5e7eb'}'>", unsafe_allow_html=True)

    # Auto-refresh
    _auto_refresh = st.toggle("Auto-refresh", value=False)
    _refresh_interval = st.select_slider(
        "Interval (s)", options=[10, 30, 60, 120], value=30
    ) if _auto_refresh else 30

    st.markdown(f"<hr style='margin:8px 0; border-color:{'rgba(255,255,255,0.1)' if _DARK else '#e5e7eb'}'>", unsafe_allow_html=True)

    # Sign out at the bottom
    if st.button("Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.query_params.clear()
        st.rerun()

# --- CACHED DATA ---

@st.cache_data(ttl=30, show_spinner=False)
def _fetch_congestion():
    return fetch(f"{QOS_URL}/congestion")

@st.cache_data(ttl=30, show_spinner=False)
def _fetch_ran():
    return fetch(f"{RAN_URL}/status")

_congestion = _fetch_congestion()
_ran        = _fetch_ran()


# ==============================================================================
# HOME
# ==============================================================================
if _page == "Home":
    _logo_b64 = __import__('base64').b64encode(open(os.path.join(ROOT, 'assets/logo.png'), 'rb').read()).decode()
    st.markdown(f"""
    <div style="display:flex; flex-direction:column; align-items:center; padding:20px 0 10px 0;">
        <img src="data:image/png;base64,{_logo_b64}" width="320" style="display:block;">
        <p style="color:#aaa; font-size:1.1rem; margin-top:8px;">Intelligent Network Quality of Service Platform</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div style="background:rgba(52,152,219,0.1);border:1px solid rgba(52,152,219,0.3);
border-radius:12px;padding:24px;text-align:center;min-height:180px;">
<div style="font-size:2rem;">&#128269;</div>
<h3 style="margin:8px 0 8px 0;">Real-Time Detection</h3>
<p style="color:#aaa;font-size:0.9rem;margin:0;">Detects network anomalies in real time before they impact users.</p>
</div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div style="background:rgba(46,204,113,0.1);border:1px solid rgba(46,204,113,0.3);
border-radius:12px;padding:24px;text-align:center;min-height:180px;">
<div style="font-size:2rem;">&#129302;</div>
<h3 style="margin:8px 0 8px 0;">AI-Powered Insights</h3>
<p style="color:#aaa;font-size:0.9rem;margin:0;">Automatic reports generated by LLM with root cause analysis.</p>
</div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div style="background:rgba(155,89,182,0.1);border:1px solid rgba(155,89,182,0.3);
border-radius:12px;padding:24px;text-align:center;min-height:180px;">
<div style="font-size:2rem;">&#9889;</div>
<h3 style="margin:8px 0 8px 0;">Self-Healing</h3>
<p style="color:#aaa;font-size:0.9rem;margin:0;">Automated corrective actions with human validation before execution.</p>
</div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Platform Capabilities")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ML Models",      "5",          "XGBoost Â· LSTM Â· PatchTST")
    m2.metric("Microservices",  "6",          "Docker-based")
    m3.metric("Monitored KPIs", "12+",        "LTE / Wi-Fi / System")
    m4.metric("Alert Rules",    "Real-time",  "Prometheus + Alertmanager")
    m5.metric("Report Engine",  "LLM (Groq)", "llama-3.3-70b")
    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("**Infrastructure Layer**")
        st.markdown("""| Service | Role |
|---------|------|
| Prometheus | Metrics collection & storage |
| Alertmanager | Alert management |
| Blackbox Exporter | ICMP / TCP probes |
| SNMP Exporter | Network device metrics |
| Discovery Service | Wi-Fi device auto-discovery |""")
    with col_right:
        st.markdown("**Intelligence Layer**")
        st.markdown("""| Service | Role |
|---------|------|
| QoS Service | Risk scoring + Self-Healing |
| Traffic Classifier | XGBoost flow classification |
| RAN Service | LTE anomaly detection (PatchTST) |
| Report Service | AI reports (Groq LLM) |
| Forecast | Network KPI forecasting (LSTM) |""")

    st.markdown("---")
    st.subheader("Navigation Guide")
    st.markdown("""| Page | Description |
|------|-------------|
| **Overview** | Global view â€” risks, congestion, RAN status |
| **Wi-Fi Devices** | Discovered devices, RTT, buffer state, activity |
| **Network Quality** | Latency, jitter, packet loss in real time |
| **QoS & Forecasting** | Risk scores, predictions, self-healing |
| **System Resources** | CPU, RAM, disk, network I/O |
| **AI Report** | Daily report generated by LLM |
| **RAN Monitor** | Real-time LTE anomalies (PatchTST Autoencoder) |
| **Traffic Classifier** | Live XGBoost flow classification |
| **Anomaly Detection** | PatchTST training & inference on LTE data |
| **Forecast** | Radio KPI forecasting (LSTM / Moving Average) |
| **Insight-QoS** | SLA dashboard, compliance, KPI drill-down |""")


# ==============================================================================
# OVERVIEW
# ==============================================================================
if _page == "Overview":
    st.header("Network Overview")
    congestion = _congestion
    ran        = _ran

    if congestion and congestion.get("instances"):
        inst      = congestion["instances"]
        avg_risk  = sum(v["risk_score"] for v in inst.values()) / len(inst)
        high_risk = sum(1 for v in inst.values() if v["risk_score"] > 0.6)
        congested = sum(1 for v in inst.values() if v.get("congestion_detected"))

        g1, g2 = st.columns(2)
        with g1:
            fig_risk = go.Figure(go.Indicator(
                mode="gauge+number+delta", value=avg_risk,
                title={"text": "Average Risk Score", "font": {"size": 18}},
                delta={"reference": 0.3, "increasing": {"color": "#e74c3c"}},
                gauge={
                    "axis": {"range": [0, 1]},
                    "bar":  {"color": "#e74c3c" if avg_risk > 0.6 else "#f39c12" if avg_risk > 0.3 else "#2ecc71"},
                    "steps": [
                        {"range": [0,   0.3], "color": "rgba(46,204,113,0.15)"},
                        {"range": [0.3, 0.6], "color": "rgba(243,156,18,0.15)"},
                        {"range": [0.6, 1.0], "color": "rgba(231,76,60,0.15)"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 2}, "value": 0.6},
                },
                number={"font": {"size": 36}},
            ))
            fig_risk.update_layout(height=250, margin=dict(l=20,r=20,t=40,b=0),
                                   paper_bgcolor=_PAPER_BG, font_color=_FONT_COLOR)
            st.plotly_chart(fig_risk, use_container_width=True)

        with g2:
            if ran and ran.get("model_loaded") and not ran.get("error"):
                score  = ran.get("anomaly_score", 0)
                thresh = ran.get("threshold", 0.033)
                fig_ran = go.Figure(go.Indicator(
                    mode="gauge+number+delta", value=round(score, 4),
                    title={"text": "RAN Anomaly Score", "font": {"size": 18}},
                    delta={"reference": thresh, "increasing": {"color": "#e74c3c"}},
                    gauge={
                        "axis": {"range": [0, max(thresh*3, score*1.5, 0.1)]},
                        "bar":  {"color": "#e74c3c" if score > thresh else "#2ecc71"},
                        "steps": [
                            {"range": [0, thresh],          "color": "rgba(46,204,113,0.15)"},
                            {"range": [thresh, thresh*3],   "color": "rgba(231,76,60,0.15)"},
                        ],
                        "threshold": {"line": {"color": "orange", "width": 3}, "value": thresh},
                    },
                    number={"font": {"size": 36}},
                ))
                fig_ran.update_layout(height=250, margin=dict(l=20,r=20,t=40,b=0),
                                      paper_bgcolor=_PAPER_BG, font_color=_FONT_COLOR)
                st.plotly_chart(fig_ran, use_container_width=True)
            else:
                st.info("RAN service not available.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Devices",   len(inst))
        c2.metric("High Risk", high_risk)
        c3.metric("Congested", congested)
        if ran and ran.get("model_loaded"):
            top = ran.get("top_features", [])
            c4.metric("Top Degraded", top[0] if top else "â€”")
    else:
        st.info("Waiting for QoS data... (are Docker services running?)")

    if congestion and congestion.get("instances"):
        st.markdown("---")
        st.subheader("Device Risk Summary")
        rows = []
        for name, v in sorted(inst.items(), key=lambda x: x[1]["risk_score"], reverse=True):
            s = v.get("signals", {})
            rows.append({
                "Device":        name,
                "Risk":          f"{risk_icon(v['risk_score'])} {v['risk_score']:.2f}",
                "Traffic Class": v.get("traffic_class", "â€”"),
                "Buffer State":  v.get("buffer_state", "â€”"),
                "Congested":     "!" if v.get("congestion_detected") else "OK",
                "RTT (ms)":      round(s.get("rtt_ms", 0), 1),
                "Jitter (ms)":   round(s.get("jitter_ms", 0), 1),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ==============================================================================
# WI-FI DEVICES
# ==============================================================================
if _page == "Wi-Fi Devices":
    st.header("Wi-Fi Devices")

    st.subheader("Device Reachability")
    up_results = prom_instant('probe_success{job="blackbox_icmp"}')
    if up_results:
        rows = []
        for r in up_results:
            rows.append({
                "Device":      r["metric"].get("instance", "â€”"),
                "Status":      "Up" if float(r["value"][1]) == 1 else "Down",
                "Customer ID": r["metric"].get("customer_id", "â€”"),
                "Zone":        r["metric"].get("zone", "â€”"),
                "Segment":     r["metric"].get("segment", "â€”"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No blackbox ICMP data yet.")

    st.markdown("---")
    st.subheader("RTT per Device (current)")
    rtt_results = prom_instant('probe_duration_seconds{job="blackbox_icmp"} * 1000')
    if rtt_results:
        rows = []
        for r in rtt_results:
            rows.append({
                "Device":      r["metric"].get("instance", "â€”"),
                "RTT (ms)":    round(float(r["value"][1]), 2),
                "Customer ID": r["metric"].get("customer_id", "â€”"),
            })
        rows.sort(key=lambda x: x["RTT (ms)"], reverse=True)
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("Buffer State (ML Prediction)")
    buf_results = prom_instant("qos_buffer_state")
    if buf_results:
        state_map = {0: "Normal", 1: "Bufferbloat", 2: "Under-buffering"}
        rows = []
        for r in buf_results:
            val = int(float(r["value"][1]))
            rows.append({"Device": r["metric"].get("instance", "â€”"),
                         "Buffer State": state_map.get(val, str(val))})
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No buffer state data yet.")

    st.markdown("---")
    st.subheader("Device Activity")
    clf = fetch(f"{CLASSIFIER_URL}/classifications")
    if clf and clf.get("devices"):
        rows = []
        for name, d in clf["devices"].items():
            rows.append({
                "Device":           name,
                "Activity":         activity_icon(d.get("activity", "Unknown")),
                "Type":             d.get("device_type", "â€”"),
                "Traffic Class":    d.get("traffic_class", "â€”"),
                "Bandwidth (Mbps)": round(d.get("total_mbps", 0), 2),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        if st.button("Classify Now"):
            try:
                r = requests.post(f"{CLASSIFIER_URL}/classify/now", timeout=5)
                if r.status_code == 200:
                    with st.spinner("Classifying devices..."):
                        time.sleep(3)
                    st.rerun()
                else:
                    st.error(f"Service returned {r.status_code}")
            except Exception as e:
                st.error(f"Failed to reach classifier: {e}")
    else:
        st.info("No classification data yet.")


# ==============================================================================
# NETWORK QUALITY
# ==============================================================================
if _page == "Network Quality":
    st.header("Network Quality")

    rtt_ts = prom_range('probe_duration_seconds{job="blackbox_icmp"} * 1000')
    if rtt_ts:
        st.plotly_chart(ts_chart(rtt_ts, "RTT / Latency over time", "ms"), use_container_width=True)
    else:
        st.info("No RTT time-series data yet.")

    jitter_ts = prom_range('stddev_over_time(probe_duration_seconds{job="blackbox_icmp"}[2m]) * 1000')
    if jitter_ts:
        st.plotly_chart(ts_chart(jitter_ts, "Jitter over time", "ms"), use_container_width=True)

    loss_ts = prom_range('1 - avg_over_time(probe_success{job="blackbox_icmp"}[2m])')
    if loss_ts:
        st.plotly_chart(ts_chart(loss_ts, "Packet Loss Rate over time", "ratio"), use_container_width=True)

    st.markdown("---")
    st.subheader("Internet Probe RTT (TCP)")
    inet_ts = prom_range('probe_duration_seconds{job="blackbox"} * 1000')
    if inet_ts:
        st.plotly_chart(ts_chart(inet_ts, "Internet Probe RTT", "ms"), use_container_width=True)
    else:
        st.info("No TCP probe data yet.")


# ==============================================================================
# QoS & FORECASTING
# ==============================================================================
if _page == "QoS & Forecasting":
    st.header("QoS & Forecasting")

    risk_ts = prom_range("qos_risk_score")
    if risk_ts:
        st.plotly_chart(ts_chart(risk_ts, "Risk Score over time"), use_container_width=True)

    forecast_ts = prom_range("qos_forecast_risk_score")
    if forecast_ts:
        st.plotly_chart(ts_chart(forecast_ts, "Forecast Risk Score over time"), use_container_width=True)

    cong_ts = prom_range("qos_congestion_score")
    if cong_ts:
        st.plotly_chart(ts_chart(cong_ts, "Congestion Score over time"), use_container_width=True)

    st.markdown("---")
    st.subheader("Predicted Breach ETA")
    congestion = _congestion
    if congestion and congestion.get("instances"):
        rows = []
        for name, v in congestion["instances"].items():
            breach = v.get("predicted_breach_minutes", {})
            rows.append({
                "Device":        name,
                "Risk Score":    f"{risk_icon(v['risk_score'])} {v['risk_score']:.2f}",
                "RTT Breach":    fmt_breach(breach.get("rtt_ms")),
                "Jitter Breach": fmt_breach(breach.get("jitter_ms")),
                "BW Breach":     fmt_breach(breach.get("bandwidth")),
                "Buffer State":  v.get("buffer_state", "â€”"),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    incidents = fetch(f"{QOS_URL}/incidents")
    if incidents and incidents.get("active_incidents"):
        st.markdown("---")
        st.subheader(f"Active Incidents ({len(incidents['active_incidents'])})")
        for inc in incidents["active_incidents"]:
            st.error(f"**{inc.get('instance')}** â€” {inc.get('alert_type')} [{inc.get('severity')}]")

    st.markdown("---")
    st.subheader("Self-Heal Console")

    sh_status = fetch(f"{QOS_URL}/self-heal/status")
    auto_on   = sh_status.get("auto_heal_enabled", False) if sh_status else False

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    with ctrl1:
        auto_toggle = st.toggle("Autonomous Mode", value=auto_on,
                                help="When ON: high/critical incidents are auto-approved and executed immediately")
        if auto_toggle != auto_on:
            try:
                requests.post(f"{QOS_URL}/self-heal/auto-mode", json={"enabled": auto_toggle}, timeout=5)
                st.rerun()
            except Exception:
                st.error("Failed to update mode")
    with ctrl2:
        if st.button("Run Self-Heal Now", use_container_width=True):
            try:
                result = requests.post(f"{QOS_URL}/self-heal/run-once", timeout=5).json()
                n = result.get("created_actions", 0)
                st.toast(f"Created {n} action(s)")
                st.rerun()
            except Exception:
                st.error("Failed to trigger self-heal")
    if sh_status:
        ctrl3.metric("Pending",  sh_status.get("pending_actions", 0))
        ctrl4.metric("Executed", sh_status.get("executed_actions", 0))

    if auto_on:
        st.success("Autonomous mode active â€” high/critical incidents are handled automatically every 30 seconds.")
    else:
        st.info("Manual mode â€” review and approve each action before execution.")

    st.markdown("---")
    self_heal = fetch(f"{QOS_URL}/self-heal/actions")
    if self_heal and self_heal.get("actions"):
        actions = list(reversed(self_heal["actions"]))[:15]
        for action in actions:
            status = action.get("status", "proposed")
            mode   = action.get("mode", "manual")
            color  = {"proposed": "ðŸŸ¡", "approved": "ðŸŸ¢", "executed": "ðŸ”µ",
                      "failed": "ðŸ”´", "rejected": "ðŸ”´", "rolled_back": "âš«"}.get(status, "âšª")
            mode_badge = "[AUTO]" if mode == "autonomous" else "[MANUAL]"
            aid        = action.get("id")
            with st.expander(
                f"{color} {mode_badge} [{status.upper()}] {action.get('alert_type','â€”')} "
                f"-> {action.get('instance','â€”')} â€” {action.get('timestamp','')[:19]}",
                expanded=(status == "proposed"),
            ):
                col_info, col_actions = st.columns([2, 1])
                with col_info:
                    st.markdown(f"**Severity:** `{action.get('severity','â€”')}` | "
                                f"**Mode:** `{mode}` | **ID:** `#{aid}`")
                    st.markdown("**Remediation Steps:**")
                    for step in action.get("steps", []):
                        st.markdown(f"- {step}")
                    if action.get("execution_notes"):
                        st.code(action["execution_notes"], language=None)
                    if action.get("original_class"):
                        st.caption(f"Original class: `{action['original_class']}` | "
                                   f"Original weight: `{action.get('original_weight', 'â€”')}`")
                with col_actions:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if status == "proposed":
                        if st.button("Approve", key=f"approve_{aid}", use_container_width=True):
                            try: requests.post(f"{QOS_URL}/self-heal/action/{aid}/approve", timeout=5); st.rerun()
                            except Exception: st.error("Failed")
                        if st.button("Reject", key=f"rej_{aid}", use_container_width=True):
                            try: requests.post(f"{QOS_URL}/self-heal/action/{aid}/reject", timeout=5); st.rerun()
                            except Exception: st.error("Failed")
                    elif status == "approved":
                        if st.button("Execute Now", key=f"exec_{aid}", use_container_width=True, type="primary"):
                            try: requests.post(f"{QOS_URL}/self-heal/action/{aid}/execute", timeout=5); st.rerun()
                            except Exception: st.error("Failed")
                    elif status == "executed":
                        if st.button("Rollback", key=f"rb_{aid}", use_container_width=True):
                            try: requests.post(f"{QOS_URL}/self-heal/action/{aid}/rollback", timeout=5); st.rerun()
                            except Exception: st.error("Failed")
    else:
        st.info("No actions yet â€” click Run Self-Heal Now or enable Autonomous Mode.")


# ==============================================================================
# SYSTEM RESOURCES
# ==============================================================================
if _page == "System Resources":
    st.header("System Resources (This PC)")

    cpu_now = prom_instant('100 - (avg(rate(windows_cpu_time_total{job="windows", mode="idle"}[1m])) * 100)')
    ram_now = prom_instant('100 - (windows_os_physical_memory_free_bytes{job="windows"} / windows_cs_physical_memory_bytes{job="windows"} * 100)')

    c1, c2 = st.columns(2)
    c1.metric("CPU Usage", f"{float(cpu_now[0]['value'][1]):.1f}%" if cpu_now else "N/A")
    c2.metric("RAM Usage", f"{float(ram_now[0]['value'][1]):.1f}%" if ram_now else "N/A")

    cpu_ts = prom_range('100 - (avg(rate(windows_cpu_time_total{job="windows", mode="idle"}[1m])) * 100)')
    if cpu_ts:
        st.plotly_chart(ts_chart(cpu_ts, "CPU Usage over time", "%", label_key="job"), use_container_width=True)
    else:
        st.info("No Windows exporter data â€” install windows_exporter on this PC.")

    ram_ts = prom_range('100 - (windows_os_physical_memory_free_bytes{job="windows"} / windows_cs_physical_memory_bytes{job="windows"} * 100)')
    if ram_ts:
        st.plotly_chart(ts_chart(ram_ts, "RAM Usage over time", "%", label_key="job"), use_container_width=True)

    disk_results = prom_instant('windows_logical_disk_free_bytes{job="windows"}')
    if disk_results:
        st.markdown("---")
        st.subheader("Disk Free Space")
        rows = []
        for r in disk_results:
            vol = r["metric"].get("volume", "â€”")
            if "HarddiskVolume" in vol:
                continue
            rows.append({"Volume": vol, "Free (GB)": round(float(r["value"][1]) / (1024**3), 1)})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    net_rx = prom_range('rate(windows_net_bytes_received_total{job="windows",nic!~".*isatap.*|.*Loopback.*"}[1m]) * 8 / 1024 / 1024')
    net_tx = prom_range('rate(windows_net_bytes_sent_total{job="windows",nic!~".*isatap.*|.*Loopback.*"}[1m]) * 8 / 1024 / 1024')
    if net_rx or net_tx:
        st.markdown("---")
        st.subheader("Network I/O")
        if net_rx:
            st.plotly_chart(ts_chart(net_rx, "Download (Mbps)", "Mbps", label_key="nic"), use_container_width=True)
        if net_tx:
            st.plotly_chart(ts_chart(net_tx, "Upload (Mbps)", "Mbps", label_key="nic"), use_container_width=True)


# ==============================================================================
# AI REPORT
# ==============================================================================
if _page == "AI Report":
    st.header("AI Network Report")

    if st.button("Generate Report", use_container_width=True):
        with st.spinner("Generating AI report with Groq..."):
            report = fetch(f"{REPORT_URL}/report/daily", timeout=30)
            if report:
                st.session_state["report"] = report
            else:
                st.error("Failed to generate report. Is the report-service running?")

    if "report" in st.session_state:
        report  = st.session_state["report"]
        summary = report.get("summary", {})
        c1, c2, c3 = st.columns(3)
        c1.metric("Devices",       summary.get("instances_seen", 0))
        c2.metric("Avg Risk",      f"{summary.get('avg_risk_score', 0):.2f}")
        c3.metric("Active Alerts", summary.get("active_alert_count", 0))
        narrative = report.get("ai_narrative", "")
        if narrative:
            st.markdown("---")
            st.markdown(narrative)
        alerts = report.get("active_alerts", [])
        if alerts:
            st.markdown("---")
            st.subheader("Active Alerts")
            for a in alerts:
                st.warning(f"**{a.get('instance')}** â€” {a.get('alert_type')} [{a.get('severity')}]")
        st.caption(f"Generated: {report.get('generated_at_utc', 'â€”')}")
    else:
        st.info("Click 'Generate Report' to get an AI-powered analysis.")


# ==============================================================================
# RAN MONITOR
# ==============================================================================
if _page == "RAN Monitor":
    st.header("RAN / LTE Anomaly Detection")
    ran = _ran

    if not ran:
        st.error("Cannot connect to RAN service. Is Docker running?")
    elif ran.get("error"):
        st.warning(f"RAN error: {ran['error']}")
    elif not ran.get("model_loaded"):
        st.info("RAN model not loaded yet.")
    else:
        score      = ran.get("anomaly_score", 0)
        thresh     = ran.get("threshold", 0.033)
        is_anomaly = ran.get("is_anomaly", False)
        top        = ran.get("top_features", [])

        if is_anomaly:
            st.error("LTE Anomaly Detected")
        else:
            st.success("LTE Signal Normal")

        c1, c2 = st.columns(2)
        c1.metric("Anomaly Score", f"{score:.4f}", delta=f"threshold: {thresh:.4f}", delta_color="inverse")
        c2.metric("Top Degraded Signal", top[0] if top else "â€”")

        ran_ts    = prom_range("ran_anomaly_score")
        thresh_ts = prom_range("ran_anomaly_threshold")
        if ran_ts:
            fig = go.Figure()
            for series in ran_ts:
                times  = [datetime.utcfromtimestamp(float(v[0])) for v in series["values"]]
                values = [float(v[1]) for v in series["values"]]
                fig.add_trace(go.Scatter(x=times, y=values, name="Anomaly Score", line=dict(color="red")))
            for series in thresh_ts:
                times  = [datetime.utcfromtimestamp(float(v[0])) for v in series["values"]]
                values = [float(v[1]) for v in series["values"]]
                fig.add_trace(go.Scatter(x=times, y=values, name="Threshold", line=dict(color="orange", dash="dash")))
            fig.update_layout(title="RAN Anomaly Score vs Threshold", height=300, margin=dict(l=0,r=0,t=40,b=0))
            st.plotly_chart(fig, use_container_width=True)

        errors = ran.get("feature_errors", {})
        if errors:
            st.markdown("---")
            st.subheader("Feature Error Breakdown")
            df = pd.DataFrame([{"Feature": k, "Error": v}
                               for k, v in sorted(errors.items(), key=lambda x: x[1], reverse=True)])
            st.bar_chart(df.set_index("Feature"))

        st.caption(f"Last updated: {ran.get('last_updated', 'â€”')}")


# ==============================================================================
# TRAFFIC CLASSIFIER
# ==============================================================================
if _page == "Traffic Classifier":
    st.subheader("QoSBuddy - Real-Time Traffic Classifier")
    st.caption("Runs a live packet sniffer and classifies network flows using XGBoost.")

    _is_admin  = ctypes.windll.shell32.IsUserAnAdmin() != 0 if os.name == 'nt' else os.getuid() == 0
    _has_npcap = os.path.exists(r"C:\Windows\System32\Npcap") or os.path.exists(r"C:\Windows\SysWOW64\Npcap")
    _tc_ready  = _is_admin and _has_npcap

    if not _is_admin:
        st.error("**Administrator required** â€” Restart the terminal as Administrator then run `streamlit run app.py` again.")
    if not _has_npcap:
        st.warning("**Npcap not detected** â€” Download and install from [npcap.com](https://npcap.com/#download), then restart.")
    if not _tc_ready:
        st.info("The Traffic Classifier captures live packets from your network interface. It requires Admin rights and the Npcap driver.")

    if _tc_ready:
        if "tc_manager" not in st.session_state:
            st.session_state.tc_manager = None
            st.session_state.tc_error   = None
            try:
                _ensure_path_first(TC_DIR)
                _evict_config()
                with _change_dir(TC_DIR):
                    _load_module("tc_config", "config.py")
                    sys.modules["config"] = sys.modules["tc_config"]
                    em = _load_module("tc_engine_manager", "engine_manager.py")
                    st.session_state.tc_manager = em.EngineManager()
            except Exception as e:
                st.session_state.tc_error = str(e)

        if st.session_state.tc_error:
            st.error(f"Traffic Classifier engine failed to load: {st.session_state.tc_error}")
        else:
            manager = st.session_state.tc_manager

            # Build interface list from Scapy
            try:
                from scapy.all import IFACES
                _iface_map = {}
                for v in IFACES.values():
                    if not v.name:
                        continue
                    label = f"{v.name[:40]} ({v.ip})" if v.ip else v.name[:40]
                    # Use network_name (NPF path) for sniffing; fall back to name
                    npf = getattr(v, "network_name", None) or v.name
                    _iface_map[label] = npf
                _iface_labels = list(_iface_map.keys())
            except Exception:
                _iface_map   = {"Wi-Fi": "Wi-Fi"}
                _iface_labels = ["Wi-Fi"]

            c1, c2, c3 = st.columns([2, 1, 1])
            with c1:
                _selected_label = st.selectbox("Network Interface", _iface_labels, key="tc_iface")
                iface = _iface_map.get(_selected_label, _selected_label)
                st.caption(f"NPF path: `{iface}`")
            with c2:
                if st.button("Start Capture", key="tc_start", use_container_width=True):
                    manager.start_capture(iface=iface)
                    time.sleep(1.5)
                    if manager.last_error:
                        st.error(f"Error: {manager.last_error}")
                    elif manager.is_running():
                        st.success("Capture started!")
                    else:
                        st.warning("Thread stopped immediately — check NPF path above")
            with c3:
                if st.button("Stop Capture", key="tc_stop", use_container_width=True):
                    try:
                        manager.stop_capture()
                        st.info("Capture stopped.")
                    except Exception:
                        st.info("Engine stopped (or was not running).")

            data = manager.get_data()
            df   = pd.DataFrame(data)
            if not df.empty:
                try:
                    df[['src_endpoint', 'dst_endpoint']] = df['connection'].str.split(' -> ', expand=True)
                    df['src_ip'] = df['src_endpoint'].str.split(':').str[0]
                except Exception:
                    df['src_ip'] = "Unknown"

            inner_tab1, inner_tab2, inner_tab3 = st.tabs([
                "Topology & Confidence", "Telemetry Stream", "Raw Ledger"
            ])

            # Status bar
            alive = manager.is_running()
            err   = manager.last_error
            buf   = len(manager.get_data())
            if err:
                st.error(f"Capture error: {err}")
            elif alive:
                st.success(f"Capture running — {buf} flow(s) classified so far. Browse the web then Force Refresh.")
            else:
                st.warning("Capture thread is not running. Click Start Capture.")

            if df.empty:
                st.info("Waiting for traffic... click Start Capture to begin.")
            else:
                with inner_tab1:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown("##### Flow Volume by Source & Class (Log Scale)")
                        agg_df = df.groupby(['src_ip', 'prediction', 'proto'])['bytes'].sum().reset_index()
                        fig_bar = px.bar(agg_df, x="bytes", y="src_ip", color="prediction",
                                         facet_col="proto", orientation="h", log_x=True, text_auto='.2s')
                        fig_bar.update_layout(margin=dict(t=20,l=10,r=10,b=10),
                                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_bar, use_container_width=True)
                    with col2:
                        st.markdown("##### Model Certainty")
                        fig_hist = px.histogram(df, x="confidence", color="prediction",
                                                facet_row="prediction", nbins=25, opacity=0.85)
                        fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                               showlegend=False, height=500, margin=dict(t=20,l=10,r=20,b=10))
                        fig_hist.update_yaxes(showticklabels=False, title="", showgrid=False)
                        fig_hist.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
                        st.plotly_chart(fig_hist, use_container_width=True)

                with inner_tab2:
                    fig_sc = px.scatter(df.tail(50), x="timestamp", y="growth", size="bytes",
                                        color="prediction", hover_name="connection",
                                        size_max=40, template="plotly_dark")
                    st.plotly_chart(fig_sc, use_container_width=True)

                with inner_tab3:
                    clean_cols     = ['timestamp','src_endpoint','dst_endpoint','proto','prediction','confidence','growth','bytes']
                    available_cols = [c for c in clean_cols if c in df.columns]
                    display_df     = df[available_cols].copy()
                    def color_prediction(val):
                        return {'Browsing':'color:#3498db;font-weight:bold;','FileTransfer':'color:#e67e22;font-weight:bold;',
                                'P2P':'color:#e74c3c;font-weight:bold;','Streaming':'color:#9b59b6;font-weight:bold;',
                                'VoIP':'color:#2ecc71;font-weight:bold;'}.get(val,'')
                    styled_df = display_df.style.map(color_prediction, subset=['prediction'])
                    st.dataframe(styled_df, use_container_width=True, hide_index=True,
                                 column_config={
                                     "confidence": st.column_config.ProgressColumn("Confidence", format="%.2f", min_value=0.0, max_value=1.0),
                                     "growth": st.column_config.NumberColumn("Growth (KB/s)", format="%.4f"),
                                     "bytes":  st.column_config.NumberColumn("Total Bytes", format="%d"),
                                 })

            col_r, _ = st.columns([1, 5])
            with col_r:
                if st.button("Force Refresh", key="tc_refresh"):
                    st.rerun()


# ==============================================================================
# ANOMALY DETECTION
# ==============================================================================
if _page == "Anomaly Detection":
    st.subheader("LTE RAN Anomaly Detection")
    st.caption("PatchTST Autoencoder trained on 4G LTE KPIs.")
    st.info("Pre-trained model loaded â€” go directly to **Detect Anomalies** tab. Use **Train Model** only to retrain on new data.")

    if "ad_loaded" not in st.session_state:
        st.session_state.ad_loaded     = False
        st.session_state.ad_load_error = None

    if not st.session_state.ad_loaded:
        try:
            _ensure_path_first(AD_DIR)
            _evict_config()
            ad_cfg_mod = _load_module("ad_config", os.path.join(AD_DIR, "config.py"))
            sys.modules["config"] = sys.modules["ad_config"]
            import torch
            from data_utils       import generate_fake_data, preprocess, save_scaler
            from dataset          import LTEWindowDataset
            from model            import build_model
            from trainer          import train_model
            from detector         import run_full_pipeline
            from torch.utils.data import DataLoader
            from groq             import Groq
            st.session_state.ad_cfg         = ad_cfg_mod
            st.session_state.ad_torch       = torch
            st.session_state.ad_gen_fake    = generate_fake_data
            st.session_state.ad_preprocess  = preprocess
            st.session_state.ad_save_scaler = save_scaler
            st.session_state.ad_LTEDataset  = LTEWindowDataset
            st.session_state.ad_build_model = build_model
            st.session_state.ad_train_model = train_model
            st.session_state.ad_pipeline    = run_full_pipeline
            st.session_state.ad_DataLoader  = DataLoader
            st.session_state.ad_Groq        = Groq
            st.session_state.ad_device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            st.session_state.ad_loaded = True
        except Exception as e:
            st.session_state.ad_load_error = str(e)

    if st.session_state.ad_load_error:
        st.warning(f"Anomaly Detection module failed to load: {st.session_state.ad_load_error}")
    else:
        ad_cfg             = st.session_state.ad_cfg
        torch              = st.session_state.ad_torch
        generate_fake_data = st.session_state.ad_gen_fake
        preprocess         = st.session_state.ad_preprocess
        save_scaler        = st.session_state.ad_save_scaler
        LTEWindowDataset   = st.session_state.ad_LTEDataset
        build_model        = st.session_state.ad_build_model
        train_model        = st.session_state.ad_train_model
        run_full_pipeline  = st.session_state.ad_pipeline
        DataLoader         = st.session_state.ad_DataLoader
        Groq               = st.session_state.ad_Groq
        device             = st.session_state.ad_device
        GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
        if not GROQ_API_KEY:
            st.warning("GROQ_API_KEY not set in .env â€” AI reports will not work.")

        @st.cache_data(show_spinner=False)
        def ad_load_data(use_fake, uploaded_files):
            if use_fake:
                return generate_fake_data(n_rows=3000, anomaly_fraction=0.03)
            if not uploaded_files:
                raise ValueError("No CSV files uploaded.")
            dfs = []
            for f in uploaded_files:
                try:
                    tmp = pd.read_csv(f)
                    tmp["operator"]      = f.name[0]
                    tmp["source_file"]   = f.name
                    tmp["mobility_type"] = "car"
                    dfs.append(tmp)
                except Exception as exc:
                    st.warning(f"Could not load {f.name}: {exc}")
            if not dfs:
                raise ValueError("No valid data could be read from uploaded files.")
            return pd.concat(dfs, ignore_index=True)

        def generate_telecom_prompt(score, threshold, top_features, kpi_values):
            return f"""You are an expert Telecommunications Network Engineer AI.
An anomaly has been detected in a 4G LTE cell.
Anomaly Score (MSE): {score:.4f} (Threshold: {threshold:.4f})
Top features: {', '.join(top_features)}
KPI Values: {kpi_values}
Provide: 1) What these KPIs mean, 2) Root causes, 3) Troubleshooting steps."""

        def ad_llm_report(prompt, provider="groq"):
            if provider == "ollama":
                try:
                    r = requests.post("http://localhost:11434/api/generate",
                                      json={"model": "llama3", "prompt": prompt, "stream": False})
                    r.raise_for_status()
                    return r.json()["response"]
                except Exception as e:
                    return f"Error connecting to Ollama: {e}"
            else:
                try:
                    client = Groq(api_key=GROQ_API_KEY)
                    resp   = client.chat.completions.create(
                        messages=[{"role": "user", "content": prompt}],
                        model="llama-3.1-8b-instant")
                    return resp.choices[0].message.content
                except Exception as e:
                    return f"Error connecting to Groq API: {e}"

        ad_tab_train, ad_tab_detect, ad_tab_vis = st.tabs([
            "Train Model", "Detect Anomalies", "Visualise KPIs"
        ])

        with ad_tab_train:
            st.header("Model Training")
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Data Source")
                src = st.radio("Select data source", ["Fake Data (Auto-gen)", "Upload CSV Files"], key="ad_train_src")
                up_train = None
                if src == "Upload CSV Files":
                    up_train = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True, key="ad_train_up")
                st.subheader("Hyperparameters")
                epochs     = st.number_input("Epochs",    1, 200, value=ad_cfg.EPOCHS,     key="ad_ep")
                batch_size = st.number_input("Batch Size",8, 128, value=ad_cfg.BATCH_SIZE, key="ad_bs")
                patience   = st.number_input("Early Stopping Patience", 3, 30, value=ad_cfg.PATIENCE, key="ad_pat")
            with c2:
                st.subheader("Action")
                if st.button("Start Training", type="primary", key="ad_train_btn"):
                    use_fake = (src == "Fake Data (Auto-gen)")
                    try:
                        with st.spinner("Loading data..."):
                            df_tr = ad_load_data(use_fake, up_train)
                            st.success(f"Data loaded: {len(df_tr):,} rows.")
                        with st.spinner("Preprocessing..."):
                            arr, scaler, _ = preprocess(df_tr, fit_scaler=True)
                            save_scaler(scaler, ad_cfg.SCALER_PATH)
                            split = int(len(arr) * (1 - ad_cfg.VAL_SPLIT))
                            tr_ds = LTEWindowDataset(arr[:split], ad_cfg.WINDOW_SIZE, ad_cfg.STRIDE)
                            vl_ds = LTEWindowDataset(arr[split:], ad_cfg.WINDOW_SIZE, ad_cfg.STRIDE)
                            if len(vl_ds) == 0:
                                st.error("Validation set too small.")
                            else:
                                tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
                                vl_ld = DataLoader(vl_ds, batch_size=batch_size, shuffle=False)
                                with st.spinner(f"Training on {device}..."):
                                    ad_cfg.EPOCHS = epochs; ad_cfg.BATCH_SIZE = batch_size; ad_cfg.PATIENCE = patience
                                    model = build_model().to(device)
                                    tl, vl_loss = train_model(model, tr_ld, vl_ld, device=device, cfg=ad_cfg)
                                st.success("Training Complete!")
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(y=tl,      mode='lines', name='Train Loss'))
                                fig.add_trace(go.Scatter(y=vl_loss, mode='lines', name='Val Loss'))
                                fig.update_layout(title="Training & Validation Loss", xaxis_title="Epoch", yaxis_title="Loss")
                                st.plotly_chart(fig, use_container_width=True)
                    except ValueError as e:
                        st.error(str(e))

        with ad_tab_detect:
            st.header("Anomaly Detection Inference")
            left_col, right_col = st.columns([3, 1])
            with left_col:
                src2 = st.radio("Select data for inference", ["Fake Data", "Upload CSV Files"], key="ad_det_src")
                up_det = None
                if src2 == "Upload CSV Files":
                    up_det = st.file_uploader("Upload CSV files", type=["csv"], accept_multiple_files=True, key="ad_det_up")
                thr_pct = st.slider("Anomaly Threshold (Percentile)", 50.0, 99.9,
                                    float(ad_cfg.ANOMALY_THRESHOLD_PERCENTILE), 0.1, key="ad_thr_slider")
            with right_col:
                st.markdown("<br><br><br>", unsafe_allow_html=True)
                run_detect = st.button("Run Detection Pipeline", type="primary", key="ad_det_btn", use_container_width=True)

            if run_detect:
                missing = [label for fp, label in [(ad_cfg.MODEL_PATH, "Model"), (ad_cfg.SCALER_PATH, "Scaler")]
                           if not os.path.exists(fp)]
                if missing:
                    st.error(f"{', '.join(missing)} file(s) not found â€” run Training first!")
                else:
                    try:
                        use_fake2 = (src2 == "Fake Data")
                        with st.spinner("Loading data..."):
                            df_inf = ad_load_data(use_fake2, up_det)
                        with st.spinner("Running Inference Pipeline..."):
                            res = run_full_pipeline(df_inf, ad_cfg.MODEL_PATH, ad_cfg.SCALER_PATH, device, threshold_pct=thr_pct)
                            st.session_state["ad_results"] = res
                    except Exception as e:
                        st.error(f"Error: {e}")

            if "ad_results" in st.session_state and run_detect:
                res  = st.session_state["ad_results"]
                df_r = res["df_results"]
                thr  = res["threshold"]
                n_an = int(df_r["Is_Anomaly"].sum())
                n_to = len(df_r)
                st.success("Detection Complete!")
                m1, m2, m3 = st.columns(3)
                m1.metric("Total Rows", f"{n_to:,}")
                m2.metric("Anomalies",  f"{n_an:,}")
                m3.metric("Anomaly %",  f"{(n_an/n_to)*100:.2f}%")
                fig_s = px.scatter(df_r, x=df_r.index, y="Anomaly_Score", color="Is_Anomaly",
                                   color_discrete_map={False: "blue", True: "red"},
                                   title=f"Anomaly Scores (Threshold = {thr:.5f})")
                fig_s.add_hline(y=thr, line_dash="dash", line_color="orange")
                st.plotly_chart(fig_s, use_container_width=True)
                st.dataframe(df_r[df_r["Is_Anomaly"]].head(50))

        with ad_tab_vis:
            st.header("KPI Visualization & Analysis")
            if "ad_results" not in st.session_state:
                st.info("No results yet. Go to 'Detect Anomalies' and run the pipeline.")
            else:
                res   = st.session_state["ad_results"]
                df_v  = res["df_results"]
                thr_v = res.get("threshold", 0.0)
                kpi_to_plot = st.selectbox("Select KPI to inspect", ad_cfg.KPI_COLUMNS)
                if kpi_to_plot in df_v.columns:
                    fig_kpi = px.scatter(df_v, x=df_v.index, y=kpi_to_plot, color="Is_Anomaly",
                                         color_discrete_map={False: "lightgray", True: "red"},
                                         title=f"{kpi_to_plot} over Time (Anomalies in Red)")
                    st.plotly_chart(fig_kpi, use_container_width=True)
                st.divider()
                st.subheader("Generative AI Incident Report")
                anomalies = df_v[df_v["Is_Anomaly"] == True]
                if not anomalies.empty:
                    selected_idx = st.selectbox("Select anomalous data point:", anomalies.index)
                    llm_provider = st.radio("LLM Engine:", ("Ollama (Local)", "Groq (Cloud)"), horizontal=True)
                    provider_key = "ollama" if "Ollama" in llm_provider else "groq"
                    if st.button("Generate Root Cause Report", key="ad_gen_btn"):
                        with st.spinner(f"Generating report using {llm_provider}..."):
                            row_data     = df_v.loc[selected_idx]
                            score        = row_data.get("Anomaly_Score", 0)
                            kpi_dict     = {col: row_data[col] for col in ad_cfg.KPI_COLUMNS if col in row_data}
                            top_features = ["RSRP", "RSRQ", "CQI"]
                            prompt       = generate_telecom_prompt(score, thr_v, top_features, kpi_dict)
                            report       = ad_llm_report(prompt, provider=provider_key)
                        st.markdown("### Incident Analysis")
                        st.info(report)
                else:
                    st.success("No anomalies detected to report on.")


# ==============================================================================
# FORECAST
# ==============================================================================
if _page == "Forecast":
    st.subheader("Network KPI Forecasting")
    st.caption("Time-series forecasting for LTE/5G radio KPIs.")
    st.divider()
    fc_tab_run, fc_tab_vis = st.tabs(["Configure & Run", "Results"])

    with fc_tab_run:
        st.header("KPI Forecast Configuration")
        fc_c1, fc_c2 = st.columns(2)
        with fc_c1:
            st.subheader("Data Source")
            fc_src = st.radio("Select data source", ["Generate Demo Data", "Upload CSV"], key="fc_src")
            fc_up = None
            if fc_src == "Upload CSV":
                fc_up = st.file_uploader("Upload KPI CSV", type=["csv"], key="fc_uploader")
            st.subheader("Forecast Settings")
            fc_kpi     = st.selectbox("KPI to Forecast",
                                      ["RSRP","RSRQ","CQI","Throughput_DL","Throughput_UL","PRB_Usage","SINR"],
                                      key="fc_kpi")
            fc_horizon = st.slider("Forecast Horizon (steps)", 10, 200, 50, key="fc_horizon")
            fc_window  = st.slider("Look-back Window (steps)", 20, 200, 60, key="fc_window")
            fc_model   = st.selectbox("Model", ["Linear Trend","Moving Average","Exponential Smoothing"], key="fc_model")
        with fc_c2:
            st.subheader("Action")
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Run Forecast", type="primary", key="fc_run_btn", use_container_width=True):
                if fc_src == "Upload CSV" and fc_up is not None:
                    df_fc = pd.read_csv(fc_up)
                    if fc_kpi not in df_fc.columns:
                        st.error(f"Column '{fc_kpi}' not found.")
                        st.stop()
                    series = df_fc[fc_kpi].dropna().values
                else:
                    np.random.seed(42)
                    t      = np.arange(300)
                    base   = {"RSRP":-90,"RSRQ":-12,"CQI":10,"Throughput_DL":50,"Throughput_UL":20,"PRB_Usage":60,"SINR":15}.get(fc_kpi,0)
                    series = base - 0.05*t + 5*np.sin(2*np.pi*t/24) + np.random.randn(300)*2

                history = series[-fc_window:]
                if fc_model == "Moving Average":
                    last_mean = np.mean(history[-min(10,len(history)):])
                    forecast  = np.full(fc_horizon, last_mean) + np.random.randn(fc_horizon)*np.std(history)*0.3
                elif fc_model == "Exponential Smoothing":
                    alpha = 0.3; smoothed = [history[0]]
                    for v in history[1:]:
                        smoothed.append(alpha*v + (1-alpha)*smoothed[-1])
                    last = smoothed[-1]
                    forecast = np.array([last*(1-alpha)**i + last*alpha for i in range(fc_horizon)])
                else:
                    x = np.arange(len(history)); coef = np.polyfit(x, history, 1)
                    forecast = np.polyval(coef, np.arange(len(history), len(history)+fc_horizon))

                df_hist = pd.DataFrame({"step": range(len(series)), "value": series, "type": "Historical"})
                df_pred = pd.DataFrame({"step": range(len(series), len(series)+fc_horizon), "value": forecast, "type": "Forecast"})
                st.session_state["fc_results"] = {"df_hist": df_hist, "df_pred": df_pred, "kpi": fc_kpi}
                st.success(f"Forecast complete! {fc_horizon} steps ahead for {fc_kpi}.")

    with fc_tab_vis:
        st.header("Forecast Results")
        if "fc_results" not in st.session_state:
            st.info("Run a forecast in the Configure tab first.")
        else:
            fcr      = st.session_state["fc_results"]
            df_hist  = fcr["df_hist"]
            df_pred  = fcr["df_pred"]
            kpi_name = fcr["kpi"]
            sigma    = df_hist["value"].std() * 0.5
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=df_hist["step"], y=df_hist["value"], mode="lines", name="Historical",
                                        line=dict(color="#3498db", width=1.5)))
            fig_fc.add_trace(go.Scatter(x=df_pred["step"], y=df_pred["value"], mode="lines", name="Forecast",
                                        line=dict(color="#e74c3c", width=2, dash="dash")))
            fig_fc.add_trace(go.Scatter(
                x=pd.concat([df_pred["step"], df_pred["step"][::-1]]),
                y=pd.concat([df_pred["value"]+sigma, (df_pred["value"]-sigma)[::-1]]),
                fill="toself", fillcolor="rgba(231,76,60,0.15)",
                line=dict(color="rgba(255,255,255,0)"), name="Confidence Band"))
            fig_fc.update_layout(title=f"{kpi_name} Forecast", xaxis_title="Time Step", yaxis_title=kpi_name,
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_fc, use_container_width=True)
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Last Observed", f"{df_hist['value'].iloc[-1]:.2f}")
            s2.metric("Forecast Mean", f"{df_pred['value'].mean():.2f}")
            s3.metric("Forecast Min",  f"{df_pred['value'].min():.2f}")
            s4.metric("Forecast Max",  f"{df_pred['value'].max():.2f}")


# ==============================================================================
# INSIGHT-QoS
# ==============================================================================
if _page == "Insight-QoS":
    st.subheader("QoS Insight Dashboard")
    st.caption("End-to-end QoS analysis, SLA tracking and performance insights.")
    st.divider()

    iq_tab_upload, iq_tab_sla, iq_tab_drill = st.tabs([
        "Load Data", "SLA Dashboard", "KPI Drill-Down"
    ])

    with iq_tab_upload:
        st.header("Load QoS Data")
        iq_c1, iq_c2 = st.columns(2)
        with iq_c1:
            iq_src = st.radio("Data source", ["Generate Demo Data", "Upload CSV"], key="iq_src")
            iq_up = None
            if iq_src == "Upload CSV":
                iq_up = st.file_uploader("Upload QoS CSV", type=["csv"], key="iq_uploader")
        with iq_c2:
            st.markdown("<br><br>", unsafe_allow_html=True)
            if st.button("Load Data", type="primary", key="iq_load_btn", use_container_width=True):
                if iq_src == "Upload CSV" and iq_up is not None:
                    df_iq = pd.read_csv(iq_up)
                else:
                    np.random.seed(7)
                    n         = 500
                    operators = np.random.choice(["Operator A", "Operator B", "Operator C"], n)
                    cells     = [f"Cell_{i:03d}" for i in np.random.randint(1, 30, n)]
                    df_iq     = pd.DataFrame({
                        "timestamp":     pd.date_range("2024-01-01", periods=n, freq="10min"),
                        "cell_id":       cells,
                        "operator":      operators,
                        "RSRP":          np.random.normal(-90, 10, n),
                        "RSRQ":          np.random.normal(-12, 4, n),
                        "CQI":           np.random.randint(1, 16, n).astype(float),
                        "SINR":          np.random.normal(15, 6, n),
                        "Throughput_DL": np.abs(np.random.normal(45, 15, n)),
                        "Throughput_UL": np.abs(np.random.normal(18, 8, n)),
                        "PRB_Usage":     np.clip(np.random.normal(60, 20, n), 0, 100),
                        "Latency_ms":    np.abs(np.random.normal(25, 10, n)),
                        "PacketLoss_%":  np.clip(np.random.exponential(1.5, n), 0, 20),
                    })
                    df_iq["SLA_Breach"] = ((df_iq["Throughput_DL"] < 20) |
                                           (df_iq["Latency_ms"]    > 50) |
                                           (df_iq["PacketLoss_%"]  > 5))
                st.session_state["iq_data"] = df_iq
                st.success(f"Loaded {len(df_iq):,} rows.")
                st.dataframe(df_iq.head(10), use_container_width=True, hide_index=True)

    with iq_tab_sla:
        st.header("SLA Compliance Dashboard")
        if "iq_data" not in st.session_state:
            st.info("Load data in the 'Load Data' tab first.")
        else:
            df_iq = st.session_state["iq_data"]
            th_c1, th_c2, th_c3 = st.columns(3)
            thr_dl  = th_c1.number_input("Min DL Throughput (Mbps)", 0.0, 200.0, 20.0)
            thr_lat = th_c2.number_input("Max Latency (ms)",          0.0, 500.0, 50.0)
            thr_pl  = th_c3.number_input("Max Packet Loss (%)",       0.0,  20.0,  5.0)
            if all(c in df_iq.columns for c in ["Throughput_DL","Latency_ms","PacketLoss_%"]):
                df_iq["SLA_Breach"] = ((df_iq["Throughput_DL"] < thr_dl) |
                                       (df_iq["Latency_ms"]    > thr_lat) |
                                       (df_iq["PacketLoss_%"]  > thr_pl))
            st.divider()
            n_total        = len(df_iq)
            n_breach       = int(df_iq["SLA_Breach"].sum()) if "SLA_Breach" in df_iq.columns else 0
            compliance_pct = (1 - n_breach / n_total) * 100 if n_total > 0 else 100
            km1, km2, km3, km4 = st.columns(4)
            km1.metric("Total Records",   f"{n_total:,}")
            km2.metric("SLA Breaches",    f"{n_breach:,}", delta=f"-{n_breach/n_total*100:.1f}%", delta_color="inverse")
            km3.metric("Compliance Rate", f"{compliance_pct:.1f}%")
            km4.metric("Unique Cells",    str(df_iq["cell_id"].nunique()) if "cell_id" in df_iq.columns else "N/A")
            st.divider()
            if "timestamp" in df_iq.columns and "SLA_Breach" in df_iq.columns:
                df_iq["timestamp"] = pd.to_datetime(df_iq["timestamp"])
                df_time = (df_iq.set_index("timestamp")["SLA_Breach"].resample("1h").mean()*100).reset_index()
                df_time.columns = ["timestamp", "breach_pct"]
                fig_sla = px.area(df_time, x="timestamp", y="breach_pct",
                                  title="SLA Breach Rate Over Time (%)", color_discrete_sequence=["#e74c3c"])
                fig_sla.update_layout(paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG, yaxis_title="Breach Rate (%)")
                st.plotly_chart(fig_sla, use_container_width=True)
            if "operator" in df_iq.columns and "SLA_Breach" in df_iq.columns:
                df_op = (df_iq.groupby("operator")["SLA_Breach"].agg(["sum","count"])
                         .rename(columns={"sum":"Breaches","count":"Total"}).reset_index())
                df_op["Compliance %"] = ((1 - df_op["Breaches"]/df_op["Total"])*100).round(2)
                fig_op = px.bar(df_op, x="operator", y="Compliance %", color="Compliance %",
                                color_continuous_scale=["#e74c3c","#f39c12","#2ecc71"],
                                title="Compliance Rate by Operator", text_auto=".1f")
                fig_op.update_layout(paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG)
                st.plotly_chart(fig_op, use_container_width=True)

    with iq_tab_drill:
        st.header("KPI Drill-Down Analysis")
        if "iq_data" not in st.session_state:
            st.info("Load data in the 'Load Data' tab first.")
        else:
            df_iq        = st.session_state["iq_data"]
            numeric_cols = df_iq.select_dtypes(include=np.number).columns.tolist()
            cat_cols     = df_iq.select_dtypes(include="object").columns.tolist()
            drill_c1, drill_c2 = st.columns(2)
            kpi_x = drill_c1.selectbox("X-axis KPI", numeric_cols, index=0, key="drill_x")
            kpi_y = drill_c2.selectbox("Y-axis KPI", numeric_cols, index=min(1,len(numeric_cols)-1), key="drill_y")
            color_by = st.selectbox("Color by",
                                    ["SLA_Breach"]+cat_cols if "SLA_Breach" in df_iq.columns else cat_cols,
                                    key="drill_color")
            fig_drill = px.scatter(df_iq, x=kpi_x, y=kpi_y, color=color_by, opacity=0.6,
                                   color_discrete_map={True:"#e74c3c",False:"#3498db"} if color_by=="SLA_Breach" else None,
                                   title=f"{kpi_x} vs {kpi_y}")
            fig_drill.update_layout(paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG)
            st.plotly_chart(fig_drill, use_container_width=True)
            st.subheader("KPI Distribution")
            kpi_dist = st.selectbox("Select KPI for distribution", numeric_cols, key="drill_dist")
            fig_dist = px.histogram(df_iq, x=kpi_dist, nbins=40, opacity=0.8, barmode="overlay",
                                    color="SLA_Breach" if "SLA_Breach" in df_iq.columns else None,
                                    color_discrete_map={True:"#e74c3c",False:"#3498db"},
                                    title=f"Distribution of {kpi_dist}")
            fig_dist.update_layout(paper_bgcolor=_PAPER_BG, plot_bgcolor=_PLOT_BG)
            st.plotly_chart(fig_dist, use_container_width=True)
            st.subheader("Descriptive Statistics")
            st.dataframe(df_iq[numeric_cols].describe().T.round(3), use_container_width=True)


# --- AUTO-REFRESH ---
if _auto_refresh:
        st_autorefresh(interval=_refresh_interval * 1000, key="autorefresh")
        st.cache_data.clear()

# --- FOOTER ---
st.divider()
st.markdown("<p style='text-align:center;color:#555;font-size:0.8rem;'>InsightQOSAI Â· Network Intelligence Suite</p>",
                unsafe_allow_html=True)
