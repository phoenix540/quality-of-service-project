"""
app_unified_v2.py
Network Intelligence Platform — 3 modules in one Streamlit app:
  1. Speed Forecasting      (Gradient Boosting)
  2. Anomaly Detection      (Isolation Forest + Groq AI)
  3. LTE RAN Anomaly        (PatchTST Autoencoder + Groq AI)

Run: streamlit run app_unified_v2.py
"""

import os, sys, time, pickle, re
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Page config moved to main app.py

# CSS moved to assets/style.css

# ════════════════════════════════════════════════════════════════════════════
#  LOAD MODELS
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_forecasting_model():
    with open('models/forecasting_model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_resource
def load_anomaly_model():
    with open('models/anomaly_model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_internet_data():
    df = pd.read_csv('Internet-Speed.csv')
    for col in ['Connection_type_Fiber','Connection_type_DSL','Connection_type_Cable']:
        df[col] = df[col].apply(lambda x: 1 if x != 0 else x)
    return df

# ─── LTE / RAN imports (optional — only if modules present) ─────────────────
RAN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'anomaly_detection_RAN')
RAN_AVAILABLE = os.path.isdir(RAN_DIR)
if RAN_AVAILABLE:
    sys.path.insert(0, RAN_DIR)
    try:
        import config as ran_cfg
        from data_utils import generate_fake_data, preprocess, load_scaler
        from model import build_model
        from detector import run_full_pipeline, compute_scores, compute_threshold, detect_anomalies, score_to_timeline
        from dataset import LTEWindowDataset
        import torch
        from torch.utils.data import DataLoader
        from trainer import train_model
        RAN_IMPORTS_OK = True
    except Exception as e:
        RAN_IMPORTS_OK = False
        RAN_IMPORT_ERROR = str(e)
else:
    RAN_IMPORTS_OK = False
    RAN_IMPORT_ERROR = "Dossier anomaly_detection_RAN introuvable."

# ─── Try to load base models ─────────────────────────────────────────────────
try:
    fcast_data    = load_forecasting_model()
    fcast_model   = fcast_data['model']
    fcast_thresh  = fcast_data['threshold']
    fcast_feats   = fcast_data['features']
    anom_data     = load_anomaly_model()
    iso_model     = anom_data['model']
    scaler_iso    = anom_data['scaler']
    anom_feats    = anom_data['features']
    df_internet   = load_internet_data()
    BASE_OK       = True
except Exception as e:
    BASE_OK = False
    BASE_ERROR = str(e)

# ════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ════════════════════════════════════════════════════════════════════════════
defaults = dict(
    active_tab='forecasting',
    monitoring=False, current_idx=0, history=[],
    anomaly_count=0, total_count=0, last_anomaly=None, incident_report=None,
    ran_results=None, ran_threshold=0.0
)
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ════════════════════════════════════════════════════════════════════════════
#  HEADER + NAVIGATION
# ════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="main-title">📡 NETWORK INTELLIGENCE PLATFORM</div>', unsafe_allow_html=True)
#st.markdown('<div class="subtitle">Gradient Boosting Forecasting · Isolation Forest · PatchTST Autoencoder · Groq AI</div>', unsafe_allow_html=True)

nc1, nc2, nc3, nc4 = st.columns([1, 1, 1.2, 3])
with nc1:
    if st.button("📈 Forecasting"):
        st.session_state.active_tab = 'forecasting'
with nc2:
    if st.button("🛡️ Anomaly (ISO)"):
        st.session_state.active_tab = 'anomaly'
# with nc3:
#     if st.button("🔬 LTE RAN (PatchTST)"):
#         st.session_state.active_tab = 'ran'

active = st.session_state.active_tab
tabs_html = ""
for key, label in [("forecasting","📈 Forecasting"),("anomaly","🛡️ Anomaly ISO")]:#,("ran","🔬 LTE RAN"):
    cls = "tab-active" if active == key else "tab-inactive"
    tabs_html += f'<span class="{cls}">{label}</span>'
st.markdown(f'<div style="margin-bottom:1.2rem;">{tabs_html}</div>', unsafe_allow_html=True)
st.markdown("---")

# ════════════════════════════════════════════════════════════════════════════
#  TAB 1 — FORECASTING (REAL-TIME STREAMING)
# ════════════════════════════════════════════════════════════════════════════
if active == 'forecasting':
    if not BASE_OK:
        st.error(f"Modèles de base non trouvés : {BASE_ERROR}")
        st.stop()

    # --- 1. REAL-TIME DATA EXTRACTION FUNCTION ---
    def fetch_live_telemetry():
        """
        REPLACE THIS with your actual real-time extraction logic.
        Examples:
        - data = requests.get('http://your-router-api/stats').json()
        - data = kafka_consumer.poll()
        - data = influx_db.query('SELECT * FROM network_stats ORDER BY time DESC LIMIT 1')
        """
        import random
        # Simulating live data fluctuating around a baseline
        return {
            "Ping_latency": max(5.0, 27.0 + random.uniform(-10, 20)),
            "Download_speed": max(5.0, 51.0 + random.uniform(-15, 10)),
            "Upload_speed": max(5.0, 51.0 + random.uniform(-10, 5)),
            "Packet_loss_rate": max(0.0, 0.5 + random.uniform(-0.2, 0.8)),
            "Router_distance": 5.0, # Usually static
            "Network_congestion": max(1.0, min(5.0, 2.5 + random.uniform(-1, 2))),
            "ISP_quality": 3.0, # Usually static
            "Connection_type_DSL": 0,
            "Connection_type_Cable": 0,
            "Connection_type_Fiber": 1,
            "Signal_strength": min(-30.0, -60.0 + random.uniform(-5, 10)),
            "Weather_conditions": 2.5 # Usually static or pulled from weather API
        }

    # --- 2. SIDEBAR CONTROLS ---
    with st.sidebar:
        st.markdown("### 📡 Live Telemetry Control")
        st.markdown("---")
        
        # Initialize session state for the live loop
        if 'live_stream_active' not in st.session_state:
            st.session_state.live_stream_active = False

        col1, col2 = st.columns(2)
        with col1:
            if st.button("▶️ Start Live", type="primary"):
                st.session_state.live_stream_active = True
        with col2:
            if st.button("⏹ Stop"):
                st.session_state.live_stream_active = False

        refresh_rate = st.slider("Refresh Rate (seconds)", 1, 10, 2)
        
        if st.session_state.live_stream_active:
            st.success("🟢 Live Stream Active")
        else:
            st.info("⚪ Stream Paused")

    st.markdown('<div class="section-hdr">⚡ Vitesse Prédite Temps Réel · Statut</div>', unsafe_allow_html=True)
    
    # --- 3. UI PLACEHOLDER FOR CONTINUOUS UPDATES ---
    # st.empty() creates a container that we can overwrite in a loop
    dashboard_placeholder = st.empty()

    # --- 4. THE REAL-TIME LOOP ---
    if st.session_state.live_stream_active:
        if st.session_state.live_stream_active:
            
            # Fetch the latest real-time data
            live_data = fetch_live_telemetry()
            
            # Format for the model
            inp = pd.DataFrame([[
                live_data["Ping_latency"], live_data["Download_speed"], live_data["Upload_speed"],
                live_data["Packet_loss_rate"], live_data["Router_distance"], live_data["Network_congestion"],
                live_data["ISP_quality"], live_data["Connection_type_DSL"], live_data["Connection_type_Cable"],
                live_data["Connection_type_Fiber"], live_data["Signal_strength"], live_data["Weather_conditions"]
            ]], columns=fcast_feats)
            
            # Make the real-time prediction
            pred_speed = max(0, fcast_model.predict(inp)[0])

            # Status logic
            if pred_speed < fcast_thresh:
                status,scls,sico,scol = "PROBLEM DETECTED","alert-critical","🔴","#ef4444"
            elif pred_speed < fcast_thresh*1.5:
                status,scls,sico,scol = "DEGRADED","alert-warning","🟠","#f97316"
            else:
                status,scls,sico,scol = "NORMAL","alert-ok","🟢","#22c55e"

            # Update the UI inside the placeholder
            with dashboard_placeholder.container():
                c1, c2, c3 = st.columns([1,1.4,1])

                # 1. Gauge Chart
                with c1:
                    fig_g = go.Figure(go.Indicator(
                        mode="gauge+number", value=pred_speed,
                        number={'suffix':" Mbps",'font':{'size':24,'color':'#e2e8f0','family':'Space Mono'}},
                        gauge={
                            'axis':{'range':[0,3500],'tickcolor':'#475569','tickfont':{'color':'#475569','size':9}},
                            'bar':{'color':scol,'thickness':0.3},'bgcolor':'#1e293b','bordercolor':'#334155',
                            'steps':[
                                {'range':[0,fcast_thresh],'color':'#450a0a'},
                                {'range':[fcast_thresh,fcast_thresh*1.5],'color':'#431407'},
                                {'range':[fcast_thresh*1.5,3500],'color':'#052e16'}
                            ],
                            'threshold':{'line':{'color':'#ef4444','width':3},'thickness':.8,'value':fcast_thresh}
                        }
                    ))
                    fig_g.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                        font={'color':'#e2e8f0'},height=240,margin=dict(t=20,b=0,l=20,r=20))
                    st.plotly_chart(fig_g, use_container_width=True, key=f"fcast_gauge_{time.time()}") # Unique key needed in loop

                # 2. Status & Metrics
                with c2:
                    st.markdown(f"""
                    <div class="{scls}">
                        <div class="alert-title">{sico} {status}</div>
                        <div style="font-size:.95rem;color:#cbd5e1;">
                            Vitesse prédite : <strong style="color:{scol}">{pred_speed:.0f} Mbps</strong>
                        </div>
                        <div style="font-size:.75rem;color:#64748b;font-family:Share Tech Mono,monospace;">
                            Seuil : {fcast_thresh:.0f} Mbps
                        </div>
                    </div>""", unsafe_allow_html=True)
                    st.markdown("<br>", unsafe_allow_html=True)
                    m1,m2,m3 = st.columns(3)
                    for col_w, lab, val, unit, bad in [
                        (m1, "Ping", live_data['Ping_latency'], "ms", live_data['Ping_latency'] > 40),
                        (m2, "Pkt Loss", live_data['Packet_loss_rate'], "%", live_data['Packet_loss_rate'] > 1.0),
                        (m3, "Congestion", live_data['Network_congestion'], "/5", live_data['Network_congestion'] > 4.0)
                    ]:
                        col_w.markdown(f"""<div class="metric-card">
                            <div class="metric-label">{lab}</div>
                            <div class="metric-value" style="color:{'#ef4444' if bad else '#38bdf8'}">{val:.1f}</div>
                            <div class="metric-unit">{unit}</div>
                        </div>""", unsafe_allow_html=True)

                # 3. Feature Importance (Static, so we just redraw it)
                with c3:
                    imps = fcast_model.feature_importances_
                    fd = pd.DataFrame({'Feature':fcast_feats,'Importance':imps}).sort_values('Importance',ascending=True).tail(8)
                    fig_i = go.Figure(go.Bar(x=fd['Importance'],y=fd['Feature'],orientation='h',
                        marker=dict(color=fd['Importance'],colorscale=[[0,'#1e3a5f'],[.5,'#38bdf8'],[1,'#00ff9f']],showscale=False)))
                    fig_i.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                        font={'color':'#94a3b8','size':10},
                        xaxis=dict(showgrid=False,zeroline=False,color='#475569',title='Importance'),
                        yaxis=dict(showgrid=False,color='#94a3b8'),
                        height=240,margin=dict(t=10,b=10,l=0,r=10))
                    st.plotly_chart(fig_i, use_container_width=True, key=f"fcast_feat_{time.time()}")
                

                sc1,sc2 = st.columns([1,2.5])
                with sc1:
                    sim_feat = st.selectbox("Paramètre à simuler",[
                        'Packet_loss_rate','Ping_latency','Network_congestion',
                        'Signal_strength','Download_speed','Upload_speed','ISP_quality'], key = "sim_live")
                with sc2:
                    rngs = {'Packet_loss_rate':(0,2),'Ping_latency':(5,50),'Network_congestion':(1,5),
                            'Signal_strength':(-90,-30),'Download_speed':(5,100),'Upload_speed':(5,100),'ISP_quality':(1,5)}
                    lo,hi = rngs[sim_feat]; svals=np.linspace(lo,hi,40)
                    spds=[]
                    for v in svals:
                        si=inp.copy(); si[sim_feat]=v; spds.append(max(0,fcast_model.predict(si)[0]))
                    fig_s=go.Figure()
                    fig_s.add_hrect(y0=0,y1=fcast_thresh,fillcolor="#450a0a",opacity=.22,line_width=0)
                    fig_s.add_hline(y=fcast_thresh,line_dash="dash",line_color="#ef4444",line_width=1.5,
                                    annotation_text=f"Seuil ({fcast_thresh:.0f} Mbps)",annotation_font_color="#ef4444")
                    fig_s.add_trace(go.Scatter(x=svals,y=spds,mode='lines',line=dict(color='#38bdf8',width=2.5),
                                            fill='tozeroy',fillcolor='rgba(56,189,248,.07)',name='Vitesse prédite'))
                    fig_s.add_trace(go.Scatter(x=[inp[sim_feat].values[0]],y=[pred_speed],mode='markers',
                                            marker=dict(color='#00ff9f',size=12),name='Valeur actuelle'))
                    fig_s.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                        font={'color':'#94a3b8'},
                        xaxis=dict(title=sim_feat.replace('_',' '),showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
                        yaxis=dict(title='Vitesse Prédite (Mbps)',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
                        height=290,margin=dict(t=20,b=40,l=60,r=20),legend=dict(bgcolor='rgba(0,0,0,0)'))
                    st.plotly_chart(fig_s, use_container_width=True, key="fcast_whatif_simulator")
                # --- NOUVEAU GRAPHIQUE : DISTRIBUTION HISTORIQUE ---
                st.markdown("---")
                st.markdown('<div class="section-hdr">📊 Distribution Historique</div>', unsafe_allow_html=True)
                fig_h=go.Figure()
                fig_h.add_trace(go.Histogram(x=df_internet['Internet_speed'],nbinsx=60,
                    marker_color='#1e3a5f',marker_line_color='#38bdf8',marker_line_width=.5,opacity=.85))
                fig_h.add_vline(x=fcast_thresh,line_dash="dash",line_color="#ef4444",line_width=2,
                                annotation_text="Seuil problème",annotation_font_color="#ef4444")
                fig_h.add_vline(x=pred_speed,line_color="#00ff9f",line_width=2.5,
                                annotation_text=f"Prédiction : {pred_speed:.0f} Mbps",annotation_font_color="#00ff9f")
                fig_h.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                    font={'color':'#94a3b8'},
                    xaxis=dict(title='Vitesse (Mbps)',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
                    yaxis=dict(title='Nb mesures',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
                    height=280,margin=dict(t=20,b=40,l=60,r=20),bargap=.05)
                st.plotly_chart(fig_h, use_container_width=True, key="fcast_historical_dist_live")
            # Pause execution for X seconds before fetching new data
            time.sleep(refresh_rate)
            st.rerun()
            
    else:
        # What to show when the stream is stopped
        with dashboard_placeholder.container():
            st.info("Appuyez sur 'Start Live' dans la barre latérale pour commencer l'extraction des données en temps réel.")

# ════════════════════════════════════════════════════════════════════════════
#  TAB 2 — ISOLATION FOREST ANOMALY
# ════════════════════════════════════════════════════════════════════════════
elif active == 'anomaly':
    if not BASE_OK:
        st.error(f"Modèles non trouvés : {BASE_ERROR}"); st.stop()

    with st.sidebar:
        st.markdown("### ⚙️ Configuration"); st.markdown("*Isolation Forest*"); st.markdown("---")
        try:
            from groq import Groq as GroqClient
            groq_ok = True
        except ImportError:
            groq_ok = False
        groq_key  = st.text_input("🔑 Groq API Key (optionnel)", value=os.environ.get("GROQ_API_KEY", ""), type="password")
        speed_ms  = st.slider("Vitesse simulation (ms/ligne)", 200, 2000, 600, 100)
        n_rows    = st.slider("Lignes à simuler", 20, 200, 60)
        st.markdown("---"); st.markdown("### 📊 Stats")
        if st.session_state.total_count > 0:
            rate = st.session_state.anomaly_count/st.session_state.total_count*100
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:.5rem;">
                <div class="metric-label">Total analysé</div>
                <div class="metric-value" style="color:#c9d1d9">{st.session_state.total_count}</div>
            </div>
            <div class="metric-card" style="margin-bottom:.5rem;">
                <div class="metric-label">Anomalies</div>
                <div class="metric-value" style="color:#ff7b72">{st.session_state.anomaly_count}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Taux</div>
                <div class="metric-value" style="color:{'#ff7b72' if rate>15 else '#00ff9f'}">{rate:.1f}%</div>
            </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-hdr-green">📡 Monitoring Temps Réel (simulation sur dataset)</div>', unsafe_allow_html=True)
    ctrl1,ctrl2,ctrl3 = st.columns([1,1,4])
    with ctrl1:
        start_btn = st.button("▶ Démarrer")
    with ctrl2:
        stop_btn  = st.button("⏹ Stop")
    with ctrl3:
        if st.session_state.monitoring:
            st.markdown('<span style="color:#00ff9f;font-family:Share Tech Mono,monospace;font-size:.82rem;">● LIVE</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color:#3d4f6b;font-family:Share Tech Mono,monospace;font-size:.82rem;">○ IDLE</span>', unsafe_allow_html=True)

    if start_btn:
        for k,v in {'monitoring':True,'current_idx':0,'history':[],'anomaly_count':0,
                     'total_count':0,'last_anomaly':None,'incident_report':None}.items():
            st.session_state[k] = v
    if stop_btn:
        st.session_state.monitoring = False

    status_ph = st.empty(); chart_ph = st.empty(); log_ph = st.empty()

    if st.session_state.monitoring:
        means_iso = df_internet[anom_feats].mean()
        stds_iso  = df_internet[anom_feats].std().replace(0,1)
        for i in range(st.session_state.current_idx,
                       min(st.session_state.current_idx+n_rows, len(df_internet))):
            if stop_btn:
                st.session_state.monitoring = False; break
            row = df_internet.iloc[i][anom_feats]
            row_s = scaler_iso.transform(pd.DataFrame([row.values],columns=anom_feats))
            score = iso_model.score_samples(row_s)[0]
            is_a  = iso_model.predict(row_s)[0] == -1
            devs  = ((row-means_iso)/stds_iso).abs().sort_values(ascending=False)
            top3  = devs.head(3)
            ts    = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            entry = dict(idx=i,score=score,is_anomaly=is_a,
                         ping=row['Ping_latency'],packet_loss=row['Packet_loss_rate'],
                         congestion=row['Network_congestion'],download=row['Download_speed'],
                         timestamp=ts,top3=top3)
            st.session_state.history.append(entry)
            st.session_state.total_count += 1
            if is_a:
                st.session_state.anomaly_count += 1
                st.session_state.last_anomaly = entry

            with status_ph.container():
                if is_a:
                    tf = top3.index[0]; tv = row[tf]; tm = means_iso[tf]
                    st.markdown(f"""<div class="status-anomaly">
                        <span style="font-family:Share Tech Mono,monospace;color:#ff003c;font-size:1rem;">
                        ⚠️ ANOMALIE — Ligne #{i} — Score: {score:.4f}</span><br>
                        <span style="color:#ff7b72;font-size:.8rem;">
                        Ping:{row['Ping_latency']:.1f}ms | PKT:{row['Packet_loss_rate']:.3f} | Cong:{row['Network_congestion']:.1f} | DL:{row['Download_speed']:.1f}Mbps</span><br>
                        <span style="color:#fca5a5;font-size:.75rem;font-family:Share Tech Mono,monospace;">
                        🔎 Feature suspecte : <b>{tf}</b> = {tv:.2f} (moy={tm:.2f})</span>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="status-normal">
                        <span style="font-family:Share Tech Mono,monospace;color:#00ff9f;">
                        ✓ NORMAL — Ligne #{i} — Score: {score:.4f}</span>
                    </div>""", unsafe_allow_html=True)

            if len(st.session_state.history) > 1:
                hdf = pd.DataFrame(st.session_state.history)
                with chart_ph.container():
                    cA,cB = st.columns([2.2,1])
                    with cA:
                        colors=['#ff003c' if a else '#00ff9f' for a in hdf['is_anomaly']]
                        fg=go.Figure()
                        fg.add_trace(go.Scatter(x=list(range(len(hdf))),y=hdf['score'],
                            mode='lines+markers',line=dict(color='#21262d',width=1.2),
                            marker=dict(color=colors,size=7),name='Score'))
                        fg.add_hline(y=-0.1,line_dash='dash',line_color='#ff7b72',line_width=1.5,
                                     annotation_text='Seuil (-0.1)',annotation_font_color='#ff7b72',annotation_font_size=10)
                        fg.add_hrect(y0=-1,y1=-0.1,fillcolor="#ff003c",opacity=.04,line_width=0)
                        fg.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                            font={'color':'#3d4f6b','size':10},
                            xaxis=dict(showgrid=True,gridcolor='#161b22',color='#3d4f6b',title='Mesure #'),
                            yaxis=dict(showgrid=True,gridcolor='#161b22',color='#3d4f6b',title='Score',range=[-.6,.1]),
                            height=270,margin=dict(t=30,b=40,l=50,r=20),
                            title=dict(text='Score Anomalie  🔴 Anomalie  🟢 Normal',
                                       font=dict(color='#3d4f6b',size=10,family='Share Tech Mono')))
                        # Key includes loop index `i` to ensure uniqueness on each iteration
                        st.plotly_chart(fg, use_container_width=True, key=f"iso_score_chart_{i}")

                        arows=[h for h in st.session_state.history if h['is_anomaly']]
                        if arows:
                            fsc={}
                            for h in arows:
                                for f in h['top3'].index[:2]: fsc[f]=fsc.get(f,0)+1
                            fsdf=pd.DataFrame(list(fsc.items()),columns=['Feature','N']).sort_values('N',ascending=True)
                            ff=go.Figure(go.Bar(x=fsdf['N'],y=fsdf['Feature'],orientation='h',
                                marker=dict(color='#ff003c',opacity=.8),
                                text=fsdf['N'],textposition='outside',textfont=dict(color='#ff7b72',size=10)))
                            ff.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                                font={'color':'#94a3b8','size':10},
                                xaxis=dict(showgrid=False,zeroline=False,color='#475569'),
                                yaxis=dict(showgrid=False,color='#94a3b8'),
                                height=200,margin=dict(t=30,b=10,l=10,r=40),
                                title=dict(text='Features les plus suspectes',
                                           font=dict(color='#ff7b72',size=10,family='Share Tech Mono')))
                            st.plotly_chart(ff, use_container_width=True, key=f"iso_features_chart_{i}")
                    with cB:
                        nc2=st.session_state.total_count-st.session_state.anomaly_count
                        fp=go.Figure(go.Pie(values=[nc2,st.session_state.anomaly_count],labels=['Normal','Anomalie'],
                            hole=.65,marker_colors=['#00ff9f','#ff003c'],textinfo='none'))
                        fp.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
                            font={'color':'#c9d1d9','family':'Share Tech Mono'},
                            height=240,margin=dict(t=30,b=10,l=10,r=10),
                            legend=dict(bgcolor='rgba(0,0,0,0)',font=dict(color='#c9d1d9',size=10)),
                            annotations=[dict(text=f"{st.session_state.anomaly_count}<br><span style='font-size:9px'>anomalies</span>",
                                x=.5,y=.5,font_size=18,showarrow=False,font=dict(color='#ff7b72',family='Share Tech Mono'))])
                        st.plotly_chart(fp, use_container_width=True, key=f"iso_pie_chart_{i}")

            with log_ph.container():
                st.markdown('<div class="section-hdr-green">📋 Journal</div>', unsafe_allow_html=True)
                lh=""
                for h in list(reversed(st.session_state.history))[:10]:
                    cls="log-entry-anomaly" if h['is_anomaly'] else "log-entry-normal"
                    icon="⚠" if h['is_anomaly'] else "✓"
                    lh+=f'<div class="{cls}">[{h["timestamp"]}] {icon} #{h["idx"]} | Score:{h["score"]:.4f} | Ping:{h["ping"]:.1f}ms | PKT:{h["packet_loss"]:.3f} | DL:{h["download"]:.1f}Mbps</div>'
                st.markdown(lh, unsafe_allow_html=True)
            time.sleep(speed_ms/1000)
            st.session_state.current_idx = i+1
        st.session_state.monitoring = False

    
    st.markdown("---")
    st.markdown('<div class="section-hdr-green">🤖 Rapport d\'Incident (Groq AI)</div>', unsafe_allow_html=True)
    if st.session_state.last_anomaly is None:
        st.info("Lance le monitoring pour détecter une anomalie, puis génère un rapport ici.")
    else:
        anom = st.session_state.last_anomaly
        r1,r2 = st.columns([1,1.6])
        with r1:
            t3h = "".join([f"&nbsp;&nbsp;• <b>{f}</b> (écart:{d:.2f}σ)<br>" for f,d in anom['top3'].items()])
            st.markdown(f"""<div class="metric-card" style="text-align:left;padding:1rem;">
                <div style="font-family:Share Tech Mono,monospace;color:#ff7b72;font-size:.76rem;">⚠ ANOMALIE #{anom['idx']} · {anom['timestamp']}<br><br></div>
                <div style="font-size:.8rem;color:#c9d1d9;line-height:1.9;">
                Ping: <b>{anom['ping']:.1f} ms</b><br>Packet Loss: <b>{anom['packet_loss']:.4f}</b><br>
                Congestion: <b>{anom['congestion']:.2f}/5</b><br>Download: <b>{anom['download']:.1f} Mbps</b><br>
                Score: <b style="color:#ff003c">{anom['score']:.4f}</b></div>
                <div style="margin-top:.7rem;font-size:.76rem;color:#ff7b72;font-family:Share Tech Mono,monospace;">🔎 Features suspectes :<br>{t3h}</div>
            </div>""", unsafe_allow_html=True)
            if not groq_key:
                st.warning("Entre ta clé Groq dans la sidebar.")
            gen_btn = st.button("🤖 Générer Rapport IA", key="iso_report", disabled=not groq_key)
        with r2:
            if groq_key and 'gen_btn' in dir() and gen_btn:
                with st.spinner("Groq AI analyse..."):
                    try:
                        from groq import Groq as GroqClient
                        prompt = f"""Tu es un expert réseau. Anomalie détectée :
- Ping: {anom['ping']:.1f} ms | Packet Loss: {anom['packet_loss']:.4f} | Congestion: {anom['congestion']:.2f}/5 | Download: {anom['download']:.1f} Mbps
- Score: {anom['score']:.4f} | Features suspectes: {', '.join(anom['top3'].index.tolist())}
Rapport structuré (fr): 1. SÉVÉRITÉ 2. CAUSE RACINE 3. IMPACT 4. ACTIONS CORRECTIVES — max 200 mots."""
                        c2=GroqClient(api_key=groq_key)
                        r=c2.chat.completions.create(model="llama-3.3-70b-versatile",
                            messages=[{"role":"user","content":prompt}],max_tokens=500)
                        st.session_state.incident_report = r.choices[0].message.content
                    except Exception as e:
                        st.error(f"Groq erreur : {e}")
            if st.session_state.incident_report:
                rhtml = re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',
                               st.session_state.incident_report.replace('\n','<br>'))
                st.markdown(f"""<div class="report-box">
                    <div class="report-title">📋 RAPPORT AUTO-GÉNÉRÉ — Groq AI</div>
                    <div style="font-size:.83rem;line-height:1.85;color:#c9d1d9;">{rhtml}</div>
                    <div style="margin-top:.8rem;font-size:.7rem;color:#3d4f6b;font-family:Share Tech Mono,monospace;">
                    {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} · llama-3.3-70b</div>
                </div>""", unsafe_allow_html=True)

# # ════════════════════════════════════════════════════════════════════════════
# #  TAB 3 — LTE RAN (PatchTST)
# # ════════════════════════════════════════════════════════════════════════════
# elif active == 'ran':
#     if not RAN_IMPORTS_OK:
#         st.error(f"⚠️ Module RAN non disponible : {RAN_IMPORT_ERROR}")
#         st.markdown("""<div class="info-box-purple">
#         Pour activer ce module, place le dossier <code>anomaly_detection_RAN/</code> dans le même répertoire que ce fichier.
#         Il contient : <code>config.py, model.py, detector.py, data_utils.py, dataset.py, trainer.py</code>
#         et le dossier <code>Models/</code> avec les fichiers .pt et .pkl pré-entraînés.
#         </div>""", unsafe_allow_html=True)
#         st.stop()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     with st.sidebar:
#         st.markdown("### 🔬 LTE RAN — Config"); st.markdown("---")
#         ran_groq_key = st.text_input("🔑 Groq API Key", type="password", key="ran_groq")
#         threshold_pct = st.slider("Seuil anomalie (percentile)", 50.0, 99.9, 95.0, 0.5)
#         st.markdown("---")
#         st.markdown("### 📡 Source de données")
#         data_src = st.radio("Source", ["Fake Data (auto-généré)","Uploader un CSV"], key="ran_src")
#         uploaded_ran = None
#         if data_src == "Uploader un CSV":
#             uploaded_ran = st.file_uploader("CSV LTE", type=["csv"], accept_multiple_files=True, key="ran_upload")
#         st.markdown("---")
#         st.markdown("### 🏋️ Entraînement (optionnel)")
#         do_train = st.checkbox("Réentraîner le modèle")
#         if do_train:
#             epochs_ui   = st.number_input("Epochs", 1, 200, ran_cfg.EPOCHS)
#             batch_ui    = st.number_input("Batch Size", 8, 128, ran_cfg.BATCH_SIZE)
#             patience_ui = st.number_input("Patience", 3, 30, ran_cfg.PATIENCE)

#     # ── Chargement données ──
#     @st.cache_data(show_spinner=False)
#     def get_ran_data(use_fake, files_hash=None):
#         return generate_fake_data(n_rows=3000, anomaly_fraction=0.03)

#     col_run, col_info = st.columns([1,3])
#     with col_run:
#         run_btn = st.button("🔎 Lancer la Détection", type="primary")

#     if run_btn:
#         # Charger données
#         with st.spinner("Chargement des données..."):
#             if data_src == "Fake Data (auto-généré)" or not uploaded_ran:
#                 df_ran = generate_fake_data(n_rows=3000, anomaly_fraction=0.03)
#             else:
#                 dfs=[]
#                 for f in uploaded_ran:
#                     try:
#                         tmp=pd.read_csv(f)
#                         tmp["operator"]=f.name[0] if f.name else "A"
#                         tmp["source_file"]=f.name
#                         tmp["mobility_type"]="car"
#                         dfs.append(tmp)
#                     except Exception as ex:
#                         st.warning(f"Impossible de lire {f.name}: {ex}")
#                 df_ran = pd.concat(dfs,ignore_index=True) if dfs else generate_fake_data()

#         # Optionnel : réentraînement
#         if do_train:
#             with st.spinner(f"Prétraitement..."):
#                 data_arr,ran_scaler,feat_names = preprocess(df_ran,fit_scaler=True)
#                 from data_utils import save_scaler
#                 save_scaler(ran_scaler, ran_cfg.SCALER_PATH)
#                 n=len(data_arr); sp=int(n*(1-ran_cfg.VAL_SPLIT))
#                 tr_ds=LTEWindowDataset(data_arr[:sp],ran_cfg.WINDOW_SIZE,ran_cfg.STRIDE)
#                 vl_ds=LTEWindowDataset(data_arr[sp:], ran_cfg.WINDOW_SIZE,ran_cfg.STRIDE)
#                 if len(vl_ds)==0:
#                     st.error("Dataset trop petit pour entraîner."); st.stop()
#                 tr_ld=DataLoader(tr_ds,batch_size=batch_ui,shuffle=True)
#                 vl_ld=DataLoader(vl_ds,batch_size=batch_ui,shuffle=False)
#             ran_cfg.EPOCHS=epochs_ui; ran_cfg.BATCH_SIZE=batch_ui; ran_cfg.PATIENCE=patience_ui
#             ran_model=build_model().to(device)
#             with st.spinner(f"Entraînement sur {device}..."):
#                 tl,vl=train_model(ran_model,tr_ld,vl_ld,device=device,cfg=ran_cfg)
#             st.success("✅ Entraînement terminé !")
#             fig_loss=go.Figure()
#             fig_loss.add_trace(go.Scatter(y=tl,mode='lines',name='Train Loss',line=dict(color='#38bdf8')))
#             fig_loss.add_trace(go.Scatter(y=vl,mode='lines',name='Val Loss',  line=dict(color='#00ff9f')))
#             fig_loss.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
#                 font={'color':'#94a3b8'},title="Courbe de loss",
#                 xaxis=dict(title='Epoch',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#                 yaxis=dict(title='MSE',  showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#                 height=280,margin=dict(t=30,b=40,l=60,r=20),legend=dict(bgcolor='rgba(0,0,0,0)'))
#             st.plotly_chart(fig_loss, use_container_width=True, key="ran_training_loss")

#         # ── Inférence ──
#         if not os.path.exists(ran_cfg.MODEL_PATH):
#             st.error("Modèle PatchTST non trouvé. Lance l'entraînement d'abord."); st.stop()

#         with st.spinner("Pipeline de détection en cours..."):
#             try:
#                 res = run_full_pipeline(df_ran, ran_cfg.MODEL_PATH, ran_cfg.SCALER_PATH,
#                                         device, threshold_pct=threshold_pct)
#                 st.session_state.ran_results   = res
#                 st.session_state.ran_threshold = res["threshold"]
#             except Exception as e:
#                 st.error(f"Erreur pipeline : {e}"); st.stop()

#     # ── Affichage résultats ──
#     if st.session_state.ran_results is not None:
#         res   = st.session_state.ran_results
#         df_r  = res["df_results"]
#         thr   = res["threshold"]
#         n_an  = df_r["Is_Anomaly"].sum()
#         n_tot = len(df_r)

#         st.markdown("---")
#         st.markdown('<div class="section-hdr-purple">📊 Résultats de Détection</div>', unsafe_allow_html=True)

#         m1,m2,m3,m4 = st.columns(4)
#         for col_w,lab,val,color in [
#             (m1,"Lignes analysées",f"{n_tot:,}","#38bdf8"),
#             (m2,"Anomalies trouvées",f"{n_an:,}","#ff7b72"),
#             (m3,"Taux anomalie",f"{n_an/n_tot*100:.2f}%","#fca5a5" if n_an/n_tot>.05 else "#00ff9f"),
#             (m4,"Seuil MSE",f"{thr:.5f}","#b392f0")
#         ]:
#             col_w.markdown(f"""<div class="metric-card">
#                 <div class="metric-label">{lab}</div>
#                 <div class="metric-value" style="font-size:1.3rem;color:{color}">{val}</div>
#             </div>""", unsafe_allow_html=True)

#         st.markdown("<br>", unsafe_allow_html=True)

#         # Scatter des scores
#         fig_sc = go.Figure()
#         clrs = ['#ff003c' if a else '#38bdf8' for a in df_r["Is_Anomaly"]]
#         fig_sc.add_trace(go.Scatter(x=df_r.index, y=df_r["Anomaly_Score"],
#             mode='markers', marker=dict(color=clrs,size=4,opacity=.7),name='Score MSE'))
#         fig_sc.add_hline(y=thr,line_dash="dash",line_color="#ff7b72",line_width=1.5,
#                          annotation_text=f"Seuil = {thr:.5f}",annotation_font_color="#ff7b72")
#         fig_sc.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
#             font={'color':'#94a3b8'},
#             title=dict(text="Scores d'anomalie MSE — 🔴 Anomalie  🔵 Normal",
#                        font=dict(color='#b392f0',size=11,family='Share Tech Mono')),
#             xaxis=dict(title='Timestep',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#             yaxis=dict(title='MSE Score',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#             height=300,margin=dict(t=40,b=40,l=60,r=20))
#         st.plotly_chart(fig_sc, use_container_width=True, key="ran_anomaly_scores_scatter")

#         # KPI selector
#         st.markdown('<div class="section-hdr-purple">📈 KPI Timeline par variable</div>', unsafe_allow_html=True)
#         st.markdown("""<div class="info-box-purple">
#         Sélectionne un KPI pour voir son évolution temporelle. Les points <b style="color:#ff003c">rouges</b>
#         sont des timesteps détectés comme anomalies par le modèle. Cela permet d'identifier
#         <b>quelle variable LTE</b> était anormale au moment de l'anomalie.
#         </div>""", unsafe_allow_html=True)

#         kpi_avail = [c for c in ran_cfg.KPI_COLUMNS if c in df_r.columns]
#         kpi_sel = st.selectbox("KPI à visualiser", kpi_avail)
#         fig_kpi = go.Figure()
#         fig_kpi.add_trace(go.Scatter(x=df_r.index, y=df_r[kpi_sel],
#             mode='markers', marker=dict(
#                 color=['#ff003c' if a else '#3d4f6b' for a in df_r["Is_Anomaly"]],
#                 size=[5 if a else 3 for a in df_r["Is_Anomaly"]], opacity=.8),
#             name=kpi_sel))
#         fig_kpi.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',
#             font={'color':'#94a3b8'},
#             title=dict(text=f"{kpi_sel} — anomalies en rouge",
#                        font=dict(color='#b392f0',size=11,family='Share Tech Mono')),
#             xaxis=dict(title='Timestep',showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#             yaxis=dict(title=kpi_sel,showgrid=True,gridcolor='#1e293b',color='#94a3b8'),
#             height=280,margin=dict(t=40,b=40,l=60,r=20))
#         # Key includes selected KPI so it refreshes properly when user changes KPI
#         st.plotly_chart(fig_kpi, use_container_width=True, key=f"ran_kpi_timeline_{kpi_sel}")

#         # Stats par KPI sur les anomalies
#         anomalies_df = df_r[df_r["Is_Anomaly"]==True]
#         if not anomalies_df.empty and len(kpi_avail) > 0:
#             st.markdown('<div class="section-hdr-purple">🔍 Statistiques KPI sur les anomalies vs normal</div>', unsafe_allow_html=True)
#             normal_df = df_r[df_r["Is_Anomaly"]==False]
#             stats_rows = []
#             for kc in kpi_avail:
#                 if kc in df_r.columns:
#                     stats_rows.append({
#                         'KPI': kc,
#                         'Moy Normal': f"{normal_df[kc].mean():.2f}" if len(normal_df)>0 else "N/A",
#                         'Moy Anomalie': f"{anomalies_df[kc].mean():.2f}",
#                         'Écart (σ)': f"{abs(anomalies_df[kc].mean()-normal_df[kc].mean())/(normal_df[kc].std()+1e-9):.2f}" if len(normal_df)>0 else "N/A"
#                     })
#             st.dataframe(pd.DataFrame(stats_rows), use_container_width=True)

#         # ── Rapport IA ──
#         st.markdown("---")
#         st.markdown('<div class="section-hdr-purple">🤖 Rapport d\'Incident LTE (Groq AI)</div>', unsafe_allow_html=True)

#         if anomalies_df.empty:
#             st.success("✅ Aucune anomalie détectée — réseau LTE sain !")
#         else:
#             rp1,rp2 = st.columns([1,1.6])
#             with rp1:
#                 sel_idx = st.selectbox("Sélectionner un point anomalie", anomalies_df.index, key="ran_idx")
#                 row_an  = df_r.loc[sel_idx]
#                 score_a = row_an.get("Anomaly_Score",0)
#                 kpi_vals= {c:f"{row_an[c]:.2f}" for c in kpi_avail if c in row_an}
#                 kv_html = "".join([f"&nbsp;&nbsp;• <b>{k}</b> = {v}<br>" for k,v in list(kpi_vals.items())[:6]])
#                 st.markdown(f"""<div class="metric-card" style="text-align:left;padding:1rem;">
#                     <div style="font-family:Share Tech Mono,monospace;color:#b392f0;font-size:.75rem;">
#                     🔬 ANOMALIE LTE #{sel_idx}<br><br></div>
#                     <div style="font-size:.78rem;color:#c9d1d9;line-height:1.9;">
#                     Score MSE: <b style="color:#ff003c">{score_a:.5f}</b><br>
#                     Seuil: <b>{thr:.5f}</b><br><br>{kv_html}</div>
#                 </div>""", unsafe_allow_html=True)
#                 if not ran_groq_key:
#                     st.warning("Entre ta clé Groq dans la sidebar.")
#                 ran_gen = st.button("🤖 Générer Rapport LTE", disabled=not ran_groq_key)

#             with rp2:
#                 if ran_groq_key and ran_gen:
#                     with st.spinner("Groq AI analyse le KPI LTE..."):
#                         try:
#                             from groq import Groq as GroqClient
#                             kpi_str = ", ".join([f"{k}={v}" for k,v in kpi_vals.items()])
#                             prompt = f"""Tu es un expert télécom LTE (4G). Analyse cette anomalie réseau radio.
# Score MSE: {score_a:.5f} (seuil: {thr:.5f}) — KPIs: {kpi_str}
# Rapport structuré (fr): 1. SÉVÉRITÉ 2. CAUSE RACINE (en lien avec les KPIs LTE : RSRP, SNR, CQI, DL_bitrate...) 3. IMPACT sur les utilisateurs 4. ACTIONS CORRECTIVES — max 220 mots."""
#                             gc=GroqClient(api_key=ran_groq_key)
#                             rp=gc.chat.completions.create(model="llama-3.3-70b-versatile",
#                                 messages=[{"role":"user","content":prompt}],max_tokens=600)
#                             ran_report = rp.choices[0].message.content
#                             rhtml2 = re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',ran_report.replace('\n','<br>'))
#                             st.markdown(f"""<div class="report-box" style="border-left-color:#b392f0;">
#                                 <div class="report-title" style="color:#b392f0;">📋 RAPPORT LTE — Groq AI</div>
#                                 <div style="font-size:.82rem;line-height:1.85;color:#c9d1d9;">{rhtml2}</div>
#                                 <div style="margin-top:.8rem;font-size:.7rem;color:#3d4f6b;font-family:Share Tech Mono,monospace;">
#                                 {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} · llama-3.3-70b</div>
#                             </div>""", unsafe_allow_html=True)
#                         except Exception as e:
#                             st.error(f"Groq erreur : {e}")

#     else:
#         st.info("Clique sur **Lancer la Détection** pour analyser les données LTE avec le modèle PatchTST.")

#     st.markdown("---")
#     st.markdown("""<div style="text-align:center;color:#21262d;font-size:.7rem;font-family:Share Tech Mono,monospace;">
#     LTE RAN Anomaly Detection · PatchTST Autoencoder · MSE Reconstruction · Groq AI
#     </div>""", unsafe_allow_html=True)