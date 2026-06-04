import time
import threading
import os
import json
from datetime import datetime, timezone
import requests
import numpy as np
import joblib
from fastapi import FastAPI, Request, Body
from prometheus_client import Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response, HTMLResponse
import torch
import torch.nn as nn
from ui import esc, render_daily_report_html, render_incidents_html, render_self_heal_html
from incident_service import (
    open_incident,
    resolve_incident,
    run_self_heal_once,
    incidents_snapshot,
    active_incidents_list,
    incident_history_tail,
    self_heal_actions_tail,
    update_self_heal_action,
    set_auto_heal,
    auto_heal_enabled,
)


PROMETHEUS_URL = "http://prometheus:9090"
POLICY_FILE = os.getenv("QOS_POLICY_FILE", "/app/policy.json")
TRAFFIC_CLASS_FILE = os.getenv("QOS_TRAFFIC_CLASS_FILE", "/app/traffic_classes.json")
ALERT_WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "").strip()
ALERT_COOLDOWN_SECONDS = int(os.getenv("ALERT_COOLDOWN_SECONDS", "180"))

# --- Risk / forecast calculation constants ---
# RTT below this baseline contributes zero latency risk
RTT_BASELINE_MS = 80.0
# Jitter at which risk saturates to 1.0
JITTER_RISK_MAX_MS = 50.0
# Multiplier for packet loss fraction: 5% loss → 1.0 risk
LOSS_RISK_SCALE = 20.0
# Multiplier for error rate fraction: 5% error rate → 1.0 risk
ERROR_RISK_SCALE = 20.0
# Bandwidth % at which risk saturates to 1.0
BW_RISK_MAX_PCT = 100.0
# ETA thresholds: <=5 min → full risk, >=30 min → zero risk
ETA_FULL_RISK_MIN = 5.0
ETA_ZERO_RISK_MIN = 30.0
# Sentinel return values from forecast_minutes_to_breach
ETA_STABLE = -1.0    # slope is flat/zero or metric already above threshold
ETA_IMPROVING = -2.0 # slope is negative — metric trending down

app = FastAPI()

# --- Prometheus metrics this service exposes ---
anomaly_score = Gauge(
    "qos_anomaly_score",
    "Z-score anomaly level per interface (higher = more anomalous)",
    ["instance", "ifIndex", "metric"]
)
risk_score = Gauge(
    "qos_risk_score",
    "Risk score 0-1 for imminent QoS degradation",
    ["instance"]
)
congestion_score = Gauge(
    "qos_congestion_score",
    "Congestion score 0-1 per instance",
    ["instance"]
)
congestion_detected = Gauge(
    "qos_congestion_detected",
    "Congestion flag per instance (1=detected, 0=normal)",
    ["instance"]
)
qos_health = Gauge(
    "qos_health",
    "Overall QoS health 0-100 (100=perfect)",
    ["instance"]
)
forecast_risk_score = Gauge(
    "qos_forecast_risk_score",
    "Forecasted near-future QoS risk 0-1",
    ["instance"]
)
predicted_breach_minutes = Gauge(
    "qos_predicted_breach_minutes",
    "Estimated minutes until SLA breach (-1 means no breach forecast)",
    ["instance", "metric"]
)
priority_weight_metric = Gauge(
    "qos_priority_weight",
    "Priority multiplier per instance (higher means more critical traffic)",
    ["instance"]
)
priority_risk_score = Gauge(
    "qos_priority_risk_score",
    "Priority-adjusted risk score per instance",
    ["instance"]
)
alert_active_metric = Gauge(
    "qos_alert_active",
    "Current active alert state per instance and alert type (1=active)",
    ["instance", "alert_type", "severity"]
)
ran_contribution_metric = Gauge(
    "qos_ran_contribution",
    "RAN anomaly score contribution blended into forecast risk (0-1)",
    ["instance"]
)
class_priority_weight_metric = Gauge(
    "qos_class_priority_weight",
    "Priority multiplier from traffic class policy",
    ["instance", "traffic_class"]
)
class_risk_score_metric = Gauge(
    "qos_class_risk_score",
    "Risk score adjusted by traffic class policy",
    ["instance", "traffic_class"]
)
buffer_state_metric = Gauge(
    "qos_buffer_state",
    "Buffer state per instance: 0=Normal, 1=Bufferbloat, 2=Under-buffering",
    ["instance"]
)

_BUFFER_MODEL_PATH = os.getenv("BUFFER_MODEL_PATH", "/app/buffer_qos_model.pkl")
try:
    buffer_model = joblib.load(_BUFFER_MODEL_PATH)
    print(f"Buffer model loaded from {_BUFFER_MODEL_PATH}")
except Exception as _e:
    buffer_model = None
    print(f"Buffer model not loaded: {_e}")

_ANOMALY_MODEL_PATH = os.getenv("ANOMALY_MODEL_PATH", "/app/anomaly_model.pkl")
_ANOMALY_CALIB_PATH = os.getenv("ANOMALY_CALIB_PATH", "/app/anomaly_calibration.json")
try:
    anomaly_model = joblib.load(_ANOMALY_MODEL_PATH)
    _anomaly_iso    = anomaly_model.named_steps["iso"]
    _anomaly_scaler = anomaly_model.named_steps["scaler"]
    with open(_ANOMALY_CALIB_PATH) as _f:
        _calib = json.load(_f)
    _anomaly_score_p95 = float(_calib["score_p95"])
    _anomaly_score_p5  = float(_calib["score_p5"])
    print(f"Anomaly model loaded from {_ANOMALY_MODEL_PATH} (p95={_anomaly_score_p95:.4f} p5={_anomaly_score_p5:.4f})")
except Exception as _e:
    anomaly_model = None
    _anomaly_iso = None
    _anomaly_scaler = None
    _anomaly_score_p95 = 0.1
    _anomaly_score_p5  = -0.3
    print(f"Anomaly model not loaded: {_e}")

_CONGESTION_MODEL_PATH = os.getenv("CONGESTION_MODEL_PATH", "/app/congestion_model.pkl")
try:
    congestion_model = joblib.load(_CONGESTION_MODEL_PATH)
    print(f"Congestion model loaded from {_CONGESTION_MODEL_PATH}")
except Exception as _e:
    congestion_model = None
    print(f"Congestion model not loaded: {_e}")

# LSTM RTT forecasting model
class _RTTForecaster(nn.Module):
    def __init__(self, hidden_size=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

_LSTM_MODEL_PATH = os.getenv("LSTM_MODEL_PATH", "/app/rtt_lstm.pt")
_lstm_model = None
_lstm_window = 10
try:
    _ckpt = torch.load(_LSTM_MODEL_PATH, map_location="cpu", weights_only=False)
    _lstm_window = _ckpt.get("window_size", 10)
    _lstm_model = _RTTForecaster()
    _lstm_model.load_state_dict(_ckpt["model_state"])
    _lstm_model.eval()
    print(f"LSTM RTT forecaster loaded from {_LSTM_MODEL_PATH} (window={_lstm_window})")
except Exception as _e:
    _lstm_model = None
    print(f"LSTM model not loaded: {_e}")

_BUFFER_STATE_MAP = {"Normal": 0, "Bufferbloat": 1, "Under-buffering": 2, "Unreachable": 3}

# --- In-memory sliding window for each metric ---
# Stores last 20 samples per (instance, ifIndex, metric_name)
history: dict = {}
WINDOW = 20
latest_status: dict = {}
alert_state: dict = {}
alert_timestamps: dict = {}
policy_cache: dict = {}
policy_cache_mtime: float = 0.0
traffic_class_cache: dict = {}
traffic_class_cache_mtime: float = 0.0


def load_policy() -> dict:
    global policy_cache
    global policy_cache_mtime
    try:
        mtime = os.path.getmtime(POLICY_FILE)
        if mtime == policy_cache_mtime and policy_cache:
            return policy_cache
        with open(POLICY_FILE, "r", encoding="utf-8") as f:
            policy_cache = json.load(f)
            policy_cache_mtime = mtime
            return policy_cache
    except Exception:
        return {
            "default_weight": 1.0,
            "critical_instances": [],
            "instance_weights": {},
            "thresholds": {
                "rtt_ms": 130.0,
                "jitter_ms": 25.0,
                "bandwidth": 85.0,
                "priority_risk_alert": 0.55,
            },
        }


def load_traffic_classes() -> dict:
    global traffic_class_cache
    global traffic_class_cache_mtime
    try:
        mtime = os.path.getmtime(TRAFFIC_CLASS_FILE)
        if mtime == traffic_class_cache_mtime and traffic_class_cache:
            return traffic_class_cache
        with open(TRAFFIC_CLASS_FILE, "r", encoding="utf-8") as f:
            traffic_class_cache = json.load(f)
            traffic_class_cache_mtime = mtime
            return traffic_class_cache
    except Exception:
        return {
            "default_class": "best_effort",
            "classes": {
                "voip": {"weight": 1.7},
                "critical_app": {"weight": 1.4},
                "best_effort": {"weight": 1.0},
            },
            "instance_class_map": {},
        }


def classify_instance(instance: str, traffic_policy: dict) -> tuple[str, float]:
    instance_map = traffic_policy.get("instance_class_map", {})
    default_class = traffic_policy.get("default_class", "best_effort")
    classes = traffic_policy.get("classes", {})
    traffic_class = instance_map.get(instance, default_class)
    class_cfg = classes.get(traffic_class, {})
    weight = max(float(class_cfg.get("weight", 1.0)), 1.0)
    return traffic_class, weight


def get_instance_weight(instance: str, policy: dict) -> float:
    weights = policy.get("instance_weights", {})
    critical_instances = set(policy.get("critical_instances", []))
    default_weight = float(policy.get("default_weight", 1.0))
    if instance in weights:
        return max(float(weights[instance]), 1.0)
    if instance in critical_instances:
        return max(default_weight, 1.35)
    return max(default_weight, 1.0)


def maybe_send_webhook(payload: dict):
    if not ALERT_WEBHOOK_URL:
        return
    try:
        requests.post(ALERT_WEBHOOK_URL, json=payload, timeout=4)
    except Exception as e:
        print(f"Alert webhook error: {e}")


def raise_or_clear_alert(instance: str, alert_type: str, severity: str, active: bool, details: dict):
    key = (instance, alert_type, severity)
    current = alert_state.get(key, False)
    alert_active_metric.labels(instance=instance, alert_type=alert_type, severity=severity).set(
        1.0 if active else 0.0
    )
    if current == active:
        return
    alert_state[key] = active
    now = time.time()
    last_sent = alert_timestamps.get(key, 0.0)
    if active and (now - last_sent) < ALERT_COOLDOWN_SECONDS:
        return
    alert_timestamps[key] = now
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "instance": instance,
        "alert_type": alert_type,
        "severity": severity,
        "state": "firing" if active else "resolved",
        "details": details,
    }
    print(f"ALERT {event}")
    if active:
        open_incident(instance, alert_type, severity, details)
    else:
        resolve_incident(instance, alert_type, details)
    maybe_send_webhook(event)

def slope_per_minute(values: list, sample_seconds: int = 15) -> float:
    if len(values) < 4:
        return 0.0
    arr = np.array(values, dtype=float)
    x = np.arange(len(arr), dtype=float)
    slope_per_sample = float(np.polyfit(x, arr, 1)[0])
    return slope_per_sample * (60.0 / sample_seconds)

def forecast_minutes_to_breach(current: float, slope_per_min: float, threshold: float) -> float:
    if current >= threshold:
        return ETA_STABLE
    if slope_per_min < -1e-9:
        return ETA_IMPROVING
    if slope_per_min <= 1e-9:
        return ETA_STABLE
    return max((threshold - current) / slope_per_min, 0.0)

def lstm_forecast_next(values: list) -> float:
    """
    Forecast the next RTT value using the trained LSTM.
    Falls back to the last observed value if the model is not loaded
    or there is insufficient history.
    """
    if _lstm_model is None or len(values) < _lstm_window:
        return float(values[-1]) if values else 0.0
    try:
        arr = np.array(values[-_lstm_window:], dtype=np.float32)
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-6:
            return float(values[-1])
        norm = (arr - mn) / (mx - mn)
        x = torch.tensor(norm).unsqueeze(0).unsqueeze(-1)  # (1, window, 1)
        with torch.no_grad():
            pred_norm = _lstm_model(x).item()
        return float(np.clip(pred_norm * (mx - mn) + mn, 0, None))
    except Exception as e:
        print(f"LSTM forecast error: {e}, falling back to last value")
        return float(values[-1])

def isolation_forest_anomaly_score(rtt: float, jitter: float, loss_pct: float, bw: float) -> float:
    """Returns 0-1 anomaly score using Isolation Forest (1 = most anomalous)."""
    if _anomaly_iso is None or _anomaly_scaler is None:
        return 0.0
    try:
        sample = np.array([[rtt, jitter, loss_pct, bw]])
        scaled = _anomaly_scaler.transform(sample)
        raw = float(_anomaly_iso.score_samples(scaled)[0])
        # 0 = clearly normal (raw near p95), 1 = anomalous (raw at or below p5)
        return float(np.clip(
            (_anomaly_score_p95 - raw) / (_anomaly_score_p95 - _anomaly_score_p5),
            0.0, 1.0
        ))
    except Exception:
        return 0.0


def random_forest_congestion_prob(rtt: float, jitter: float, loss_pct: float, bw: float) -> float:
    """Returns congestion probability 0-1 using Random Forest."""
    if congestion_model is None:
        return 0.0
    try:
        sample = np.array([[rtt, jitter, loss_pct, bw]])
        return float(congestion_model.predict_proba(sample)[0][1])
    except Exception:
        return 0.0


def query_prometheus(promql: str) -> list:
    try:
        r = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query",
            params={"query": promql},
            timeout=5
        )
        data = r.json()
        if data["status"] == "success":
            return data["data"]["result"]
    except Exception as e:
        print(f"Prometheus query error: {e}")
    return []

def get_ran_anomaly_score() -> float:
    """Fetch the latest RAN anomaly score from ran-service via Prometheus."""
    try:
        results = query_prometheus("ran_anomaly_score")
        if results:
            return float(results[0]["value"][1])
    except Exception:
        pass
    return 0.0

def query_range(promql: str, minutes: int = 5) -> list:
    end = time.time()
    start = end - (minutes * 60)
    try:
        r = requests.get(
            f"{PROMETHEUS_URL}/api/v1/query_range",
            params={
                "query": promql,
                "start": start,
                "end": end,
                "step": "15s"
            },
            timeout=5
        )
        data = r.json()
        if data["status"] == "success":
            return data["data"]["result"]
    except Exception as e:
        print(f"Prometheus range query error: {e}")
    return []

def zscore(values: list) -> float:
    if len(values) < 3:
        return 0.0
    arr = np.array(values, dtype=float)
    mean = np.mean(arr[:-1])
    std = np.std(arr[:-1])
    if std < 1e-10:
        return 0.0
    return abs((arr[-1] - mean) / std)

def update_history(key: tuple, value: float):
    if key not in history:
        history[key] = []
    history[key].append(value)
    if len(history[key]) > WINDOW:
        history[key].pop(0)

def run_analysis():
    while True:
        try:
            analyze_latency()
            analyze_jitter()        # add this
            analyze_throughput()    # add this
            analyze_packet_loss()
            analyze_errors()
            analyze_bandwidth()
            compute_risk()
        except Exception as e:
            print(f"Analysis error: {e}")
        time.sleep(15)

def analyze_latency():
    results = query_prometheus("qos:rtt_ms")
    for r in results:
        instance = r["metric"].get("instance", "unknown")
        raw = r.get("value")
        if not raw:
            continue
        val = float(raw[1])
        key = (instance, "0", "rtt_ms")
        update_history(key, val)
        z = zscore(history[key])
        anomaly_score.labels(
            instance=instance, ifIndex="0", metric="rtt_ms"
        ).set(z)

def analyze_packet_loss():
    results = query_prometheus("qos:packet_loss_rate_in")
    for r in results:
        instance = r["metric"].get("instance", "unknown")
        ifindex = r["metric"].get("ifIndex", "0")
        raw = r.get("value")
        if not raw:
            continue
        val = float(raw[1])
        key = (instance, ifindex, "packet_loss")
        update_history(key, val)
        z = zscore(history[key])
        anomaly_score.labels(
            instance=instance, ifIndex=ifindex, metric="packet_loss"
        ).set(z)

def analyze_errors():
    results = query_prometheus("qos:error_rate_in")
    for r in results:
        instance = r["metric"].get("instance", "unknown")
        ifindex = r["metric"].get("ifIndex", "0")
        raw = r.get("value")
        if not raw:
            continue
        val = float(raw[1])
        key = (instance, ifindex, "error_rate")
        update_history(key, val)
        z = zscore(history[key])
        anomaly_score.labels(
            instance=instance, ifIndex=ifindex, metric="error_rate"
        ).set(z)

def analyze_bandwidth():
    results = query_prometheus("qos:bandwidth_utilization")
    for r in results:
        instance = r["metric"].get("instance", "unknown")
        ifindex = r["metric"].get("ifIndex", "0")
        raw = r.get("value")
        if not raw:
            continue
        val = float(raw[1])
        key = (instance, ifindex, "bandwidth")
        update_history(key, val)
        z = zscore(history[key])
        anomaly_score.labels(
            instance=instance, ifIndex=ifindex, metric="bandwidth"
        ).set(z)

def analyze_jitter():
    # ICMP only — TCP probes have high variance from connection setup, not real network jitter
    results = query_range("probe_duration_seconds{job='blackbox_icmp'}", minutes=2)
    if not results:
        print("Jitter analysis: no probe data returned from Prometheus")
        return
    for r in results:
        instance = r["metric"].get("instance", "unknown")
        values = [float(v[1]) * 1000 for v in r["values"]]  # convert to ms
        if len(values) < 2:
            print(f"Jitter analysis [{instance}]: only {len(values)} probe sample(s) in window, skipping")
            continue
        jitter = float(np.std(values))
        key = (instance, "0", "jitter_ms")
        update_history(key, jitter)
        z = zscore(history[key])
        anomaly_score.labels(
            instance=instance, ifIndex="0", metric="jitter_ms"
        ).set(z)

def analyze_throughput():
    for direction, metric in [("in", "qos:throughput_in_bps"),
                               ("out", "qos:throughput_out_bps")]:
        results = query_prometheus(metric)
        for r in results:
            instance = r["metric"].get("instance", "unknown")
            ifindex = r["metric"].get("ifIndex", "0")
            raw = r.get("value")
            if not raw:
                continue
            val = float(raw[1])
            key = (instance, ifindex, f"throughput_{direction}")
            update_history(key, val)
            z = zscore(history[key])
            anomaly_score.labels(
                instance=instance,
                ifIndex=ifindex,
                metric=f"throughput_{direction}"
            ).set(z)

def compute_risk():
    policy = load_policy()
    traffic_policy = load_traffic_classes()
    thresholds = policy.get("thresholds", {})
    rtt_threshold = float(thresholds.get("rtt_ms", 130.0))
    jitter_threshold = float(thresholds.get("jitter_ms", 25.0))
    bandwidth_threshold = float(thresholds.get("bandwidth", 85.0))
    priority_risk_alert_threshold = float(thresholds.get("priority_risk_alert", 0.55))

    instances = set()
    for key in history:
        instances.add(key[0])

    for instance in instances:
        scores = []
        latest = {
            "jitter_ms": 0.0,
            "rtt_ms": 0.0,
            "packet_loss": 0.0,
            "error_rate": 0.0,
            "bandwidth": 0.0,
            "throughput_in": 0.0,
        }

        # Jitter risk (saturates at JITTER_RISK_MAX_MS)
        jit_key = (instance, "0", "jitter_ms")
        if jit_key in history and history[jit_key]:
            jit = history[jit_key][-1]
            latest["jitter_ms"] = jit
            scores.append(min(jit / JITTER_RISK_MAX_MS, 1.0))

        # Latency risk — aligned with forecast path: zero below RTT_BASELINE_MS,
        # saturates at rtt_threshold (from policy, e.g. 130ms)
        lat_key = (instance, "0", "rtt_ms")
        if lat_key in history and history[lat_key]:
            lat = history[lat_key][-1]
            latest["rtt_ms"] = lat
            lat_risk = float(np.clip(
                (lat - RTT_BASELINE_MS) / (rtt_threshold - RTT_BASELINE_MS),
                0.0, 1.0
            ))
            scores.append(lat_risk)

        # Packet loss risk (fraction 0..1, saturates at 1/LOSS_RISK_SCALE)
        for key in history:
            if key[0] == instance and key[2] == "packet_loss":
                pl = history[key][-1] if history[key] else 0
                latest["packet_loss"] = max(latest["packet_loss"], pl)
                scores.append(min(pl * LOSS_RISK_SCALE, 1.0))

        # Error rate risk (fraction 0..1, saturates at 1/ERROR_RISK_SCALE)
        for key in history:
            if key[0] == instance and key[2] == "error_rate":
                er = history[key][-1] if history[key] else 0
                latest["error_rate"] = max(latest["error_rate"], er)
                scores.append(min(er * ERROR_RISK_SCALE, 1.0))

        # Bandwidth risk (saturates at BW_RISK_MAX_PCT %)
        for key in history:
            if key[0] == instance and key[2] == "bandwidth":
                bw = history[key][-1] if history[key] else 0
                latest["bandwidth"] = max(latest["bandwidth"], bw)
                scores.append(min(bw / BW_RISK_MAX_PCT, 1.0))

        # Capture latest throughput_in (bps) for buffer state prediction
        for key in history:
            if key[0] == instance and key[2] == "throughput_in":
                tp = history[key][-1] if history[key] else 0.0
                latest["throughput_in"] = max(latest["throughput_in"], tp)
                break

        if scores:
            # Weighted average — latency + packet loss weighted higher
            risk = float(np.mean(scores))
            risk_score.labels(instance=instance).set(risk)
            health = round((1 - risk) * 100, 2)
            qos_health.labels(instance=instance).set(health)
            priority_weight = get_instance_weight(instance, policy)
            traffic_class, class_weight = classify_instance(instance, traffic_policy)
            combined_weight = priority_weight * class_weight
            adjusted_risk = float(np.clip(risk * combined_weight, 0.0, 1.0))
            priority_weight_metric.labels(instance=instance).set(priority_weight)
            priority_risk_score.labels(instance=instance).set(adjusted_risk)
            class_priority_weight_metric.labels(instance=instance, traffic_class=traffic_class).set(class_weight)
            class_risk_score_metric.labels(instance=instance, traffic_class=traffic_class).set(adjusted_risk)

            loss_pct_cong = latest["packet_loss"] * 100
            congestion = random_forest_congestion_prob(
                latest["rtt_ms"], latest["jitter_ms"], loss_pct_cong, latest["bandwidth"]
            )
            is_congested = congestion > 0.5

            # --- Isolation Forest anomaly detection ---
            # Scores how anomalous the current signals are vs learned normal behaviour
            rtt_hist = history.get((instance, "0", "rtt_ms"), [])
            jitter_hist = history.get((instance, "0", "jitter_ms"), [])
            bw_hist = []
            for key in history:
                if key[0] == instance and key[2] == "bandwidth":
                    bw_hist = history[key]
                    break

            loss_pct = latest["packet_loss"] * 100
            if_anomaly_score = isolation_forest_anomaly_score(
                latest["rtt_ms"], latest["jitter_ms"], loss_pct, latest["bandwidth"]
            )
            # Use anomaly score as the forecast risk signal (replaces ARIMA RTT forecast)
            forecast_rtt_risk = if_anomaly_score

            # LSTM RTT forecast for ETA slope calculation
            if rtt_hist:
                rtt_forecast = lstm_forecast_next(rtt_hist)
            else:
                rtt_forecast = latest["rtt_ms"]

            # Keep a simple ETA-based signal for jitter/bandwidth using slope as backup
            rtt_slope = slope_per_minute(rtt_hist)
            jitter_slope = slope_per_minute(jitter_hist)
            bw_slope = slope_per_minute(bw_hist)

            rtt_eta = forecast_minutes_to_breach(latest["rtt_ms"], rtt_slope, rtt_threshold)
            jitter_eta = forecast_minutes_to_breach(latest["jitter_ms"], jitter_slope, jitter_threshold)
            bw_eta = forecast_minutes_to_breach(latest["bandwidth"], bw_slope, bandwidth_threshold)

            eta_values = [v for v in [rtt_eta, jitter_eta, bw_eta] if v >= 0]
            min_eta = min(eta_values) if eta_values else ETA_STABLE
            eta_risk = 0.0
            if min_eta >= 0:
                # ETA_FULL_RISK_MIN (5 min) -> risk 1.0, ETA_ZERO_RISK_MIN (30 min) -> risk 0.0
                eta_risk = float(np.clip(
                    (ETA_ZERO_RISK_MIN - min_eta) / (ETA_ZERO_RISK_MIN - ETA_FULL_RISK_MIN),
                    0.0, 1.0
                ))

            # RAN anomaly contribution — boosts risk when LTE radio is degraded.
            # Fetched once per compute_risk() cycle (cached at call site).
            ran_score = get_ran_anomaly_score()
            # Normalise: ran_score is raw MSE, clamp to [0,1] using 0.05 as saturation point.
            ran_norm = float(np.clip(ran_score / 0.05, 0.0, 1.0))
            ran_contribution_metric.labels(instance=instance).set(ran_norm)

            # Final forecast risk: blend current state, LSTM RTT forecast, ETA trend, and RAN signal.
            # Weights: 35% risk + 35% LSTM + 15% ETA + 15% RAN
            forecast_risk = float(np.clip(
                (0.35 * risk) + (0.35 * forecast_rtt_risk) + (0.15 * eta_risk) + (0.15 * ran_norm),
                0.0, 1.0
            ))
            forecast_risk_score.labels(instance=instance).set(forecast_risk)
            predicted_breach_minutes.labels(instance=instance, metric="rtt_ms").set(rtt_eta)
            predicted_breach_minutes.labels(instance=instance, metric="jitter_ms").set(jitter_eta)
            predicted_breach_minutes.labels(instance=instance, metric="bandwidth").set(bw_eta)

            congestion_score.labels(instance=instance).set(congestion)
            congestion_detected.labels(instance=instance).set(
                1.0 if is_congested else 0.0
            )
            latest_status[instance] = {
                "risk_score": round(risk, 6),
                "priority_weight": round(priority_weight, 3),
                "traffic_class": traffic_class,
                "traffic_class_weight": round(class_weight, 3),
                "combined_priority_weight": round(combined_weight, 3),
                "priority_risk_score": round(adjusted_risk, 6),
                "forecast_risk_score": round(forecast_risk, 6),
                "health": health,
                "congestion_score": round(congestion, 6),
                "congestion_detected": bool(is_congested),
                "predicted_breach_minutes": {
                    # >=0: minutes until breach; -1: stable/no trend; -2: improving
                    "rtt_ms": round(rtt_eta, 2) if rtt_eta >= 0 else rtt_eta,
                    "jitter_ms": round(jitter_eta, 2) if jitter_eta >= 0 else jitter_eta,
                    "bandwidth": round(bw_eta, 2) if bw_eta >= 0 else bw_eta,
                },
                "signals": {
                    "rtt_ms": round(latest["rtt_ms"], 3),
                    "jitter_ms": round(latest["jitter_ms"], 3),
                    "packet_loss_rate": round(latest["packet_loss"], 6),
                    "error_rate": round(latest["error_rate"], 6),
                    "bandwidth_utilization": round(latest["bandwidth"], 3),
                },
            }
            # Buffer state prediction using real KPI values
            # Skip unreachable hosts (probe timeout ~5000ms or 100% loss)
            host_unreachable = latest["rtt_ms"] > 2000 or latest["packet_loss"] >= 1.0
            buffer_label = "Unreachable" if host_unreachable else "Normal"
            if buffer_model is not None and not host_unreachable:
                packet_loss_pct = latest["packet_loss"] * 100
                features = np.array([[
                    latest["rtt_ms"],
                    latest["jitter_ms"],
                    packet_loss_pct,
                ]])
                buffer_label = buffer_model.predict(features)[0]

            buffer_state_val = _BUFFER_STATE_MAP.get(buffer_label, 0)
            buffer_state_metric.labels(instance=instance).set(buffer_state_val)
            latest_status[instance]["buffer_state"] = buffer_label

            raise_or_clear_alert(
                instance=instance,
                alert_type="bufferbloat",
                severity="warning",
                active=(buffer_label == "Bufferbloat"),
                details={"buffer_state": buffer_label, "rtt_ms": round(latest["rtt_ms"], 2), "jitter_ms": round(latest["jitter_ms"], 2)},
            )
            raise_or_clear_alert(
                instance=instance,
                alert_type="under_buffering",
                severity="warning",
                active=(buffer_label == "Under-buffering"),
                details={"buffer_state": buffer_label, "packet_loss_rate": round(latest["packet_loss"], 6), "throughput_in_bps": round(latest["throughput_in"], 2)},
            )

            print(
                f"[{instance}] risk={risk:.3f} health={health} "
                f"congestion_score={congestion:.3f} forecast_risk={forecast_risk:.3f} "
                f"congested={'yes' if is_congested else 'no'} "
                f"rtt_forecast={rtt_forecast:.1f}ms buffer={buffer_label}"
            )
            raise_or_clear_alert(
                instance=instance,
                alert_type="priority_risk_high",
                severity="critical" if priority_weight > 1.0 else "warning",
                active=adjusted_risk >= priority_risk_alert_threshold,
                details={
                    "priority_weight": round(priority_weight, 3),
                    "traffic_class": traffic_class,
                    "traffic_class_weight": round(class_weight, 3),
                    "combined_priority_weight": round(combined_weight, 3),
                    "risk_score": round(risk, 4),
                    "priority_risk_score": round(adjusted_risk, 4),
                },
            )
            raise_or_clear_alert(
                instance=instance,
                alert_type="forecast_breach_soon",
                severity="warning",
                active=(min_eta >= 0 and min_eta < 10),
                details={
                    "min_eta_minutes": round(min_eta, 2) if min_eta >= 0 else -1.0,
                    "rtt_eta": round(rtt_eta, 2) if rtt_eta >= 0 else -1.0,
                    "jitter_eta": round(jitter_eta, 2) if jitter_eta >= 0 else -1.0,
                    "bandwidth_eta": round(bw_eta, 2) if bw_eta >= 0 else -1.0,
                },
            )

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/health")
def health():
    return {"status": "ok", "history_keys": len(history)}

@app.get("/congestion")
def congestion():
    return {
        "status": "ok",
        "instances": latest_status,
        "instance_count": len(latest_status),
    }


@app.get("/buffer-state")
def buffer_state():
    result = {
        instance: {
            "buffer_state": status.get("buffer_state", "Normal"),
            "rtt_ms": status.get("signals", {}).get("rtt_ms", 0.0),
            "jitter_ms": status.get("signals", {}).get("jitter_ms", 0.0),
            "packet_loss_rate": status.get("signals", {}).get("packet_loss_rate", 0.0),
        }
        for instance, status in latest_status.items()
    }
    return {"status": "ok", "instances": result, "instance_count": len(result)}


@app.get("/report/daily")
def daily_report():
    policy = load_policy()
    traffic_policy = load_traffic_classes()
    instances = []
    total_risk = 0.0
    total_forecast = 0.0
    active_alerts = []
    for instance, status in latest_status.items():
        total_risk += float(status.get("risk_score", 0.0))
        total_forecast += float(status.get("forecast_risk_score", 0.0))
        instances.append(
            {
                "instance": instance,
                "priority_weight": status.get("priority_weight", 1.0),
                "traffic_class": status.get("traffic_class", "best_effort"),
                "traffic_class_weight": status.get("traffic_class_weight", 1.0),
                "combined_priority_weight": status.get("combined_priority_weight", 1.0),
                "risk_score": status.get("risk_score", 0.0),
                "priority_risk_score": status.get("priority_risk_score", 0.0),
                "forecast_risk_score": status.get("forecast_risk_score", 0.0),
                "congestion_detected": status.get("congestion_detected", False),
                "signals": status.get("signals", {}),
                "predicted_breach_minutes": status.get("predicted_breach_minutes", {}),
            }
        )
    for key, is_active in alert_state.items():
        if is_active:
            instance, alert_type, severity = key
            active_alerts.append(
                {
                    "instance": instance,
                    "alert_type": alert_type,
                    "severity": severity,
                }
            )
    count = max(len(instances), 1)
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "instances_seen": len(instances),
            "avg_risk_score": round(total_risk / count, 4),
            "avg_forecast_risk_score": round(total_forecast / count, 4),
            "active_alert_count": len(active_alerts),
        },
        "policy": policy,
        "traffic_policy": traffic_policy,
        "active_alerts": active_alerts,
        "active_incidents": active_incidents_list(),
        "incident_history": incident_history_tail(50),
        "instances": instances,
        "llm_prompt_hint": (
            "Generate an executive and engineering network health report. "
            "Call out high-priority instances first, active alerts, top risks, "
            "and forecasted breaches with recommended remediation actions."
        ),
    }
    return report


@app.get("/report/daily/view", response_class=HTMLResponse)
def daily_report_view():
    report = daily_report()
    summary = report.get("summary", {})
    active_alerts = report.get("active_alerts", [])
    instances = report.get("instances", [])

    alert_rows = ""
    if active_alerts:
        for a in active_alerts:
            alert_rows += (
                "<tr>"
                f"<td>{esc(a.get('instance', ''))}</td>"
                f"<td>{esc(a.get('alert_type', ''))}</td>"
                f"<td>{esc(a.get('severity', ''))}</td>"
                "</tr>"
            )
    else:
        alert_rows = "<tr><td colspan='3'>No active alerts</td></tr>"

    instance_rows = ""
    if instances:
        for i in instances:
            signals = i.get("signals", {})
            instance_rows += (
                "<tr>"
                f"<td>{esc(i.get('instance', ''))}</td>"
                f"<td>{esc(i.get('priority_weight', 1.0))}</td>"
                f"<td>{esc(i.get('risk_score', 0.0))}</td>"
                f"<td>{esc(i.get('priority_risk_score', 0.0))}</td>"
                f"<td>{esc(i.get('forecast_risk_score', 0.0))}</td>"
                f"<td>{esc(i.get('congestion_detected', False))}</td>"
                f"<td>{esc(signals.get('rtt_ms', 0.0))}</td>"
                f"<td>{esc(signals.get('jitter_ms', 0.0))}</td>"
                f"<td>{esc(signals.get('bandwidth_utilization', 0.0))}</td>"
                "</tr>"
            )
    else:
        instance_rows = "<tr><td colspan='9'>No instance data yet</td></tr>"

    html = render_daily_report_html(report, summary, alert_rows, instance_rows)
    return HTMLResponse(content=html)


@app.post("/webhooks/alertmanager")
async def alertmanager_webhook(request: Request):
    payload = await request.json()
    alerts = payload.get("alerts", [])
    print(f"Alertmanager webhook received: {len(alerts)} alerts")
    return {"status": "ok", "received_alerts": len(alerts)}


@app.get("/incidents")
def incidents():
    return incidents_snapshot()


@app.get("/incidents/view", response_class=HTMLResponse)
def incidents_view():
    data = incidents()
    active = data.get("active", [])
    history = data.get("history", [])


    active_rows = ""
    for item in active:
        active_rows += (
            "<tr>"
            f"<td>{esc(item.get('id'))}</td>"
            f"<td>{esc(item.get('instance'))}</td>"
            f"<td>{esc(item.get('alert_type'))}</td>"
            f"<td>{esc(item.get('severity'))}</td>"
            f"<td>{esc(item.get('opened_at'))}</td>"
            "</tr>"
        )
    if not active_rows:
        active_rows = "<tr><td colspan='5'>No active incidents</td></tr>"

    history_rows = ""
    for item in history[-30:]:
        history_rows += (
            "<tr>"
            f"<td>{esc(item.get('id'))}</td>"
            f"<td>{esc(item.get('instance'))}</td>"
            f"<td>{esc(item.get('alert_type'))}</td>"
            f"<td>{esc(item.get('status'))}</td>"
            f"<td>{esc(item.get('opened_at'))}</td>"
            f"<td>{esc(item.get('resolved_at'))}</td>"
            "</tr>"
        )
    if not history_rows:
        history_rows = "<tr><td colspan='6'>No incident history</td></tr>"

    html = render_incidents_html(
        active_count=data.get("active_count", 0),
        history_count=data.get("history_count", 0),
        active_rows=active_rows,
        history_rows=history_rows,
    )
    return HTMLResponse(content=html)


@app.post("/self-heal/run-once")
def self_heal_run_once():
    return run_self_heal_once()


@app.post("/self-heal/auto-mode")
def self_heal_set_auto(payload: dict = Body(default={})):
    enabled = bool(payload.get("enabled", False))
    set_auto_heal(enabled)
    return {"status": "ok", "auto_heal_enabled": enabled}


@app.get("/self-heal/status")
def self_heal_status():
    return {
        "status": "ok",
        "auto_heal_enabled": auto_heal_enabled,
        "pending_actions":  sum(1 for a in self_heal_actions_tail(100) if a["status"] == "proposed"),
        "executed_actions": sum(1 for a in self_heal_actions_tail(100) if a["status"] == "executed"),
        "rolled_back":      sum(1 for a in self_heal_actions_tail(100) if a["status"] == "rolled_back"),
    }


@app.get("/self-heal/actions")
def self_heal_actions_endpoint():
    return {
        "status": "ok",
        "count": len(self_heal_actions_tail(100)),
        "actions": self_heal_actions_tail(100),
    }


@app.post("/self-heal/action/{action_id}/{decision}")
def self_heal_action_decision(
    action_id: int,
    decision: str,
    payload: dict = Body(default={}),
):
    actor = str(payload.get("actor", "operator"))
    notes = str(payload.get("notes", ""))
    return update_self_heal_action(action_id=action_id, decision=decision, actor=actor, notes=notes)


@app.get("/self-heal/view", response_class=HTMLResponse)
def self_heal_view():
    rows = ""
    for a in self_heal_actions_tail(50):
        steps = "<br>".join(
            str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            for s in a.get("steps", [])
        )
        rows += (
            "<tr>"
            f"<td>{a.get('id')}</td>"
            f"<td>{a.get('timestamp')}</td>"
            f"<td>{a.get('instance')}</td>"
            f"<td>{a.get('alert_type')}</td>"
            f"<td>{a.get('mode')}</td>"
            f"<td>{a.get('status')}</td>"
            f"<td>{a.get('approval_state', 'pending')}</td>"
            "<td>"
            f"<button onclick=\"decideAction({a.get('id')}, 'approve')\">Approve</button> "
            f"<button onclick=\"decideAction({a.get('id')}, 'reject')\">Reject</button> "
            f"<button onclick=\"decideAction({a.get('id')}, 'execute')\">Execute</button> "
            f"<button onclick=\"decideAction({a.get('id')}, 'rollback')\">Rollback</button>"
            "</td>"
            f"<td>{steps}</td>"
            "</tr>"
        )
    if not rows:
        rows = "<tr><td colspan='9'>No self-healing actions yet. Click Run Once.</td></tr>"
    html = render_self_heal_html(rows)
    return HTMLResponse(content=html)

# Start background analysis thread
threading.Thread(target=run_analysis, daemon=True).start()