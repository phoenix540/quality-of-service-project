"""
api.py - FastAPI service wrapping the PatchTST LTE anomaly detector.
Exposes Prometheus metrics so the QoS monitoring stack can consume
the RAN anomaly signal alongside RTT/jitter/packet-loss.

Endpoints
---------
GET /metrics   – Prometheus scrape endpoint
GET /status    – Human-readable JSON of latest inference result
GET /health    – Liveness probe
"""

import os
import sys
import time
import threading

import numpy as np
import torch
from fastapi import FastAPI
from starlette.responses import Response
from prometheus_client import Gauge, generate_latest, CONTENT_TYPE_LATEST
from torch.utils.data import DataLoader

# ── path to colleague's project (mounted via docker-compose volume) ──────────
RAN_PROJECT_PATH = os.getenv("RAN_PROJECT_PATH", "/ran_project")
sys.path.insert(0, RAN_PROJECT_PATH)

import config as ran_config                                  # noqa: E402
from model import build_model                                # noqa: E402
from data_utils import preprocess, load_scaler, generate_fake_data  # noqa: E402
from dataset import LTEWindowDataset                         # noqa: E402

# ── how often to run inference (seconds) ─────────────────────────────────────
INFERENCE_INTERVAL = int(os.getenv("RAN_INFERENCE_INTERVAL", "30"))

app = FastAPI(title="RAN Anomaly Service")

# ── Prometheus gauges ─────────────────────────────────────────────────────────
g_score      = Gauge("ran_anomaly_score",     "PatchTST MSE anomaly score (latest window)")
g_is_anomaly = Gauge("ran_is_anomaly",        "1 = anomaly detected, 0 = normal")
g_threshold  = Gauge("ran_anomaly_threshold", "Current anomaly score threshold")
g_feat_err   = Gauge("ran_feature_error",     "Mean reconstruction error per LTE feature", ["feature"])
g_loaded     = Gauge("ran_model_loaded",      "1 = model loaded OK, 0 = failed")

# ── shared state ──────────────────────────────────────────────────────────────
latest: dict = {
    "anomaly_score":  0.0,
    "is_anomaly":     False,
    "threshold":      0.0,
    "top_features":   [],
    "feature_errors": {},
    "last_updated":   None,
    "error":          None,
}

_model     = None
_scaler    = None
_threshold = None          # threshold baked into the checkpoint (if present)
_device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_lock      = threading.Lock()


# ── model loading ─────────────────────────────────────────────────────────────

def _load_model() -> bool:
    global _model, _scaler, _threshold
    try:
        _scaler = load_scaler(ran_config.SCALER_PATH)

        _model = build_model()
        ckpt = torch.load(ran_config.MODEL_PATH, map_location=_device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            _model.load_state_dict(ckpt["model_state_dict"])
            _threshold = ckpt.get("threshold", None)
        else:
            _model.load_state_dict(ckpt)
            _threshold = None

        _model.to(_device).eval()
        g_loaded.set(1.0)
        print(f"[RAN] Model loaded. checkpoint threshold={_threshold}", flush=True)
        return True
    except Exception as exc:
        print(f"[RAN] Model load failed: {exc}", flush=True)
        g_loaded.set(0.0)
        return False


# ── inference ─────────────────────────────────────────────────────────────────

def _run_inference():
    global _scaler

    try:
        # Use fake data if no real CSV feed is configured.
        # Point RAN_CSV_PATH env-var to a folder of real LTE CSVs to use real data.
        csv_path = os.getenv("RAN_CSV_PATH", "")
        if csv_path and os.path.isdir(csv_path):
            from data_utils import load_csv_data
            df = load_csv_data(csv_path)
        else:
            df = generate_fake_data(n_rows=600, anomaly_fraction=0.03)

        # Preprocess – fit scaler first time if not available
        if _scaler is None:
            data_arr, new_scaler, feat_names = preprocess(df, fit_scaler=True)
            with _lock:
                _scaler = new_scaler
        else:
            data_arr, _, feat_names = preprocess(df, scaler=_scaler, fit_scaler=False)

        dataset = LTEWindowDataset(data_arr, ran_config.WINDOW_SIZE, ran_config.STRIDE)
        loader  = DataLoader(dataset, batch_size=ran_config.BATCH_SIZE, shuffle=False)

        all_scores      = []
        all_feat_errors = []

        _model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(_device)

                scores = _model.anomaly_score(batch)          # (B,)
                all_scores.extend(scores.cpu().numpy().tolist())

                recon      = _model(batch)
                feat_err   = torch.abs(batch - recon).mean(dim=(0, 1))  # (n_features,)
                all_feat_errors.append(feat_err.cpu().numpy())

        scores_arr = np.array(all_scores, dtype=np.float32)

        # Threshold: use checkpoint value if available, else percentile
        if _threshold is not None:
            thresh = float(_threshold)
        else:
            thresh = float(np.percentile(scores_arr, ran_config.ANOMALY_THRESHOLD_PERCENTILE))

        latest_score = float(scores_arr[-1]) if len(scores_arr) else 0.0
        is_anomaly   = bool(latest_score > thresh)

        # Per-feature error (average across all windows)
        mean_feat_err = np.mean(all_feat_errors, axis=0) if all_feat_errors else np.zeros(len(feat_names))
        top_idx       = np.argsort(mean_feat_err)[-3:][::-1]
        top_features  = [feat_names[i] for i in top_idx]
        feat_err_dict = {feat_names[i]: float(mean_feat_err[i]) for i in range(len(feat_names))}

        # Update Prometheus
        g_score.set(latest_score)
        g_is_anomaly.set(1.0 if is_anomaly else 0.0)
        g_threshold.set(thresh)
        for feat, err in feat_err_dict.items():
            g_feat_err.labels(feature=feat).set(err)

        # Update shared state
        with _lock:
            latest.update({
                "anomaly_score":  latest_score,
                "is_anomaly":     is_anomaly,
                "threshold":      thresh,
                "top_features":   top_features,
                "feature_errors": feat_err_dict,
                "last_updated":   time.time(),
                "error":          None,
            })

        print(
            f"[RAN] score={latest_score:.4f} thresh={thresh:.4f} "
            f"anomaly={is_anomaly} top={top_features}",
            flush=True,
        )

    except Exception as exc:
        print(f"[RAN] Inference error: {exc}", flush=True)
        with _lock:
            latest["error"] = str(exc)


def _inference_loop():
    while True:
        if _model is not None:
            _run_inference()
        time.sleep(INFERENCE_INTERVAL)


# ── FastAPI lifecycle ─────────────────────────────────────────────────────────

@app.on_event("startup")
def _startup():
    _load_model()
    t = threading.Thread(target=_inference_loop, daemon=True)
    t.start()
    print("[RAN] Inference loop started.", flush=True)


# ── HTTP endpoints ────────────────────────────────────────────────────────────

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/status")
def status():
    with _lock:
        return {"status": "ok", "model_loaded": _model is not None, **latest}


@app.get("/health")
def health():
    return {"status": "ok"}
