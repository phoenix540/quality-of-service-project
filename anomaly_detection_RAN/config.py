"""
config.py – Central configuration for the LTE Anomaly Detection project.
All hyperparameters, column definitions, and file paths live here.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "Models")

MODEL_PATH  = os.path.join(MODELS_DIR, "best_patchtst_model.pt")
SCALER_PATH = os.path.join(MODELS_DIR, "kpi_scaler.pkl")

# ─── KPI columns (raw, before feature engineering) ────────────────────────────
KPI_COLUMNS = [
    "RSRP",
    "RSRQ",
    "SNR",
    "CQI",
    "RSSI",
    "DL_bitrate",
    "UL_bitrate",
    "NRxRSRP",
    "NRxRSRQ",
    "ServingCell_Distance",
]

# Engineered features added during preprocessing
ENGINEERED_FEATURES = ["RSRP_delta", "HO_pressure", "DL_efficiency"]

# Final feature list used by the model (all 13)
ALL_FEATURES = KPI_COLUMNS + ENGINEERED_FEATURES

# ─── Dataset & windowing ──────────────────────────────────────────────────────
WINDOW_SIZE = 128   # timesteps per sliding window
STRIDE      = 32    # step between consecutive windows
BATCH_SIZE  = 32
VAL_SPLIT   = 0.15  # fraction of data reserved for validation

# ─── Model architecture ───────────────────────────────────────────────────────
N_FEATURES = len(ALL_FEATURES)  # 13
PATCH_LEN  = 16
D_MODEL    = 64
N_HEADS    = 4
N_LAYERS   = 2
D_FF       = 128
DROPOUT    = 0.35

# ─── Training ─────────────────────────────────────────────────────────────────
EPOCHS        = 80
LEARNING_RATE = 3e-4
WEIGHT_DECAY  = 8e-3
PATIENCE      = 12      # early-stopping patience
NOISE_STD     = 0.01    # denoising noise level

# ─── Anomaly detection ────────────────────────────────────────────────────────
ANOMALY_THRESHOLD_PERCENTILE = 95   # scores above this → anomaly
