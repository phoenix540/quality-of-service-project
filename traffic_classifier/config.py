"""
config.py
---------
All tuneable constants for the traffic classifier.
Edit this file to change behaviour without touching any other module.
"""

# ── Model artifacts ────────────────────────────────────────────────────────
import os as _os
MODEL_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "models")

MODEL_FILES = {
    "model"         : "xgb_model.pkl",
    "scaler"        : "scaler.pkl",
    "label_encoder" : "label_encoder.pkl",
    "feature_cols"  : "feature_columns.pkl",
    "sentinel_cols" : "sentinel_cols.pkl",
}

# ── The 7 target classes (for reference / display) ────────────────────────
TARGET_CLASSES = ["Browsing", "Chat", "Email", "FileTransfer", "P2P", "Streaming", "VoIP"]

# ── Flow timing (all in microseconds unless stated) ───────────────────────

# A gap larger than this between two consecutive packets in the same flow
# marks the end of an "active burst" and the start of an "idle period".
# Matches the ISCX dataset definition (1 second). Enlarged to 2 seconds for Streams.
IDLE_THRESHOLD_US: float = 2_000_000.0

# A flow with no new packet for this many SECONDS is considered finished
# and will be classified.
FLOW_IDLE_TIMEOUT_SEC: float = 30.0

# Even if flows are still active, force a classify (without flush) every N seconds
# so you see output regularly.
FLUSH_INTERVAL_SEC: float = 5.0

# Minimum number of packets a flow must have before we attempt classification
# (need at least 2 to compute any inter-arrival time).
MIN_PACKETS_TO_CLASSIFY: int = 2

# ── Confidence thresholds (used for colour coding in the console) ─────────
CONF_HIGH:   float = 0.85   # 🟢
CONF_MEDIUM: float = 0.60   # 🟡
                             # 🔴  below CONF_MEDIUM

# ── Dynamic history overrides ─────────────────────────────────────────────
# Number of packets a flow must have to trigger a Browsing -> Streaming upgrade
HISTORY_REVAL_PACKETS: int = 500

# ── Display ───────────────────────────────────────────────────────────────
TOP_N_PROBABILITIES: int = 3   # how many top-class probabilities to show
