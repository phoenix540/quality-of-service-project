"""
Isolation Forest — unsupervised anomaly detection for network signals.
Trained only on normal network behavior. At inference time, samples that
deviate significantly from normal get a high anomaly score (0-1).
"""

import json
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

np.random.seed(42)
n = 3000

# Normal network behavior — low RTT, low jitter, minimal loss, moderate bandwidth
rtt     = np.random.normal(20, 8, n)
jitter  = np.random.normal(5, 3, n)
loss    = np.random.normal(0.5, 0.3, n)
bw      = np.random.normal(20, 10, n)

X = np.column_stack([rtt, jitter, loss, bw])
X = np.clip(X, 0, None)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("iso", IsolationForest(contamination=0.05, n_estimators=200, random_state=42)),
])
model.fit(X)

iso = model.named_steps["iso"]
scaler = model.named_steps["scaler"]

# Calibrate using actual score distribution on training data
# score_samples: more negative = more anomalous
train_scores = iso.score_samples(scaler.transform(X))
score_p95 = float(np.percentile(train_scores, 95))  # very normal baseline
score_p5  = float(np.percentile(train_scores,  5))  # anomaly boundary

# Save calibration so app.py can normalise scores correctly
with open("anomaly_calibration.json", "w") as f:
    json.dump({"score_p95": score_p95, "score_p5": score_p5}, f)
print(f"Calibration saved: p95={score_p95:.4f}  p5={score_p5:.4f}")

def _score(sample):
    scaled = scaler.transform(sample)
    raw = float(iso.score_samples(scaled)[0])
    # 0 when raw==p95 (clearly normal), 1 when raw<=p5 (anomalous)
    normalized = float(np.clip((score_p95 - raw) / (score_p95 - score_p5), 0.0, 1.0))
    return round(normalized, 3)

normal_sample  = np.array([[15, 4, 0.3, 25]])
anomaly_sample = np.array([[250, 80, 15, 90]])
print(f"Normal sample anomaly score  : {_score(normal_sample)}")
print(f"Anomaly sample anomaly score : {_score(anomaly_sample)}")

joblib.dump(model, "anomaly_model.pkl")
print("Anomaly model saved: anomaly_model.pkl")
