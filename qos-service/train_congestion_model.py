"""
Random Forest — supervised congestion classifier.
Predicts whether a device is congested (1) or not (0) based on
RTT, jitter, packet loss and bandwidth utilization.
Replaces the manual threshold logic in compute_risk().
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import joblib

np.random.seed(42)
n = 2000

# --- Not congested ---
not_congested = np.column_stack([
    np.random.normal(20,  8,  n),   # rtt_ms       — low
    np.random.normal(5,   3,  n),   # jitter_ms    — stable
    np.random.normal(0.3, 0.2, n),  # packet_loss% — minimal
    np.random.normal(20,  10, n),   # bandwidth%   — low utilization
])

# --- Congested ---
congested = np.column_stack([
    np.random.normal(160, 50, n),   # rtt_ms       — high
    np.random.normal(45,  15, n),   # jitter_ms    — variable
    np.random.normal(5,   2,  n),   # packet_loss% — elevated
    np.random.normal(82,  8,  n),   # bandwidth%   — near saturation
])

# --- Borderline (makes the model more robust) ---
n2 = n // 2
borderline_not = np.column_stack([
    np.random.normal(80,  20, n2),
    np.random.normal(18,  8,  n2),
    np.random.normal(1.5, 0.8, n2),
    np.random.normal(55,  15, n2),
])
borderline_yes = np.column_stack([
    np.random.normal(120, 30, n2),
    np.random.normal(30,  12, n2),
    np.random.normal(3.0, 1.5, n2),
    np.random.normal(70,  10, n2),
])

X = np.vstack([not_congested, congested, borderline_not, borderline_yes])
X = np.clip(X, 0, None)
y = np.array([0]*n + [1]*n + [0]*n2 + [1]*n2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)),
])
model.fit(X_train, y_train)

preds = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, preds):.3f}")
print(classification_report(y_test, preds, target_names=["Not Congested", "Congested"]))

joblib.dump(model, "congestion_model.pkl")
print("Congestion model saved: congestion_model.pkl")
