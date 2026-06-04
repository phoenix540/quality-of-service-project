import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

np.random.seed(42)

n = 2000

# Normal: fast local network — low RTT, low jitter, no packet loss
normal = {
    "latency":     np.random.normal(10, 5, n),   # 2-20ms typical home LAN
    "jitter":      np.random.normal(3, 2, n),    # <5ms is healthy
    "packet_loss": np.abs(np.random.normal(0, 0.5, n)),  # essentially 0
    "label": ["Normal"] * n,
}

# Bufferbloat: buffers are too large — packets queue instead of being dropped
# Symptoms: high RTT, high jitter, but LOW packet loss (packets arrive late, not dropped)
bufferbloat = {
    "latency":     np.random.normal(200, 80, n),   # 100-400ms
    "jitter":      np.random.normal(100, 50, n),   # very high variance
    "packet_loss": np.abs(np.random.normal(0.5, 1.0, n)),  # low/no loss
    "label": ["Bufferbloat"] * n,
}

# Under-buffering: buffers too small — packets are dropped under burst load
# Symptoms: moderate RTT, moderate jitter, HIGH packet loss
under_buffering = {
    "latency":     np.random.normal(50, 20, n),    # elevated but not extreme
    "jitter":      np.random.normal(20, 10, n),    # moderate
    "packet_loss": np.random.normal(15, 8, n),     # significant packet drops
    "label": ["Under-buffering"] * n,
}

X = np.concatenate([
    np.column_stack([normal["latency"],        normal["jitter"],        normal["packet_loss"]]),
    np.column_stack([bufferbloat["latency"],   bufferbloat["jitter"],   bufferbloat["packet_loss"]]),
    np.column_stack([under_buffering["latency"], under_buffering["jitter"], under_buffering["packet_loss"]]),
])
X = np.clip(X, 0, None)
y = np.array(normal["label"] + bufferbloat["label"] + under_buffering["label"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=3000)),
])

model.fit(X_train, y_train)
preds = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

joblib.dump(model, "buffer_qos_model.pkl")
print("Model saved: buffer_qos_model.pkl")
