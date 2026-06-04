import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

print("Loading data...")
df = pd.read_csv('Internet-Speed.csv')

# Fix binary columns
cols = ['Connection_type_Fiber', 'Connection_type_DSL', 'Connection_type_Cable']
for col in cols:
    df[col] = df[col].apply(lambda x: 1 if x != 0 else x)

# Problem threshold (bottom 25%)
threshold = df['Internet_speed'].quantile(0.25)
print(f"Problem threshold: {threshold:.2f} Mbps")

# Features
X = df.drop(columns=['Internet_speed'])
y = df['Internet_speed']
feature_names = list(X.columns)

# ── Train Forecasting model ──────────────────────────────────────────────────
print("Training Forecasting model (GradientBoosting)...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
gb = GradientBoostingRegressor(random_state=42)
gb.fit(X_train, y_train)

from sklearn.metrics import r2_score
r2 = r2_score(y_test, gb.predict(X_test))
print(f"Forecasting R² = {r2:.4f}")

with open('forecasting_model.pkl', 'wb') as f:
    pickle.dump({'model': gb, 'threshold': threshold, 'features': feature_names}, f)
print("forecasting_model.pkl saved!")

# ── Train Anomaly model ───────────────────────────────────────────────────────
print("Training Anomaly model (IsolationForest)...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
iso = IsolationForest(contamination=0.1, random_state=42)
iso.fit(X_scaled)

with open('anomaly_model.pkl', 'wb') as f:
    pickle.dump({'model': iso, 'scaler': scaler, 'features': feature_names}, f)
print("anomaly_model.pkl saved!")

print("\n✅ Both models trained and saved successfully!")
print(f"Features: {feature_names}")
