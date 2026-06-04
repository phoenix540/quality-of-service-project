"""
LSTM-based RTT forecasting model.

Architecture:
  - Input:  sequence of WINDOW_SIZE past RTT values (normalized)
  - LSTM:   2 layers, hidden_size=64
  - Output: next RTT value (denormalized)

Trained on synthetic time series covering the patterns seen in real home
networks: stable, gradual degradation, congestion spikes, recovery, oscillation.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import joblib

WINDOW_SIZE = 10   # number of past RTT values used as input
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
EPOCHS      = 60
BATCH_SIZE  = 64
LR          = 1e-3

np.random.seed(42)
torch.manual_seed(42)


# ── Synthetic data generation ─────────────────────────────────────────────────

def _noise(n, scale=2.0):
    return np.random.normal(0, scale, n)


def gen_stable(n=300):
    """Healthy device — low, flat RTT."""
    base = np.random.uniform(5, 25)
    return base + _noise(n, 1.5)


def gen_gradual_increase(n=300):
    """Slow congestion build-up."""
    start = np.random.uniform(10, 30)
    end   = np.random.uniform(80, 250)
    trend = np.linspace(start, end, n)
    return trend + _noise(n, 5)


def gen_spike_recovery(n=300):
    """Sudden congestion burst then recovery."""
    base   = np.random.uniform(10, 30)
    series = base + _noise(n, 2)
    spike_start = np.random.randint(50, 150)
    spike_len   = np.random.randint(20, 80)
    peak        = np.random.uniform(200, 500)
    for i in range(spike_len):
        t = i / spike_len
        # Rise fast, fall slowly
        if t < 0.3:
            series[spike_start + i] = base + (peak - base) * (t / 0.3)
        else:
            series[spike_start + i] = base + (peak - base) * (1 - (t - 0.3) / 0.7)
    return np.clip(series, 0, None) + _noise(n, 3)


def gen_oscillating(n=300):
    """Periodic congestion (e.g. scheduled background traffic)."""
    base   = np.random.uniform(15, 40)
    amp    = np.random.uniform(20, 80)
    period = np.random.uniform(20, 60)
    t      = np.arange(n)
    return base + amp * (0.5 + 0.5 * np.sin(2 * np.pi * t / period)) + _noise(n, 3)


def gen_step_degradation(n=300):
    """Sudden step-change in RTT (e.g. route change)."""
    base   = np.random.uniform(10, 30)
    series = base + _noise(n, 2)
    step_at = np.random.randint(80, 200)
    jump    = np.random.uniform(50, 200)
    series[step_at:] += jump
    return np.clip(series, 0, None) + _noise(n, 4)


def gen_random_walk(n=300):
    """Drifting RTT — Brownian motion."""
    start = np.random.uniform(10, 50)
    steps = np.random.normal(0, 3, n)
    series = np.cumsum(steps) + start
    return np.clip(series, 1, 600)


def build_dataset(num_series=200):
    generators = [
        gen_stable, gen_gradual_increase, gen_spike_recovery,
        gen_oscillating, gen_step_degradation, gen_random_walk,
    ]
    X, y = [], []
    for _ in range(num_series):
        gen = generators[np.random.randint(len(generators))]
        series = gen(np.random.randint(200, 400))
        series = np.clip(series, 0, 2000)
        # Normalize per series to [0,1]
        mn, mx = series.min(), series.max()
        if mx - mn < 1e-6:
            continue
        norm = (series - mn) / (mx - mn)
        for i in range(len(norm) - WINDOW_SIZE):
            X.append(norm[i:i + WINDOW_SIZE])
            y.append(norm[i + WINDOW_SIZE])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────

class RTTDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X).unsqueeze(-1)  # (N, window, 1)
        self.y = torch.tensor(y).unsqueeze(-1)  # (N, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ── Model ─────────────────────────────────────────────────────────────────────

class RTTForecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=0.2,
        )
        self.fc = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


# ── Training ──────────────────────────────────────────────────────────────────

def train():
    print("Building RTT dataset...")
    X, y = build_dataset(num_series=300)
    print(f"  {len(X)} training windows")

    split = int(0.85 * len(X))
    train_ds = RTTDataset(X[:split], y[:split])
    val_ds   = RTTDataset(X[split:], y[split:])
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")
    model  = RTTForecaster().to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    sched  = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=5, factor=0.5)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                val_loss += loss_fn(model(xb), yb).item()

        train_loss /= len(train_dl)
        val_loss   /= len(val_dl)
        sched.step(val_loss)

        if val_loss < best_val:
            best_val   = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0:
            print(f"  Epoch {epoch:3d}/{EPOCHS} — train={train_loss:.5f}  val={val_loss:.5f}")

    model.load_state_dict(best_state)
    torch.save({"model_state": best_state, "window_size": WINDOW_SIZE}, "rtt_lstm.pt")
    print(f"LSTM saved: rtt_lstm.pt  (best val loss={best_val:.5f})")
    return model


if __name__ == "__main__":
    train()
