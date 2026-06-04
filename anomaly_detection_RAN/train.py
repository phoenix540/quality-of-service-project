import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

import config
from model import build_model
from dataset import LTEWindowDataset
from data_utils import load_csv_data, preprocess, save_scaler

def train():
    # 1. Load and Preprocess
    # df = load_csv_data("path/to/your/data") # Use your real data path
    from data_utils import generate_fake_data
    df = generate_fake_data(n_rows=5000) 
    
    data_arr, scaler, _ = preprocess(df, fit_scaler=True)
    save_scaler(scaler)

    # 2. Dataset & Split
    full_ds = LTEWindowDataset(data_arr, config.WINDOW_SIZE, config.STRIDE)
    train_idx, val_idx = train_test_split(np.arange(len(full_ds)), test_size=config.VAL_SPLIT)
    
    train_loader = DataLoader(Subset(full_ds, train_idx), batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=config.BATCH_SIZE)

    # 3. Model Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    criterion = nn.MSELoss()

    # 4. Training Loop (Simplified)
    best_val_loss = float('inf')
    for epoch in range(10):  # Reduced for example
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            # Gaussian Noise Augmentation
            noise = torch.randn_like(batch) * 0.01
            noisy_batch = batch + noise
            
            output = model(noisy_batch)
            loss = criterion(output, batch)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    # 5. Threshold Calibration
    model.eval()
    errors = []
    with torch.no_grad():
        for batch in train_loader:
            batch = batch.to(device)
            score = model.anomaly_score(batch)
            errors.extend(score.cpu().numpy())
    
    threshold = np.percentile(errors, 95) # 95th percentile as anomaly threshold
    
    # 6. Save State
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': threshold,
        'feature_names': config.ALL_FEATURES
    }, config.MODEL_PATH)
    print(f"Model saved with threshold: {threshold:.6f}")

if __name__ == "__main__":
    train()