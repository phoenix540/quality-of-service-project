import torch
import numpy as np
import pandas as pd
import config
from model import build_model
from data_utils import preprocess, load_scaler
from dataset import LTEWindowDataset

def run_inference(new_df):
    # 1. Load Assets
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(config.MODEL_PATH, map_location=device)
    scaler = load_scaler()
    
    model = build_model()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    threshold = checkpoint['threshold']

    # 2. Preprocess
    data_arr, _, feat_names = preprocess(new_df, scaler=scaler, fit_scaler=False)
    dataset = LTEWindowDataset(data_arr, config.WINDOW_SIZE, config.STRIDE)
    loader = DataLoader(dataset, batch_size=1)

    # 3. Score Windows
    results = []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            batch = batch.to(device)
            score = model.anomaly_score(batch).item()
            
            if score > threshold:
                # Root Cause Analysis Logic from image
                recon = model(batch)
                diff = torch.abs(batch - recon).squeeze(0).cpu().numpy()
                feat_errors = diff.mean(axis=0)
                
                # Get Top 3 Offending Features
                top_idx = np.argsort(feat_errors)[-3:][::-1]
                top_feats = [feat_names[j] for j in top_idx]
                
                results.append({
                    "window_idx": i,
                    "score": score,
                    "is_anomaly": True,
                    "top_features": top_feats
                })

    return pd.DataFrame(results)

if __name__ == "__main__":
    # Test with generated data
    from data_utils import generate_fake_data
    test_df = generate_fake_data(n_rows=500)
    anomalies = run_inference(test_df)
    print(anomalies)