"""
detector.py – Inference pipeline for anomaly detection.
Scores windows, computes threshold, detects anomalies, and maps back to original timeline.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from dataset import LTEWindowDataset
from model import build_model
from data_utils import preprocess, load_scaler

def compute_scores(
    model: torch.nn.Module,
    data_array: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """
    Computes anomaly scores (MSE) for all sliding windows.
    Returns an array of shape (N_windows,).
    """
    dataset = LTEWindowDataset(data_array, config.WINDOW_SIZE, config.STRIDE)
    loader  = DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=False)

    model.eval()
    scores = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            # anomaly_score returns shape (batch_size,)
            batch_scores = model.anomaly_score(batch)
            scores.append(batch_scores.cpu().numpy())

    return np.concatenate(scores, axis=0)


def compute_threshold(scores: np.ndarray, percentile: float = config.ANOMALY_THRESHOLD_PERCENTILE) -> float:
    """
    Compute the threshold based on the given percentile of scores.
    """
    return np.percentile(scores, percentile)


def detect_anomalies(scores: np.ndarray, threshold: float) -> np.ndarray:
    """
    Returns a boolean mask where True indicates an anomaly (score > threshold).
    """
    return scores > threshold


def score_to_timeline(
    scores: np.ndarray,
    n_timesteps: int,
    window_size: int = config.WINDOW_SIZE,
    stride: int = config.STRIDE,
) -> np.ndarray:
    """
    Maps window-level scores back to original timesteps.
    Because windows overlap, a single timestep might belong to multiple windows.
    We take the maximum score across all windows covering that timestep.
    """
    # Initialize with zeros
    timeline_scores = np.zeros(n_timesteps, dtype=np.float32)
    
    # We'll just build an array of lists to hold scores per timestep, then max them
    # For large arrays this can be slow, but it's simple and precise for overlapping windows.
    # A faster vectorized approach:
    coverage = np.zeros(n_timesteps, dtype=np.float32)
    
    for i, score in enumerate(scores):
        start = i * stride
        end   = start + window_size
        if end > n_timesteps:
            break
            
        # we assign the score to all timesteps in this window.
        # Since we want max score per timestep:
        timeline_scores[start:end] = np.maximum(timeline_scores[start:end], score)
        coverage[start:end] += 1
        
    return timeline_scores


def run_full_pipeline(
    df: pd.DataFrame,
    model_path: str = config.MODEL_PATH,
    scaler_path: str = config.SCALER_PATH,
    device: torch.device = torch.device("cpu"),
    threshold_pct: float = config.ANOMALY_THRESHOLD_PERCENTILE
) -> dict:
    """
    End-to-end inference pipeline:
    1. Preprocess & Scale
    2. Load Model
    3. Compute Scores
    4. Compute Threshold & Detect
    5. Map back to original dataframe

    Returns a dict with 'df_results', 'threshold', and 'scores_timeline'.
    """
    print("Starting anomaly detection pipeline...")
    
    # 1. Load scaler & preprocess
    scaler = load_scaler(scaler_path)
    if scaler is None:
        raise ValueError(f"Could not load scaler from {scaler_path}. Please train a model first.")

    data_array, _, feature_names = preprocess(df, scaler=scaler, fit_scaler=False)
    
    # 2. Load model
    model = build_model()
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint) # Backward compatibility for old checkpoints
        print(f"Loaded model weights from {model_path}")
    except Exception as e:
        raise ValueError(f"Could not load model weights from {model_path}. Error: {e}")
    
    model.to(device)
    
    # 3. Compute scores
    print("Computing anomaly scores...")
    window_scores = compute_scores(model, data_array, device)
    
    # 4. Map to timeline
    timeline_scores = score_to_timeline(window_scores, len(data_array))
    
    # 5. Threshold & Detect
    threshold = compute_threshold(timeline_scores, threshold_pct)
    is_anomaly = detect_anomalies(timeline_scores, threshold)
    
    # 6. Prepare results
    df_results = df.copy()
    
    # We must match the length of preprocessed array (some rows were dropped during clean)
    # The simple way is to re-run the exact dropping logic to get a 1:1 mapping, 
    # but preprocess() already drops rows. We need the cleaned DF.
    
    # Quick re-clean to match rows exactly
    kpi_cols = [c for c in config.KPI_COLUMNS if c in df_results.columns]
    if "Timestamp" in df_results.columns:
        df_results["Timestamp"] = pd.to_datetime(df_results["Timestamp"], format="%Y.%m.%d_%H.%M.%S", errors="coerce")
        df_results = df_results.dropna(subset=["Timestamp"])
        df_results = df_results.sort_values(["operator", "CellID", "Timestamp"]).reset_index(drop=True)
    
    for col in kpi_cols:
        if df_results[col].dtype == object:
            df_results[col] = df_results[col].replace({"-": np.nan, "": np.nan})
        df_results[col] = pd.to_numeric(df_results[col], errors="coerce")
        
    df_results = df_results.dropna(subset=kpi_cols, thresh=int(len(kpi_cols) * 0.5))
    df_results = df_results.reset_index(drop=True)
    
    # Now assign
    df_results["Anomaly_Score"] = timeline_scores
    df_results["Is_Anomaly"]    = is_anomaly
    
    print(f"Detection complete. Found {is_anomaly.sum()} anomalous timesteps out of {len(is_anomaly)}.")
    
    return {
        "df_results": df_results,
        "threshold": threshold,
        "scores_timeline": timeline_scores,
        "feature_names": feature_names,
        "data_array_scaled": data_array
    }
