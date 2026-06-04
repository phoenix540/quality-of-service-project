"""
main.py – CLI entry point for the LTE Anomaly Detection pipeline.
Supports --mode train and --mode detect.
"""

import argparse
import sys
import torch
from torch.utils.data import DataLoader

import config
from data_utils import generate_fake_data, load_csv_data, preprocess, save_scaler
from dataset import LTEWindowDataset
from model import build_model
from trainer import train_model
from detector import compute_scores, compute_threshold, detect_anomalies, score_to_timeline

def main():
    parser = argparse.ArgumentParser(description="LTE Anomaly Detection with PatchTST Autoencoder")
    parser.add_argument(
        "--mode", type=str, required=True, choices=["train", "detect"],
        help="Pipeline mode: 'train' or 'detect'"
    )
    parser.add_argument(
        "--data", type=str, default="fake",
        help="Path to folder containing CSVs, or 'fake' to generate synthetic data."
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ─── Load Data ────────────────────────────────────────────────────────────
    if args.data.lower() == "fake":
        print("Generating fake LTE data...")
        df = generate_fake_data(n_rows=5000, anomaly_fraction=0.02)
    else:
        print(f"Loading CSV data from {args.data}...")
        try:
            df = load_csv_data(args.data)
        except Exception as e:
            print(f"Error loading data: {e}")
            sys.exit(1)

    print(f"Raw data shape: {df.shape}")

    # ─── TRAIN MODE ───────────────────────────────────────────────────────────
    if args.mode == "train":
        print("\n--- TRAIN MODE ---")
        # 1. Preprocess and fit scaler
        data_array, scaler, feature_names = preprocess(df, scaler=None, fit_scaler=True)
        save_scaler(scaler, config.SCALER_PATH)

        # 2. Split train/val (Sequential split)
        n_total = len(data_array)
        split_idx = int(n_total * (1 - config.VAL_SPLIT))
        train_data = data_array[:split_idx]
        val_data   = data_array[split_idx:]

        print(f"Train/Val split: {len(train_data)} / {len(val_data)} steps")

        # 3. Create datasets and loaders
        train_dataset = LTEWindowDataset(train_data, config.WINDOW_SIZE, config.STRIDE)
        val_dataset   = LTEWindowDataset(val_data,   config.WINDOW_SIZE, config.STRIDE)

        train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_dataset,   batch_size=config.BATCH_SIZE, shuffle=False)

        print(f"Train/Val windows: {len(train_dataset)} / {len(val_dataset)}")

        # 4. Build and train model
        model = build_model().to(device)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model parameters: {total_params:,}")

        train_losses, val_losses = train_model(model, train_loader, val_loader, device)
        print("Training successfully finished.")


    # ─── DETECT MODE ──────────────────────────────────────────────────────────
    elif args.mode == "detect":
        print("\n--- DETECT MODE ---")
        from data_utils import load_scaler
        
        # 1. Load scaler and preprocess
        scaler = load_scaler(config.SCALER_PATH)
        if scaler is None:
            print(f"Error: Scaler not found at {config.SCALER_PATH}. Run training first.")
            sys.exit(1)

        data_array, _, feature_names = preprocess(df, scaler=scaler, fit_scaler=False)
        
        # 2. Load model
        model = build_model()
        try:
            checkpoint = torch.load(config.MODEL_PATH, map_location=device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
        except Exception as e:
            print(f"Error loading model at {config.MODEL_PATH}: {e}")
            sys.exit(1)
            
        model = model.to(device)

        # 3. Compute scores and detect
        window_scores = compute_scores(model, data_array, device)
        timeline_scores = score_to_timeline(window_scores, n_timesteps=len(data_array))
        
        threshold = compute_threshold(timeline_scores, config.ANOMALY_THRESHOLD_PERCENTILE)
        is_anomaly = detect_anomalies(timeline_scores, threshold)

        print(f"\nDetection Results:")
        print(f"Total evaluated timesteps : {len(timeline_scores)}")
        print(f"Threshold (P{config.ANOMALY_THRESHOLD_PERCENTILE})          : {threshold:.6f}")
        print(f"Anomalies detected        : {is_anomaly.sum()} ({(is_anomaly.sum() / len(is_anomaly)) * 100:.2f}%)")


if __name__ == "__main__":
    main()