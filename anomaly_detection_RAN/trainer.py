"""
trainer.py – Training loop for the PatchTST Autoencoder.
Implements a denoising target (noise injected to input, target is clean).
Auto-saves the best model based on validation loss.
"""

import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

import config

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    noise_std: float = 0.01,
) -> float:
    """
    Train for a single epoch.
    Injects Gaussian noise into the inputs so the autoencoder learns robust
    features, while computing loss against the original clean data.
    """
    model.train()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        # Noise augmentation
        noisy_batch = batch + torch.randn_like(batch) * noise_std

        optimizer.zero_grad()
        reconstruction = model(noisy_batch)
        loss = criterion(reconstruction, batch)  # MSE(recon, CLEAN)
        loss.backward()
        
        # Gradient clipping prevents exploding gradients
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluate model on the validation set."""
    model.eval()
    total_loss = 0.0

    for batch in loader:
        batch = batch.to(device)
        reconstruction = model(batch)
        loss = criterion(reconstruction, batch)
        total_loss += loss.item()

    return total_loss / len(loader)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg=None,
) -> tuple[list[float], list[float]]:
    """
    Main training loop with Cosine Annealing and Early Stopping.
    Saves the best model state dictionary to the path specified in config.
    """
    c = cfg or config

    criterion = nn.MSELoss()
    optimizer = AdamW(model.parameters(), lr=c.LEARNING_RATE, weight_decay=c.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=c.EPOCHS, eta_min=1e-6)

    train_losses = []
    val_losses   = []
    best_val_loss = float("inf")
    patience_counter = 0

    print(f"Training on {device} for up to {c.EPOCHS} epochs...")
    print(f"Early stopping patience: {c.PATIENCE} epochs")
    print("-" * 55)

    os.makedirs(os.path.dirname(c.MODEL_PATH), exist_ok=True)

    for epoch in range(1, c.EPOCHS + 1):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, noise_std=c.NOISE_STD
        )
        val_loss = validate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Early stopping logic & model saving
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), c.MODEL_PATH)
            flag = " ← best"
        else:
            patience_counter += 1
            flag = ""

        if epoch % 5 == 0 or epoch == 1:
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch:3d}/{c.EPOCHS} | "
                f"Train: {train_loss:.6f} | "
                f"Val: {val_loss:.6f} | "
                f"LR: {current_lr:.2e}{flag}"
            )

        if patience_counter >= c.PATIENCE:
            print(f"\nEarly stopping at epoch {epoch} (no improvement for {c.PATIENCE} epochs)")
            break

    print(f"\nTraining complete. Best val loss: {best_val_loss:.6f}")
    
    # Reload best weights before computing threshold and returning
    model.load_state_dict(torch.load(c.MODEL_PATH, map_location=device))
    print(f"Best model weights loaded. Calibrating threshold on validation set...")

    # Calibrate threshold on val scores after training
    import numpy as np
    model.eval()
    val_scores = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            val_scores.extend(model.anomaly_score(batch).cpu().numpy().tolist())
            
    if len(val_scores) > 0:
        threshold = float(np.percentile(val_scores, c.ANOMALY_THRESHOLD_PERCENTILE))
    else:
        threshold = 0.0
        
    print(f"Calibrated threshold (P{c.ANOMALY_THRESHOLD_PERCENTILE}): {threshold:.6f}")

    # Fix - save full checkpoint dict matching what inference expects
    torch.save({
        'model_state_dict': model.state_dict(),
        'threshold': threshold,
        'feature_names': c.ALL_FEATURES
    }, c.MODEL_PATH)
    print(f"Full checkpoint saved to {c.MODEL_PATH}.")

    return train_losses, val_losses
