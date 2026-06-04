"""
model.py – PatchTST Autoencoder for unsupervised anomaly detection.

Architecture
------------
Input window (T, F)
  → PatchEmbedding   → (n_patches, d_model)
  → PositionalEncoding
  → TransformerEncoder  (n_layers × multi-head self-attention)
  → Decoder            (Linear → GELU → Dropout → Linear)
  → Reconstructed window (T, F)

Anomaly score = MSE(input, reconstruction)
"""

import math

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """
    Splits the time window into non-overlapping patches and projects each
    patch to *d_model* dimensions.

    Parameters
    ----------
    patch_len  : number of timesteps per patch.
    d_model    : embedding dimension.
    n_features : number of input KPI features.
    dropout    : dropout probability.
    """

    def __init__(
        self,
        patch_len: int,
        d_model: int,
        n_features: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_len  = patch_len
        self.projection = nn.Linear(patch_len * n_features, d_model)
        self.norm       = nn.LayerNorm(d_model)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        B, T, F = x.shape
        n_patches = T // self.patch_len
        x = x[:, : n_patches * self.patch_len, :]           # trim
        x = x.reshape(B, n_patches, self.patch_len * F)     # patch
        x = self.projection(x)                               # (B, n_patches, d_model)
        x = self.norm(x)
        return self.dropout(x)


class PositionalEncoding(nn.Module):
    """Classic sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10_000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class PatchTSTAutoencoder(nn.Module):
    """
    PatchTST Autoencoder for unsupervised LTE anomaly detection.

    Parameters
    ----------
    n_features : number of KPI / engineered features (13 by default).
    seq_len    : window size (must be divisible by patch_len).
    patch_len  : timesteps per patch (default 16).
    d_model    : transformer embedding dimension (default 64).
    n_heads    : number of attention heads (default 4).
    n_layers   : number of encoder layers (default 2).
    d_ff       : feed-forward dimension (default 128).
    dropout    : dropout probability (default 0.35).
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int,
        patch_len: int   = 16,
        d_model: int     = 64,
        n_heads: int     = 4,
        n_layers: int    = 2,
        d_ff: int        = 128,
        dropout: float   = 0.35,
    ):
        super().__init__()
        assert seq_len % patch_len == 0, (
            f"seq_len ({seq_len}) must be divisible by patch_len ({patch_len})"
        )
        self.patch_len  = patch_len
        self.n_patches  = seq_len // patch_len
        self.n_features = n_features
        self.seq_len    = seq_len

        # ── Encoder ──────────────────────────────────────────────────────────
        self.patch_embed = PatchEmbedding(patch_len, d_model, n_features, dropout)
        self.pos_enc     = PositionalEncoding(d_model, max_len=self.n_patches + 10, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = n_heads,
            dim_feedforward = d_ff,
            dropout         = dropout,
            activation      = "gelu",
            batch_first     = True,
            norm_first      = True,   # Pre-LN → more stable
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = n_layers,
            norm       = nn.LayerNorm(d_model),
        )

        # ── Decoder ──────────────────────────────────────────────────────────
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, patch_len * n_features),
        )

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, n_features)

        Returns
        -------
        reconstruction : (batch, seq_len, n_features)
        """
        B = x.shape[0]

        patches = self.patch_embed(x)         # (B, n_patches, d_model)
        patches = self.pos_enc(patches)
        encoded = self.transformer(patches)   # (B, n_patches, d_model)

        recon_patches = self.decoder(encoded) # (B, n_patches, patch_len * n_features)
        reconstruction = recon_patches.reshape(
            B, self.n_patches * self.patch_len, self.n_features
        )
        return reconstruction

    @torch.no_grad()
    def anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-sample MSE between input and reconstruction.
        Higher score ⟹ more anomalous.

        Parameters
        ----------
        x : (batch, seq_len, n_features)

        Returns
        -------
        scores : (batch,) float32 tensor
        """
        self.eval()
        recon = self.forward(x)
        return ((x - recon) ** 2).mean(dim=(1, 2))


# ─── Factory ──────────────────────────────────────────────────────────────────

def build_model(cfg=None) -> PatchTSTAutoencoder:
    """Instantiate the model using settings from *config.py* (or a dict)."""
    import config as default_cfg

    c = cfg or default_cfg
    return PatchTSTAutoencoder(
        n_features = c.N_FEATURES,
        seq_len    = c.WINDOW_SIZE,
        patch_len  = c.PATCH_LEN,
        d_model    = c.D_MODEL,
        n_heads    = c.N_HEADS,
        n_layers   = c.N_LAYERS,
        d_ff       = c.D_FF,
        dropout    = c.DROPOUT,
    )
