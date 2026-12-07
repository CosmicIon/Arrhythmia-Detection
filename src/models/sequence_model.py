"""Multi-beat sequence context dataset and BiGRU classifier (Experiment E7)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def build_within_record_sequence_map(
    metadata: pd.DataFrame,
    window_radius: int = 5,
    causal_only: bool = False,
) -> np.ndarray:
    """Build (N, seq_len) index table of neighboring beats strictly within each recording.

    Guarantees zero sequence leakage across recordings or train/val/test subjects.
    Edge beats are clamped to recording boundaries (never circularly wrapped).
    """
    n_total = len(metadata)
    if causal_only:
        offsets = np.arange(-2 * window_radius, 1, dtype=np.int64)
    else:
        offsets = np.arange(-window_radius, window_radius + 1, dtype=np.int64)

    seq_len = len(offsets)
    seq_map = np.zeros((n_total, seq_len), dtype=np.int64)

    meta_reset = metadata.reset_index(drop=True)
    for _, grp in meta_reset.groupby("record_id", sort=False):
        rec_indices = grp.index.to_numpy(dtype=np.int64)
        m = len(rec_indices)
        pos = np.arange(m, dtype=np.int64)[:, None] + offsets[None, :]
        pos = np.clip(pos, 0, m - 1)
        seq_map[rec_indices] = rec_indices[pos]

    return seq_map


class BeatSequenceDataset(Dataset):
    """Dataset returning sequences of fused beat embeddings `(L, D)` for center-beat classification."""

    def __init__(
        self,
        indices: np.ndarray,
        seq_map: np.ndarray,
        embeddings: np.ndarray,
        labels: np.ndarray,
        center_pos: Optional[int] = None,
        augment: bool = False,
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seq_map = seq_map
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.center_pos = (seq_map.shape[1] // 2) if center_pos is None else int(center_pos)
        self.augment = augment
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        idx = int(self.indices[item])
        seq_indices = self.seq_map[idx]
        seq = self.embeddings[seq_indices].copy()  # (L, D)
        if self.augment and self.noise_std > 0:
            seq = seq + self.rng.normal(0.0, self.noise_std, size=seq.shape).astype(np.float32)
        return {
            "seq": torch.from_numpy(seq),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "sample_idx": torch.tensor(idx, dtype=torch.long),
        }


class BeatSequenceBiGRU(nn.Module):
    """Multi-beat temporal context classifier over consecutive heartbeat embeddings.

    Distinguishes isolated premature beats (S/V) from sustained irregular rhythms
    such as Atrial Fibrillation by modeling inter-beat rhythm context across L beats.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_classes: int = 5,
        dropout: float = 0.35,
        bidirectional: bool = True,
        center_idx: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.center_idx = center_idx
        self.bidirectional = bidirectional
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        gru_out_dim = hidden_dim * (2 if bidirectional else 1)
        self.attn_score = nn.Linear(gru_out_dim, 1)

        # Combine center beat input projection + center GRU state + context attention pool
        combined_dim = hidden_dim + gru_out_dim * 2
        self.head = nn.Sequential(
            nn.LayerNorm(combined_dim),
            nn.Linear(combined_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, batch: Dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
        x = batch["seq"] if isinstance(batch, dict) else batch  # (B, L, D)
        proj = self.in_proj(x)                                  # (B, L, H)
        gru_out, _ = self.gru(proj)                             # (B, L, H*dir)

        c_idx = (x.shape[1] - 1) if (not self.bidirectional and self.center_idx is None) else (
            (x.shape[1] // 2) if self.center_idx is None else self.center_idx
        )
        center_proj = proj[:, c_idx, :]
        center_gru = gru_out[:, c_idx, :]

        attn_w = torch.softmax(self.attn_score(gru_out), dim=1)  # (B, L, 1)
        context_pool = (gru_out * attn_w).sum(dim=1)             # (B, H*dir)

        fused = torch.cat([center_proj, center_gru, context_pool], dim=1)
        return self.head(fused)


@torch.no_grad()
def extract_multiview_embeddings(
    fusion_model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 512,
    num_workers: int = 2,
    use_amp: bool = True,
) -> np.ndarray:
    """Extract frozen fused embeddings `(N, D)` for every sample in `dataset` in exact index order."""
    fusion_model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    amp_enabled = use_amp and device.type == "cuda"
    embs: List[np.ndarray] = []
    for batch in loader:
        batch_dev = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()
        }
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            _, details = fusion_model(batch_dev, return_details=True)
            emb = details["fused_embedding"].float()
        embs.append(emb.cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)
