"""Multi-view feature-fusion architectures combining 1D ECG, 2D CWT, and physiological features."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from src.models.cnn_1d import ECGResNet1D
from src.models.cnn_2d import CWTResNet2D
from src.models.feature_mlp import PhysiologicalFeatureMLP


class MultiViewFusionNet(nn.Module):
    """Feature-level fusion network supporting 2-branch (E5) and 3-branch (E6) configurations.

    Modes:
    - `concat`: Direct concatenation (128 + 128 + 64 = 320) -> LayerNorm -> MLP -> logits.
    - `gated`: Learnable branch gating weights conditioned on concatenated embeddings.
    - `attention`: Cross-view MultiheadAttention across projected branch tokens.
    """

    def __init__(
        self,
        cnn_1d: Optional[ECGResNet1D] = None,
        cnn_2d: Optional[CWTResNet2D] = None,
        feature_mlp: Optional[PhysiologicalFeatureMLP] = None,
        num_classes: int = 5,
        fusion_mode: str = "concat",
        hidden_dim: int = 192,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if cnn_1d is None and cnn_2d is None and feature_mlp is None:
            raise ValueError("At least one branch must be provided to MultiViewFusionNet.")
        if fusion_mode not in ("concat", "gated", "attention"):
            raise ValueError(f"Unsupported fusion_mode: {fusion_mode!r}")

        self.cnn_1d = cnn_1d
        self.cnn_2d = cnn_2d
        self.feature_mlp = feature_mlp
        self.fusion_mode = fusion_mode

        branch_dims: List[int] = []
        self.branch_names: List[str] = []
        if cnn_1d is not None:
            branch_dims.append(cnn_1d.embedding_dim)
            self.branch_names.append("raw_1d")
        if cnn_2d is not None:
            branch_dims.append(cnn_2d.embedding_dim)
            self.branch_names.append("cwt_2d")
        if feature_mlp is not None:
            branch_dims.append(feature_mlp.embedding_dim)
            self.branch_names.append("handcrafted")

        self.total_embed_dim = sum(branch_dims)

        if fusion_mode == "gated":
            self.branch_norms = nn.ModuleList([nn.LayerNorm(d) for d in branch_dims])
            self.gate_net = nn.Sequential(
                nn.Linear(self.total_embed_dim, len(branch_dims)),
                nn.Sigmoid(),
            )

        if fusion_mode == "attention":
            self.attn_dim = 128
            self.token_projs = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(d, self.attn_dim), nn.LayerNorm(self.attn_dim))
                    for d in branch_dims
                ]
            )
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=self.attn_dim, num_heads=4, dropout=dropout * 0.5, batch_first=True
            )
            self.attn_norm = nn.LayerNorm(self.attn_dim)
            classifier_in_dim = self.attn_dim * len(branch_dims)
        else:
            classifier_in_dim = self.total_embed_dim

        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_in_dim),
            nn.Linear(classifier_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.7),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def encode_branches(self, batch: Dict[str, torch.Tensor]) -> List[torch.Tensor]:
        embeddings: List[torch.Tensor] = []
        if self.cnn_1d is not None:
            embeddings.append(self.cnn_1d(batch["raw"]))
        if self.cnn_2d is not None:
            embeddings.append(self.cnn_2d(batch["cwt"]))
        if self.feature_mlp is not None:
            embeddings.append(self.feature_mlp(batch["features"]))
        return embeddings

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        return_details: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        branch_embs = self.encode_branches(batch)
        details: Dict[str, torch.Tensor] = {}

        if self.fusion_mode == "concat":
            fused = torch.cat(branch_embs, dim=1)
        elif self.fusion_mode == "gated":
            normed = [norm(e) for norm, e in zip(self.branch_norms, branch_embs)]
            concat_raw = torch.cat(normed, dim=1)
            gates = self.gate_net(concat_raw)  # (B, num_branches)
            gated = [e * gates[:, i : i + 1] for i, e in enumerate(normed)]
            fused = torch.cat(gated, dim=1)
            details["branch_gates"] = gates
        else:  # attention
            tokens = torch.stack(
                [proj(e) for proj, e in zip(self.token_projs, branch_embs)], dim=1
            )  # (B, num_branches, attn_dim)
            attn_out, attn_weights = self.cross_attn(tokens, tokens, tokens)
            tokens_out = self.attn_norm(tokens + attn_out)
            fused = tokens_out.flatten(1)
            details["attn_weights"] = attn_weights

        logits = self.classifier(fused)
        if return_details:
            details["fused_embedding"] = fused
            return logits, details
        return logits


def build_model_from_config(
    experiment_name: str,
    config: Dict[str, Any],
    num_handcrafted_features: int,
    num_classes: int = 5,
) -> nn.Module:
    """Factory creating E2, E3, E4, E5, or E6 neural models from unified config."""
    from src.models.cnn_1d import ECG1DClassifier
    from src.models.cnn_2d import CWT2DClassifier
    from src.models.feature_mlp import FeatureMLPClassifier

    m_cfg = config.get("models", {})
    c1d_cfg = m_cfg.get("cnn_1d", {})
    c2d_cfg = m_cfg.get("cnn_2d", {})
    mlp_cfg = m_cfg.get("feature_mlp", {})
    fus_cfg = m_cfg.get("fusion", {})

    def make_1d() -> ECGResNet1D:
        return ECGResNet1D(
            in_channels=int(c1d_cfg.get("in_channels", 2)),
            base_channels=int(c1d_cfg.get("base_channels", 32)),
            embedding_dim=int(c1d_cfg.get("embedding_dim", 128)),
            dropout=float(c1d_cfg.get("dropout", 0.3)),
            use_se=bool(c1d_cfg.get("use_se", True)),
        )

    def make_2d() -> CWTResNet2D:
        return CWTResNet2D(
            in_channels=int(c2d_cfg.get("in_channels", 2)),
            base_channels=int(c2d_cfg.get("base_channels", 24)),
            embedding_dim=int(c2d_cfg.get("embedding_dim", 128)),
            dropout=float(c2d_cfg.get("dropout", 0.3)),
        )

    def make_mlp() -> PhysiologicalFeatureMLP:
        return PhysiologicalFeatureMLP(
            in_features=num_handcrafted_features,
            hidden_dims=tuple(mlp_cfg.get("hidden_dims", [128, 96])),
            embedding_dim=int(mlp_cfg.get("embedding_dim", 64)),
            dropout=float(mlp_cfg.get("dropout", 0.25)),
        )

    exp = experiment_name.upper()
    if exp == "E2":
        return ECG1DClassifier(make_1d(), num_classes=num_classes)
    if exp == "E3":
        return CWT2DClassifier(make_2d(), num_classes=num_classes)
    if exp == "E4":
        return FeatureMLPClassifier(make_mlp(), num_classes=num_classes)
    if exp == "E5":
        return MultiViewFusionNet(
            cnn_1d=make_1d(),
            cnn_2d=make_2d(),
            feature_mlp=None,
            num_classes=num_classes,
            fusion_mode=str(fus_cfg.get("mode", "concat")),
            hidden_dim=int(fus_cfg.get("hidden_dim", 192)),
            dropout=float(fus_cfg.get("dropout", 0.35)),
        )
    if exp == "E6":
        return MultiViewFusionNet(
            cnn_1d=make_1d(),
            cnn_2d=make_2d(),
            feature_mlp=make_mlp(),
            num_classes=num_classes,
            fusion_mode=str(fus_cfg.get("mode", "concat")),
            hidden_dim=int(fus_cfg.get("hidden_dim", 192)),
            dropout=float(fus_cfg.get("dropout", 0.35)),
        )
    raise ValueError(f"Unknown neural experiment {experiment_name!r}. Expected E2..E6.")
