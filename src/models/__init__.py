"""Neural network backbones and multi-view fusion models."""

from src.models.cnn_1d import ECG1DClassifier, ECGResNet1D, ResidualBlock1D, SEBlock1D
from src.models.cnn_2d import CWT2DClassifier, CWTResNet2D, ResidualBlock2D
from src.models.feature_mlp import FeatureMLPClassifier, PhysiologicalFeatureMLP
from src.models.fusion_model import MultiViewFusionNet, build_model_from_config
from src.models.sequence_model import (
    BeatSequenceBiGRU,
    BeatSequenceDataset,
    build_within_record_sequence_map,
    extract_multiview_embeddings,
)

__all__ = [
    "SEBlock1D",
    "ResidualBlock1D",
    "ECGResNet1D",
    "ECG1DClassifier",
    "ResidualBlock2D",
    "CWTResNet2D",
    "CWT2DClassifier",
    "PhysiologicalFeatureMLP",
    "FeatureMLPClassifier",
    "MultiViewFusionNet",
    "build_model_from_config",
    "BeatSequenceBiGRU",
    "BeatSequenceDataset",
    "build_within_record_sequence_map",
    "extract_multiview_embeddings",
]
