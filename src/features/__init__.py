"""Feature extraction modules: CWT time-frequency scalograms and physiological handcrafted features."""

from src.features.cwt import (
    CWTNormalizer,
    compute_cwt_for_batch,
    compute_cwt_scales,
    estimate_cwt_storage_gb,
    generate_or_load_cwt_memmap,
    plot_cwt_scalograms_by_class,
)
from src.features.handcrafted import (
    HandcraftedFeatureExtractor,
    extract_handcrafted_features,
    get_handcrafted_feature_names,
)

__all__ = [
    "CWTNormalizer",
    "compute_cwt_for_batch",
    "compute_cwt_scales",
    "estimate_cwt_storage_gb",
    "generate_or_load_cwt_memmap",
    "plot_cwt_scalograms_by_class",
    "HandcraftedFeatureExtractor",
    "extract_handcrafted_features",
    "get_handcrafted_feature_names",
]
