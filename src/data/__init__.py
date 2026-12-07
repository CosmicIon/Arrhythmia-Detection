"""Data discovery, AAMI mapping, preprocessing, segmentation, and patient-independent splitting."""

from src.data.annotation_mapping import (
    AAMI_4CLASS_NAMES,
    AAMI_5CLASS_NAMES,
    MITBIH_BEAT_TO_AAMI,
    classify_annotation_symbol,
    get_class_names,
    get_label_to_index,
    map_symbol_to_aami,
)
from src.data.dataset_loader import (
    OFFICIAL_MITDB_RECORDS,
    RecordMetadata,
    discover_record_ids,
    get_subject_id,
    load_record_signal_and_annotations,
    read_record_header,
    verify_record_triplets,
)
from src.data.exploration import ExplorationArtifacts, run_dataset_exploration
from src.data.preprocessing import (
    ChannelNormalizer,
    apply_channel_policy,
    apply_ecg_filters,
    plot_filtering_comparison,
)
from src.data.segmentation import (
    BeatLocator,
    SegmentationResult,
    compute_window_geometry,
    segment_all_recordings,
)
from src.data.splitting import SplitResult, create_patient_independent_split

__all__ = [
    "AAMI_4CLASS_NAMES",
    "AAMI_5CLASS_NAMES",
    "MITBIH_BEAT_TO_AAMI",
    "classify_annotation_symbol",
    "get_class_names",
    "get_label_to_index",
    "map_symbol_to_aami",
    "OFFICIAL_MITDB_RECORDS",
    "RecordMetadata",
    "discover_record_ids",
    "get_subject_id",
    "load_record_signal_and_annotations",
    "read_record_header",
    "verify_record_triplets",
    "ExplorationArtifacts",
    "run_dataset_exploration",
    "ChannelNormalizer",
    "apply_channel_policy",
    "apply_ecg_filters",
    "plot_filtering_comparison",
    "BeatLocator",
    "SegmentationResult",
    "compute_window_geometry",
    "segment_all_recordings",
    "SplitResult",
    "create_patient_independent_split",
]
