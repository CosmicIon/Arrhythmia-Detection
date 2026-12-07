"""AAMI EC57 heartbeat annotation mapping and non-beat symbol filtering for MIT-BIH."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

AAMI_5CLASS_NAMES: List[str] = ["N", "S", "V", "F", "Q"]
AAMI_4CLASS_NAMES: List[str] = ["N", "S", "V", "F"]

AAMI_CLASS_DESCRIPTIONS: Dict[str, str] = {
    "N": "Normal beat (and bundle branch / nodal / atrial escape beats)",
    "S": "Supraventricular ectopic beat",
    "V": "Ventricular ectopic beat",
    "F": "Fusion beat (ventricular + normal)",
    "Q": "Unknown / paced / fusion-of-paced / unclassifiable beat",
}

# Official AAMI EC57 mapping from MIT-BIH beat annotation symbols
AAMI_GROUP_TO_SYMBOLS: Dict[str, Tuple[str, ...]] = {
    "N": ("N", "L", "R", "e", "j"),
    "S": ("A", "a", "J", "S"),
    "V": ("V", "E"),
    "F": ("F",),
    "Q": ("/", "f", "Q"),
}

MITBIH_BEAT_TO_AAMI: Dict[str, str] = {
    sym: aami_cls
    for aami_cls, syms in AAMI_GROUP_TO_SYMBOLS.items()
    for sym in syms
}

# Human-readable definitions for MIT-BIH annotation symbols (PhysioNet / WFDB standard)
MITBIH_SYMBOL_DESCRIPTIONS: Dict[str, str] = {
    "N": "Normal beat",
    "L": "Left bundle branch block beat",
    "R": "Right bundle branch block beat",
    "e": "Atrial escape beat",
    "j": "Nodal (junctional) escape beat",
    "A": "Atrial premature beat",
    "a": "Aberrated atrial premature beat",
    "J": "Nodal (junctional) premature beat",
    "S": "Supraventricular premature or ectopic beat",
    "V": "Premature ventricular contraction",
    "E": "Ventricular escape beat",
    "F": "Fusion of ventricular and normal beat",
    "/": "Paced beat",
    "f": "Fusion of paced and normal beat",
    "Q": "Unclassifiable beat",
    # Non-beat / rhythm / signal quality / artifact annotations in MIT-BIH
    "+": "Rhythm change",
    "~": "Change in signal quality",
    "|": "Isolated QRS-like artifact",
    "x": "Non-conducted P-wave (blocked APC)",
    "[": "Start of ventricular flutter/fibrillation",
    "!": "Ventricular flutter wave",
    "]": "End of ventricular flutter/fibrillation",
    '"': "Comment annotation",
    "^": "Non-captured pacemaker artifact",
    "s": "ST segment change",
    "t": "T-wave change",
    "u": "U-wave change",
    "?": "Learning / unknown non-beat",
    "p": "P-wave peak",
    "(": "Waveform onset",
    ")": "Waveform offset",
}

KNOWN_NON_BEAT_SYMBOLS = frozenset(
    {
        "+",
        "~",
        "|",
        "x",
        "[",
        "!",
        "]",
        '"',
        "^",
        "s",
        "t",
        "u",
        "?",
        "p",
        "(",
        ")",
        "=",
        "`",
        "'",
        "*",
        "D",
        "@",
    }
)


def get_class_names(task_mode: str = "5class") -> List[str]:
    """Return ordered class label list for 5-class or 4-class benchmark."""
    if task_mode == "5class":
        return list(AAMI_5CLASS_NAMES)
    if task_mode == "4class":
        return list(AAMI_4CLASS_NAMES)
    raise ValueError(f"Unsupported task_mode: {task_mode!r}. Expected '5class' or '4class'.")


def get_label_to_index(task_mode: str = "5class") -> Dict[str, int]:
    """Return mapping from AAMI class name to integer class index."""
    return {cls_name: idx for idx, cls_name in enumerate(get_class_names(task_mode))}


def map_symbol_to_aami(symbol: str, task_mode: str = "5class") -> Optional[str]:
    """Map an MIT-BIH annotation symbol to an AAMI class, or None if non-beat/excluded.

    In 5-class mode, returns one of {'N', 'S', 'V', 'F', 'Q'} or None for non-beat symbols.
    In 4-class mode, returns one of {'N', 'S', 'V', 'F'} or None for 'Q' and non-beat symbols.
    """
    aami = MITBIH_BEAT_TO_AAMI.get(symbol)
    if aami is None:
        return None
    if task_mode == "4class" and aami == "Q":
        return None
    if task_mode not in ("5class", "4class"):
        raise ValueError(f"Unsupported task_mode: {task_mode!r}")
    return aami


def classify_annotation_symbol(symbol: str) -> str:
    """Categorize a raw WFDB symbol as 'aami_beat', 'known_non_beat', or 'unknown'."""
    if symbol in MITBIH_BEAT_TO_AAMI:
        return "aami_beat"
    if symbol in KNOWN_NON_BEAT_SYMBOLS:
        return "known_non_beat"
    return "unknown"
