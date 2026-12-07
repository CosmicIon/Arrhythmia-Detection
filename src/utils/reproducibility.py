"""Reproducibility, seeding, and hardware/CUDA resource inspection."""

from __future__ import annotations

import os
import random
from typing import Any, Dict

import numpy as np


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        else:
            torch.backends.cudnn.benchmark = True
    except ImportError:
        pass


def get_device_info() -> Dict[str, Any]:
    """Detect available compute device, GPU memory, CPU cores, and AMP capability."""
    info: Dict[str, Any] = {
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": False,
        "device": "cpu",
        "gpu_name": None,
        "gpu_memory_gb": None,
        "amp_supported": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            info["cuda_available"] = True
            info["device"] = f"cuda:{idx}"
            info["gpu_name"] = props.name
            info["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
            info["amp_supported"] = True
    except ImportError:
        pass
    return info


def get_optimal_num_workers(requested_workers: int = 2) -> int:
    """Clamp DataLoader workers safely for Kaggle/Windows CPU budgets."""
    cpu_count = os.cpu_count() or 1
    if requested_workers < 0:
        return 0
    return min(requested_workers, max(0, cpu_count - 1)) if cpu_count > 1 else 0


def log_environment_info() -> Dict[str, Any]:
    """Print and return concise compute resource summary."""
    info = get_device_info()
    if info["cuda_available"]:
        print(
            f"[Hardware] CUDA GPU detected: {info['gpu_name']} "
            f"({info['gpu_memory_gb']} GB VRAM) | CPUs: {info['cpu_count']} | AMP: enabled"
        )
    else:
        print(
            f"[Hardware] Running on CPU ({info['cpu_count']} cores) | AMP: disabled"
        )
    return info
