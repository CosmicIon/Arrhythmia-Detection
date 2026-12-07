"""Kaggle-first and local path resolution for the MIT-BIH Arrhythmia project."""

from __future__ import annotations

import os
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

CANONICAL_SAMPLE_RECORD = "100"
EXCLUDED_SUBDIRS = {"x_mitdb", "__macosx", ".git"}


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved read-only input and writable working paths."""

    is_kaggle: bool
    repo_root: Path
    dataset_dir: Path
    working_root: Path
    cache_dir: Path
    checkpoints_dir: Path
    metrics_dir: Path
    plots_dir: Path
    predictions_dir: Path
    logs_dir: Path

    def ensure_working_dirs(self) -> None:
        """Create all writable output directories without touching input paths."""
        for directory in (
            self.working_root,
            self.cache_dir,
            self.checkpoints_dir,
            self.metrics_dir,
            self.plots_dir,
            self.predictions_dir,
            self.logs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def is_kaggle_environment() -> bool:
    """Detect whether execution is occurring inside a Kaggle Notebook."""
    return Path("/kaggle/input").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def _is_valid_mitdb_dir(candidate: Path) -> bool:
    """Check whether a directory holds canonical WFDB MIT-BIH record triplets."""
    if not candidate.is_dir():
        return False
    if any(part.lower() in EXCLUDED_SUBDIRS for part in candidate.parts):
        return False
    required_exts = (".dat", ".hea", ".atr")
    return all((candidate / f"{CANONICAL_SAMPLE_RECORD}{ext}").is_file() for ext in required_exts)


def _search_directory_for_mitdb(root: Path) -> Optional[Path]:
    """Recursively find a directory containing canonical MIT-BIH WFDB files."""
    if not root.exists() or not root.is_dir():
        return None
    if _is_valid_mitdb_dir(root):
        return root

    candidates = []
    for dirpath, dirnames, filenames in os.walk(root):
        # Prune excluded subdirectories such as x_mitdb
        dirnames[:] = [
            d for d in sorted(dirnames) if d.lower() not in EXCLUDED_SUBDIRS
        ]
        current = Path(dirpath)
        if _is_valid_mitdb_dir(current):
            has_records_file = "RECORDS" in filenames
            dat_count = sum(1 for f in filenames if f.endswith(".dat"))
            candidates.append((has_records_file, dat_count, current))

    if not candidates:
        return None
    # Prefer directories with an official RECORDS file and all 48 recordings
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def resolve_mitdb_directory(
    explicit_path: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Locate the MIT-BIH WFDB dataset directory in Kaggle or local workspace.

    Search order:
    1. Explicit path argument (`explicit_path`)
    2. `MITDB_DIR` environment variable
    3. `/kaggle/input/` recursive scan (if running on Kaggle)
    4. Configured `paths.local_dataset_dir`
    5. Local `mitdb-1.0.0.zip` auto-extraction to `data/raw/` (only outside `/kaggle/input`)
    """
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]

    paths_cfg = (config or {}).get("paths", {})

    # 1. Explicit path
    if explicit_path is not None:
        p = Path(explicit_path)
        found = _search_directory_for_mitdb(p)
        if found is not None:
            return found

    # 2. Environment variable
    env_dir = os.environ.get("MITDB_DIR")
    if env_dir:
        found = _search_directory_for_mitdb(Path(env_dir))
        if found is not None:
            return found

    # 3. Kaggle input scan (recursive, handles nested directories and .zip fallback)
    kaggle_input = Path(paths_cfg.get("kaggle_input_root", "/kaggle/input"))
    if kaggle_input.exists():
        found = _search_directory_for_mitdb(kaggle_input)
        if found is not None:
            return found
        # If Kaggle left a .zip archive unextracted inside /kaggle/input/, extract to /kaggle/working
        kaggle_work_root = Path(
            paths_cfg.get("kaggle_working_root", "/kaggle/working/arrhythmia_project")
        )
        extract_target = kaggle_work_root / "_mitdb_extracted"
        if extract_target.exists():
            found = _search_directory_for_mitdb(extract_target)
            if found is not None:
                return found
        for zpath in sorted(kaggle_input.rglob("*.zip")):
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    if any(name.endswith("100.dat") for name in zf.namelist()):
                        extract_target.mkdir(parents=True, exist_ok=True)
                        zf.extractall(extract_target)
                        found = _search_directory_for_mitdb(extract_target)
                        if found is not None:
                            return found
            except zipfile.BadZipFile:
                continue

    # 4. Configured local dataset directory
    local_dir_cfg = paths_cfg.get(
        "local_dataset_dir", "data/raw/mit-bih-arrhythmia-database-1.0.0"
    )
    local_dir = Path(local_dir_cfg)
    if not local_dir.is_absolute():
        local_dir = repo_root / local_dir
    found = _search_directory_for_mitdb(local_dir)
    if found is not None:
        return found

    # 5. Local zip fallback (only in local workspace, never assumes internet)
    zip_cfg = paths_cfg.get("local_zip_path", "mitdb-1.0.0.zip")
    zip_path = Path(zip_cfg)
    if not zip_path.is_absolute():
        zip_path = repo_root / zip_path
    if not is_kaggle_environment() and zip_path.is_file():
        extract_target = repo_root / "data" / "raw"
        extract_target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_target)
        found = _search_directory_for_mitdb(extract_target)
        if found is not None:
            return found

    raise FileNotFoundError(
        "Could not locate the MIT-BIH Arrhythmia Database WFDB files.\n"
        "Expected 48 recording triplets (<record_id>.dat, <record_id>.hea, <record_id>.atr), "
        "e.g., 100.dat, 100.hea, 100.atr (excluding x_mitdb).\n"
        f"Checked:\n"
        f"  - explicit_path: {explicit_path}\n"
        f"  - MITDB_DIR env: {env_dir}\n"
        f"  - Kaggle input root: {kaggle_input}\n"
        f"  - Local dataset dir: {local_dir}\n"
        "In Kaggle: attach the WFDB MIT-BIH Arrhythmia Database dataset so its files appear "
        "under /kaggle/input/ (nested directories are supported). Internet downloads are disabled."
    )


def resolve_project_paths(
    config: Optional[Dict[str, Any]] = None,
    explicit_dataset_dir: Optional[str | Path] = None,
    explicit_working_root: Optional[str | Path] = None,
    repo_root: Optional[Path] = None,
    require_dataset: bool = True,
) -> ProjectPaths:
    """Resolve input and writable working paths for Kaggle or local execution."""
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[2]

    kaggle = is_kaggle_environment()
    paths_cfg = (config or {}).get("paths", {})

    if explicit_working_root is not None:
        working_root = Path(explicit_working_root)
    elif kaggle:
        working_root = Path(
            paths_cfg.get("kaggle_working_root", "/kaggle/working/arrhythmia_project")
        )
    else:
        local_work = Path(paths_cfg.get("local_working_root", "outputs"))
        working_root = local_work if local_work.is_absolute() else (repo_root / local_work)

    if require_dataset:
        dataset_dir = resolve_mitdb_directory(
            explicit_path=explicit_dataset_dir,
            config=config,
            repo_root=repo_root,
        )
    else:
        dataset_dir = (
            Path(explicit_dataset_dir)
            if explicit_dataset_dir is not None
            else (repo_root / paths_cfg.get("local_dataset_dir", "data/raw/mit-bih-arrhythmia-database-1.0.0"))
        )

    project_paths = ProjectPaths(
        is_kaggle=kaggle,
        repo_root=repo_root,
        dataset_dir=dataset_dir,
        working_root=working_root,
        cache_dir=working_root / "cache",
        checkpoints_dir=working_root / "checkpoints",
        metrics_dir=working_root / "metrics",
        plots_dir=working_root / "plots",
        predictions_dir=working_root / "predictions",
        logs_dir=working_root / "logs",
    )
    project_paths.ensure_working_dirs()
    return project_paths
