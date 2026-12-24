"""
Central config loader for CYCLOVUE.

Reads config.yaml from the project root. If a config.local.yaml also
exists (gitignored), its values override config.yaml — useful if your
local dataset paths shouldn't be committed.

Usage:
    from src.config import load_config
    cfg = load_config()
    print(cfg.local_tcir_paths())
    print(cfg.local_ibtracs_path())
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import os

from .data.channels import CHANNEL_NAMES, BASELINE_CHANNELS, INPUT_MODES, PMW_SENTINEL_THRESHOLD

try:
    import yaml
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyYAML is required. Install it with: pip install pyyaml"
    ) from e

# Project root = parent of the src/ folder this file lives in
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve(path_str: str) -> Path:
    """Resolve a config path relative to the project root, unless it's already absolute."""
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass
class Config:
    raw: dict = field(repr=False)

    # ---- Data mode ----
    data_mode: str = "drive"          # "drive" or "local"

    # ---- Drive (permanent) ----
    drive_root: Path = None
    tcir_files: dict = None          # {label: filename}
    ibtracs_csv_name: str = None

    # ---- Local (Colab ephemeral disk) ----
    local_root: Path = None

    # ---- Outputs ----
    metadata_dir: Path = None
    processed_dir: Path = None
    models_dir: Path = None

    # ---- Inspection ----
    preview_rows: int = 5
    tcir_nan_check_sample_size: int = 50

    # ---- Channels ----
    selected_channels: list = None
    channel_names: list = None
    pmw_sentinel_threshold: float = PMW_SENTINEL_THRESHOLD

    # ---- Split ----
    train_years: tuple = (2003, 2014)
    val_years: tuple = (2015, 2016)
    test_years: tuple = (2017, 2017)

    # ---- Normalization ----
    normalization_sample_size: int = 2000
    normalization_stats_file: Path = None
    index_file: Path = None

    # ---- Training ----
    training: dict = None

    def drive_tcir_paths(self) -> dict[str, Path]:
        """Full Drive paths for each TCIR file, keyed by label (all_2017, atln_epac_wpac, cpac_io_sh)."""
        return {label: self.drive_root / fname for label, fname in self.tcir_files.items()}

    def local_tcir_paths(self) -> dict[str, Path]:
        """Where each TCIR file should live after copying to local (fast) disk."""
        return {label: self.local_root / fname for label, fname in self.tcir_files.items()}

    def active_tcir_paths(self) -> dict[str, Path]:
        """Return TCIR paths for the currently active data_mode ('drive' or 'local')."""
        if self.data_mode == "drive":
            return self.drive_tcir_paths()
        return self.local_tcir_paths()

    def drive_ibtracs_path(self) -> Path:
        return self.drive_root / self.ibtracs_csv_name

    def local_ibtracs_path(self) -> Path:
        return self.local_root / self.ibtracs_csv_name

    def active_ibtracs_path(self) -> Path:
        """Return IBTrACS path for the currently active data_mode."""
        if self.data_mode == "drive":
            return self.drive_ibtracs_path()
        return self.local_ibtracs_path()


def load_config() -> Config:
    base_path = PROJECT_ROOT / "config.yaml"
    local_path = PROJECT_ROOT / "config.local.yaml"

    if not base_path.exists():
        raise FileNotFoundError(f"config.yaml not found at {base_path}")

    with open(base_path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}

    if local_path.exists():
        with open(local_path, "r", encoding="utf-8") as f:
            local_raw = yaml.safe_load(f) or {}
        for section, values in local_raw.items():
            if isinstance(values, dict) and section in raw:
                raw[section].update(values)
            else:
                raw[section] = values

    paths = raw.get("paths", {})
    inspection = raw.get("inspection", {})
    channels = raw.get("channels", {})
    split = raw.get("split", {})
    normalization = raw.get("normalization", {})
    training = raw.get("training", {})

    import platform
    raw_drive_root = paths.get("drive_root", "auto")
    if str(raw_drive_root).lower() == "auto":
        if platform.system() == "Windows":
            resolved_drive_root = Path(r"G:\My Drive\CYCLOVUE\data\raw")
        else:
            resolved_drive_root = Path("/content/drive/MyDrive/CYCLOVUE/data/raw")
    else:
        resolved_drive_root = Path(raw_drive_root)

    mode = os.environ.get("CYCLOVUE_DATA_MODE", paths.get("data_mode", "drive"))
    if mode not in {"drive", "local"}:
        raise ValueError(f"Unsupported data mode: {mode}")
    input_mode = channels.get("input_mode")
    if input_mode is not None and input_mode not in INPUT_MODES:
        raise ValueError(f"Unsupported channel input mode: {input_mode}")
    selected = list(INPUT_MODES[input_mode] if input_mode else channels.get("selected", BASELINE_CHANNELS))
    if tuple(selected) not in INPUT_MODES.values():
        raise ValueError("Supported TCIR inputs: IR1/WV/VIS, IR1/WV/PMW, or IR1/WV/VIS/PMW")
    if list(channels.get("names", CHANNEL_NAMES)) != list(CHANNEL_NAMES):
        raise ValueError("TCIR channel names must follow IR1, WV, VIS, PMW")
    return Config(
        raw=raw,
        data_mode=mode,
        drive_root=_resolve(os.environ.get("CYCLOVUE_DATA_ROOT", str(resolved_drive_root))) if mode == "drive" else resolved_drive_root,
        tcir_files=dict(paths.get("tcir_files", {})),
        ibtracs_csv_name=paths.get("ibtracs_csv", "ibtracs.NI.list.v04r01.csv"),
        local_root=_resolve(os.environ.get("CYCLOVUE_DATA_ROOT", paths.get("local_root", "data/raw"))) if mode == "local" else _resolve(paths.get("local_root", "data/raw")),
        metadata_dir=_resolve(paths.get("metadata_dir", "data/metadata")),
        processed_dir=_resolve(paths.get("processed_dir", "data/processed")),
        models_dir=_resolve(paths.get("models_dir", "models")),
        preview_rows=int(inspection.get("preview_rows", 5)),
        tcir_nan_check_sample_size=int(inspection.get("tcir_nan_check_sample_size", 50)),
        selected_channels=selected,
        channel_names=list(CHANNEL_NAMES),
        pmw_sentinel_threshold=float(channels.get("pmw_sentinel_threshold", PMW_SENTINEL_THRESHOLD)),
        train_years=tuple(split.get("train_years", [2003, 2014])),
        val_years=tuple(split.get("val_years", [2015, 2016])),
        test_years=tuple(split.get("test_years", [2017, 2017])),
        normalization_sample_size=int(normalization.get("sample_size", 2000)),
        index_file=_resolve(paths.get("index_file", "data/metadata/tcir_merged_index.csv")),
        normalization_stats_file=_resolve(normalization.get("stats_file", "data/metadata/normalization_stats.json")),
        training=dict(training),
    )


def run_diagnostics():
    import platform
    cfg = load_config()
    env = platform.system()
    if env == "Windows":
        env_details = f"Windows (Antigravity/Desktop) [{platform.version()}]"
    else:
        env_details = f"Linux/Colab [{platform.version()}]"
        
    print("=== CYCLOVUE ENVIRONMENT DIAGNOSTICS ===")
    print(f"Environment  : {env_details}")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Data mode    : {cfg.data_mode}")
    print("\n--- TCIR Paths ---")
    for label, p in cfg.active_tcir_paths().items():
        exists = "FOUND" if p.exists() else "NOT FOUND"
        print(f"  {label:<15}: {exists:<9} | {p}")
        
    print("\n--- IBTrACS Path ---")
    ib_path = cfg.active_ibtracs_path()
    ib_exists = "FOUND" if ib_path.exists() else "NOT FOUND"
    print(f"  IBTrACS        : {ib_exists:<9} | {ib_path}")
    print("========================================\n")


if __name__ == "__main__":
    run_diagnostics()
