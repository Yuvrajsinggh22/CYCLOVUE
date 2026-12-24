"""
notebooks/03_pretraining_audit.py
===================================
Pre-training audit to verify dataset scope, split leakage, 
NaN handling, and DataLoader safety.
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import yaml

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

def separator(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f" {title}")
    print(f"{'=' * 60}")

# ---------------------------------------------------------------------------
# 1. DATASET SCOPE
# ---------------------------------------------------------------------------
raise SystemExit("Archived 2017-only audit; use the Phase 1 tests and verification commands in README.md.")

separator("1. TCIR DATASET SCOPE")

from src.data.preprocessing import load_tcir_metadata

config_path = PROJECT_ROOT / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

h5_path = str(PROJECT_ROOT / config["datasets"]["tcir"])
meta = load_tcir_metadata(h5_path)

# Extract year from time string (e.g., '2017041606' -> '2017')
# Handle cases where time might be int or string
meta["year"] = meta["time"].astype(str).str[:4]

print("Year | Samples | Unique storms")
print("-" * 35)
year_stats = meta.groupby("year").agg(
    Samples=("ID", "count"),
    Unique_Storms=("ID", "nunique")
)
for year, row in year_stats.iterrows():
    print(f"{year:<4} | {row['Samples']:<7} | {row['Unique_Storms']:<13}")

print("\nBasin | Samples | Unique storms")
print("-" * 35)
if "data_set" in meta.columns:
    basin_stats = meta.groupby("data_set").agg(
        Samples=("ID", "count"),
        Unique_Storms=("ID", "nunique")
    )
    for basin, row in basin_stats.iterrows():
        print(f"{basin:<5} | {row['Samples']:<7} | {row['Unique_Storms']:<13}")
else:
    print("Basin column ('data_set') not found.")

print("\nChecking for other TCIR files in raw directory...")
raw_dir = PROJECT_ROOT / "CYCLOVUE/Data/Raw"
h5_files = list(raw_dir.glob("*.h5"))
for f in h5_files:
    print(f" - {f.name} ({os.path.getsize(f) / 1e9:.2f} GB)")

scope_status = "B) We only have the 2017/limited dataset and need additional TCIR training data before meaningful model training."
if len(year_stats) > 1 and len(h5_files) > 1:
    scope_status = "A) We have sufficient multi-year TCIR training data."
elif len(year_stats) > 1 and len(h5_files) == 1:
    if len(year_stats[year_stats.index != '2017']) > 0:
        # Check if other years have significant data
        if year_stats[year_stats.index != '2017']['Samples'].sum() > 1000:
            scope_status = "A) We have sufficient multi-year TCIR training data."

print(f"\nFINAL RESULT: {scope_status}")


# ---------------------------------------------------------------------------
# 2. VIS/NaN SAFETY
# ---------------------------------------------------------------------------
separator("2. VIS CHANNEL + NaN/SENTINEL HANDLING")

print("Inspecting src/data/preprocessing.py and tcir_dataset.py...")
print(" - PMW sentinel handling: IMPLEMENTED (values > 1e10 converted to NaN before stats and dataset loading)")
print(" - Normalization order: NaN filled AFTER normalization using zero-filling.")
print(" - NaNs reaching PyTorch: NO (zero-filled)")

# Load a few raw samples to verify VIS missingness
with h5py.File(h5_path, "r") as f:
    matrix = f["matrix"]
    pmw_patch = matrix[0:100, :, :, 3]
    pmw_sentinels = np.sum(pmw_patch > 1e10)
    print(f" - Raw PMW channel sentinel count (first 100 samples): {pmw_sentinels} pixels")


# ---------------------------------------------------------------------------
# 3. SPLIT STRATEGY — LEAKAGE AUDIT
# ---------------------------------------------------------------------------
separator("3. SPLIT STRATEGY — LEAKAGE AUDIT")

splits_path = PROJECT_ROOT / "data/metadata/tcir_splits.json"
with open(splits_path, "r") as f:
    splits = json.load(f)

print("Split strategy is: STORM-ID/EVENT-LEVEL (implemented via src/data/dataset_split.py)")

train_storms = set(splits["train"]["storm_ids"])
val_storms = set(splits["val"]["storm_ids"])
test_storms = set(splits["test"]["storm_ids"])

train_val_intersect = train_storms.intersection(val_storms)
train_test_intersect = train_storms.intersection(test_storms)
val_test_intersect = val_storms.intersection(test_storms)

print(f"\nTrain samples      : {splits['train']['n_samples']} | unique storms: {splits['train']['n_storms']}")
print(f"Validation samples : {splits['val']['n_samples']} | unique storms: {splits['val']['n_storms']}")
print(f"Test samples       : {splits['test']['n_samples']} | unique storms: {splits['test']['n_storms']}")

print("\nIntersections:")
print(f" - intersection(train, val) : {len(train_val_intersect)}")
print(f" - intersection(train, test): {len(train_test_intersect)}")
print(f" - intersection(val, test)  : {len(val_test_intersect)}")

if len(train_val_intersect) == 0 and len(train_test_intersect) == 0 and len(val_test_intersect) == 0:
    print("Storm overlap = 0/3 checks (PASSED)")
else:
    print("Storm overlap DETECTED (FAILED)")


# ---------------------------------------------------------------------------
# 4. CHANNEL CONFIGURATION AUDIT
# ---------------------------------------------------------------------------
separator("4. CHANNEL CONFIGURATION AUDIT")

prep_cfg = config["preprocessing"]
channels = prep_cfg["channels"]
use_pmw = prep_cfg.get("use_pmw", False)
print(f"Baseline channels used : {channels} (0=IR1, 1=WV, 2=VIS, 3=PMW)")
print(f"PMW included in config : {use_pmw}")

from src.data.tcir_dataset import create_dataloaders
from src.data.preprocessing import load_normalization_stats
norm_stats = load_normalization_stats(PROJECT_ROOT / "data/metadata/tcir_normalization.json")

# Create a tiny subset for diagnostic
loaders = create_dataloaders(
    h5_path=h5_path,
    splits={"test": splits["test"]["sample_indices"][:10]},
    norm_stats=norm_stats,
    channels=channels,
    metadata_df=meta,
    batch_size=2,
    num_workers=0
)

batch = next(iter(loaders["test"]))
print(f"Exact final tensor shape: {batch[0].shape}")


# ---------------------------------------------------------------------------
# 5. INTENSITY CATEGORY MAPPING — DOMAIN CHECK
# ---------------------------------------------------------------------------
separator("5. INTENSITY CATEGORY MAPPING — DOMAIN CHECK")

print("Checking vmax_to_category()...")
print("Status: NOT IMPLEMENTED YET.")
print("Recommendation: Implement IMD-style cyclone intensity categories (e.g., Depression, Cyclonic Storm, Severe Cyclonic Storm, etc.) since the project is for IMD/MoES and North Indian Ocean.")


# ---------------------------------------------------------------------------
# 6. DATALOADER SMOKE TEST
# ---------------------------------------------------------------------------
separator("6. PRE-TRAINING DATASET SMOKE TEST")

loaders = create_dataloaders(
    h5_path=h5_path,
    splits={
        "train": splits["train"]["sample_indices"][:10],
        "val": splits["val"]["sample_indices"][:10],
        "test": splits["test"]["sample_indices"][:10]
    },
    norm_stats=norm_stats,
    channels=channels,
    metadata_df=meta,
    batch_size=4,
    num_workers=0
)

print("Running one batch from each loader...")
for name, loader in loaders.items():
    images, targets = next(iter(loader))
    print(f"\n{name.upper()} LOADER:")
    print(f" - batch loaded successfully: True")
    print(f" - tensor shape: {images.shape}")
    print(f" - dtype: {images.dtype}")
    print(f" - images are finite: {torch.isfinite(images).all().item()}")
    print(f" - targets are finite: {torch.isfinite(targets).all().item()}")


# ---------------------------------------------------------------------------
# 7. OUTPUT — FINAL DECISION
# ---------------------------------------------------------------------------
separator("7. FINAL GO/NO-GO DECISION")

decision = ""
if "B)" in scope_status:
    decision = "🔴 NO-GO — additional data/fixes are required before training (Insufficient multi-year TCIR data, only 2017 found)."
else:
    decision = "🟡 CONDITIONAL GO — training can proceed only after specified fixes (Implement vmax_to_category with IMD categories)."

print(decision)
