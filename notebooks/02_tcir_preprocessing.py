"""
notebooks/02_tcir_preprocessing.py
===================================
End-to-end TCIR preprocessing pipeline.

Runs all preprocessing steps in order:
  1. Load & validate metadata
  2. Storm-wise train/val/test split
  3. Verify zero ID leakage
  4. Compute channel-wise normalization (training split only)
  5. Save metadata & normalization JSON files
  6. Create PyTorch DataLoaders and verify a batch
  7. Visualize samples
  8. Print final summary

Usage:
    python notebooks/02_tcir_preprocessing.py
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Setup — add project root to sys.path so we can import src.data
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("02_tcir_preprocessing")

# Force UTF-8 output on Windows
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def separator(title: str) -> None:
    """Print a visual section separator."""
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 0 — Load configuration                                       ║
# ╚══════════════════════════════════════════════════════════════════════╝

raise SystemExit("Archived 2017-only preprocessing; use python -m src.data.tcir_merge for Phase 1 v2. Original artifacts are preserved.")

separator("STEP 0: Loading Configuration")

config_path = PROJECT_ROOT / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)

h5_path = str(PROJECT_ROOT / config["datasets"]["tcir"])
prep_cfg = config["preprocessing"]

channels = prep_cfg["channels"]
if prep_cfg.get("use_pmw", False):
    channels = prep_cfg["channels_with_pmw"]

seed = prep_cfg["seed"]
split_ratios = prep_cfg["split_ratios"]
batch_size = prep_cfg["batch_size"]
num_workers = prep_cfg["num_workers"]
vmax_max = prep_cfg["vmax_max_valid"]
metadata_dir = PROJECT_ROOT / prep_cfg["metadata_dir"]

from src.data.preprocessing import CHANNEL_NAMES as channel_names
channel_label = "+".join(channel_names[c] for c in channels)

print(f"Project root:     {PROJECT_ROOT}")
print(f"HDF5 path:        {h5_path}")
print(f"Channels:         {channels} ({channel_label})")
print(f"PMW included:     {prep_cfg.get('use_pmw', False)}")
print(f"Seed:             {seed}")
print(f"Split ratios:     {split_ratios}")
print(f"Batch size:       {batch_size}")
print(f"Metadata dir:     {metadata_dir}")

# Verify HDF5 exists
assert os.path.isfile(h5_path), f"TCIR HDF5 not found at {h5_path}"
print(f"HDF5 file exists: True ({os.path.getsize(h5_path) / 1e9:.2f} GB)")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 1 — Load and validate metadata                               ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 1: Loading & Validating Metadata")

from src.data.preprocessing import load_tcir_metadata, validate_metadata

meta_raw = load_tcir_metadata(h5_path)
print(f"\nRaw metadata shape: {meta_raw.shape}")
print(f"Columns: {list(meta_raw.columns)}")
print(f"Unique storm IDs: {meta_raw['ID'].nunique()}")
print(f"\nFirst 3 records:")
print(meta_raw.head(3).to_string())

meta_clean, rejected = validate_metadata(meta_raw, vmax_max=vmax_max)

print(f"\nValidation results:")
print(f"  Valid samples:    {len(meta_clean)}")
print(f"  Rejected samples: {len(rejected)}")

if len(rejected) > 0:
    print(f"\n  Rejected records:")
    print(rejected[["ID", "Vmax", "rejection_reason"]].to_string())
else:
    print("  No records rejected.")

print(f"\nVmax statistics (validated):")
vmax = meta_clean["Vmax"]
print(f"  Count:  {len(vmax)}")
print(f"  Mean:   {vmax.mean():.2f} kt")
print(f"  Std:    {vmax.std():.2f} kt")
print(f"  Min:    {vmax.min():.1f} kt")
print(f"  Max:    {vmax.max():.1f} kt")
print(f"  Median: {vmax.median():.1f} kt")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 2 — Storm-wise train/val/test split                          ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 2: Creating Storm-Wise Splits")

from src.data.dataset_split import (
    create_storm_splits,
    verify_no_leakage,
    print_split_summary,
    save_splits,
)

splits = create_storm_splits(
    meta_clean,
    train_ratio=split_ratios["train"],
    val_ratio=split_ratios["val"],
    test_ratio=split_ratios["test"],
    seed=seed,
)

print_split_summary(meta_clean, splits)


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 3 — Verify zero storm-ID leakage                             ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 3: Verifying Zero Storm-ID Leakage")

verify_no_leakage(meta_clean, splits)
print("PASSED: Zero overlap between train, val, and test storm IDs.")

# Also print explicit sets for auditing
for name in ("train", "val", "test"):
    storm_ids = sorted(meta_clean.loc[splits[name], "ID"].unique())
    print(f"  {name}: {len(storm_ids)} unique storms — "
          f"first 5: {storm_ids[:5]}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 4 — Compute normalization statistics (training split only)    ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 4: Computing Normalization Statistics")

from src.data.preprocessing import (
    compute_normalization_stats,
    save_normalization_stats,
)

print(f"Computing stats over {len(splits['train'])} training samples "
      f"for channels {channels}...")
print("(This reads each training sample once — may take a few minutes)")

t0 = time.time()
norm_stats = compute_normalization_stats(
    h5_path, splits["train"], channels, batch_size=200
)
elapsed = time.time() - t0
print(f"Completed in {elapsed:.1f}s\n")

print(f"{'Channel':<8} {'Name':<6} {'Mean':>12} {'Std':>12} "
      f"{'Min':>12} {'Max':>12} {'NaN %':>10}")
print("-" * 72)
for ch in channels:
    s = norm_stats[ch]
    print(f"  {ch:<6d} {s['channel_name']:<6s} {s['mean']:>12.4f} "
          f"{s['std']:>12.4f} {s['min']:>12.4f} {s['max']:>12.4f} "
          f"{s['nan_fraction'] * 100:>9.4f}%")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 5 — Save metadata files                                      ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 5: Saving Metadata Files")

metadata_dir.mkdir(parents=True, exist_ok=True)

norm_path = metadata_dir / "tcir_normalization.json"
save_normalization_stats(norm_stats, str(norm_path))
print(f"Saved: {norm_path}")

splits_path = metadata_dir / "tcir_splits.json"
save_splits(splits, meta_clean, str(splits_path))
print(f"Saved: {splits_path}")

# Save preprocessing config snapshot for reproducibility
config_snapshot = {
    "channels": channels,
    "channel_names": {str(c): channel_names[c] for c in channels},
    "use_pmw": prep_cfg.get("use_pmw", False),
    "seed": seed,
    "split_ratios": split_ratios,
    "vmax_max_valid": vmax_max,
    "n_valid_samples": len(meta_clean),
    "n_rejected_samples": len(rejected),
    "n_total_raw": len(meta_raw),
}
config_snap_path = metadata_dir / "tcir_preprocessing_config.json"
with open(config_snap_path, "w") as f:
    json.dump(config_snapshot, f, indent=2)
print(f"Saved: {config_snap_path}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 6 — Create DataLoaders and verify a batch                     ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 6: Creating DataLoaders & Verifying a Batch")

from src.data.tcir_dataset import create_dataloaders

loaders = create_dataloaders(
    h5_path=h5_path,
    splits=splits,
    norm_stats=norm_stats,
    channels=channels,
    metadata_df=meta_clean,
    batch_size=batch_size,
    num_workers=0,  # Use 0 workers on Windows to avoid multiprocessing issues
    return_metadata=False,
)

print(f"\nDataLoaders created: {list(loaders.keys())}")

# Fetch one batch from each loader
for name, loader in loaders.items():
    batch = next(iter(loader))
    images, targets = batch
    print(f"\n  {name} batch:")
    print(f"    images:  shape={images.shape}  dtype={images.dtype}  "
          f"min={images.min():.4f}  max={images.max():.4f}")
    print(f"    targets: shape={targets.shape}  dtype={targets.dtype}  "
          f"min={targets.min():.1f}  max={targets.max():.1f}  "
          f"mean={targets.mean():.1f}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 7 — Visualize samples                                        ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("STEP 7: Saving Sample Visualizations")

try:
    import matplotlib
    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt

    # Grab 4 samples from the training loader (with metadata)
    from src.data.tcir_dataset import TCIRDataset

    viz_dataset = TCIRDataset(
        h5_path=h5_path,
        indices=splits["train"][:4],
        channels=channels,
        norm_stats=norm_stats,
        metadata_df=meta_clean,
        return_metadata=True,
    )

    n_samples = min(4, len(viz_dataset))
    n_channels = len(channels)

    fig, axes = plt.subplots(
        n_samples, n_channels,
        figsize=(4 * n_channels, 4 * n_samples),
    )
    if n_samples == 1:
        axes = axes[np.newaxis, :]
    if n_channels == 1:
        axes = axes[:, np.newaxis]

    for i in range(n_samples):
        image, target, meta_info = viz_dataset[i]
        for j, ch_idx in enumerate(channels):
            ax = axes[i, j]
            ch_data = image[j].numpy()
            im = ax.imshow(ch_data, cmap="inferno", aspect="equal")
            ax.set_title(
                f"{channel_names[ch_idx]} | Vmax={target:.0f}kt",
                fontsize=9,
            )
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("TCIR Preprocessed Samples (Normalised)", fontsize=14, y=1.01)
    plt.tight_layout()

    viz_path = metadata_dir / "sample_visualization.png"
    fig.savefig(viz_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualization: {viz_path}")

except ImportError:
    print("matplotlib not available, skipping visualization.")
except Exception as e:
    print(f"Visualization failed (non-critical): {e}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║  STEP 8 — Final summary                                            ║
# ╚══════════════════════════════════════════════════════════════════════╝

separator("FINAL SUMMARY")

print(f"""
FILES GENERATED:
  {norm_path}
  {splits_path}
  {config_snap_path}
  {metadata_dir / 'sample_visualization.png'} (if matplotlib available)

DATASET:
  Total raw samples:       {len(meta_raw)}
  Rejected samples:        {len(rejected)}
  Valid samples:            {len(meta_clean)}
  Unique storms:           {meta_clean['ID'].nunique()}

SPLITS (storm-wise, seed={seed}):
  Train:  {len(splits['train']):>5d} samples  |  {meta_clean.loc[splits['train'], 'ID'].nunique()} storms
  Val:    {len(splits['val']):>5d} samples  |  {meta_clean.loc[splits['val'], 'ID'].nunique()} storms
  Test:   {len(splits['test']):>5d} samples  |  {meta_clean.loc[splits['test'], 'ID'].nunique()} storms

STORM-ID LEAKAGE: ZERO (verified)

INPUT TENSOR:
  Shape:  ({len(channels)}, 201, 201)
  Dtype:  float32
  Channels: {channel_label}

NORMALIZATION:
  Method: per-channel z-score (mean/std from training split only)
  NaN handling: replaced with 0.0 after normalization

PMW STRATEGY:
  Currently EXCLUDED (historical baseline)
  VIS channel has substantial nighttime missingness; PMW is excluded from historical models
  PMW is reserved for a later research phase

READY FOR: EfficientNet-B0 training stage
""")

print("=" * 70)
print("  TCIR PREPROCESSING COMPLETE")
print("=" * 70)
