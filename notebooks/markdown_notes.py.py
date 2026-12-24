raise SystemExit("Archived notebook export. Use the corresponding .ipynb with its documented environment.")
# %% [markdown]
# # CYCLOVUE — Data Pipeline Setup (Phase 0, final step before training)
# 
# Runs everything needed between "datasets are on Drive" and "ready to train":
# 
# 1. Mount Google Drive and verify all raw datasets exist (**no local copy**)
# 2. Build a unified (virtual) index across all 3 TCIR files, deduped, split by year
# 3. Compute per-channel normalization stats from a train-split sample
# 4. Build the `TCIRDataset` / `DataLoader` and run a full smoke test
# 5. IMD intensity category sanity check
# 6. Print a final GO/NO-GO readiness summary
# 
# **Using Google Drive directly — no local dataset copy.**
# 
# **Still does NOT build or train the EfficientNet-B0 model** — that's the next notebook, only after this one shows GO.

# %% [markdown]
# ## 0. Setup — Mount Drive, attach CYCLOVUE project code

# %%
import sys, os, importlib
from pathlib import Path


try:
    from google.colab import drive
    IN_COLAB = True
    drive.mount('/content/drive')
    PROJECT_ROOT = "/content/drive/MyDrive/CYCLOVUE"
except ImportError:
    IN_COLAB = False
    current_dir = Path(os.getcwd())
    if (current_dir / "src").exists():
        PROJECT_ROOT = str(current_dir)
    elif (current_dir.parent / "src").exists():
        PROJECT_ROOT = str(current_dir.parent)
    else:
        PROJECT_ROOT = str(current_dir)

# Clear any stale cached imports
for mod_name in list(sys.modules):
    if mod_name.startswith('src'):
        del sys.modules[mod_name]

sys.path = [p for p in sys.path if p != PROJECT_ROOT]
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
importlib.invalidate_caches()

print("Working directory:", os.getcwd())
print("Project files:", os.listdir(PROJECT_ROOT)[:20])
print("src exists:", os.path.isdir(os.path.join(PROJECT_ROOT, "src")))


# %%
# Archived notebook shell command: !pip install -q pyyaml h5py tables pandas numpy torch

# %%
from src.config import load_config

cfg = load_config()

print("✅ Config loaded successfully!")
print("Data mode   :", cfg.data_mode)
print("Drive root  :", cfg.drive_root)
print("Local root  :", cfg.local_root)
print("Active paths:")
for label, p in cfg.active_tcir_paths().items():
    print(f"   {label}: {p}")

# %% [markdown]
# ## 1. Verify Drive datasets — NO local copy
# 
# **Using Google Drive directly — no local dataset copy.**
# 
# HDF5 files are read lazily from the mounted Drive path. This avoids the
# `OSError: [Errno 28] No space left on device` that occurred when copying
# ~45 GB of data to the Colab ephemeral disk.

# %%
import os

print("DATA MODE:", cfg.data_mode)
print()

active_paths = cfg.active_tcir_paths()
all_ok = True

print("TCIR files:")
print("=" * 60)
for label, path in active_paths.items():
    exists = path.exists()
    if exists:
        size_gb = os.path.getsize(path) / (1024**3)
        print(f"  ✅ {label:20s} {path.name:30s} {size_gb:8.2f} GB")
    else:
        print(f"  ❌ {label:20s} NOT FOUND at {path}")
        all_ok = False

# IBTrACS
ibtracs = cfg.active_ibtracs_path()
print()
if ibtracs.exists():
    size_mb = os.path.getsize(ibtracs) / (1024**2)
    print(f"  ✅ ibtracs           {ibtracs.name:30s} {size_mb:8.2f} MB")
else:
    print(f"  ❌ IBTrACS NOT FOUND at {ibtracs}")
    all_ok = False

print()
if all_ok:
    print("✅ All required datasets are available on Drive.")
    print("   No local copy needed — reading directly from Drive.")
else:
    print("❌ Some files are MISSING. Check paths in config.yaml.")

# %% [markdown]
# ## 2. Build the merged TCIR index
# 
# Reads `info` from all 3 `.h5` files (directly from Drive), auto-discovers the ID/time/Vmax columns
# from actual values (not assumed names), dedupes the TCIR-ALL_2017 vs. big-file
# overlap, and assigns each frame to train/val/test by year (2003-14 / 2015-16 / 2017).

# %%
import inspect
import src.data.tcir_merge as tm
from src.config import load_config

cfg = load_config()

print("Data mode:", cfg.data_mode)
print("Drive mode paths:")
for label, path in cfg.active_tcir_paths().items():
    print(f"  {label}: {path}")

source = inspect.getsource(tm.build_merged_index)

print("\n--- tcir_merge check ---")
print("active_tcir_paths:", "active_tcir_paths" in source)
print("local_tcir_paths:", "local_tcir_paths" in source)

# %%
import inspect
import src.data.tcir_merge as tm

print("tcir_merge file:")
print(tm.__file__)

print("\nChecking path logic:")
source = inspect.getsource(tm.build_merged_index)

if "active_tcir_paths" in source:
    print("✅ active_tcir_paths() is present")
else:
    print("❌ active_tcir_paths() NOT found")

if "local_tcir_paths" in source:
    print("⚠️ local_tcir_paths() is still present")

print("\nRelevant lines:")
for line in source.splitlines():
    if "tcir_paths" in line or "not found" in line:
        print(line)

# %%
from src.data.tcir_merge import build_merged_index

merged_index = build_merged_index()
merged_index.head()

# %% [markdown]
# ## 3. Compute normalization stats
# 
# Per-channel mean/std from a sample of the train split (config: `normalization.sample_size`,
# default 2000 frames) — not the full ~40k train frames.

# %%
from src.data.normalization import compute_normalization_stats

stats = compute_normalization_stats()

# %% [markdown]
# ## 4. Build Datasets + DataLoaders, run smoke test

# %%
import torch
from torch.utils.data import DataLoader

from src.data.tcir_dataset import TCIRDataset
from src.config import load_config

cfg = load_config()
batch_size = cfg.training.get("batch_size", 32)

datasets = {split: TCIRDataset(split=split) for split in ("train", "val", "test")}
loaders = {
    split: DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=2)
    for split, ds in datasets.items()
}

for split, ds in datasets.items():
    print(f"{split}: {len(ds)} samples")

# %%
smoke_results = {}
for split, loader in loaders.items():
    images, targets = next(iter(loader))
    finite_images = torch.isfinite(images).all().item()
    finite_targets = torch.isfinite(targets).all().item()
    smoke_results[split] = {
        "batch_shape": tuple(images.shape),
        "dtype": str(images.dtype),
        "finite_images": finite_images,
        "finite_targets": finite_targets,
        "target_range": (targets.min().item(), targets.max().item()),
    }
    print(f"[{split}] shape={smoke_results[split]['batch_shape']} dtype={smoke_results[split]['dtype']} "
          f"finite_images={finite_images} finite_targets={finite_targets} "
          f"target_range={smoke_results[split]['target_range']}")

# %% [markdown]
# ## 5. IMD intensity category sanity check
# 
# Quick check that the label mapping (used for reporting, not the regression target itself)
# covers the actual Vmax range seen in the data.

# %%
from src.models.classifier import vmax_to_category
import pandas as pd

for split in ("train", "val", "test"):
    vmax_vals = merged_index[merged_index["split"] == split]["Vmax"].dropna()
    if len(vmax_vals):
        sample_vals = vmax_vals.sample(min(5, len(vmax_vals)), random_state=0)
        print(f"[{split}] Vmax range: [{vmax_vals.min():.1f}, {vmax_vals.max():.1f}] kt")
        for v in sample_vals:
            print(f"    {v:.1f} kt -> {vmax_to_category(v)}")

# %% [markdown]
# ## 6. Final GO/NO-GO readiness summary

# %%
print("=" * 70)
print("CYCLOVUE — Data Pipeline Readiness Summary")
print("=" * 70)

print(f"\nData mode: {cfg.data_mode} (reading HDF5 directly from {'Drive' if cfg.data_mode == 'drive' else 'local disk'})")

issues = []

for split in ("train", "val", "test"):
    n = len(datasets[split])
    print(f"{split:>5} split: {n} frames")
    if n == 0:
        issues.append(f"{split} split is EMPTY")

for split, r in smoke_results.items():
    expected_channels = len(cfg.selected_channels)
    if r["batch_shape"][1:] != (expected_channels, 201, 201):
        issues.append(f"{split} batch shape unexpected: {r['batch_shape']}")
    if not r["finite_images"]:
        issues.append(f"{split} batch has non-finite image values")
    if not r["finite_targets"]:
        issues.append(f"{split} batch has non-finite targets")

print(f"\nSelected channels: {cfg.selected_channels} -> "
      f"{[cfg.channel_names[c] for c in cfg.selected_channels]}")
print(f"Normalization stats: mean={stats['mean']}, std={stats['std']}")

print("\nIssues found:")
if issues:
    for i in issues:
        print(f"  - {i}")
    print("\n>>> NO-GO — resolve the issues above before training. <<<")
else:
    print("  (none)")
    print("\n>>> GO — pipeline is ready. Proceed to the training notebook. <<<")


