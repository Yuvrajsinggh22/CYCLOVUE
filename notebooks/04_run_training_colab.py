raise SystemExit("Archived notebook export. Use the corresponding .ipynb with its documented environment.")
# %% [markdown]
# # CYCLOVUE — Phase 2A: EfficientNet-B0 Training (Colab Launcher)
#
# **Instructions:**
# 1. Open this file in Google Colab
# 2. Go to **Runtime → Change runtime type → GPU** (T4 or better)
# 3. Click **Runtime → Run all**
#
# This notebook:
# - Mounts Google Drive
# - Verifies the project and datasets exist
# - Verifies CUDA GPU is available
# - Installs dependencies
# - Runs the full training script
#
# All outputs (model weights, checkpoints, metrics, plots) are saved to
# Google Drive under `CYCLOVUE/models/phase2_baseline/` — they persist
# across Colab runtime disconnects.

# %% [markdown]
# ## Step 1: Mount Google Drive

# %%
from google.colab import drive
drive.mount('/content/drive')

import os
PROJECT_ROOT = "/content/drive/MyDrive/CYCLOVUE"

if not os.path.isdir(PROJECT_ROOT):
    raise FileNotFoundError(
        f"❌ Project not found at {PROJECT_ROOT}\n"
        "Make sure the CYCLOVUE folder is in your Google Drive root.\n"
        "If it's elsewhere, update PROJECT_ROOT above."
    )
print(f"✅ Project found at {PROJECT_ROOT}")
print("Contents:", os.listdir(PROJECT_ROOT)[:15])

# %% [markdown]
# ## Step 2: Verify datasets on Drive

# %%
import sys
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from src.config import load_config
cfg = load_config()

print(f"Data mode: {cfg.data_mode}")
print(f"Drive root: {cfg.drive_root}")
print()

all_ok = True
for label, path in cfg.drive_tcir_paths().items():
    if path.exists():
        size_gb = path.stat().st_size / (1024**3)
        print(f"  ✅ {label:20s} {path.name:30s} {size_gb:8.2f} GB")
    else:
        print(f"  ❌ {label:20s} NOT FOUND at {path}")
        all_ok = False

ibtracs = cfg.drive_ibtracs_path()
if ibtracs.exists():
    size_mb = ibtracs.stat().st_size / (1024**2)
    print(f"  ✅ {'ibtracs':20s} {ibtracs.name:30s} {size_mb:8.2f} MB")
else:
    print(f"  ❌ IBTrACS NOT FOUND at {ibtracs}")
    all_ok = False

if not all_ok:
    raise FileNotFoundError(
        "❌ Some dataset files are missing from Google Drive.\n"
        "Check that TCIR HDF5 files and IBTrACS CSV are in:\n"
        f"  {cfg.drive_root}"
    )
print("\n✅ All datasets verified on Drive.")

# %% [markdown]
# ## Step 3: Verify GPU

# %%
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "❌ No GPU detected!\n"
        "Go to Runtime → Change runtime type → Hardware accelerator → GPU"
    )

print(f"✅ CUDA available")
print(f"   GPU: {torch.cuda.get_device_name(0)}")
print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"   PyTorch: {torch.__version__}")
print(f"   CUDA: {torch.version.cuda}")

# %% [markdown]
# ## Step 4: Install dependencies

# %%
# Archived notebook shell command: !pip install -q pyyaml h5py tables pandas numpy torch torchvision matplotlib

# %% [markdown]
# ## Step 5: Check for existing checkpoint (resume support)

# %%
from pathlib import Path

experiment_dir = Path(PROJECT_ROOT) / "models" / "phase2_baseline"
checkpoint_path = experiment_dir / "checkpoint.pth"
best_weights_path = experiment_dir / "efficientnet_b0_best.pth"

if checkpoint_path.exists():
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    print(f"📋 Found existing checkpoint:")
    print(f"   Epoch: {ckpt['epoch']}")
    print(f"   Best val MAE: {ckpt['best_val_mae']:.4f}")
    print(f"   Patience counter: {ckpt['patience_counter']}")
    print(f"\n   Training will RESUME from epoch {ckpt['epoch'] + 1}")
else:
    print("📋 No checkpoint found — training will start from epoch 0")

if best_weights_path.exists():
    print(f"   Best weights already exist at: {best_weights_path}")

# %% [markdown]
# ## Step 6: 🚀 RUN TRAINING
#
# This is the main training step. It will:
# - Read datasets directly from Drive (optimised DataLoader)
# - Build DataLoaders
# - Train EfficientNet-B0 for Vmax regression
# - Save checkpoints to Drive (survives runtime disconnects)
# - Evaluate on test set
# - Save plots and metrics
#
# **Expected duration: ~4-8 hours on a T4 GPU**

# %%
# Run the full training script
# Archived notebook shell command: !cd {PROJECT_ROOT} && python notebooks/04_efficientnet_training.py

# %% [markdown]
# ## Step 7: Verify outputs

# %%
print("=" * 60)
print("PHASE 2A OUTPUT VERIFICATION")
print("=" * 60)

experiment_dir = Path(PROJECT_ROOT) / "models" / "phase2_baseline"

expected_files = [
    "efficientnet_b0_best.pth",
    "checkpoint.pth",
    "config_snapshot.yaml",
    "training_log.txt",
    "test_metrics.json",
    "evaluation/scatter_plot.png",
    "evaluation/error_dist.png",
]

all_present = True
for fname in expected_files:
    fpath = experiment_dir / fname
    if fpath.exists():
        size = fpath.stat().st_size
        if size > 1e6:
            print(f"  ✅ {fname:40s} {size/1e6:.1f} MB")
        else:
            print(f"  ✅ {fname:40s} {size/1e3:.1f} KB")
    else:
        print(f"  ❌ {fname:40s} MISSING")
        all_present = False

print()
if all_present:
    print("✅ All Phase 2A outputs are present on Google Drive.")
    print("   They will persist across Colab runtime disconnects.")
else:
    print("❌ Some outputs are missing — check the training log above.")

# %%
# Print the test metrics
import json

metrics_path = experiment_dir / "test_metrics.json"
if metrics_path.exists():
    with open(metrics_path) as f:
        metrics = json.load(f)
    print("\n" + "=" * 60)
    print("FINAL TEST METRICS")
    print("=" * 60)
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")
else:
    print("❌ test_metrics.json not found — training may not have completed.")

# %% [markdown]
# ## Step 8: Display evaluation plots

# %%
from IPython.display import display, Image as IPImage

scatter = experiment_dir / "evaluation" / "scatter_plot.png"
error_hist = experiment_dir / "evaluation" / "error_dist.png"

if scatter.exists():
    print("Predicted vs Actual Vmax:")
    display(IPImage(filename=str(scatter), width=600))
else:
    print("❌ scatter_plot.png not found")

if error_hist.exists():
    print("\nPrediction Error Distribution:")
    display(IPImage(filename=str(error_hist), width=600))
else:
    print("❌ error_dist.png not found")

# %% [markdown]
# ## ✅ Phase 2A Complete
#
# **Next step:** Phase 2B — Model Comparison (ResNet50, MobileNetV2)
#
# All artifacts are saved to Google Drive at:
# ```
# CYCLOVUE/models/phase2_baseline/
# ```
