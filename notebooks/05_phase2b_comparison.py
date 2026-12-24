"""
notebooks/05_phase2b_comparison.py
======================================
Model comparison training for Vmax (max sustained wind speed
in knots) using the TCIR satellite imagery pipeline.

Run as:
    python notebooks/05_phase2b_comparison.py --model resnet50
    python notebooks/05_phase2b_comparison.py --model mobilenetv2

This is a standalone .py script (not a Jupyter notebook) to avoid kernel
stability issues during long training runs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — plots saved to disk
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# 0. Project root + imports
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.config import load_config
from src.data.tcir_dataset import TCIRDataset
from src.models.classifier import (
    create_efficientnet_b0_regressor,
    create_resnet50_regressor,
    create_mobilenet_v2_regressor,
    vmax_to_category,
)

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 2B Model Comparison")
    parser.add_argument("--model", type=str, required=True, choices=["resnet50", "mobilenetv2"], help="Model backbone to train")
    return parser.parse_args()

args = parse_args()
model_name = args.model


def separator(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f" {title}")
    print(f"{'=' * 70}")


class _Tee:
    """Mirror stdout to a log file while preserving console output."""
    def __init__(self, filepath: Path):
        self._file = open(filepath, "a", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._file.write(data)
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()
        sys.stdout = self._stdout


# ═══════════════════════════════════════════════════════════════════════════
# a.  LOAD CONFIG + SET SEEDS
# ═══════════════════════════════════════════════════════════════════════════
separator("a. CONFIG + REPRODUCIBILITY")

cfg = load_config()
training_cfg = cfg.training

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

print(f"Random seed           : {SEED}")
print(f"Project root          : {PROJECT_ROOT}")
print(f"Data mode (config)    : {cfg.data_mode}")
print(f"Training config       : {training_cfg}")

# ---- Experiment directory (phase2_comparison) ----
experiment_dir = PROJECT_ROOT / "models" / "phase2_comparison" / model_name
experiment_dir.mkdir(parents=True, exist_ok=True)
eval_save_dir = experiment_dir / "evaluation"
eval_save_dir.mkdir(parents=True, exist_ok=True)

# Save config snapshot (frozen copy of config at training time)
config_snapshot_path = experiment_dir / "config_snapshot.yaml"
with open(config_snapshot_path, "w", encoding="utf-8") as _f:
    yaml.dump(cfg.raw, _f, default_flow_style=False, sort_keys=False)
print(f"Experiment dir        : {experiment_dir}")
print(f"Config snapshot       : {config_snapshot_path}")

# Start training log (mirrors all stdout to file)
training_log_path = experiment_dir / "training_log.txt"
_tee = _Tee(training_log_path)
print(f"Training log          : {training_log_path}")

# ═══════════════════════════════════════════════════════════════════════════
# b.  CUDA CHECK
# ═══════════════════════════════════════════════════════════════════════════
separator("b. CUDA AVAILABILITY")

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available.  This training script requires a GPU.\n"
        "If running on Colab, go to Runtime -> Change runtime type -> GPU."
    )

device = torch.device("cuda")
print(f"Device                : {device}")
print(f"GPU name              : {torch.cuda.get_device_name(0)}")
print(f"GPU memory            : {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"PyTorch version       : {torch.__version__}")
print(f"CUDA version          : {torch.version.cuda}")

# ═══════════════════════════════════════════════════════════════════════════
# c.  VERIFY DRIVE DATASETS  (hard-fail if any file is missing)
# ═══════════════════════════════════════════════════════════════════════════
separator("c. VERIFY DRIVE DATASETS")

# Data is read directly from Google Drive — no local copy.
# data_mode must be 'drive' so TCIRDataset uses drive_root paths.
cfg.data_mode = "drive"
print(f"[config] data_mode = '{cfg.data_mode}' — reading HDF5 files directly from Drive.")
print(f"[config] drive_root = {cfg.drive_root}")

missing_drive = []
print("\nTCIR files on Drive:")
for label, path in cfg.drive_tcir_paths().items():
    if path.exists():
        size_gb = path.stat().st_size / 1e9
        print(f"  ✓ {label:20s} {path.name:35s} {size_gb:7.2f} GB")
    else:
        print(f"  ✗ {label:20s} NOT FOUND at {path}")
        missing_drive.append((label, path))

ibtracs_drive = cfg.drive_ibtracs_path()
if ibtracs_drive.exists():
    size_mb = ibtracs_drive.stat().st_size / 1e6
    print(f"  ✓ {'ibtracs':20s} {ibtracs_drive.name:35s} {size_mb:7.2f} MB")
else:
    print(f"  ✗ IBTrACS NOT FOUND at {ibtracs_drive}")
    missing_drive.append(("ibtracs", ibtracs_drive))

if missing_drive:
    raise FileNotFoundError(
        f"HARD FAIL: {len(missing_drive)} file(s) missing from Drive — "
        f"training CANNOT proceed.\n"
        f"Missing: {[(l, str(p)) for l, p in missing_drive]}\n"
        "Check config.yaml paths.drive_root and verify the files exist on Google Drive."
    )

print("\n[drive] All required dataset files verified on Drive. ✓")

# ═══════════════════════════════════════════════════════════════════════════
# d.  BUILD DATASETS + DATALOADERS
# ═══════════════════════════════════════════════════════════════════════════
separator("d. DATASET + DATALOADER CONSTRUCTION")

batch_size = int(training_cfg["batch_size"])

train_ds = TCIRDataset(split="train")
val_ds   = TCIRDataset(split="val")
test_ds  = TCIRDataset(split="test")

# ---------------------------------------------------------------------------
# HDF5 multi-worker safety audit (DO NOT CHANGE without re-auditing):
#
#   TCIRDataset.__init__ initialises self._h5_handles = {} — an EMPTY dict.
#   No HDF5 file is opened at construction time.
#
#   h5py.File() is called ONLY inside _get_h5_handle(), which is called from
#   __getitem__(). PyTorch DataLoader forks BEFORE any __getitem__ call, so
#   every worker starts with _h5_handles = {} and opens its own independent
#   file handles on first use in that process.
#
#   Result: zero cross-process handle sharing. ✓ SAFE for num_workers > 0.
#
#   persistent_workers=True: keeps workers alive across epochs. Handles stay
#   open within each worker — eliminates per-epoch h5py open/close overhead.
#   No new sharing is introduced. ✓ SAFE.
#
#   prefetch_factor=2: each worker queues 2 batches ahead. Since each worker
#   reads independently via its own handle, no contention. ✓ SAFE.
#
#   num_workers=4: Colab provides ~2 vCPUs. 4 workers saturate the available
#   CPU threads for Drive FUSE reads without causing OS-level contention.
#   Setting higher (e.g. 8) would be SLOWER due to CPU scheduling overhead.
#
#   pin_memory=True: enables async CPU→GPU transfer (requires CUDA). ✓ SAFE.
# ---------------------------------------------------------------------------
_NUM_WORKERS = 4   # matches Colab vCPU count — do NOT blindly increase
_PREFETCH    = 2   # PyTorch default; safe with lazy-handle HDF5 dataset

_LOADER_KWARGS = dict(
    num_workers=_NUM_WORKERS,
    pin_memory=True,
    drop_last=False,
    prefetch_factor=_PREFETCH,
    persistent_workers=True,
)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **_LOADER_KWARGS)
val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **_LOADER_KWARGS)
test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, **_LOADER_KWARGS)

print(f"Train split   : {len(train_ds):>7,} frames  |  {len(train_loader):>5} batches")
print(f"Val split     : {len(val_ds):>7,} frames  |  {len(val_loader):>5} batches")
print(f"Test split    : {len(test_ds):>7,} frames  |  {len(test_loader):>5} batches")
print(f"Batch size    : {batch_size}")
print(f"num_workers   : {_NUM_WORKERS}  (safe — h5py handles opened post-fork per worker)")
print(f"prefetch      : {_PREFETCH}   (safe — independent reads per worker)")
print(f"persistent_wk : True  (safe — handles stay open within each worker across epochs)")

# ---------------------------------------------------------------------------
# DataLoader smoke test — runs BEFORE training starts.
# Verifies: shapes, dtypes, finite values, CUDA transfer.
# Checks 3 batches from the train loader and 1 each from val/test.
# Hard-fails on any shape mismatch, NaN/Inf, or CUDA transfer error.
# ---------------------------------------------------------------------------
separator("d2. DATALOADER SMOKE TEST")

_EXPECTED_IMG_SHAPE = (batch_size, 3, 201, 201)
_smoke_errors = []

print("Checking 3 train batches...")
_train_iter = iter(train_loader)
for _smoke_i in range(3):
    _imgs, _tgts = next(_train_iter)
    _shape_ok  = tuple(_imgs.shape) == _EXPECTED_IMG_SHAPE
    _finite_ok = torch.isfinite(_imgs).all().item() and torch.isfinite(_tgts).all().item()
    _dtype_ok  = _imgs.dtype == torch.float32 and _tgts.dtype == torch.float32

    # CUDA transfer test
    try:
        _imgs_gpu = _imgs.to(device, non_blocking=True)
        _tgts_gpu = _tgts.to(device, non_blocking=True)
        torch.cuda.synchronize()
        _cuda_ok = True
    except Exception as _e:
        _cuda_ok = False
        _smoke_errors.append(f"CUDA transfer failed on train batch {_smoke_i}: {_e}")

    _status = "✓" if (_shape_ok and _finite_ok and _dtype_ok and _cuda_ok) else "✗"
    print(f"  [{_status}] batch {_smoke_i}: shape={tuple(_imgs.shape)} "
          f"dtype={_imgs.dtype} finite={_finite_ok} "
          f"tgt_range=[{_tgts.min().item():.1f},{_tgts.max().item():.1f}] "
          f"cuda={'✓' if _cuda_ok else '✗'}")

    if not _shape_ok:
        _smoke_errors.append(
            f"Train batch {_smoke_i}: expected image shape {_EXPECTED_IMG_SHAPE}, "
            f"got {tuple(_imgs.shape)}"
        )
    if not _finite_ok:
        _smoke_errors.append(f"Train batch {_smoke_i}: non-finite values detected")
    if not _dtype_ok:
        _smoke_errors.append(f"Train batch {_smoke_i}: unexpected dtype (img={_imgs.dtype} tgt={_tgts.dtype})")

del _train_iter

print("\nChecking 1 val batch and 1 test batch...")
for _split_name, _loader in [("val", val_loader), ("test", test_loader)]:
    _imgs, _tgts = next(iter(_loader))
    # Last batch may be smaller — only check C×H×W
    _chw_ok = tuple(_imgs.shape[1:]) == (3, 201, 201)
    _finite_ok = torch.isfinite(_imgs).all().item() and torch.isfinite(_tgts).all().item()
    _status = "✓" if (_chw_ok and _finite_ok) else "✗"
    print(f"  [{_status}] {_split_name}: shape={tuple(_imgs.shape)} "
          f"finite={_finite_ok} tgt_range=[{_tgts.min().item():.1f},{_tgts.max().item():.1f}]")
    if not _chw_ok:
        _smoke_errors.append(f"{_split_name}: unexpected CHW shape {tuple(_imgs.shape[1:])}")
    if not _finite_ok:
        _smoke_errors.append(f"{_split_name}: non-finite values detected")

if _smoke_errors:
    raise RuntimeError(
        f"DataLoader smoke test FAILED with {len(_smoke_errors)} error(s):\n"
        + "\n".join(f"  - {e}" for e in _smoke_errors)
        + "\n\nFix the errors above before training."
    )

print("\n✓ All smoke test checks passed — DataLoader is safe to use for training.")

# ═══════════════════════════════════════════════════════════════════════════
# e.  BUILD MODEL
# ═══════════════════════════════════════════════════════════════════════════
separator("e. MODEL CONSTRUCTION")

if model_name == "resnet50":
    model = create_resnet50_regressor(pretrained=True).to(device)
elif model_name == "mobilenetv2":
    model = create_mobilenet_v2_regressor(pretrained=True).to(device)
else:
    raise ValueError(f"Unknown model {model_name}")
total_params     = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total parameters      : {total_params:>12,}")
print(f"Trainable parameters  : {trainable_params:>12,}")

# ═══════════════════════════════════════════════════════════════════════════
# f.  OPTIMIZER + SCHEDULER  (constructed BEFORE checkpoint resume)
# ═══════════════════════════════════════════════════════════════════════════
separator("f. OPTIMIZER + SCHEDULER")

lr           = float(training_cfg["learning_rate"])
weight_decay = float(training_cfg["weight_decay"])
max_epochs   = int(training_cfg["epochs"])
patience     = int(training_cfg["patience"])

optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2,
)

print(f"Optimizer  : Adam (lr={lr}, weight_decay={weight_decay})")
print(f"Scheduler  : ReduceLROnPlateau (factor=0.5, patience=2)")
print(f"Max epochs : {max_epochs}")
print(f"ES patience: {patience}")

# ═══════════════════════════════════════════════════════════════════════════
# g.  CHECKPOINT / RESUME LOGIC
# ═══════════════════════════════════════════════════════════════════════════
separator("g. CHECKPOINT / RESUME")

checkpoint_path   = experiment_dir / "checkpoint.pth"
best_weights_path = experiment_dir / f"{model_name}_best.pth"

start_epoch       = 0
best_val_mae      = float("inf")
patience_counter  = 0
resumed_from_ckpt = False
resumed_epoch     = None

if checkpoint_path.exists():
    print(f"[checkpoint] Found existing checkpoint at {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch      = ckpt["epoch"] + 1  # resume from NEXT epoch
    best_val_mae     = ckpt["best_val_mae"]
    patience_counter = ckpt["patience_counter"]
    resumed_from_ckpt = True
    resumed_epoch     = ckpt["epoch"]
    print(f"[checkpoint] Resuming from epoch {start_epoch} "
          f"(best_val_mae={best_val_mae:.4f}, patience_counter={patience_counter})")
else:
    print(f"[checkpoint] No checkpoint found — starting fresh from epoch 0.")

print(f"[paths] Experiment dir: {experiment_dir}")
print(f"[paths] Checkpoint    : {checkpoint_path}")
print(f"[paths] Best weights  : {best_weights_path}")
print(f"[paths] Eval plots    : {eval_save_dir}")

# ═══════════════════════════════════════════════════════════════════════════
# h.  TRAINING LOOP
# ═══════════════════════════════════════════════════════════════════════════
separator("h. TRAINING LOOP")

criterion = nn.SmoothL1Loss()
early_stopped = False
final_epoch = start_epoch  # track the last completed epoch

for epoch in range(start_epoch, max_epochs):
    final_epoch = epoch
    t_epoch = time.time()

    # --- Train ---
    model.train()
    train_loss_sum = 0.0
    train_mae_sum  = 0.0
    train_n        = 0

    for images, targets in train_loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        preds = model(images).squeeze(1)  # (B,)
        loss = criterion(preds, targets)

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"NaN/Inf loss detected at epoch {epoch} during TRAINING.  "
                f"Stopping immediately.  Batch targets range: "
                f"[{targets.min().item():.2f}, {targets.max().item():.2f}], "
                f"preds range: [{preds.min().item():.2f}, {preds.max().item():.2f}]"
            )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = targets.size(0)
        train_loss_sum += loss.item() * bs
        train_mae_sum  += (preds - targets).abs().sum().item()
        train_n        += bs

    train_loss = train_loss_sum / train_n
    train_mae  = train_mae_sum / train_n

    # --- Validate ---
    model.eval()
    val_loss_sum = 0.0
    val_mae_sum  = 0.0
    val_n        = 0

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            preds = model(images).squeeze(1)
            loss = criterion(preds, targets)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"NaN/Inf loss detected at epoch {epoch} during VALIDATION."
                )

            bs = targets.size(0)
            val_loss_sum += loss.item() * bs
            val_mae_sum  += (preds - targets).abs().sum().item()
            val_n        += bs

    val_loss = val_loss_sum / val_n
    val_mae  = val_mae_sum / val_n

    # --- LR scheduler step ---
    old_lr = optimizer.param_groups[0]["lr"]
    scheduler.step(val_mae)
    current_lr = optimizer.param_groups[0]["lr"]
    if current_lr != old_lr:
        print(f"Epoch {epoch + 1:05d}: reducing learning rate of group 0 to {current_lr:.4e}.")

    elapsed = time.time() - t_epoch
    print(f"[Epoch {epoch + 1:>2}/{max_epochs}] "
          f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
          f"train_mae={train_mae:.2f}  val_mae={val_mae:.2f}  "
          f"lr={current_lr:.2e}  ({elapsed:.1f}s)")

    # --- Save FULL checkpoint every epoch ---
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_mae": best_val_mae,
        "patience_counter": patience_counter,
    }, checkpoint_path)

    # --- Best-weights logic ---
    if val_mae < best_val_mae:
        best_val_mae = val_mae
        patience_counter = 0
        torch.save(model.state_dict(), best_weights_path)
        print(f"  ↳ New best val MAE = {best_val_mae:.4f} — saved weights to {best_weights_path}")
        # Also update the checkpoint's best_val_mae
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_mae": best_val_mae,
            "patience_counter": patience_counter,
        }, checkpoint_path)
    else:
        patience_counter += 1
        print(f"  ↳ No improvement (patience {patience_counter}/{patience})")
        # Update checkpoint with incremented patience counter
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_mae": best_val_mae,
            "patience_counter": patience_counter,
        }, checkpoint_path)
        if patience_counter >= patience:
            print(f"\n  *** Early stopping triggered at epoch {epoch + 1} ***")
            early_stopped = True
            break

print(f"\nTraining finished.  Best val MAE: {best_val_mae:.4f}")
if early_stopped:
    print(f"Early stopping after epoch {final_epoch + 1} (patience={patience}).")
else:
    print(f"Completed all {max_epochs} epochs.")

# ═══════════════════════════════════════════════════════════════════════════
# i.  TEST-SET EVALUATION  (load best weights, NOT the checkpoint)
# ═══════════════════════════════════════════════════════════════════════════
separator("i. TEST-SET EVALUATION")

if not best_weights_path.exists():
    raise FileNotFoundError(
        f"Best weights not found at {best_weights_path} — "
        f"this means no epoch improved over the initial best_val_mae. "
        f"Something is wrong with training."
    )

model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
model.eval()
print(f"Loaded best weights from {best_weights_path}")

all_preds   = []
all_targets = []

with torch.no_grad():
    for images, targets in test_loader:
        images = images.to(device, non_blocking=True)
        preds = model(images).squeeze(1)
        all_preds.append(preds.cpu())
        all_targets.append(targets)

all_preds   = torch.cat(all_preds).numpy()
all_targets = torch.cat(all_targets).numpy()

errors = all_preds - all_targets
test_mae  = float(np.mean(np.abs(errors)))
test_rmse = float(np.sqrt(np.mean(errors ** 2)))

print(f"\nTest samples : {len(all_targets)}")
print(f"Test MAE     : {test_mae:.4f} knots")
print(f"Test RMSE    : {test_rmse:.4f} knots")
print(f"Predictions  : min={all_preds.min():.2f}, max={all_preds.max():.2f}")
print(f"Actuals      : min={all_targets.min():.2f}, max={all_targets.max():.2f}")

# ═══════════════════════════════════════════════════════════════════════════
# j.  EVALUATION PLOTS
# ═══════════════════════════════════════════════════════════════════════════
separator("j. EVALUATION PLOTS")

# --- Scatter plot: predicted vs actual ---
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(all_targets, all_preds, alpha=0.3, s=8, c="#1f77b4", edgecolors="none")
vmin = min(all_targets.min(), all_preds.min()) - 5
vmax = max(all_targets.max(), all_preds.max()) + 5
ax.plot([vmin, vmax], [vmin, vmax], "--", color="red", linewidth=1.5, label="y = x")
ax.set_xlabel("Actual Vmax (knots)", fontsize=12)
ax.set_ylabel("Predicted Vmax (knots)", fontsize=12)
ax.set_title(f"{model_name.capitalize()} — Predicted vs Actual Vmax\n"
             f"Test MAE={test_mae:.2f} kt, RMSE={test_rmse:.2f} kt", fontsize=13)
ax.legend(fontsize=11)
ax.set_xlim(vmin, vmax)
ax.set_ylim(vmin, vmax)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
scatter_path = eval_save_dir / "scatter_plot.png"
fig.tight_layout()
fig.savefig(scatter_path, dpi=150)
plt.close(fig)
print(f"Saved scatter plot → {scatter_path}")

# --- Error distribution histogram ---
fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(errors, bins=60, color="#2ca02c", edgecolor="black", alpha=0.75)
ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
ax.set_xlabel("Prediction Error (knots)", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.set_title(f"{model_name.capitalize()} — Prediction Error Distribution\n"
             f"Mean error={errors.mean():.2f}, Std={errors.std():.2f}", fontsize=13)
ax.grid(True, alpha=0.3)
error_dist_path = eval_save_dir / "error_dist.png"
fig.tight_layout()
fig.savefig(error_dist_path, dpi=150)
plt.close(fig)
print(f"Saved error histogram → {error_dist_path}")

# ═══════════════════════════════════════════════════════════════════════════
# k.  SAMPLE PREDICTIONS WITH IMD CATEGORY
# ═══════════════════════════════════════════════════════════════════════════
separator("k. SAMPLE PREDICTIONS (with IMD category)")

rng = np.random.default_rng(SEED)
sample_indices = rng.choice(len(all_targets), size=min(5, len(all_targets)), replace=False)

print(f"{'Idx':>5}  {'Actual':>8}  {'Predicted':>9}  {'Error':>7}  {'Actual Category':<40}  {'Predicted Category':<40}")
print("-" * 155)
for idx in sample_indices:
    actual = float(all_targets[idx])
    predicted = float(all_preds[idx])
    error = predicted - actual
    cat_actual = vmax_to_category(actual)
    cat_predicted = vmax_to_category(predicted)
    match = "✓" if cat_actual == cat_predicted else "✗"
    print(f"{idx:>5}  {actual:>8.2f}  {predicted:>9.2f}  {error:>+7.2f}  {cat_actual:<40}  {cat_predicted:<40}  {match}")

# ═══════════════════════════════════════════════════════════════════════════
# k2. SAVE TEST METRICS JSON
# ═══════════════════════════════════════════════════════════════════════════
separator("k2. SAVE TEST METRICS")

test_metrics = {
    "model": model_name,
    "phase": "phase2_comparison",
    "test_samples": int(len(all_targets)),
    "test_mae": round(test_mae, 4),
    "test_rmse": round(test_rmse, 4),
    "pred_min": round(float(all_preds.min()), 2),
    "pred_max": round(float(all_preds.max()), 2),
    "actual_min": round(float(all_targets.min()), 2),
    "actual_max": round(float(all_targets.max()), 2),
    "mean_error": round(float(errors.mean()), 4),
    "std_error": round(float(errors.std()), 4),
    "best_val_mae": round(best_val_mae, 4),
    "total_params": total_params,
    "trainable_params": trainable_params,
    "epochs_trained": final_epoch + 1,
    "early_stopped": early_stopped,
    "resumed_from_checkpoint": resumed_from_ckpt,
    "seed": SEED,
    "learning_rate": lr,
    "weight_decay": weight_decay,
    "batch_size": batch_size,
    "loss_function": "SmoothL1Loss",
    "optimizer": "Adam",
    "scheduler": "ReduceLROnPlateau",
    "checkpoint_path": str(checkpoint_path),
    "best_weights_path": str(best_weights_path),
    "scatter_plot_path": str(scatter_path),
    "error_dist_path": str(error_dist_path),
}

test_metrics_path = experiment_dir / "test_metrics.json"
with open(test_metrics_path, "w", encoding="utf-8") as f:
    json.dump(test_metrics, f, indent=2)
print(f"Saved test metrics → {test_metrics_path}")

# ═══════════════════════════════════════════════════════════════════════════
# l.  FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
separator("l. FINAL SUMMARY")

print(f"""
PHASE          : Phase 2B — Model Comparison
STATUS         : COMPLETED
WHAT WAS RUN   : notebooks/05_phase2b_comparison.py
MODEL          : {model_name} (pretrained=True, regression)
DATA           : TCIR satellite imagery (IR1, WV, VIS — 3ch × 201×201)
TRAIN SAMPLES  : {len(train_ds):,}
VAL SAMPLES    : {len(val_ds):,}
TEST SAMPLES   : {len(test_ds):,}
BEST VAL METRIC: {best_val_mae:.4f} knots (MAE)
FINAL TEST MAE : {test_mae:.4f} knots
FINAL TEST RMSE: {test_rmse:.4f} knots
CHECKPOINT     : {checkpoint_path}
BEST MODEL     : {best_weights_path}
PLOTS          : {scatter_path}, {error_dist_path}
METRICS JSON   : {test_metrics_path}
CONFIG SNAPSHOT: {config_snapshot_path}
TRAINING LOG   : {training_log_path}
WARNINGS       : {'Early stopping triggered at epoch ' + str(final_epoch + 1) if early_stopped else 'None'}
ANOMALIES      : None detected
NEXT STEP      : Phase 2B — Model Comparison (ResNet50, MobileNetV2)
""")

# Close the training log tee
_tee.close()
