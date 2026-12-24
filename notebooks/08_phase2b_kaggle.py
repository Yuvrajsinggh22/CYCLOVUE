"""
notebooks/08_phase2b_kaggle.py
================================
Phase 2B — Model Comparison on Kaggle GPU.

Trains MobileNetV2 (and optionally ResNet50) using the EXISTING verified
CYCLOVUE pipeline.  Designed for a Kaggle Notebook with GPU accelerator.

KAGGLE SETUP (do this BEFORE running):
  1. In Kaggle, create a new Notebook.
  2. Attach your CYCLOVUE raw data as a Kaggle Dataset.
     The dataset should contain:
       - TCIR-ATLN_EPAC_WPAC.h5
       - TCIR-CPAC_IO_SH.h5
       - TCIR-ALL_2017.h5
       - ibtracs.NI.list.v04r01.csv
  3. Upload the CYCLOVUE project code as a second Dataset (or utility script).
  4. Enable GPU: Settings -> Accelerator -> GPU T4 x2 (or GPU P100).
  5. Run:  !python /kaggle/working/CYCLOVUE/notebooks/08_phase2b_kaggle.py

Data flow (DO NOT bypass or modify):
    Kaggle Dataset HDF5 (/kaggle/input/<dataset>/...)
        | existing TCIRDataset — no changes to src/data/
        | selected channels: IR1, WV, VIS  [0, 1, 2]
        | normalization stats from data/metadata/normalization_stats.json
        | NaN-safe handling + tensor conversion
        | float32 tensor [3, 201, 201]
        |
    MobileNetV2 / ResNet50 (ImageNet pretrained, regression head -> 1)
        |
    Vmax in knots
"""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader


# ═══════════════════════════════════════════════════════════════════════════
# 0. KAGGLE ENVIRONMENT DETECTION + PROJECT ROOT
# ═══════════════════════════════════════════════════════════════════════════

def detect_kaggle():
    """Return True if we're running inside a Kaggle kernel."""
    return os.path.isdir("/kaggle") and os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None

IS_KAGGLE = detect_kaggle()

# Determine project root
# On Kaggle the CYCLOVUE project code must be accessible. Typical setups:
#   a) Cloned/uploaded to /kaggle/working/CYCLOVUE/
#   b) Attached as a Kaggle Dataset at /kaggle/input/cyclovue-code/
# We search in priority order.
_CANDIDATE_ROOTS = [
    Path("/kaggle/working/CYCLOVUE"),
    Path("/kaggle/working"),
    Path("/kaggle/input/cyclovue-code/CYCLOVUE"),
    Path("/kaggle/input/cyclovue-code"),
    Path(__file__).resolve().parent.parent,  # fallback: relative to script
]

PROJECT_ROOT = None
for _root in _CANDIDATE_ROOTS:
    if (_root / "src" / "config.py").exists():
        PROJECT_ROOT = _root
        break

if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Cannot find CYCLOVUE project root.\n"
        "Ensure src/config.py exists in one of:\n"
        + "\n".join(f"  {p}" for p in _CANDIDATE_ROOTS)
    )

sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.config import load_config
from src.data.tcir_dataset import TCIRDataset
from src.models.classifier import (
    create_mobilenet_v2_regressor,
    create_resnet50_regressor,
    vmax_to_category,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1. FIND THE KAGGLE RAW DATA MOUNT
# ═══════════════════════════════════════════════════════════════════════════

REQUIRED_FILES = [
    "TCIR-ATLN_EPAC_WPAC.h5",
    "TCIR-CPAC_IO_SH.h5",
    "TCIR-ALL_2017.h5",
    "ibtracs.NI.list.v04r01.csv",
]

def find_kaggle_data_root() -> Path:
    """
    Search /kaggle/input/ for the directory containing the TCIR HDF5 files.
    Returns the first match.
    """
    input_root = Path("/kaggle/input")
    if not input_root.exists():
        raise FileNotFoundError("/kaggle/input not found — are you on Kaggle?")

    # Check each dataset directory (and one level of subdirectories)
    for ds_dir in sorted(input_root.iterdir()):
        if not ds_dir.is_dir():
            continue
        # Check top level
        if all((ds_dir / f).exists() for f in REQUIRED_FILES):
            return ds_dir
        # Check one level down (some datasets nest files in a subfolder)
        for sub in ds_dir.iterdir():
            if sub.is_dir() and all((sub / f).exists() for f in REQUIRED_FILES):
                return sub

    raise FileNotFoundError(
        f"Could not find the TCIR data files in /kaggle/input/.\n"
        f"Required: {REQUIRED_FILES}\n"
        f"Available datasets: {[d.name for d in input_root.iterdir() if d.is_dir()]}\n"
        "Please attach the correct Kaggle Dataset."
    )


# ═══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════

SEED        = 42
BATCH_SIZE  = 32      # T4/P100 have 16GB VRAM — 32 is safe
NUM_WORKERS = 2       # Kaggle provides 2 vCPUs
PREFETCH    = 2
USE_AMP     = True

MODELS_TO_TRAIN = ["mobilenetv2"]  # resnet50 added dynamically if resources allow


# ═══════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def separator(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


class _Tee:
    """Mirror stdout to a log file while preserving console output."""
    def __init__(self, filepath: Path):
        self._file = open(filepath, "w", encoding="utf-8")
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


def gpu_mem_str() -> str:
    if not torch.cuda.is_available():
        return "N/A"
    alloc    = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    total    = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"alloc={alloc:.2f}GB  reserved={reserved:.2f}GB  total={total:.2f}GB"


def check_resources_for_next_model() -> tuple[bool, str]:
    """
    Check if there are sufficient resources to train another model.
    Returns (ok: bool, reason: str).
    """
    # Check GPU
    if not torch.cuda.is_available():
        return False, "GPU no longer available"

    # Check VRAM (should be mostly free after clearing previous model)
    torch.cuda.empty_cache()
    free_vram = (torch.cuda.get_device_properties(0).total_memory
                 - torch.cuda.memory_reserved()) / 1e9
    if free_vram < 1.0:
        return False, f"Only {free_vram:.1f} GB VRAM free"

    # Check disk space (need ~500MB for weights + checkpoints)
    _, _, disk_free = shutil.disk_usage("/kaggle/working")
    disk_free_gb = disk_free / 1e9
    if disk_free_gb < 1.0:
        return False, f"Only {disk_free_gb:.1f} GB disk free"

    return True, "OK"


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING FUNCTION (shared for MobileNetV2 and ResNet50)
# ═══════════════════════════════════════════════════════════════════════════

def train_model(
    model_name: str,
    cfg,
    device: torch.device,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    train_ds,
    val_ds,
    test_ds,
) -> dict:
    """
    Full training pipeline for a single model. Returns test_metrics dict.
    """

    experiment_dir = PROJECT_ROOT / "models" / "phase2_comparison" / model_name
    eval_save_dir  = experiment_dir / "evaluation"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    eval_save_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path   = experiment_dir / "checkpoint.pth"
    best_weights_path = experiment_dir / f"{model_name}_best.pth"
    training_log_path = experiment_dir / "training_log.txt"
    config_snap_path  = experiment_dir / "config_snapshot.yaml"

    # Save config snapshot
    with open(config_snap_path, "w", encoding="utf-8") as f:
        yaml.dump(cfg.raw, f, default_flow_style=False, sort_keys=False)

    _tee = _Tee(training_log_path)

    separator(f"MODEL: {model_name.upper()}")
    print(f"Experiment dir        : {experiment_dir}")
    print(f"Config snapshot       : {config_snap_path}")
    print(f"Training log          : {training_log_path}")

    # ---- Build model ----
    separator(f"{model_name} — MODEL CONSTRUCTION")

    if model_name == "mobilenetv2":
        model = create_mobilenet_v2_regressor(pretrained=True).to(device)
    elif model_name == "resnet50":
        model = create_resnet50_regressor(pretrained=True).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters      : {total_params:>12,}")
    print(f"Trainable parameters  : {trainable_params:>12,}")
    print(f"GPU memory after build: {gpu_mem_str()}")

    # ---- Smoke test ----
    separator(f"{model_name} — SMOKE TEST")

    _smoke_errors = []
    print("Loading one training batch...")
    _t0 = time.time()
    _smoke_iter = iter(train_loader)
    _smoke_imgs, _smoke_tgts = next(_smoke_iter)
    del _smoke_iter
    print(f"  Batch loaded in       : {time.time() - _t0:.2f}s")
    print(f"  Image tensor shape    : {tuple(_smoke_imgs.shape)}  (expected [{BATCH_SIZE}, 3, 201, 201])")
    print(f"  Image dtype           : {_smoke_imgs.dtype}")
    print(f"  Target range          : [{_smoke_tgts.min().item():.1f}, {_smoke_tgts.max().item():.1f}] knots")
    print(f"  Image finite?         : {torch.isfinite(_smoke_imgs).all().item()}")

    if tuple(_smoke_imgs.shape) != (BATCH_SIZE, 3, 201, 201):
        _smoke_errors.append(f"Shape mismatch: {tuple(_smoke_imgs.shape)}")
    if _smoke_imgs.dtype != torch.float32:
        _smoke_errors.append(f"Wrong dtype: {_smoke_imgs.dtype}")
    if not torch.isfinite(_smoke_imgs).all():
        _smoke_errors.append("Non-finite image values")

    print(f"\nRunning forward + backward on GPU...")
    _sm = create_mobilenet_v2_regressor(pretrained=False).to(device) if model_name == "mobilenetv2" \
        else create_resnet50_regressor(pretrained=False).to(device)
    _sm_crit   = nn.SmoothL1Loss()
    _sm_optim  = torch.optim.Adam(_sm.parameters(), lr=1e-3)
    _sm_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    _sm.train()

    try:
        _sx = _smoke_imgs.to(device, non_blocking=True)
        _sy = _smoke_tgts.to(device, non_blocking=True)
        torch.cuda.synchronize()
        print(f"  CUDA transfer         : OK")
        print(f"  GPU memory after xfr  : {gpu_mem_str()}")

        _sm_optim.zero_grad()
        with torch.amp.autocast("cuda", enabled=USE_AMP):
            _sout  = _sm(_sx).squeeze(1)
            _sloss = _sm_crit(_sout, _sy)

        print(f"  Forward output shape  : {tuple(_sout.shape)}  (expected [{BATCH_SIZE}])")
        print(f"  Loss value            : {_sloss.item():.4f}  (finite: {torch.isfinite(_sloss).item()})")

        _sm_scaler.scale(_sloss).backward()
        _sm_scaler.step(_sm_optim)
        _sm_scaler.update()
        torch.cuda.synchronize()
        print(f"  Backward pass         : OK")
        print(f"  GPU memory after bwd  : {gpu_mem_str()}")

    except torch.cuda.OutOfMemoryError as _oom:
        _smoke_errors.append(f"CUDA OOM: {_oom}")
        print(f"  [ERROR] CUDA OOM: {_oom}")
    except Exception as _e:
        _smoke_errors.append(f"Exception: {_e}")
        print(f"  [ERROR] {_e}")
    finally:
        del _sm, _sm_optim, _sm_scaler
        torch.cuda.empty_cache()

    if _smoke_errors:
        _tee.close()
        raise RuntimeError(
            f"SMOKE TEST FAILED for {model_name}:\n"
            + "\n".join(f"  * {e}" for e in _smoke_errors)
        )

    print(f"\nSMOKE TEST PASSED — {model_name} forward/backward verified on GPU.")

    # ---- Optimizer + Scheduler + Loss ----
    separator(f"{model_name} — OPTIMIZER + SCHEDULER + LOSS")

    training_cfg = cfg.training
    lr           = float(training_cfg["learning_rate"])
    weight_decay = float(training_cfg["weight_decay"])
    max_epochs   = int(training_cfg["epochs"])
    patience     = int(training_cfg["patience"])

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2,
    )
    criterion = nn.SmoothL1Loss()
    scaler    = torch.amp.GradScaler("cuda", enabled=USE_AMP)

    print(f"Loss function         : SmoothL1Loss  (identical to Phase 2A)")
    print(f"Optimizer             : Adam  (lr={lr}, weight_decay={weight_decay})")
    print(f"Scheduler             : ReduceLROnPlateau (mode=min, factor=0.5, patience=2)")
    print(f"AMP GradScaler        : enabled={USE_AMP}")
    print(f"Max epochs            : {max_epochs}")
    print(f"Early-stop patience   : {patience}  (metric: val MAE — NOT test)")

    # ---- Checkpoint / Resume ----
    separator(f"{model_name} — CHECKPOINT / RESUME")

    start_epoch       = 0
    best_val_mae      = float("inf")
    patience_counter  = 0
    resumed_from_ckpt = False

    if checkpoint_path.exists():
        print(f"[checkpoint] Found: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if ckpt.get("model_name", model_name) == model_name:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch      = ckpt["epoch"] + 1
            best_val_mae     = ckpt["best_val_mae"]
            patience_counter = ckpt["patience_counter"]
            resumed_from_ckpt = True
            print(f"  Resuming from epoch   : {start_epoch}")
            print(f"  Best val MAE so far   : {best_val_mae:.4f}")
            print(f"  Patience counter      : {patience_counter}/{patience}")
        else:
            print(f"  [WARN] Checkpoint model mismatch — starting fresh.")
    else:
        print("[checkpoint] No checkpoint — starting from epoch 0.")

    # ---- Training Loop ----
    separator(f"{model_name} — TRAINING LOOP")

    print(f"Starting epoch {start_epoch + 1} / {max_epochs}  |  AMP: {USE_AMP}\n")

    early_stopped  = False
    final_epoch    = start_epoch
    training_start = time.time()

    for epoch in range(start_epoch, max_epochs):
        final_epoch = epoch
        t_epoch     = time.time()

        # -- Train --
        model.train()
        train_loss_sum = 0.0
        train_mae_sum  = 0.0
        train_n        = 0

        for images, targets in train_loader:
            images  = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                preds = model(images).squeeze(1)
                loss  = criterion(preds, targets)
            if not torch.isfinite(loss):
                _tee.close()
                raise RuntimeError(
                    f"NaN/Inf loss at epoch {epoch+1} TRAIN.\n"
                    f"targets: [{targets.min().item():.2f}, {targets.max().item():.2f}]\n"
                    f"preds:   [{preds.min().item():.2f}, {preds.max().item():.2f}]"
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs              = targets.size(0)
            train_loss_sum += loss.item() * bs
            train_mae_sum  += (preds.detach() - targets).abs().sum().item()
            train_n        += bs

        train_loss = train_loss_sum / train_n
        train_mae  = train_mae_sum  / train_n

        # -- Validate --
        model.eval()
        val_loss_sum = 0.0
        val_mae_sum  = 0.0
        val_n        = 0

        with torch.no_grad():
            for images, targets in val_loader:
                images  = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=USE_AMP):
                    preds = model(images).squeeze(1)
                    loss  = criterion(preds, targets)
                if not torch.isfinite(loss):
                    _tee.close()
                    raise RuntimeError(f"NaN/Inf loss at epoch {epoch+1} VAL.")
                bs            = targets.size(0)
                val_loss_sum += loss.item() * bs
                val_mae_sum  += (preds - targets).abs().sum().item()
                val_n        += bs

        val_loss = val_loss_sum / val_n
        val_mae  = val_mae_sum  / val_n

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_mae)
        current_lr = optimizer.param_groups[0]["lr"]
        if current_lr != old_lr:
            print(f"  [LR] {old_lr:.4e} -> {current_lr:.4e}")

        elapsed = time.time() - t_epoch
        print(
            f"[Epoch {epoch+1:>2}/{max_epochs}]  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"train_mae={train_mae:.2f}  val_mae={val_mae:.2f}  "
            f"lr={current_lr:.2e}  ({elapsed:.1f}s)"
        )

        # Save checkpoint after every epoch
        _ckpt_state = {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict":    scaler.state_dict(),
            "best_val_mae":         best_val_mae,
            "patience_counter":     patience_counter,
            "model_name":           model_name,
        }
        torch.save(_ckpt_state, checkpoint_path)

        if val_mae < best_val_mae:
            best_val_mae     = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), best_weights_path)
            # Update checkpoint with new best
            _ckpt_state["best_val_mae"] = best_val_mae
            _ckpt_state["patience_counter"] = 0
            torch.save(_ckpt_state, checkpoint_path)
            print(f"  >> New best val MAE = {best_val_mae:.4f} — saved weights")
        else:
            patience_counter += 1
            _ckpt_state["patience_counter"] = patience_counter
            torch.save(_ckpt_state, checkpoint_path)
            print(f"  >> No improvement  (patience {patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"\n  *** Early stopping at epoch {epoch+1} ***")
                early_stopped = True
                break

    total_training_time = time.time() - training_start
    print(f"\nTraining done.  Best val MAE: {best_val_mae:.4f}  |  "
          f"Total: {total_training_time/60:.1f} min")

    # ---- Test-set evaluation ----
    separator(f"{model_name} — TEST-SET EVALUATION (best weights)")

    if not best_weights_path.exists():
        _tee.close()
        raise FileNotFoundError(f"Best weights not found at {best_weights_path}")

    model.load_state_dict(
        torch.load(best_weights_path, map_location=device, weights_only=True)
    )
    model.eval()
    print(f"Loaded best weights from {best_weights_path}")

    all_preds   = []
    all_targets = []

    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=USE_AMP):
                preds = model(images).squeeze(1)
            all_preds.append(preds.cpu().float())
            all_targets.append(targets.float())

    all_preds   = torch.cat(all_preds).numpy()
    all_targets = torch.cat(all_targets).numpy()

    errors    = all_preds - all_targets
    test_mae  = float(np.mean(np.abs(errors)))
    test_rmse = float(np.sqrt(np.mean(errors ** 2)))

    print(f"\nTest samples          : {len(all_targets)}")
    print(f"Test MAE              : {test_mae:.4f} knots")
    print(f"Test RMSE             : {test_rmse:.4f} knots")
    print(f"Predictions  range    : [{all_preds.min():.2f}, {all_preds.max():.2f}]")
    print(f"Actuals      range    : [{all_targets.min():.2f}, {all_targets.max():.2f}]")
    print(f"Mean error (bias)     : {errors.mean():.4f} knots")
    print(f"Std of error          : {errors.std():.4f} knots")

    # ---- Evaluation plots ----
    separator(f"{model_name} — EVALUATION PLOTS")

    # Scatter plot
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(all_targets, all_preds, alpha=0.25, s=6, c="#2196F3", edgecolors="none")
    _vmin = min(all_targets.min(), all_preds.min()) - 5
    _vmax = max(all_targets.max(), all_preds.max()) + 5
    ax.plot([_vmin, _vmax], [_vmin, _vmax], "--", color="#E53935", linewidth=1.5, label="y = x")
    ax.set_xlabel("Actual Vmax (knots)", fontsize=12)
    ax.set_ylabel("Predicted Vmax (knots)", fontsize=12)
    ax.set_title(f"{model_name} — Predicted vs Actual Vmax\n"
                 f"Test MAE={test_mae:.2f} kt   RMSE={test_rmse:.2f} kt", fontsize=12)
    ax.legend(fontsize=10)
    ax.set_xlim(_vmin, _vmax)
    ax.set_ylim(_vmin, _vmax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    scatter_path = eval_save_dir / "scatter_plot.png"
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    print(f"Saved scatter plot     -> {scatter_path}")

    # Error histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errors, bins=60, color="#43A047", edgecolor="black", alpha=0.75)
    ax.axvline(0, color="#E53935", linestyle="--", linewidth=1.5, label="zero error")
    ax.axvline(errors.mean(), color="#FB8C00", linestyle="-", linewidth=1.5,
               label=f"mean={errors.mean():.2f} kt")
    ax.set_xlabel("Prediction Error (knots)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(f"{model_name} — Error Distribution\n"
                 f"Mean={errors.mean():.2f} kt   Std={errors.std():.2f} kt", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    error_dist_path = eval_save_dir / "error_dist.png"
    fig.tight_layout()
    fig.savefig(error_dist_path, dpi=150)
    plt.close(fig)
    print(f"Saved error histogram  -> {error_dist_path}")

    # ---- Sample predictions with IMD category ----
    separator(f"{model_name} — SAMPLE PREDICTIONS (IMD categories)")

    rng = np.random.default_rng(SEED)
    sample_indices = rng.choice(len(all_targets), size=min(5, len(all_targets)), replace=False)

    print(f"{'Idx':>5}  {'Actual':>8}  {'Predicted':>9}  {'Error':>7}  "
          f"{'Actual Category':<40}  {'Pred Category':<40}  Match")
    print("-" * 155)
    for idx in sample_indices:
        actual    = float(all_targets[idx])
        predicted = float(all_preds[idx])
        error     = predicted - actual
        cat_a     = vmax_to_category(actual)
        cat_p     = vmax_to_category(predicted)
        match     = "OK" if cat_a == cat_p else "WRONG"
        print(f"{idx:>5}  {actual:>8.2f}  {predicted:>9.2f}  {error:>+7.2f}  "
              f"{cat_a:<40}  {cat_p:<40}  {match}")

    # ---- Save test metrics JSON ----
    separator(f"{model_name} — SAVE TEST METRICS JSON")

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A"
    vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

    test_metrics = {
        "model":                    model_name,
        "phase":                    "phase2_comparison",
        "gpu":                      gpu_name,
        "vram_total_gb":            round(vram_gb, 3),
        "amp_enabled":              USE_AMP,
        "batch_size":               BATCH_SIZE,
        "num_workers":              NUM_WORKERS,
        "test_samples":             int(len(all_targets)),
        "test_mae":                 round(test_mae, 4),
        "test_rmse":                round(test_rmse, 4),
        "pred_min":                 round(float(all_preds.min()), 2),
        "pred_max":                 round(float(all_preds.max()), 2),
        "actual_min":               round(float(all_targets.min()), 2),
        "actual_max":               round(float(all_targets.max()), 2),
        "mean_error":               round(float(errors.mean()), 4),
        "std_error":                round(float(errors.std()), 4),
        "best_val_mae":             round(best_val_mae, 4),
        "total_params":             total_params,
        "trainable_params":         trainable_params,
        "epochs_trained":           final_epoch + 1,
        "early_stopped":            early_stopped,
        "resumed_from_checkpoint":  resumed_from_ckpt,
        "seed":                     SEED,
        "learning_rate":            lr,
        "weight_decay":             weight_decay,
        "loss_function":            "SmoothL1Loss",
        "optimizer":                "Adam",
        "scheduler":                "ReduceLROnPlateau(mode=min, factor=0.5, patience=2)",
        "train_samples":            len(train_ds),
        "val_samples":              len(val_ds),
        "training_time_minutes":    round(total_training_time / 60, 2),
        "checkpoint_path":          str(checkpoint_path),
        "best_weights_path":        str(best_weights_path),
        "scatter_plot_path":        str(scatter_path),
        "error_dist_path":          str(error_dist_path),
    }

    metrics_path = experiment_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Saved test metrics     -> {metrics_path}")

    # ---- Final summary ----
    separator(f"{model_name} — FINAL REPORT")
    print(f"""
PHASE          : Phase 2B — Model Comparison
STATUS         : COMPLETED
MODEL          : {model_name}
GPU            : {gpu_name}
DATA           : TCIR satellite imagery (IR1, WV, VIS — 3ch x 201x201)
TRAIN SAMPLES  : {len(train_ds):,}
VAL SAMPLES    : {len(val_ds):,}
TEST SAMPLES   : {len(test_ds):,}
BEST VAL MAE   : {best_val_mae:.4f} knots
FINAL TEST MAE : {test_mae:.4f} knots
FINAL TEST RMSE: {test_rmse:.4f} knots
PARAMETERS     : {total_params:,}
TRAINING TIME  : {total_training_time/60:.1f} minutes
EARLY STOPPED  : {early_stopped} {'(epoch ' + str(final_epoch+1) + ')' if early_stopped else ''}
BEST MODEL     : {best_weights_path}
CHECKPOINT     : {checkpoint_path}
PLOTS          : {scatter_path}, {error_dist_path}
METRICS JSON   : {metrics_path}
CONFIG SNAPSHOT: {config_snap_path}
TRAINING LOG   : {training_log_path}
WARNINGS       : {'Early stopping at epoch ' + str(final_epoch+1) if early_stopped else 'None'}
ANOMALIES      : None detected
""")

    _tee.close()

    # Clean up model from GPU
    del model, optimizer, scheduler, scaler
    torch.cuda.empty_cache()

    return test_metrics


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():

    # ================================================================
    # a. ENVIRONMENT + SEEDS
    # ================================================================
    separator("a. ENVIRONMENT + REPRODUCIBILITY")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    print(f"OS                    : {platform.system()} {platform.version()}")
    print(f"Python                : {sys.version.split()[0]}")
    print(f"Kaggle environment    : {IS_KAGGLE}")
    print(f"Project root          : {PROJECT_ROOT}")
    print(f"Random seed           : {SEED}")
    print(f"Batch size            : {BATCH_SIZE}")
    print(f"num_workers           : {NUM_WORKERS}")
    print(f"AMP enabled           : {USE_AMP}")

    # ================================================================
    # b. GPU VERIFICATION
    # ================================================================
    separator("b. CUDA + GPU VERIFICATION")

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is NOT available.\n"
            "On Kaggle: Settings -> Accelerator -> GPU T4 x2 (or GPU P100).\n"
            "STOPPING — GPU is required for Phase 2B training."
        )

    device    = torch.device("cuda")
    gpu_name  = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    vram_gb   = gpu_props.total_memory / 1e9

    print(f"CUDA available        : True  OK")
    print(f"GPU name              : {gpu_name}")
    print(f"VRAM (total)          : {vram_gb:.3f} GB")
    print(f"CUDA version          : {torch.version.cuda}")
    print(f"PyTorch version       : {torch.__version__}")
    print(f"cuDNN version         : {torch.backends.cudnn.version()}")
    print(f"GPU memory (start)    : {gpu_mem_str()}")

    # Confirm this is actually a Kaggle GPU
    if IS_KAGGLE:
        print(f"\nKaggle GPU confirmed  : {gpu_name}")
    else:
        print(f"\n[WARNING] Not running inside Kaggle. GPU detected: {gpu_name}")
        print(f"          Proceeding anyway — ensure this is intentional.")

    # ================================================================
    # c. DATA SOURCE — KAGGLE DATASET
    # ================================================================
    separator("c. DATA SOURCE")

    cfg = load_config()
    training_cfg = cfg.training

    if IS_KAGGLE:
        kaggle_data_root = find_kaggle_data_root()
        print(f"Kaggle data root      : {kaggle_data_root}")

        # Override the drive_root in config to point at Kaggle input
        cfg.drive_root = kaggle_data_root
        cfg.data_mode  = "drive"  # TCIRDataset uses active_tcir_paths -> drive_root

        # Record the Kaggle dataset/version
        kaggle_dataset_id = str(kaggle_data_root.relative_to("/kaggle/input"))
        print(f"Kaggle dataset/version: {kaggle_dataset_id}")
    else:
        # Non-Kaggle fallback: use whatever config resolves to
        cfg.data_mode = "drive"
        kaggle_dataset_id = "N/A (not on Kaggle)"
        print(f"Data mode             : {cfg.data_mode}")
        print(f"Drive root            : {cfg.drive_root}")

    # Verify all required files
    print(f"\nVerifying data files...")
    missing = []
    total_gb = 0.0
    for label, path in cfg.drive_tcir_paths().items():
        if path.exists():
            size_gb = path.stat().st_size / 1e9
            total_gb += size_gb
            print(f"  OK  {label:20s}  {path.name:40s}  {size_gb:7.3f} GB")
        else:
            print(f"  MISSING  {label:20s}  {path}")
            missing.append((label, path))

    ibtracs_path = cfg.drive_root / cfg.ibtracs_csv_name
    if ibtracs_path.exists():
        print(f"  OK  {'ibtracs':20s}  {ibtracs_path.name:40s}  {ibtracs_path.stat().st_size/1e6:.1f} MB")
    else:
        missing.append(("ibtracs", ibtracs_path))

    if missing:
        raise FileNotFoundError(
            f"HARD FAIL: {len(missing)} file(s) missing.\n"
            + "\n".join(f"  {l}: {p}" for l, p in missing)
        )

    print(f"\n  Total data: {total_gb:.2f} GB")
    print("  All files verified OK")

    # ================================================================
    # d. METADATA VERIFICATION
    # ================================================================
    separator("d. METADATA VERIFICATION")

    index_path      = cfg.metadata_dir / "tcir_merged_index.csv"
    norm_stats_path = cfg.normalization_stats_file

    for label, p in [("Merged index CSV", index_path), ("Norm stats JSON", norm_stats_path)]:
        if not p.exists():
            raise FileNotFoundError(f"HARD FAIL: {label} not found at {p}")
        print(f"  OK  {label:25s}  {p.name:40s}  {p.stat().st_size/1e3:.1f} KB")

    with open(norm_stats_path) as f:
        _norm = json.load(f)
    print(f"\n  Channels : {_norm.get('channel_names', _norm.get('selected_channels'))}")
    print(f"  Mean     : {[round(v, 4) for v in _norm['mean']]}")
    print(f"  Std      : {[round(v, 4) for v in _norm['std']]}")
    print(f"  Sample n : {_norm.get('sample_size_used', '?')}")

    # ================================================================
    # e. DATASETS + DATALOADERS (existing TCIRDataset — unchanged)
    # ================================================================
    separator("e. DATASET + DATALOADER CONSTRUCTION (via TCIRDataset)")

    train_ds = TCIRDataset(split="train", config=cfg)
    val_ds   = TCIRDataset(split="val", config=cfg)
    test_ds  = TCIRDataset(split="test", config=cfg)

    _LOADER_KWARGS = dict(
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
        prefetch_factor=PREFETCH,
        persistent_workers=True,
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  **_LOADER_KWARGS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, **_LOADER_KWARGS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, **_LOADER_KWARGS)

    print(f"Train split           : {len(train_ds):>7,} frames  |  {len(train_loader):>5} batches")
    print(f"Val split             : {len(val_ds):>7,} frames  |  {len(val_loader):>5} batches")
    print(f"Test split            : {len(test_ds):>7,} frames  |  {len(test_loader):>5} batches")
    print(f"Batch size            : {BATCH_SIZE}")
    print(f"num_workers           : {NUM_WORKERS}")
    print(f"prefetch_factor       : {PREFETCH}")
    print(f"persistent_workers    : True")
    print(f"pin_memory            : True")

    # ================================================================
    # f. TRAIN MODELS
    # ================================================================

    all_metrics = {}

    # --- MobileNetV2 (always) ---
    m2_metrics = train_model(
        model_name="mobilenetv2",
        cfg=cfg,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
    )
    all_metrics["mobilenetv2"] = m2_metrics

    # --- ResNet50 (only if resources allow) ---
    separator("RESOURCE CHECK — ResNet50")
    ok, reason = check_resources_for_next_model()
    if ok:
        print(f"Resources OK ({reason}) — proceeding with ResNet50.\n")
        r50_metrics = train_model(
            model_name="resnet50",
            cfg=cfg,
            device=device,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            train_ds=train_ds,
            val_ds=val_ds,
            test_ds=test_ds,
        )
        all_metrics["resnet50"] = r50_metrics
    else:
        print(f"MobileNetV2 completed; ResNet50 deferred due to resource/time constraints.")
        print(f"Reason: {reason}")

    # ================================================================
    # g. FINAL COMPARISON TABLE
    # ================================================================
    separator("FINAL COMPARISON TABLE")

    # Include Phase 2A baseline (DO NOT retrain)
    all_metrics["efficientnet_b0"] = {
        "model": "efficientnet_b0",
        "test_mae": 7.3678,
        "test_rmse": 9.8220,
        "best_val_mae": 7.9849,
        "total_params": 4_008_829,
        "training_time_minutes": None,  # ran in a previous session
    }

    print(f"\n{'Model':<20} {'Best Val MAE':>12} {'Test MAE':>10} {'Test RMSE':>11} "
          f"{'Parameters':>12} {'Time (min)':>12}")
    print("-" * 82)
    for name, m in all_metrics.items():
        t_min = m.get("training_time_minutes")
        t_str = f"{t_min:.1f}" if t_min is not None else "—"
        print(f"{name:<20} {m['best_val_mae']:>12.4f} {m['test_mae']:>10.4f} {m['test_rmse']:>11.4f} "
              f"{m['total_params']:>12,} {t_str:>12}")

    # Determine best backbone by validation MAE
    best_model = min(
        all_metrics.keys(),
        key=lambda k: all_metrics[k]["best_val_mae"]
    )
    print(f"\nBest backbone (by val MAE): {best_model}")

    # Save comparison summary
    comparison_path = PROJECT_ROOT / "models" / "phase2_comparison" / "comparison_summary.json"
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump({
            "kaggle_dataset": kaggle_dataset_id,
            "models": all_metrics,
            "best_by_val_mae": best_model,
        }, f, indent=2, default=str)
    print(f"\nSaved comparison      -> {comparison_path}")

    print("\n" + "=" * 70)
    print("  Phase 2B COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
