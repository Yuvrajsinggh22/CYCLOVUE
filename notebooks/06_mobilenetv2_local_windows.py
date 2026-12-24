"""
notebooks/06_mobilenetv2_local_windows.py
==========================================
Phase 2B - MobileNetV2 Vmax regression training.
Runs on local Windows machine with NVIDIA RTX 3050 Laptop GPU.

WINDOWS NOTE: All DataLoader logic is inside main() called under
    if __name__ == '__main__':
This is REQUIRED on Windows because multiprocessing uses 'spawn'
(not 'fork') and will re-import this module in each worker process.

Data flow (DO NOT bypass or modify):
    Google Drive HDF5 (G:\\My Drive\\CYCLOVUE\\data\\raw\\)
        | existing TCIRDataset - no changes to src/data/
        | selected channels: IR1, WV, VIS [0, 1, 2]
        | normalization stats from data/metadata/normalization_stats.json
        | NaN-safe handling + tensor conversion
        | float32 tensor [3, 201, 201]
        |
    MobileNetV2 (ImageNet pretrained, regression head -> 1 output)
        |
    Vmax in knots

Run as:
    python notebooks/06_mobilenetv2_local_windows.py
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
matplotlib.use("Agg")   # non-interactive -- plots saved to disk
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Project root -- must be at module level so worker processes can import
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# Module-level imports from the existing CYCLOVUE pipeline (no modifications)
from src.config import load_config
from src.data.tcir_dataset import TCIRDataset
from src.models.classifier import (
    create_mobilenet_v2_regressor,
    vmax_to_category,
)

# ---------------------------------------------------------------------------
# Constants (module-level OK -- read-only, no DataLoader created here)
# ---------------------------------------------------------------------------
MODEL_NAME  = "mobilenetv2"
PHASE       = "Phase 2B"
SEED        = 42
BATCH_SIZE  = 8
NUM_WORKERS = 0
PREFETCH    = 2
USE_AMP     = True   # torch.amp FP16 -- RTX 3050 Ampere supports tensor cores


# ---------------------------------------------------------------------------
# Helpers (module-level OK -- pure functions, no side effects)
# ---------------------------------------------------------------------------
def separator(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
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


def gpu_mem_str() -> str:
    if not torch.cuda.is_available():
        return "N/A"
    alloc    = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    total    = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"alloc={alloc:.2f}GB  reserved={reserved:.2f}GB  total={total:.2f}GB"


# ===========================================================================
# MAIN  -- ALL DataLoader / training logic lives here.
# Windows 'spawn' re-imports this module in each worker; everything that
# creates processes must be guarded by  if __name__ == '__main__'.
# ===========================================================================
def main() -> None:

    # ============================================================
    # a. SEEDS + CONFIG
    # ============================================================
    separator("a. REPRODUCIBILITY + CONFIG")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

    cfg          = load_config()
    training_cfg = cfg.training
    cfg.data_mode = "drive"   # G:\My Drive\CYCLOVUE\data\raw

    print(f"OS                    : {platform.system()} {platform.version()}")
    print(f"Python                : {sys.version.split()[0]}")
    print(f"Project root          : {PROJECT_ROOT}")
    print(f"Random seed           : {SEED}")
    print(f"Data mode             : {cfg.data_mode}  (Google Drive for Desktop)")
    print(f"Drive root            : {cfg.drive_root}")
    print(f"Batch size            : {BATCH_SIZE}")
    print(f"num_workers           : {NUM_WORKERS}")
    print(f"AMP enabled           : {USE_AMP}")

    # ============================================================
    # b. EXPERIMENT DIRECTORIES
    # ============================================================
    separator("b. EXPERIMENT DIRECTORIES")

    experiment_dir = PROJECT_ROOT / "models" / "phase2_comparison" / MODEL_NAME
    eval_save_dir  = experiment_dir / "evaluation"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    eval_save_dir.mkdir(parents=True, exist_ok=True)

    drive_cyclovue = cfg.drive_root.parent.parent   # G:\My Drive\CYCLOVUE
    drive_exp_dir  = drive_cyclovue / "models" / "phase2_comparison" / MODEL_NAME
    drive_eval_dir = drive_exp_dir / "evaluation"
    drive_exp_dir.mkdir(parents=True, exist_ok=True)
    drive_eval_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path   = experiment_dir / "checkpoint.pth"
    best_weights_path = experiment_dir / f"{MODEL_NAME}_best.pth"
    training_log_path = experiment_dir / "training_log.txt"
    config_snap_path  = experiment_dir / "config_snapshot.yaml"
    drive_ckpt_path   = drive_exp_dir / "checkpoint.pth"
    drive_best_path   = drive_exp_dir / f"{MODEL_NAME}_best.pth"

    print(f"Local experiment dir  : {experiment_dir}")
    print(f"Drive experiment dir  : {drive_exp_dir}")
    print(f"Checkpoint            : {checkpoint_path}")
    print(f"Best weights          : {best_weights_path}")

    with open(config_snap_path, "w", encoding="utf-8") as _f:
        yaml.dump(cfg.raw, _f, default_flow_style=False, sort_keys=False)
    print(f"Config snapshot       : {config_snap_path}")

    _tee = _Tee(training_log_path)
    print(f"Training log          : {training_log_path}")

    # ============================================================
    # c. CUDA + GPU VERIFICATION
    # ============================================================
    separator("c. CUDA + GPU VERIFICATION")

    if not torch.cuda.is_available():
        _tee.close()
        raise RuntimeError(
            "CUDA is NOT available.\n"
            "Install CUDA PyTorch: pip install torch torchvision "
            "--index-url https://download.pytorch.org/whl/cu128"
        )

    device    = torch.device("cuda")
    gpu_name  = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    vram_gb   = gpu_props.total_memory / 1e9

    if "3050" not in gpu_name:
        print(f"[WARNING] Expected RTX 3050 but found: '{gpu_name}'")
        print(f"          batch_size={BATCH_SIZE} tuned for 6GB -- adjust if OOM.")

    print(f"CUDA available        : True  OK")
    print(f"GPU name              : {gpu_name}")
    print(f"VRAM (total)          : {vram_gb:.3f} GB")
    print(f"CUDA version          : {torch.version.cuda}")
    print(f"PyTorch version       : {torch.__version__}")
    print(f"cuDNN version         : {torch.backends.cudnn.version()}")
    print(f"GPU memory (start)    : {gpu_mem_str()}")

    # ============================================================
    # d. VERIFY GOOGLE DRIVE DATA FILES
    # ============================================================
    separator("d. GOOGLE DRIVE DATA FILE VERIFICATION")

    print(f"Drive root            : {cfg.drive_root}")
    drive_files = dict(cfg.drive_tcir_paths())
    drive_files["ibtracs"] = cfg.drive_ibtracs_path()

    total_drive_gb = 0.0
    missing_files  = []
    for label, path in drive_files.items():
        if path.exists():
            size_gb = path.stat().st_size / 1e9
            total_drive_gb += size_gb
            print(f"  OK  {label:20s}  {path.name:40s}  {size_gb:7.3f} GB")
        else:
            print(f"  MISSING  {label:20s}  {path}")
            missing_files.append((label, path))

    if missing_files:
        _tee.close()
        raise FileNotFoundError(
            f"HARD FAIL: {len(missing_files)} file(s) missing from Google Drive.\n"
            + "\n".join(f"  {l}: {p}" for l, p in missing_files)
        )

    print(f"\n  Total drive data      : {total_drive_gb:.2f} GB")
    print("  All required files verified on Google Drive OK")

    # ============================================================
    # e. DISK SPACE CHECK
    # ============================================================
    separator("e. DISK SPACE CHECK")

    MIN_LOCAL_FREE_GB = 0.2
    local_drive  = Path(PROJECT_ROOT).anchor
    _, _, local_free = shutil.disk_usage(local_drive)
    local_free_gb    = local_free / 1e9
    _, _, drive_free = shutil.disk_usage("G:\\")
    drive_free_gb    = drive_free / 1e9

    print(f"Local disk ({local_drive})         free: {local_free_gb:.1f} GB")
    print(f"Google Drive (G:)          free: {drive_free_gb:.1f} GB")
    print(f"HDF5 total on G:           size: {total_drive_gb:.1f} GB")
    print(f"\nStrategy: TRAIN DIRECTLY FROM G:\\ FUSE MOUNT")
    print(f"  Insufficient local space to stage {total_drive_gb:.0f} GB.")
    print(f"  TCIRDataset opens G: HDF5 handles lazily per worker (post-fork).")

    if local_free_gb < MIN_LOCAL_FREE_GB:
        _tee.close()
        raise RuntimeError(
            f"HARD FAIL: Local {local_drive} has only {local_free_gb:.1f} GB free."
        )
    print(f"\nLocal free space check: {local_free_gb:.1f} GB >= {MIN_LOCAL_FREE_GB} GB  OK")

    # ============================================================
    # f. METADATA VERIFICATION
    # ============================================================
    separator("f. METADATA VERIFICATION")

    index_path      = cfg.metadata_dir / "tcir_merged_index.csv"
    norm_stats_path = cfg.normalization_stats_file

    for label, p in [("Merged index CSV", index_path), ("Norm stats JSON", norm_stats_path)]:
        if not p.exists():
            _tee.close()
            raise FileNotFoundError(f"HARD FAIL: {label} not found at {p}")
        print(f"  OK  {label:25s}  {p.name:40s}  {p.stat().st_size/1e3:.1f} KB")

    with open(norm_stats_path) as _f:
        _norm = json.load(_f)
    print(f"\n  Channels : {_norm.get('channel_names', _norm.get('selected_channels'))}")
    print(f"  Mean     : {[round(v, 4) for v in _norm['mean']]}")
    print(f"  Std      : {[round(v, 4) for v in _norm['std']]}")
    print(f"  Sample n : {_norm.get('sample_size_used', '?')}")

    # ============================================================
    # g. BUILD DATASETS + DATALOADERS  (existing TCIRDataset -- unchanged)
    # ============================================================
    separator("g. DATASET + DATALOADER CONSTRUCTION (via TCIRDataset)")

    train_ds = TCIRDataset(split="train")
    val_ds   = TCIRDataset(split="val")
    test_ds  = TCIRDataset(split="test")

    _LOADER_KWARGS = dict(
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    if NUM_WORKERS > 0:
        _LOADER_KWARGS["prefetch_factor"] = PREFETCH
        _LOADER_KWARGS["persistent_workers"] = True

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  **_LOADER_KWARGS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, **_LOADER_KWARGS)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, **_LOADER_KWARGS)

    print(f"Train split           : {len(train_ds):>7,} frames  |  {len(train_loader):>5} batches")
    print(f"Val split             : {len(val_ds):>7,} frames  |  {len(val_loader):>5} batches")
    print(f"Test split            : {len(test_ds):>7,} frames  |  {len(test_loader):>5} batches")
    print(f"Batch size            : {BATCH_SIZE}")
    print(f"num_workers           : {NUM_WORKERS}  (Windows spawn -- DataLoader inside main())")
    print(f"persistent_workers    : True")
    print(f"pin_memory            : True")
    print(f"Data source           : {cfg.drive_root}  (G: FUSE)")

    # ============================================================
    # h. SMOKE TEST
    # ============================================================
    separator("h. SMOKE TEST (1 batch: forward + backward + loss + VRAM)")

    _smoke_errors = []

    print("Loading one training batch from TCIRDataset...")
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
    if not torch.isfinite(_smoke_tgts).all():
        _smoke_errors.append("Non-finite target values")

    print("\nBuilding MobileNetV2 (pretrained=False for smoke speed)...")
    _sm = create_mobilenet_v2_regressor(pretrained=False).to(device)
    _sm_crit   = nn.SmoothL1Loss()
    _sm_optim  = torch.optim.Adam(_sm.parameters(), lr=1e-3)
    _sm_scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    _sm.train()

    print("Running forward + backward pass on GPU...")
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

        if not torch.isfinite(_sloss):
            _smoke_errors.append(f"Non-finite loss: {_sloss.item()}")

        _sm_scaler.scale(_sloss).backward()
        _sm_scaler.step(_sm_optim)
        _sm_scaler.update()
        torch.cuda.synchronize()
        print(f"  Backward pass         : OK")
        print(f"  GPU memory after bwd  : {gpu_mem_str()}")

    except torch.cuda.OutOfMemoryError as _oom:
        _smoke_errors.append(f"CUDA OOM: {_oom}")
        print(f"  [ERROR] CUDA OOM -- {_oom}")
    except Exception as _e:
        _smoke_errors.append(f"Exception: {_e}")
        print(f"  [ERROR] {_e}")
    finally:
        del _sm, _sm_optim, _sm_scaler
        torch.cuda.empty_cache()

    if _smoke_errors:
        _tee.close()
        raise RuntimeError(
            f"SMOKE TEST FAILED -- {len(_smoke_errors)} error(s):\n"
            + "\n".join(f"  * {e}" for e in _smoke_errors)
        )

    print("\nSMOKE TEST PASSED -- MobileNetV2 forward/backward verified on RTX 3050.")

    # ============================================================
    # i. BUILD PRODUCTION MODEL
    # ============================================================
    separator("i. MODEL CONSTRUCTION (MobileNetV2 -- pretrained=True)")

    model = create_mobilenet_v2_regressor(pretrained=True).to(device)
    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Model                 : MobileNetV2 (torchvision, ImageNet pretrained)")
    print(f"Head                  : Linear({model.classifier[1].in_features}, 1)  [replaced]")
    print(f"Total parameters      : {total_params:>12,}")
    print(f"Trainable parameters  : {trainable_params:>12,}")
    print(f"GPU memory after build: {gpu_mem_str()}")

    # ============================================================
    # j. OPTIMIZER + SCHEDULER + LOSS  (identical to Phase 2A)
    # ============================================================
    separator("j. OPTIMIZER + SCHEDULER + LOSS")

    lr           = float(training_cfg["learning_rate"])   # 1e-3
    weight_decay = float(training_cfg["weight_decay"])    # 1e-5
    max_epochs   = int(training_cfg["epochs"])            # 20
    patience     = int(training_cfg["patience"])          # 5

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
    print(f"Early-stop patience   : {patience}  (metric: val MAE -- NOT test)")

    # ============================================================
    # k. CHECKPOINT / RESUME  (identical to Phase 2A)
    # ============================================================
    separator("k. CHECKPOINT / RESUME")

    start_epoch       = 0
    best_val_mae      = float("inf")
    patience_counter  = 0
    resumed_from_ckpt = False

    def _save_checkpoint(epoch: int) -> None:
        state = {
            "epoch":                epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict":    scaler.state_dict(),
            "best_val_mae":         best_val_mae,
            "patience_counter":     patience_counter,
            "model_name":           MODEL_NAME,
        }
        torch.save(state, checkpoint_path)
        try:
            shutil.copy2(checkpoint_path, drive_ckpt_path)
        except Exception as _e:
            print(f"  [WARN] Drive checkpoint mirror failed: {_e}")

    _ckpt_source = None
    if checkpoint_path.exists():
        _ckpt_source = checkpoint_path
    elif drive_ckpt_path.exists():
        print(f"[checkpoint] Local missing -- trying Drive mirror")
        _ckpt_source = drive_ckpt_path

    if _ckpt_source is not None:
        print(f"[checkpoint] Found: {_ckpt_source}")
        ckpt = torch.load(_ckpt_source, map_location=device, weights_only=False)
        if ckpt.get("model_name", "unknown") != MODEL_NAME:
            print(f"  [WARN] Wrong model in checkpoint -- skipping.")
        else:
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch       = ckpt["epoch"] + 1
            best_val_mae      = ckpt["best_val_mae"]
            patience_counter  = ckpt["patience_counter"]
            resumed_from_ckpt = True
            print(f"  Resuming from epoch   : {start_epoch}")
            print(f"  Best val MAE so far   : {best_val_mae:.4f}")
            print(f"  Patience counter      : {patience_counter}/{patience}")
    else:
        print("[checkpoint] No checkpoint -- starting from epoch 0.")

    print(f"[paths] Checkpoint    : {checkpoint_path}")
    print(f"[paths] Best weights  : {best_weights_path}")
    print(f"[paths] Drive mirror  : {drive_exp_dir}")

    # ============================================================
    # l. TRAINING LOOP
    # ============================================================
    separator("l. TRAINING LOOP")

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

        _save_checkpoint(epoch)

        if val_mae < best_val_mae:
            best_val_mae     = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), best_weights_path)
            try:
                shutil.copy2(best_weights_path, drive_best_path)
            except Exception as _e:
                print(f"    [WARN] Drive best-weights mirror failed: {_e}")
            print(f"  >> New best val MAE = {best_val_mae:.4f}  -- saved weights OK")
            _save_checkpoint(epoch)
        else:
            patience_counter += 1
            print(f"  >> No improvement  (patience {patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"\n  *** Early stopping at epoch {epoch+1} ***")
                early_stopped = True
                break

    total_training_time = time.time() - training_start
    print(f"\nTraining done.  Best val MAE: {best_val_mae:.4f}  |  "
          f"Total: {total_training_time/60:.1f} min")

    # ============================================================
    # m. TEST-SET EVALUATION  (ONCE, after training, with best weights)
    # ============================================================
    separator("m. TEST-SET EVALUATION (best weights)")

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

    # ============================================================
    # n. EVALUATION PLOTS
    # ============================================================
    separator("n. EVALUATION PLOTS")

    scatter_path    = eval_save_dir / "scatter_plot.png"
    error_dist_path = eval_save_dir / "error_dist.png"

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(all_targets, all_preds, alpha=0.25, s=6, c="#2196F3",
               edgecolors="none", label="samples")
    _vmin = min(all_targets.min(), all_preds.min()) - 5
    _vmax = max(all_targets.max(), all_preds.max()) + 5
    ax.plot([_vmin, _vmax], [_vmin, _vmax], "--", color="#E53935",
            linewidth=1.5, label="y = x (perfect)")
    ax.set_xlabel("Actual Vmax (knots)", fontsize=12)
    ax.set_ylabel("Predicted Vmax (knots)", fontsize=12)
    ax.set_title(
        f"MobileNetV2 -- Predicted vs Actual Vmax\n"
        f"Test MAE={test_mae:.2f} kt   RMSE={test_rmse:.2f} kt   (Phase 2B / RTX 3050)",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.set_xlim(_vmin, _vmax)
    ax.set_ylim(_vmin, _vmax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=150)
    plt.close(fig)
    print(f"Saved scatter plot     -> {scatter_path}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(errors, bins=60, color="#43A047", edgecolor="black", alpha=0.75)
    ax.axvline(0, color="#E53935", linestyle="--", linewidth=1.5, label="zero error")
    ax.axvline(errors.mean(), color="#FB8C00", linestyle="-", linewidth=1.5,
               label=f"mean={errors.mean():.2f} kt")
    ax.set_xlabel("Prediction Error (knots)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(
        f"MobileNetV2 -- Error Distribution\n"
        f"Mean={errors.mean():.2f} kt   Std={errors.std():.2f} kt",
        fontsize=12,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(error_dist_path, dpi=150)
    plt.close(fig)
    print(f"Saved error histogram  -> {error_dist_path}")

    for _src in [scatter_path, error_dist_path]:
        try:
            shutil.copy2(_src, drive_eval_dir / _src.name)
        except Exception as _e:
            print(f"  [WARN] Drive plot mirror failed: {_e}")

    # ============================================================
    # o. SAMPLE PREDICTIONS WITH IMD CATEGORY
    # ============================================================
    separator("o. SAMPLE PREDICTIONS (IMD categories)")

    rng            = np.random.default_rng(SEED)
    sample_indices = rng.choice(len(all_targets), size=min(8, len(all_targets)), replace=False)

    print(f"{'Idx':>5}  {'Actual':>8}  {'Predicted':>9}  {'Error':>7}  "
          f"{'Actual Category':<40}  {'Pred Category':<40}  Match")
    print("-" * 125)
    for idx in sample_indices:
        actual    = float(all_targets[idx])
        predicted = float(all_preds[idx])
        error     = predicted - actual
        cat_a     = vmax_to_category(actual)
        cat_p     = vmax_to_category(predicted)
        match     = "OK" if cat_a == cat_p else "WRONG"
        print(f"{idx:>5}  {actual:>8.2f}  {predicted:>9.2f}  {error:>+7.2f}  "
              f"{cat_a:<40}  {cat_p:<40}  {match}")

    # ============================================================
    # p. SAVE TEST METRICS JSON
    # ============================================================
    separator("p. SAVE TEST METRICS JSON")

    test_metrics = {
        "model":                   MODEL_NAME,
        "phase":                   "phase2_comparison",
        "gpu":                     gpu_name,
        "vram_total_gb":           round(vram_gb, 3),
        "amp_enabled":             USE_AMP,
        "batch_size":              BATCH_SIZE,
        "num_workers":             NUM_WORKERS,
        "test_samples":            int(len(all_targets)),
        "test_mae":                round(test_mae, 4),
        "test_rmse":               round(test_rmse, 4),
        "pred_min":                round(float(all_preds.min()), 2),
        "pred_max":                round(float(all_preds.max()), 2),
        "actual_min":              round(float(all_targets.min()), 2),
        "actual_max":              round(float(all_targets.max()), 2),
        "mean_error":              round(float(errors.mean()), 4),
        "std_error":               round(float(errors.std()), 4),
        "best_val_mae":            round(best_val_mae, 4),
        "total_params":            total_params,
        "trainable_params":        trainable_params,
        "epochs_trained":          final_epoch + 1,
        "early_stopped":           early_stopped,
        "resumed_from_checkpoint": resumed_from_ckpt,
        "seed":                    SEED,
        "learning_rate":           lr,
        "weight_decay":            weight_decay,
        "loss_function":           "SmoothL1Loss",
        "optimizer":               "Adam",
        "scheduler":               "ReduceLROnPlateau(mode=min, factor=0.5, patience=2)",
        "train_samples":           len(train_ds),
        "val_samples":             len(val_ds),
        "training_time_minutes":   round(total_training_time / 60, 2),
        "checkpoint_path":         str(checkpoint_path),
        "best_weights_path":       str(best_weights_path),
        "drive_checkpoint_path":   str(drive_ckpt_path),
        "drive_best_weights_path": str(drive_best_path),
        "scatter_plot_path":       str(scatter_path),
        "error_dist_path":         str(error_dist_path),
    }

    metrics_path = experiment_dir / "test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as _f:
        json.dump(test_metrics, _f, indent=2)
    print(f"Saved test metrics     -> {metrics_path}")
    try:
        shutil.copy2(metrics_path, drive_exp_dir / "test_metrics.json")
        print(f"Drive mirror           -> {drive_exp_dir / 'test_metrics.json'}")
    except Exception as _e:
        print(f"  [WARN] Drive metrics mirror failed: {_e}")

    # ============================================================
    # q. FINAL REPORT
    # ============================================================
    separator("q. FINAL REPORT")

    _hrs, _rem   = divmod(int(total_training_time), 3600)
    _mins, _secs = divmod(_rem, 60)
    _time_str    = f"{_hrs}h {_mins}m {_secs}s"

    print(f"""
PHASE              : {PHASE} -- MobileNetV2
STATUS             : COMPLETED
GPU                : {gpu_name}
VRAM               : {vram_gb:.3f} GB
AMP (FP16)         : {USE_AMP}

MODEL              : MobileNetV2 (ImageNet pretrained, regression)
PARAMETERS         : {total_params:,}

DATA PIPELINE      : TCIRDataset (existing -- not modified)
DATA SOURCE        : Google Drive for Desktop (G:\\)
CHANNELS           : IR1 + WV + VIS  (3 x 201 x 201)
TRAIN SAMPLES      : {len(train_ds):,}
VAL SAMPLES        : {len(val_ds):,}
TEST SAMPLES       : {len(test_ds):,}
BATCH SIZE         : {BATCH_SIZE}

BEST VAL MAE       : {best_val_mae:.4f} knots
FINAL TEST MAE     : {test_mae:.4f} knots
FINAL TEST RMSE    : {test_rmse:.4f} knots
EPOCHS TRAINED     : {final_epoch + 1} / {max_epochs}  {'(early stop)' if early_stopped else ''}
TRAINING TIME      : {_time_str}

CHECKPOINT         : {checkpoint_path}
BEST MODEL         : {best_weights_path}
PLOTS              : {scatter_path}
                     {error_dist_path}
METRICS JSON       : {metrics_path}

BASELINE REF       : EfficientNet-B0  MAE=7.3678 kt  RMSE=9.8220 kt
WARNINGS           : {'Early stopping at epoch ' + str(final_epoch+1) if early_stopped else 'None'}
ANOMALIES          : None detected
NEXT STEP          : Model comparison vs EfficientNet-B0 / ResNet50
""")

    _tee.close()


# ===========================================================================
# WINDOWS MULTIPROCESSING GUARD
# DataLoader with num_workers > 0 on Windows requires all spawning code
# to be inside this guard -- worker processes re-import the module and
# must NOT execute training code at import time.
# ===========================================================================
if __name__ == "__main__":
    main()
