# CYCLOVUE Phase 3 Training Configurations

## Primary experiments

Only three configurations are defined in `configs/phase3/`: [E0](configs/phase3/E0.yaml), [E1](configs/phase3/E1.yaml), and [E2](configs/phase3/E2.yaml). Full-scale model training has not started. The common data source is `data/metadata/tcir_merged_index_v2.csv` with 60,059 train / 10,540 validation / 4,480 held-out test frames and disjoint storm IDs. The runner never opens a test DataLoader. The four-channel normalization was fitted from 768 train observations, and candidate weights/missingness are from the verified Phase 3A artifacts. Alignment hashes are recorded for provenance, while IBTrACS values remain outside image features and learning targets.

| Setting | E0 | E1 | E2 |
|---|---|---|---|
| Input | IR1/WV/VIS | IR1/WV/VIS/PMW | IR1/WV/VIS/PMW |
| Mask feature planes | No | Yes | Yes |
| Reliability-aware gate | No | No | Yes |
| Modality dropout / partial masking | No | No | Yes |
| Local-global pooling | No | No | Yes |
| Ordinal head | No | No | Yes |
| Regression / ordinal / consistency coefficients | 1 / 0 / 0 | 1 / 0 / 0 | 1 / 1 / 0.2 |
| Train-only candidate intensity/category weights | No | No | Yes |

All experiments apply the observed-mask all-invalid quality policy. All use identical training budgets, selection metric and fresh seeded shared backbone. E0 is a clean v2 regression baseline, distinct from the recovered historical baseline checkpoint.

| Shared training setting | Value |
|---|---|
| Seed and initialization | 42; new EfficientNet-B0 `weights=None`, no downloads |
| Optimizer | AdamW, LR 0.0003, weight decay 0.0001 |
| Configured full budget | 20 epochs maximum |
| Default batch / workers | 4 / 0, configurable |
| AMP | CUDA autocast + GradScaler (initial scale 1,024); FP32 CPU fallback |
| Gradient norm cap | 5.0 |
| Schedule | ReduceLROnPlateau, factor 0.5, patience 2, validation MAE |
| Early stopping | Validation MAE, patience 5 |
| Default invocation | One bounded smoke epoch, eight train / four validation observations |
| Logging and checkpoint | Per-epoch JSON/optional local MLflow, separate versioned epoch checkpoint and best pointer |

The validation MAE uses available observations only, with coverage and common E0-eligible MAE reported separately. Full-run selection uses validation MAE; any architecture selection must preserve the holdout. When comparing E0/E1/E2, common coverage is defined by at least one valid IR1/WV/VIS pixel, so PMW-only samples cannot distort paired comparisons. No synthetic dropout is applied on validation. See [architecture](PHASE_3_MODEL_ARCHITECTURE.md) for quality rules and objective definitions.

## Windows smoke and resume commands

Project root must contain the Phase 3A v2 index, alignment, four-channel stats, per-frame quality and imbalance summary. Use the existing verified Python interpreter, with no global package replacements:

```powershell
$python = 'python'
$env:PYTHONPATH = '.phase1-deps'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -m src.training.train_phase3 --experiment E0 --output reports/phase3b/my_smoke_e0 --device auto
& $python -m src.training.train_phase3 --experiment E1 --output reports/phase3b/my_smoke_e1 --device auto
& $python -m src.training.train_phase3 --experiment E2 --output reports/phase3b/my_smoke_e2 --device auto
```

Each invocation defaults to one smoke epoch only; choose an unused output directory. To verify continuation of the smoke checkpoint in the same directory:

```powershell
& $python -m src.training.train_phase3 --experiment E2 --output reports/phase3b/my_smoke_e2 --device auto --resume reports/phase3b/my_smoke_e2/checkpoint_epoch_0001.pt
```

Resume checks configuration, original index, normalization, weights, alignment/quality checksums, precision setting and run mode. The full model, AdamW state, scheduler, AMP scaler, Python/Torch CPU/CUDA RNG and progress restore. Full training resumes at the next epoch using an epoch-seeded loader; no mid-epoch resume is promised. Torch/CUDA kernel nondeterminism may still affect bitwise reproducibility across environments. Smoke checkpoints cannot start or resume a full run; Phase 3C begins from fresh initialization. Resuming a full run requires its original output directory, matching settings, and latest full checkpoint. Earlier epochs are preserved.

## Colab training launcher (Phase 3C only after authorization)

Open [11_phase3c_training_colab.ipynb](notebooks/11_phase3c_training_colab.ipynb). Set `PROJECT_ROOT` to the Drive directory containing this updated project and its Phase 3A artifacts; set `DRIVE_RAW`, `EXPERIMENT`, unique `RUN_ID`, `BATCH_SIZE`, `NUM_WORKERS`, and `DEVICE`. Mount Drive and run the dependency/GPU/RAM/disk verification cells. Default `RUN_FULL_TRAINING=False` and `COPY_APPROVED=False`. A CPU supports smoke use; the recommended GPU runtime for full training must be checked for available memory. If the dataset is already cached locally, reuse only verified-size local copies; enabling optional copying explicitly requires capacity and user approval. Mount I/O from Phase 2/3A was the predominant delay, so local SSD copies of required train/validation files are preferable when authorized and feasible. RAW copy is not needed for brief smoke checks. Start with batch size 4; adapt batch size only for available GPU memory and record the override, keeping budgets and comparison conditions consistent.

When Phase 3C is authorized separately, the notebook requires `RUN_FULL_TRAINING=True` and the exact explicit `FULL_TRAINING_AUTHORIZATION='AUTHORIZE PHASE 3C FULL TRAINING'` before launching a full run. CLI full mode is also opt-in through `--full-train`, using a new `models/phase3c/<run_id>` output. Do not enable this flag during Phase 3B. All model checkpoints, best pointer and metric JSON persist on Drive in the selected output directory. `--mlflow` optionally tracks with the existing installed MLflow; core training works without it. Use the Phase 2 `.phase2-deps;.phase1-deps` overlay only when optional tracking is desired, or a compatible Colab tracking environment with MLflow available. Verified local tracking logged actual E2 smoke metrics in `reports/phase3b/mlruns/`; no network/cloud tracker is required.

The notebook schema and Python code syntax were validated locally. The full training budget, live Colab runtime, full-epoch throughput and later model quality are unverified. Historical Phase 2 models and holdout metrics remain intact.
