# CYCLOVUE — Tropical Cyclone Intelligence

Smart India Hackathon 2026 · Problem Statement 26070 (MoES / IMD)

Current capability is single-frame tropical cyclone intensity regression (Vmax in knots) from TCIR satellite patches. The three historical CNNs and their evaluation artifacts have been recovered locally. The foundation includes an independently checked, storm-disjoint metadata index. Phase 2 reproduced all three historical benchmarks on the complete 4,480-frame 2017 cohort and added scientific evaluation and a local research inference API. See [Phase 1 report](PHASE_1_COMPLETION_REPORT.md), [project status](PROJECT_STATUS.md), and [decision log](DECISION_LOG.md).

## Setup and data paths

Use an isolated Python 3.13 environment. NumPy 2.2.6 and pandas 2.2.3 are the tested combination. The previous NumPy 2.4.4/pandas 2.2.2 installation crashed during timestamp parsing. Install a matched PyTorch and torchvision pair for the target CPU/CUDA environment.

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux/Colab/Kaggle use `source .venv/bin/activate` if working in a virtual environment. On Colab mount Drive before inspecting data. The default Drive root resolves to `G:\My Drive\CYCLOVUE\data\raw` on Windows and `/content/drive/MyDrive/CYCLOVUE/data/raw` on Linux. For a local disk or Kaggle read-only input mount, configure `config.local.yaml` (ignored) or set `CYCLOVUE_DATA_MODE=local` and `CYCLOVUE_DATA_ROOT` to the directory with these files:

- `TCIR-ATLN_EPAC_WPAC.h5`
- `TCIR-CPAC_IO_SH.h5`
- `TCIR-ALL_2017.h5`
- `ibtracs.NI.list.v04r01.csv` (inspection only)

```yaml
paths:
  data_mode: local
  local_root: data/raw
```

Original HDF5 archives must be extracted before use. The full dataset is about 48.5 GB. Phase 1 reads metadata and a handful of frames remotely without copying the datasets. Generated files in `data/` and `models/` are ignored by Git.

## Channel contract

| Source index | Channel | Historical CNN input |
|---|---|---|
| 0 | IR1 | Yes |
| 1 | WV | Yes |
| 2 | VIS | Yes |
| 3 | PMW | Excluded |

The input is float32 `(3, 201, 201)` in IR1/WV/VIS order, per-channel z-score using the original statistics, then missing values mapped to zero. PMW sentinel filtering is applied to source channel 3 in the shared preprocessing helper. All restored models retain a single scalar Vmax output.

## Metadata and reproducibility

- `data/metadata/tcir_merged_index.csv` and `normalization_stats.json` are historical baseline inputs. Config defaults to this pair so existing callers reproduce the original cohort.
- `data/metadata/tcir_merged_index_v2.csv` contains all source metadata and first-observed storm-year assignments. It retains source file labels and zero-based matrix row positions. Use v2 for future research. Existing checkpoints were trained with the historical index.
- `models/recovered_phase2/` contains the original Drive directory layout, checkpoint and evaluation files, metadata backups, and recovery manifest. The aborted local training folders are kept separately.

To reconstruct v2 in an environment where its output does not yet exist:

```bash
python -m src.data.tcir_merge
```

The command requires all three sources and refuses to replace an existing index. Future experiments can compute their own train-only normalization into a new path using `python -m src.data.normalization --index data/metadata/tcir_merged_index_v2.csv --output data/metadata/normalization_stats_v2.json`. This full sample generation has been deferred. Historical statistics are preserved. For future controlled v2 experiments, set `paths.index_file` and `normalization.stats_file` explicitly to the corresponding versioned artifacts.

## Read-only inspection and smoke tests

```bash
python -m src.config
python -m src.tcir_inspect
python -m src.ibtracs_inspect
python -m pytest tests -v
python -m src.verify_phase1
```

The last command verifies historical hashes, v2-to-source metadata alignment, test-cohort identity, baseline preprocessing equality on three real samples, strict checkpoint loading, and finite inference. Missing datasets cause the data-access smoke tests to skip. The Phase 1 synthetic tests require no TCIR data. Training scripts and exploratory notebooks are retained as historical work. See the status document before running them. Full training, IBTrACS fusion, forecasting, and public deployment remain later phases. Phase 2 completes historical evaluation.

## Phase 2 — historical baseline evaluation and research inference

Phase 2 uses the exact recovered historical best weights and normalization, enriched with v2 metadata through one-to-one source row keys. The original 2017 holdout contains 4,480 observations from 92 storms. The recovered CNNs were trained on the historical frame-year split, which had two overlapping train/validation storms.

### Windows verified environment

Use the installed interpreter and project-local overlay from Phase 1. For the existing machine:

```powershell
$python = 'python'
$env:PYTHONPATH = '.phase1-deps'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -m pytest tests -q
```

For a fresh isolated environment, install `requirements.txt` and an appropriate matching PyTorch/torchvision wheel pair. Never install over the working global CUDA stack just to reproduce this run.

### Reproduce or resume evaluation

```powershell
& $python -m src.evaluation.runner --output reports/phase2/my_smoke --smoke --batch-size 8 --device auto
& $python -m src.evaluation.runner --output reports/phase2/my_full_run --batch-size 32 --device auto
& $python -m src.evaluation.metrics --output reports/phase2/my_full_run
& $python -m src.evaluation.plots --output reports/phase2/my_full_run
& $python -m src.evaluation.efficiency --output reports/phase2/my_full_run --batch-size 4 --warmup 2 --repeats 5
& $python -m src.evaluation.failure_images --output reports/phase2/my_full_run
```

Resume an interrupted run by issuing the same runner command (same output, batch size, resolved device, and artifact hashes). Completed source-ordered batches are validated and reused. A smoke run has a separate directory and cannot produce full-cohort summaries. CPU fallback uses `--device cpu` in a separate run directory. Evaluation reads batches once and shares them across the three models. Outputs are ignored by Git. See `run_manifest.json` for provenance and run status.

For Colab set `CYCLOVUE_DATA_MODE=drive`, mount Drive and set `CYCLOVUE_DATA_ROOT` appropriately. For Kaggle set `CYCLOVUE_DATA_MODE=local` and `CYCLOVUE_DATA_ROOT` to the directory containing the mounted `TCIR-ALL_2017.h5`. Place recovered `models/recovered_phase2` and `data/metadata/tcir_merged_index_v2.csv` in the configured locations, use the repository root as working directory, and run the same module commands with `python`. Put the output on a persistent writable mount or save it before the session ends. The runner requires the original manifest and original normalization/index; data paths are configurable. Linux runners may use a compatible wheel pair rather than the Windows CUDA build. No connected Colab or Kaggle runtime was exercised.

### Inference and local API

```powershell
& $python -m src.inference.cli --source all_2017 --row 0 --model efficientnet_b0 --device auto
& $python -m uvicorn src.inference.api:app --host 127.0.0.1 --port 8000
```

In another terminal with the same environment, use a real configured TCIR observation:

```powershell
& $python -m src.inference.api_example --source all_2017 --row 0 --model efficientnet_b0
```

API endpoints are `GET /health`, `GET /models`, `GET /models/{model_id}`, and `POST /predict`. Request `application/json` fields:

| Field | Format |
|---|---|
| `model_id` | `efficientnet_b0`, `mobilenetv2`, or `resnet50` |
| `channels` | `["IR1","WV","VIS"]` or `["IR1","WV","VIS","PMW"]`, in that exact order |
| `shape` | `[B,201,201,C]` with 1–4 frames and 3 or 4 channels |
| `encoding` | `base64-float32-le` |
| `data` | Base64 C-contiguous little-endian float32 raw pixels, matching the shape |

Raw NaN and infinity are treated as missing. The response includes Vmax in knots, provisional wind-threshold category, raw channel missing fractions, and artifact/preprocessing versions. Normalized tensors are never accepted by the HTTP endpoint. The registry does not return internal paths. Body size is capped at 4,000,000 bytes, with batch size at most four. Invalid fields, encodings or shapes return 422, oversized request bodies 413, unknown model detail 404, unsupported media type 415, and model service errors 503. The local service is a research prototype and does not issue operational weather forecasts or warnings.

### Optional MLflow tracking

Standalone CSV and JSON are the primary results. To use optional tracking in a separate local overlay:

```powershell
& $python -m pip install --target .phase2-deps -r requirements-tracking.txt
$env:PYTHONPATH = '.phase2-deps;.phase1-deps'
$env:MLFLOW_ENABLE_TELEMETRY = 'false'
& $python -m src.evaluation.tracking --output reports/phase2/my_full_run
$env:PYTHONPATH = '.phase1-deps'
```

This uses a local MLflow file store under the result parent directory and creates one run per model with model/dataset/statistics hashes, configurations, performance metrics and artifacts. The core inference and evaluation modules do not require MLflow. Do not use the tracking overlay for normal API/testing, as its dependencies are separately resolved.

See [Phase 2 completion report](PHASE_2_COMPLETION_REPORT.md), [model benchmark report](MODEL_BENCHMARK_REPORT.md) and [failure analysis](MODEL_FAILURE_ANALYSIS.md) for results and limitations. Threshold-derived intensity categories remain provisional because TCIR best-track wind averaging is not established as IMD three-minute surface wind. Missing VIS is an observed data-quality state, without verified day/night annotations.

## Phase 3A — TCIR/IBTrACS integration and training preparation

Phase 3A preserves every historical baseline artifact and the corrected storm-disjoint v2 index. The regional IBTrACS CSV is aligned by explicit ATCF/SID identity, basin, exact UTC timestamps and geodesic position, with conservative approximate matching only when an exact timestamp is absent. The original 75,079 TCIR rows remain usable, including unmatched frames. IBTrACS winds, pressure, timestamps and all other best-track fields are **offline metadata/targets only**. Never add contemporaneous or future best-track observations to the image model features. Severity thresholds remain provisional until agency wind averaging has been harmonized.

### Run data preparation on Windows

Reuse the working environment from Phase 1. The commands below write new versioned artifacts only; do not rerun a completed output name.

```powershell
$python = 'python'
$env:PYTHONPATH = '.phase1-deps'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -m src.data.ibtracs_alignment
& $python -m src.data.normalization_v2 --sample-size 768 --seed 42 --block-size 16
& $python -m src.data.training_imbalance
& $python -m src.data.loading_benchmark --batch-size 8
& $python -m pytest tests -q
```

A completed version refuses overwrites. For another normalization experiment, supply a new `--output` such as `data/metadata/normalization_stats_v2_4ch_2000.json` and `--sample-size 2000`; use the matching `--stats` path and a new `--output-dir` for imbalance analysis. Interrupted normalization resumes from the same output-named `_blocks` directory with matching index hash, seed, sample size and block size. It reads actual contiguous source-row ranges only from the corrected training split. The 768-frame result is a reproducible sampled estimate, not a full training-image census. Keep these new statistics separate from the historical original `normalization_stats.json`.

### Opt in to new dataset modes

Historical defaults in `config.yaml` remain unchanged. For future preparation, the following is an example of a **local** override, or pass the mode and v2 stats explicitly to `TCIRDataset`:

```yaml
paths:
  index_file: data/metadata/tcir_merged_index_v2.csv
normalization:
  stats_file: data/metadata/normalization_stats_v2_4ch.json
channels:
  input_mode: ir1_wv_vis_pmw
```

| Mode | Physical channels | Shape |
|---|---|---|
| `ir1_wv_vis` | IR1, WV, VIS | `(3, 201, 201)` |
| `ir1_wv_pmw` | IR1, WV, PMW | `(3, 201, 201)` |
| `ir1_wv_vis_pmw` | IR1, WV, VIS, PMW | `(4, 201, 201)` |

```python
from src.data.tcir_dataset import TCIRDataset
from torch.utils.data import DataLoader

dataset = TCIRDataset('train', input_mode='ir1_wv_vis_pmw', return_quality=True)
images, targets, observed_mask, quality = next(iter(DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)))
dataset.close()
```

The default dataset return remains `(image, target)` for historical callers. `return_quality=True` additionally returns the uint8 observed-pixel mask and per-channel `valid_fraction` and `available` flags. Mask 1 means a genuinely observed finite pixel (including real zero); mask 0 means NaN, infinity or a PMW fill sentinel (`abs(value)>1e10`). Invalid normalized pixels are zero-filled. Only TCIR raw pixels and TCIR Vmax target enter the dataset; the aligned IBTrACS metadata is deliberately not ingested. The original three-channel inference engine uses its archived exact normalization and weights. The new input modes prepare data for later architectures and must not be fed to the historical CNNs.

### Colab preparation

Open [notebooks/10_phase3a_data_preparation_colab.ipynb](notebooks/10_phase3a_data_preparation_colab.ipynb). Place the updated Phase 3A source and corrected index in your Drive project directory, then set `PROJECT_ROOT`, `DRIVE_RAW`, `INDEX`, and a unique `RUN_ID`. Mount Drive, verify scientific dependencies and hardware, and run the notebook in sequence. A CPU runtime suffices for data preparation. `COPY_APPROVED=False` by default. If a future run needs local HDF5 copies, inspect individual sizes and available `/content` storage before explicitly enabling the optional copy cell. It skips matching-size local copies and refuses incomplete or conflicting files. No complete raw datasets were copied in Phase 3A. Normalization and smoke tests use source-ordered reads; default DataLoader `num_workers=0` avoids excessive mounted-Drive random access. Outputs are exported to the specified Drive run directory. Live Colab execution is unverified; local notebook schema and code syntax were validated.

See [Phase 3A completion](PHASE_3A_COMPLETION_REPORT.md) and [TCIR–IBTrACS alignment report](TCIR_IBTRACS_ALIGNMENT_REPORT.md) for measured coverage, normalization, weights, performance, and next-phase readiness.

## Phase 3B — advanced multi-modal model and training infrastructure

Phase 3B implements a single modular EfficientNet-B0 for three/four-channel satellite intensity estimation with optional mask planes, reliability gating, local-global pooling and CORAL provisional severity. All configs start from freshly initialized `weights=None` backbones and the same v2 training-only normalization, preserving the original historical models and statistics. The train/validation runner excludes selected-channel all-invalid observations and logs coverage and common E0-eligible metrics. IBTrACS remains offline metadata; historical/current/future best-track values do not enter satellite model inputs.

| Config | Main components | Parameters |
|---|---|---:|
| E0 | IR1/WV/VIS regression | 4,008,829 |
| E1 | IR1/WV/VIS/PMW + mask planes, regression | 4,010,269 |
| E2 | Four-channel gated masks, train-only dropout, local-global features, regression + CORAL + consistency | 4,026,360 |

### Smoke and resume

Use the existing Windows interpreter and overlay. The default training entry point is **smoke only**, with eight training and four validation frames. Each full run must receive separate authorization for Phase 3C. The existing historical API and checkpoints are unchanged.

```powershell
$python = 'python'
$env:PYTHONPATH = '.phase1-deps'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -m src.training.train_phase3 --experiment E0 --output reports/phase3b/my_smoke_e0 --device auto
& $python -m src.training.train_phase3 --experiment E1 --output reports/phase3b/my_smoke_e1 --device auto
& $python -m src.training.train_phase3 --experiment E2 --output reports/phase3b/my_smoke_e2 --device auto
& $python -m pytest tests -q
```

Resume the same smoke run with `--resume reports/phase3b/my_smoke_e2/checkpoint_epoch_0001.pt` and the original output directory and matching settings. This restores model, optimizer, scheduler, AMP scaler, random state and progress for one more bounded smoke epoch. Smoke artifacts cannot resume full training. Full Phase 3C training is explicitly guarded by `--full-train`, uses a distinct run directory and fresh initialization, and was not performed during Phase 3B. The loader supports `--batch-size` and `--workers` overrides; save the exact settings for reproducibility.

For future new-model inference, load the appropriate trained model state and use `CycloneModel.eval().predict(normalized_bchw, observed_mask)`. Raw binary masks must come from observed pixel validity. An all-invalid observation receives `insufficient_data` with null Vmax and severity. The model returns provisional category and optional ordinal probabilities/embedding diagnostics; internal gating weights are model diagnostics. Phase 3B smoke checkpoints are execution verification artifacts only and should not be used as deployed estimates.

### Colab training notebook

[Phase 3C Colab training launcher](notebooks/11_phase3c_training_colab.ipynb) was prepared and syntax-validated in Phase 3B. Place the updated source and Phase 3A artifacts in the configured Drive project; mount Drive, verify paths/dependencies/GPU/RAM/disk, choose E0/E1/E2 and a unique `RUN_ID`. `RUN_FULL_TRAINING=False` and `COPY_APPROVED=False` by default. Only upon separately authorized Phase 3C training set `RUN_FULL_TRAINING=True` and `FULL_TRAINING_AUTHORIZATION='AUTHORIZE PHASE 3C FULL TRAINING'`. Optional local HDF5 caching is capacity-checked and disabled by default. Persistent epoch checkpoints and JSON metrics save to Drive; local MLflow is optional. Full/live Colab execution remains unverified.

Read [Phase 3B completion](PHASE_3B_COMPLETION_REPORT.md), [model architecture](PHASE_3_MODEL_ARCHITECTURE.md) and [training configs](PHASE_3_TRAINING_CONFIGS.md) for exact model design, loss details, GPU smoke results and Phase 3C instructions. The original and new test suites passed (61 tests); new E0/E1/E2 smoke results verify execution without establishing model quality.

## Phase 3C — quality-preserving optimization

The current launcher is [12_phase3c_optimized_training_colab.ipynb](notebooks/12_phase3c_optimized_training_colab.ipynb). The authorized versioned source bundle and notebook have been staged in `My Drive/CYCLOVUE/phase3c_optimized_v1`. The bundle includes the verified official ImageNet EfficientNet-B0 checkpoint, required corrected metadata and source code. The raw TCIR files remain in the original Drive directory.

Open the notebook on a GPU runtime and run its cells in order. It verifies the bundle, capacity-checks one local cache, and benchmarks batch sizes 16/32/64 and DataLoader workers. Full training is disabled by default. When explicitly enabled, E2 runs followed by E0. Set `RUN_OPTIONAL_E1=True` before the pilot to include the preserved E1 configuration in benchmarking and optional full training at the common stable batch. It retains 20 epochs, patience 5, full 60,059/10,540 train/validation rows, original resolution, validity masks and E2 architecture. Reopening and rerunning the notebook after a disconnect resumes from a saved epoch if the current pilot supports the original effective batch. Results and resumable checkpoints are stored under the versioned Drive `runs/` directory.

The [optimization report](PHASE_3C_OPTIMIZATION_REPORT.md) records the earlier local pilot.

## Phase 3C training results

All three Phase 3C runs finished with early stopping. E2 achieved the lowest common validation MAE (8.0084 kt at epoch 11). E0 led on frames at or above 90 kt (11.6598 kt MAE). The three latest checkpoints match the final logs. All three local backups contain epoch 1. Wind averaging conventions remain unresolved and category labels are provisional. The 4,480-frame test split remains reserved. [Training completion report](PHASE_3C_TRAINING_COMPLETION_REPORT.md) · [Epoch metrics](reports/phase3c/closure/training_summary.json)
