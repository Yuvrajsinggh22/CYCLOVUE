# CYCLOVUE Phase 2 Completion Report

**Phase:** Comprehensive Model Evaluation, Benchmarking and Initial Inference Engine  
**Run ID:** `historical_2017_v1`  
**Date:** 2026-12-22 (local time)

## Executive result

All three recovered CNN baselines reproduced their historical holdout errors over the complete original 4,480 observations from 92 storms. The versioned evaluation cache contains 13,440 finite model predictions. The new framework supports independent scientific evaluation, reusable inference and a bounded local research API. Full evaluation did not require retraining, changing model weights, modifying original normalization, altering benchmark observations, or copying the raw dataset into the repository.

| Model | Historical MAE (kt) | Recomputed MAE (kt) | Historical RMSE (kt) | Recomputed RMSE (kt) |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 7.3678 | 7.367815 | 9.8220 | 9.822040 |
| MobileNetV2 | 7.4021 | 7.402080 | 9.9702 | 9.970166 |
| ResNet50 | 7.8016 | 7.801613 | 10.5734 | 10.573417 |

All three reproduce the historical values to within the explicitly defined 0.01 kt tolerance for both MAE and RMSE. They round to the archived metrics. The result verifies the original baseline computation; the recovered models still have their historical training/validation provenance, including overlap of two cyclone IDs between train and validation. The v2 index was used only to enrich metadata.

## Initial state and prerequisites

Phase 1 documentation, actual code, model manifest, data indexes, requirements and Git working tree were reviewed before changes. Recomputed SHA-256 checks matched all 24 original recovered artifact entries. Historical split counts 60,039 / 10,560 / 4,480 and v2 counts 60,059 / 10,540 / 4,480 were independently confirmed. Historical and v2 test keys, IDs, times and targets were identical in order. V2 split overlap was zero. The actual historical HDF5 info table was subsequently reconciled against all 4,480 test rows by original source index, ID, time, Vmax, basin, latitude and longitude. The matrix shape was (4580, 201, 201, 4). See `source_verification.json`.

The existing Windows Python 3.13.7 interpreter and `.phase1-deps/` overlay were retained. Verified dependencies include NumPy 2.2.6, pandas 2.2.3, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, h5py 3.16.0, pytest 9.2.0, matplotlib 3.10.8, FastAPI 0.111.0, Pydantic 2.13.5, HTTPX 0.28.1 and scikit-learn 1.8.0. The RTX 3050 laptop GPU had 6,144 MiB total VRAM and ~6,002 MiB free at initial inspection. The local C: volume reported ~10.36 GB free. No replacement CUDA or PyTorch stack was installed.

### Plan and execution

1. Verify Phase 1 prerequisites and checksums; establish strict model registry and original preprocessing provenance.
2. Design source-ordered batched, resumable inference; run eight-frame real GPU smoke test and full historical cohort once.
3. Compute cached regression, storm-balanced, paired bootstrap, category, basin, intensity, VIS and failure metrics and plots.
4. Implement reusable engine, configured-source CLI and validated local API; verify actual and deterministic synthetic input behavior.
5. Measure latency and throughput after the full evaluation, integrate optional local MLflow and write research reports.

The eight-frame smoke run succeeded, with first-batch model loading included in about 2.5 seconds. The full read-only mounted HDF5 evaluation completed in roughly 1,451 seconds (24.2 minutes). Approximately 1,374 seconds were HDF5 reads, 11 seconds preprocessing and 64 seconds model calls including first load/transfer. The mounted Drive was the dominant cost. Batch size 32 fit the GPU and was shared by all models. The runner persisted each batch atomically and verifies complete, unique model/source-row keys. It produced 140 chunk CSVs and consolidated them after all 4,480 frames finished. No full-cohort inference was repeated for metrics or plots.

## Implementation files

| File or directory | Role |
|---|---|
| `src/inference/registry.py` | Stable IDs, architecture factories, artifact manifest integrity, public model metadata and strict safe loading. |
| `src/inference/engine.py` | Versioned baseline preprocessing, raw channel/shape validation, quality information, lazy cached models, CPU/GPU, single and batch structured outputs. |
| `src/inference/cli.py` | CLI for configured TCIR source label and row. |
| `src/inference/api.py`, `api_example.py` | Local FastAPI service, bounded base64 input schema and actual-sample client. |
| `src/evaluation/runner.py` | Source-ordered shared batch evaluation, historical/v2 alignment, device and batch options, run manifests and resumable checks. |
| `src/evaluation/metrics.py`, `plots.py` | Regression, per-storm, clustered bootstrap, paired differences, category, subgroup, percentiles and research visualization. |
| `src/evaluation/efficiency.py`, `failure_images.py` | Timed model benchmarking and traceable satellite failure imagery. |
| `src/evaluation/tracking.py` | Optional local MLflow tracking; standalone reports still supported. |
| `src/models/classifier.py` | Validates finite nonnegative wind inputs, clarifies provisional thresholds, same original architecture factories and valid boundaries. |
| `tests/test_phase2.py` | Regression, category, input, API, checkpoint, cache and integration coverage. |
| `requirements.txt`, `requirements-tracking.txt`, `.gitignore` | Core API/evaluation dependencies, isolated optional tracking dependency; generated reports and local overlays excluded. |
| `README.md`, `PROJECT_STATUS.md`, `DECISION_LOG.md` | Updated engineering instructions, verified status, and research choices. |
| `MODEL_BENCHMARK_REPORT.md`, `MODEL_FAILURE_ANALYSIS.md`, this report | Phase 2 deliverables. |

## Preprocessing, reproducibility and evaluation provenance

The registry loads exact original float32 normalization values and best weight SHA-256 hashes from `models/recovered_phase2`; model loading uses `weights_only=True`, strict architecture checks and `.eval()` with `pretrained=False`. It does not use the last resume weights. The baseline engine explicitly replays the old VIS >1e10 absolute guard before shared Phase 1 normalization for exact checkpoint provenance. A simultaneous comparison with the repaired Phase 1 helper found **4,480/4,480 identical tensors, zero legacy VIS sentinel pixels** in the cohort. Raw availability fractions were calculated before imputation. The normalized model input was BCHW float32, shape (B,3,201,201). No PMW input was enabled.

The registry and run manifest record model version and checkpoint hashes, index and v2 metadata hashes, normalization checksum, device, batch size and environment. Prediction rows include source labels and row offsets, original and derived longitude, storm/time, basin, actual/predicted winds and provisional categories, signed/absolute error and raw channel missing fractions. `predictions_enriched.csv` contains explicit available-channel flags. The original cohort and index are separate from v2 and remain intact.

All metrics and confidence intervals are derived from the cached predictions. MAE, MSE, RMSE, R², signed bias, median error, standard deviation, P90/P95 are reported, plus frame-weighted and storm-balanced performance, per-storm metrics and 2,000 paired storm bootstrap draws (seed 42). See [Model Benchmark Report](MODEL_BENCHMARK_REPORT.md) for the exact metrics and uncertainty. EfficientNet-B0 has the lowest frame-weighted MAE, MobileNetV2 the lowest storm-balanced MAE, and their paired frame-level MAE difference confidence interval includes zero. ResNet50 shows higher observed errors on this cohort. The historical within-architecture validation-best policy remains intact; no final production model is selected using this test cohort.

## Regional, severity and missing-data analysis

The TCIR IO subset contains 118 frames from four storms, all satisfying the descriptive northern geographic proxy (`IO`, latitude >=0, longitude normalized to 40–100E). Its performance is 7.58 kt MAE for EfficientNet-B0, 7.02 for MobileNetV2 and 7.37 for ResNet50. Four storms provide limited regional evidence and do not establish an agency-harmonized North Indian Ocean benchmark.

All eight provisional categories are included. Exact threshold accuracy is 52.30%, 52.46% and 51.09% respectively. The original TCIR data source description identifies HURDAT2 and JTWC best-track provenance; their documented one-minute sustained wind conventions differ from the IMD three-minute convention. Row-specific 2017 harmonization was unresolved, so categories remain provisional wind-speed thresholds. Source links and full confusion/ordinal statistics are in the benchmark report. No learned severity classification or cloud-structure classifier was built.

Fully available VIS: 937 frames / 54 storms; partially missing: 1,196 / 77; fully missing: 2,347 / 91. The partially missing group shows greater MAE than the fully missing group for each model; descriptive frame-level Spearman correlations are close to zero. Missing VIS is not a verified nighttime indicator. The weak cohort (<34 kt) exhibits positive prediction bias, while extreme (>=90 kt) has negative bias for each model. See [Model Failure Analysis](MODEL_FAILURE_ANALYSIS.md), including cases with larger underestimation despite fully available VIS.

## Inference and local service verification

The API exposes `/health`, `/models`, `/models/{model_id}` and `/predict`. The request accepts explicit IR1/WV/VIS or IR1/WV/VIS/PMW channel order plus raw little-endian float32 base64 BHWC shape `(B,201,201,C)`. Maximum batch 4; streamed body limit 4,000,000 bytes. It rejects unknown model IDs, invalid shapes/encodings, arbitrary path fields and oversized bodies. Model versions, normalization provenance and flags are returned. Internal filesystem paths, weights and stack traces are excluded from API output. Startup binds 127.0.0.1 in README examples and no public deployment occurred.

A real `all_2017`, row 0 observation (201701L, actual 55 kt) returned HTTP 200 through FastAPI TestClient, with EfficientNet-B0 prediction 65.05380249 kt on CPU. The direct engine yielded exactly the same value. Two identical batch observations yielded 65.05381012 kt, within the specified 0.005 kt single/batch numerical tolerance. See `api_real_sample.json`. Tests exercise all endpoints, invalid payloads and synthetic missing VIS; use `src.inference.api_example` for a real localhost request from another terminal. The service is a research prototype, with contemporaneous intensity estimates only.

## Test commands and verified outcomes

With the existing Python interpreter and `$env:PYTHONPATH='.phase1-deps'`, `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'`:

| Command or check | Result |
|---|---|
| Artifact manifest SHA-256 validation and original/v2 alignment | Passed: 24/24 recovery artifacts, 4,480 identical holdout rows and 92 storms, zero v2 storm overlaps. |
| `python -m src.evaluation.runner --output reports/phase2/real_smoke_v1 --device cuda --batch-size 8 --smoke` | Passed: 8 real frames × 3 models. |
| `python -m src.evaluation.runner --output reports/phase2/historical_2017_v1 --device cuda --batch-size 32` | Passed: 4,480 × 3, complete run manifest. |
| `python -m src.evaluation.metrics --output reports/phase2/historical_2017_v1` | Passed: overall, paired, category, subgroup and error tables. |
| `python -m pytest tests -q` (authorized Drive access) | Passed: 34 tests, 0 failed and 0 skipped (10.49 s on the verified run). |
| Real input API TestClient and direct/batch agreement | Passed: HTTP 200 and consistent estimates. |
| `python -m compileall -q src tests notebooks` | Passed. |
| Scoped `git diff --check` on changed tracked text files | Passed. |

The first restricted standalone Phase 2 test attempt was stopped after stalling in the restricted environment; the complete authorized suite ran successfully twice. Drive read access required escalation in this Codex environment. The known 2.96 GB historic HDF5 blob remains reachable in Git history. The working tree includes pre-existing deleted raw files and untracked source files. The initial `master` HEAD remains `fad177b27a26f195fecd9045aa883ff7a2d3b8a1`.

## Remaining scientific and engineering limitations

- Historical train/validation leakage remains part of baseline provenance. The 2017 test observations were previously inspected; future architecture decisions must use new validation data and an appropriately isolated benchmark.
- The IO subset is small, and wind averaging/harmonization and regional agency semantics remain unresolved. Threshold severity is provisional.
- The models estimate contemporaneous single-frame Vmax, with no detection, track forecasting or other advanced tasks. Performance on unseen years, sensors or operational inputs is unverified.
- Colab and Kaggle are supported via documented source paths and resumable runner arguments; live execution there was not verified. CPU/GPU efficiency is specific to this local machine and settings.
- Git history cleanup requires separate explicit authorization. The original raw-data deletions were already present and were preserved.

## Phase 3 readiness

The verified historical benchmark, cached scientific figures, data-quality analysis, and registry/inference interface make the project ready to begin the next authorized research phase. Prioritize: (1) verified TCIR/IBTrACS storm/time matching and wind conventions with auditable provenance, (2) versioned train-only v2 normalization, (3) leakage-safe v2 experimental split policy and checks, (4) design and evaluate a PMW-enabled missing-modality-aware model with matched IR/WV/VIS ablations, (5) use independent validation metrics and later test evidence for model selection. Consider temporal forecasting and new objectives only in their designated phases. No Phase 3 implementation was performed.

## Efficiency, figures and tracking verification

The measured CPU/GPU benchmark completed for all 12 model/device/batch configurations (batch 1 and 4), with two warm-ups and five timed repeats. The initial 20-repeat CPU attempt was stopped after nearly ten minutes with no completed timing output, and contributed no numbers. Five repeats provide a descriptive P50/P95 estimate, with limited precision for tail latency. `efficiency_manifest.json` records CPU threads, FP32 and TF32 settings, hardware and HDF5 timing. The GPU used synchronized forward timing; end-to-end timing excludes HDF5. Full measurements and the accuracy-efficiency trade-off are reported in [MODEL_BENCHMARK_REPORT.md](MODEL_BENCHMARK_REPORT.md).

| Model | Weight file MB | CPU single P50 ms | GPU single P50 ms | GPU batch4 frames/s |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 16.34 | 26.36 | 8.58 | 514.63 |
| MobileNetV2 | 9.15 | 53.97 | 4.11 | 747.29 |
| ResNet50 | 94.36 | 3793.80 | 6.12 | 257.28 |

CPU model-only throughput was notably variable, with ResNet50 slow under these local conditions. MobileNetV2 is the smallest and fastest measured GPU model, EfficientNet-B0 the lowest frame-level MAE and fastest observed CPU model. Weight architecture stayed unchanged. There was no quantization, distillation or export.

The plotting command produced 11 reproducible research figures in `plots/` including all requested evaluation views and efficiency latency. The failure-visualization command read targeted source rows and produced eight distinct satellite panels in `failure_images/`, with traceable IDs, UTC times, and original channel units. Representative figures were visually inspected. `plot_manifest.json` lists the figure paths.

Optional MLflow Skinny 3.19.0 was installed in the separate `.phase2-deps` overlay and verified with local file tracking. The full evaluation produced three local MLflow runs in `reports/phase2/mlruns/`, containing model/index/statistics hash parameters, hardware manifest, metrics and plots. Run IDs:

- EfficientNet-B0 `c57382bf8d8a4f67b79744c732e1432d`
- MobileNetV2 `900c0274276d4c71a51374aef948c771`
- ResNet50 `d52b0638535e44059cb463242d34e8e8`

Core execution remains independent of MLflow. See `tracking_status.json`, `requirements-tracking.txt`, and README for optional tracking commands.

Final additional commands executed successfully:

- `python -m src.evaluation.efficiency --output reports/phase2/historical_2017_v1 --batch-size 4 --warmup 2 --repeats 5`
- `python -m src.evaluation.plots --output reports/phase2/historical_2017_v1`
- `python -m src.evaluation.failure_images --output reports/phase2/historical_2017_v1`
- `python -m src.evaluation.tracking --output reports/phase2/historical_2017_v1` (separate MLflow overlay)
- Final `python -m pytest tests -q`: **34 passed, 0 failed, 0 skipped (22.11 seconds)**.

### Acceptance status

| Phase 2 criterion | Status |
|---|---|
| Complete historical benchmark reproduction, 4,480 observations per model | Passed |
| Versioned cache and all source-key/metadata/preprocessing checks | Passed |
| Comprehensive metrics, storm bootstrap and paired comparisons | Passed |
| Provisional severity, regional and missing-data analyses | Passed with documented scientific limitations |
| Evaluation plots, traceable real failure examples | Passed |
| CPU/GPU efficiency benchmark | Passed with five-repeat limitations |
| Reusable inference engine and localhost research API | Passed |
| Optional isolated MLflow and standalone results | Passed |
| Existing and added tests | Passed (34/34) |
| Live Colab/Kaggle runtime validation | Not verified |
| Git history rewrite/cleanup | Blocked pending explicit authorization, outside requested development changes |
| Phase 3 work | Not started |

**Phase 2 complete.** The next research phase may be authorized independently. Preserve this run, artifacts and holdout provenance as the reference evaluation.

Post-run integrity check reconfirmed all 24 recovered files, the original local historical index and normalization hashes, 4,480 exact holdout keys, 13,440 unique predictions, 140 chunk caches, 11 figures, 8 failure panels, 12 efficiency rows and three tracked runs. The actual CLI command `python -m src.inference.cli --model mobilenetv2 --source all_2017 --row 0 --device cuda` passed, reporting 57.31085205 kt and the provisional Severe Cyclonic Storm (SCS) threshold category. No Git staging, commits, pushes, remote changes or history rewrites were performed. The already-existing raw-data deletion entries remain as initially observed.
