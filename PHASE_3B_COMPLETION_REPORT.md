# CYCLOVUE — Phase 3B Completion Report

**Phase:** Advanced Model Architecture and Training Infrastructure  
**Date:** 2026-12-23 (local time)  
**Status:** Complete — architecture, configurations, real-data smoke verification and training infrastructure. Full Phase 3C training is pending separate authorization.

## 1. Initial state and plan

The Phase 3A completion/alignment reports, Phase 2 completion/benchmark/failure reports, project status, decision log, README, data pipeline, historical model factories, evaluator and existing tests were reviewed before edits. Rechecked the v2 index (75,079 observations, train 60,059 / validation 10,540 / historical test 4,480, zero storm overlap), regional alignment (3,711 matched), four-channel normalization (768 train-only observations, 74 storms), train candidate weights, and the 24 recovered artifact hashes. Four original Phase 2 result hashes matched the previous recorded hashes. Reused the existing Windows Python 3.13.7 and `.phase1-deps` environment, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128. The RTX 3050 laptop GPU (6,144 MiB total, about 5,842 MiB free at initial inspection) was available. No weight/data download or package replacement was required.

Implementation proceeded through (1) explicit input-quality and all-invalid policy, (2) one modular fresh EfficientNet-B0 architecture with configurable masks/gate/pooling/subtasks, (3) training-only dropout and weighted/consistency losses, (4) E0/E1/E2 config-driven checkpointable training and guarded Colab launcher, and (5) focused tests, bounded real-data GPU smoke and checkpoint restoration. All Phase 3A artifacts were used as immutable preparation inputs. No historical test images were used for Phase 3 training or model selection. IBTrACS was validated as offline provenance only, with no best-track input features.

## 2. Architecture implementation

[PHASE_3_MODEL_ARCHITECTURE.md](PHASE_3_MODEL_ARCHITECTURE.md) documents design, tensor shapes, equations, initialization, gating, pooling, ordinal and loss semantics. The new module `CycloneModel` uses one fresh torchvision EfficientNet-B0 with `weights=None` and a common seed. Shared backbone initialization is equal across E0/E1/E2. When needed the fourth physical stem plane starts from the mean of the three fresh kernels, and mask planes start at zero. The original CNN factories/weights and historical inference path are untouched.

| Config | Physical input | Extra components | Trainable parameters | Embedding |
|---|---|---|---:|---:|
| E0 | IR1/WV/VIS | Standard global regression | 4,008,829 | 1,280 |
| E1 | IR1/WV/VIS/PMW | Observed mask input planes | 4,010,269 | 1,280 |
| E2 | IR1/WV/VIS/PMW | Masks, gated fusion, local/global, dropout, CORAL, weighted and consistency losses | 4,026,360 | 1,344 |

E2 adds only 17,531 parameters (approximately 0.44%) compared with E0. Its existing stage-5 feature map measured 112×13×13 on 201×201 inputs, from which central 7×7 and full-map pooled representations are projected to 64 features and combined with final 1,280 global features. Regression uses numerical softplus and a fixed 40-kt train-median bias. The ordinal head has seven ordered cumulative logits for eight provisional severity categories at the original thresholds 17, 28, 34, 48, 64, 90, 120 knots. Category probabilities are nonnegative, sum to one and are rank-consistent. Severity remains provisional, pending wind convention harmonization. No structural pattern classifier or future forecasting model was created.

### Input quality and all-invalid policy

`TCIRDataset` continues to return `(image, target, observed_mask, quality)` when quality is enabled; the historical two-tensor contract is unaffected. The new trainer checks selected-channel raw observed masks before the backbone, dropping rows without a single valid pixel from model computation, BatchNorm, losses, optimizer and eligible accuracy metrics. All-invalid batches are skipped with no optimizer step. The metadata rows remain unchanged. The epoch records total, eligible, excluded-all-invalid count and empty batches; metrics and coverage are separate. Future common-cohort comparisons use E0's eligible IR1/WV/VIS mask, with common coverage and common MAE also logged. This handles PMW-only observations without changing any data split.

The inference method `CycloneModel.predict(...)` requires normalized inputs, explicit physical mask and eval mode. It filters invalid inputs and returns `status=insufficient_data` with null wind/category rather than a fabricated estimate. Entire-invalid inference and mixed eligible batches were tested. The original Phase 2 API is unchanged; smoke weights are not production-registered.

### Gating, dropout and losses

E2 uses a small reliability MLP from per-channel observed mean, mean absolute magnitude and validity fraction. Masked softmax gives zero weight to completely unavailable channels, unit sum over available channels and zero weights for wholly invalid samples. Gates initialize uniformly among available channels. They are diagnostic model weights, requiring future validation for learned reliability behavior.

The training-only E2 complete synthetic channel masking probabilities are `[0.00911458, 0.00911458, 0.13151042, 0.00911458]` in IR1/WV/VIS/PMW order, derived as 0.5 times Phase 3A sampled fully-missing frequency. Partial-region masking is also enabled with probability 0.10 and area fraction 0.15. Effective masks and fractions reflect synthetic masking, original observed masks are preserved, and the strongest observed channel is restored when synthetic dropout would erase the last valid pixel. No dropout is applied during validation/inference. The three configs use the same 10-kt scaled Smooth L1 objective, with regression-only E0/E1 and E2 weighted regression, CORAL BCE and differentiable cumulative probability consistency (1.0 / 1.0 / 0.2). E2 uses the existing train-only candidate intensity-bin and class weights for their respective losses; no sampling method, focal loss or additional balancing method was applied.

## 3. Real-data smoke results (GPU, FP32/AMP transitions)

All three primary experiments executed one bounded epoch of eight actual train frames and four validation frames on the RTX 3050 with CUDA AMP, batch size 4, zero DataLoader workers, fresh initialization, and identical sample keys. Two known all-invalid training frames (201401L, `atln_epac_wpac` rows 11420 and 11421) were deliberately included to exercise rejection. The other six had available IR1/WV. Validation rows 2244–2247 of source `all_2017` are July 2016 observations from 201701S, explicitly assigned `val` in v2; they are outside the 2017 historical test cohort. All three comparisons used the same eligible rows. Each smoke run completed two optimizer updates, no nonfinite gradient batches, and changed the regression head weights. No test split model inference, full training or tuning was performed in Phase 3B.

| Experiment | Train eligible / total | Excluded | Validation eligible / total | Updates | Wall s | Peak allocated GPU MiB | Peak reserved GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | 6/8 | 2 | 4/4 | 2 | 22.97 | 184.32 | 200.00 |
| E1 | 6/8 | 2 | 4/4 | 2 | 16.33 | 187.61 | 200.00 |
| E2 | 6/8 | 2 | 4/4 | 2 | 16.68 | 191.56 | 202.00 |

Wall time includes mounted HDF5 data access, CPU preparation, training and validation; CUDA memory is PyTorch observed peak allocated/reserved bytes, and excludes other processes/driver context. Timings are limited smoke measurements, not a full-run performance benchmark. Input tensors after exclusions were `(3,3,201,201)` for E0 and `(3,4,201,201)` for E1/E2. Regression output `(3,)` for all, ordinal E2 `(3,7)`, embeddings `(3,1280)` and `(3,1344)`, gate diagnostics `(3,3)` / `(3,4)`. AMP scaler was enabled for each. The three checkpoint files were approximately 48.6, 48.6 and 48.8 MB including optimizer/RNG/progress.

| Experiment | Train mean total | Regression | Ordinal | Consistency | Validation total | Validation MAE kt (4 frames) |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 1.661467 | 1.661467 | 0 | 0 | 1.175000 | 16.75000 |
| E1 | 1.656779 | 1.656779 | 0 | 0 | 1.171875 | 16.71875 |
| E2 | 3.411223 | 2.791494 | 0.611379 | 0.041752 | 1.754170 | 16.71875 |

Losses above are reported as eligible-count-weighted means of batch objectives. E2 validation ordinal loss 0.574688 and consistency 0.038034. E2 synthetic masking removed 11,767 originally observed pixels across the two training batches and none in validation. The ordinal probability sum was checked in each applicable smoke batch. E2 pre-clipping gradient norms were approximately 4.05 and 18.58, both finite; gradient norm cap 5 was implemented. E2 example gates moved from uniform 0.25 to near-uniform learnable values after one optimizer step. These values and the four-frame validation MAE establish **functional execution only**. No performance improvement, architecture ranking or final-model selection is claimed. Do not use these smoke checkpoints for production or as full training initialization.

Smoke outputs: [E0 manifest and epoch record](reports/phase3b/smoke_e0_v1/run_manifest.json), [E0 epoch](reports/phase3b/smoke_e0_v1/epoch_0001.json), [E1 manifest](reports/phase3b/smoke_e1_v1/run_manifest.json), [E1 epoch](reports/phase3b/smoke_e1_v1/epoch_0001.json), [E2 epoch-one](reports/phase3b/smoke_e2_v1/epoch_0001.json), [E2 run manifest](reports/phase3b/smoke_e2_v1/run_manifest.json). Each epoch record contains all batch losses, input/output shapes, gating/fractions, gradients, coverage and runtime.

### Checkpoint and inference verification

Loaded the actual E2 epoch-one checkpoint strictly. Every model tensor matched the saved state, 222 AdamW optimizer-state entries were restored, scheduler last epoch and AMP scaler state matched (scale 1,024, growth tracker 2), and progress restored epoch 1 / two updates. Four actual train rows were read through the loaded model. For `atln_epac_wpac` row 108 with missing VIS, its gate was exactly zero and the other gate weights summed to one. Row 11420 returned `insufficient_data` with null Vmax; ordinal probabilities summed to one for eligible observations. These are untrained research smoke results. See [checkpoint restoration verification](reports/phase3b/smoke_e2_v1/checkpoint_resume_verification.json).

The actual CLI resumed E2 for **one additional bounded smoke epoch**, preserving epoch one and writing a separate epoch-two checkpoint and metrics. Epoch-two progress restored and advanced from 2 to 4 optimizer updates, train/validation coverage remained 6/8 and 4/4. E2 resumed common eligibility was 6 train / 4 validation, matching primary E0 eligibility. Mean train components were total 3.434424, regression 2.798076, ordinal 0.628022, consistency 0.041627; the epoch wall time was 17.79 seconds and peak allocated 190.45 MiB. No full training or test selection was undertaken. The additional epoch is solely resume verification, excluded from the equal-budget first-epoch comparison. [E2 resumed epoch](reports/phase3b/smoke_e2_v1/epoch_0002.json). Smoke and full checkpoint modes are mutually incompatible by design. The new runner logs common-cohort metrics directly; the first three smoke runs had identical eligible membership since E0 channels are a subset of E1/E2 and all observed counts matched.

## 4. Phase 3C infrastructure and Colab instructions

Three configs have the same seed, corrected split and initialization, batch size 4 (adjustable), workers 0, AdamW LR 3e-4/weight decay 1e-4, AMP CUDA/CPU FP32 fallback, gradient clipping, ReduceLROnPlateau using validation MAE, and a 20-epoch full budget with early stopping patience 5. Full training requires explicit `--full-train`; default CLI uses one bounded smoke epoch. Best and versioned per-epoch checkpoints preserve scheduler, optimizer, scaler, model, RNG, and progress with provenance and separate smoke/full mode. Epoch-boundary resumes restore per-epoch seeded DataLoaders. Validation coverage, common coverage/errors, losses and selection metric are recorded. MLflow is optional; the existing isolated MLflow 3.19.0 overlay was exercised against local tracking using actual E2 smoke results, verification run `6775a630b13644c88d6cabc334fd73f8`. See [tracking verification](reports/phase3b/smoke_e2_v1/tracking_verification.json).

Open [notebooks/11_phase3c_training_colab.ipynb](notebooks/11_phase3c_training_colab.ipynb), place updated Phase 3B source and Phase 3A data artifacts in `PROJECT_ROOT` on Drive, select E0/E1/E2, choose a unique `RUN_ID`, and verify GPU/RAM/disk/dependencies. Defaults are smoke, copy disabled, optional local tracking disabled and batch size 4. The notebook can copy only required train/validation HDF5s to local SSD after explicit approval and capacity check, skipping existing matching-size files. Then run the configured CLI and inspect persistent metrics and checkpoint paths on Drive. Full mode requires separate authorization using both `RUN_FULL_TRAINING=True` and the exact `FULL_TRAINING_AUTHORIZATION='AUTHORIZE PHASE 3C FULL TRAINING'`. Notebook schema and all Python cells were validated locally. No live Colab execution or full-scale training was performed. See [PHASE_3_TRAINING_CONFIGS.md](PHASE_3_TRAINING_CONFIGS.md) for precise Windows and Colab commands, budget and resume usage.

## 5. Created and modified files

| Path | Role |
|---|---|
| `src/data/quality_policy.py` | Observed quality, eligibility and training-only synthetic effective masks. |
| `src/models/multimodal.py` | Configurable shared EfficientNet-B0, adapted stem, regression, optional CORAL, embedding and insufficient-data prediction. |
| `src/models/fusion.py` | Lightweight reliability gate and local/global pooling. |
| `src/models/ordinal.py` | Existing threshold categories, ordered cutpoints, ordinal targets/decode/eight-class probabilities. |
| `src/models/multitask_loss.py` | Standard/weighted scaled Huber, ordinal BCE, differentiable consistency. |
| `src/training/experiment.py`, `src/training/checkpoint.py`, `src/training/train_phase3.py`, `src/training/__init__.py` | Validated E0/E1/E2 configs and provenance, resumable checkpoint and bounded/full-mode guarded runner. |
| `configs/phase3/E0.yaml`, `E1.yaml`, `E2.yaml` | Exactly three primary experiments. |
| `tests/test_phase3b.py` | Focused architecture, attention, all-invalid, mask/dropout, ordinal, loss, gradient, checkpoint, common-coverage and config tests. |
| `notebooks/11_phase3c_training_colab.ipynb` | Smoke-default, guarded full training, GPU/storage/Drive setup and persistent metrics. |
| `reports/phase3b/` | Actual three smoke run directories, E2 resumption/verification, local tracking, four checkpoint files; ignored by Git. |
| `.gitignore` | Ignore Phase 3B generated results/checkpoints. |
| `README.md`, `PROJECT_STATUS.md`, `DECISION_LOG.md` | Updated project documentation. |
| `PHASE_3B_COMPLETION_REPORT.md`, `PHASE_3_MODEL_ARCHITECTURE.md`, `PHASE_3_TRAINING_CONFIGS.md` | Required documentation and research engineering decisions. |

Original `src/models/classifier.py`, inference engine, dataset contracts and Phase 3A files remain intact. No new runtime dependencies or external weights were installed.

## 6. Verification and acceptance status

Commands used the verified Python interpreter and `$env:PYTHONPATH='.phase1-deps'`, `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'`. Actual mounted-data runs used read-only Drive access. One initial assertion in the new gate unit test compared a gradient-bearing scalar to `pytest.approx`, causing the test library to attempt a NumPy conversion; the assertion was corrected to extract the scalar. Subsequent complete test suites passed. No model behavior changed for that correction.

| Check | Outcome |
|---|---|
| Actual `python -m src.training.train_phase3 --experiment E0 --output reports/phase3b/smoke_e0_v1 --device cuda` | Passed, smoke only. |
| E1 and E2 same invocation with corresponding experiment/output | Passed, smoke only. |
| Actual E2 `--resume .../checkpoint_epoch_0001.pt` in same run | Passed, second bounded smoke epoch only. |
| Checkpoint strict restore, optimizer/scheduler/scaler and real all-invalid/missing channel prediction | Passed. |
| Local optional MLflow check from measured E2 epoch | Passed. |
| `python -m compileall -q src tests notebooks`, notebook nbformat/AST | Passed. |
| Scoped Git diff check on existing changed tracked text | Passed (line-ending warnings only). |
| Final full pytest | 61 passed in 13.42 seconds; 0 failed, 0 skipped. |
| Live Colab runtime and full training budget | Not verified. |
| Historical model/index/Phase 2 benchmark reproduction | Original hashes retained; no expensive full re-evaluation repeated. |

## 7. Remaining limitations and readiness

**Ready for the separately authorized Phase 3C training phase.** The implementation, v2 artifact reuse, mask policy, learnable gate, CORAL/consistency objective, candidate weights and GPU smoke are verified. Proceed with the three primary configurations only and select/compare using the training budget and independent validation, including eligible and common-cohort coverage. Full model quality and learned reliability behavior remain unverified. The existing normalization represents a 768-frame sampled training estimate; it remains an acceptable initial experiment choice without refitting on validation or test. Wind averaging remains unresolved and categories provisional. Mounted Drive throughput and Colab resource capacity should be checked before full training. The legacy Git history cleanup remains separate pending authorization. No full training, new historical weights, additional architectures, forecasting/detection, knowledge distillation, frontend or deployment occurred. Phase 3B stops at this boundary.

### Final integrity and test result

**61 passed in 13.42 seconds, 0 failed and 0 skipped** in the final complete `python -m pytest tests -q` run, comprising the previous 46 and 15 Phase 3B tests. The final verification reconfirmed all 24 recovered hashes, original local stats/index, all four original Phase 2 result SHA-256 values, the corrected v2 index, original Phase 3A alignment and training-only stats/sample/quality provenance, and exact common source-row selection. All eight real optimizer updates were accounted for (two per primary smoke, plus two E2 resume updates), with four new mode-marked smoke checkpoints. Git HEAD is still `fad177b27a26f195fecd9045aa883ff7a2d3b8a1`; existing working-tree changes and historical raw-file deletion entries were retained. No new files were deleted, staged, committed, pushed or history rewritten.
