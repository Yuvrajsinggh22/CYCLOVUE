# CYCLOVUE project status

**Date:** 2026-12-23 (local time)  
**Current phase:** Phase 3C — Quality-preserving training optimization (implemented and locally verified; Colab execution pending)

| Area | Status | Evidence |
|---|---|---|
| Historical artifacts | Verified | All 24 recovered files, legacy index/stats and four Phase 2 result hashes preserved. |
| Phase 2 full benchmark | Verified | 4,480 holdout frames, 92 storms, 13,440 predictions; all historical errors reproduced previously. No expensive re-evaluation in Phase 3B. |
| TCIR v2 split | Verified | 75,079 frames; train 60,059, validation 10,540, test 4,480; storm-disjoint. |
| Phase 3A regional alignment | Verified | 3,711 matched frames across 87 storms, 98.89% IO coverage; all rows preserved. Offline metadata. |
| Four-channel normalization, masks and weights | Verified | Reuse original 768 training-only samples from 74 storms; no new normalization fit. |
| E0/E1/E2 architecture | Passed | Shared fresh EfficientNet-B0; parameters 4,008,829 / 4,010,269 / 4,026,360. Masks, gate, local-global and CORAL/consistency verified. |
| All-invalid policy | Passed | Excluded before CNN/loss, empty batch safe, new inference returns insufficient-data and null wind/category. |
| Real GPU smoke | Passed | E0/E1/E2 completed same source rows, six eligible and two excluded train observations, four eligible validation each; two optimizer updates per experiment. E2 bounded resume advanced to four updates total. |
| Training and checkpoint infrastructure | Passed | CLI default smoke, validated train/val-only full config, AMP, AdamW, scheduling, early stopping, checkpoint restoration. Actual scaler/scheduler/optimizer restored. |
| Tests | Passed | 61 passed, 0 failed or skipped. |
| Local MLflow | Passed | Optional tracking verified with actual E2 smoke records. |
| Colab runtime and full training | Not verified | Smoke-default guarded notebook syntax and schema validated; full training pending explicit Phase 3C authorization. |
| Wind convention and global coverage | Partial | Agency measurements retained offline; labels remain provisional. |
| Git history | Open | Original oversized raw blobs retained; cleanup requires explicit approval. |

## Preserved baseline benchmark

| Model | Recomputed MAE (kt) | Recomputed RMSE (kt) |
|---|---:|---:|
| EfficientNet-B0 | 7.367815 | 9.822040 |
| MobileNetV2 | 7.402080 | 9.970166 |
| ResNet50 | 7.801613 | 10.573417 |

These are Phase 2 historical results and weights, never used as Phase 3 model initialization. E0/E1/E2 smoke results verify execution and do not demonstrate improved performance. Full training and model selection remain Phase 3C work, using v2 train/validation and untouched historical holdout.

## Current deliverables

- [Phase 3B completion report](PHASE_3B_COMPLETION_REPORT.md), [architecture](PHASE_3_MODEL_ARCHITECTURE.md), [training configurations](PHASE_3_TRAINING_CONFIGS.md), [Phase 3C Colab notebook](notebooks/11_phase3c_training_colab.ipynb).
- `src/data/quality_policy.py`, `src/models/multimodal.py`, `fusion.py`, `ordinal.py`, `multitask_loss.py`, `src/training/`, `configs/phase3/{E0,E1,E2}.yaml` and `tests/test_phase3b.py`.
- `reports/phase3b/` holds real smoke manifests, batch losses and four smoke checkpoints, E2 checkpoint/inference verification and local MLflow results.
- [Phase 3A completion report](PHASE_3A_COMPLETION_REPORT.md), [alignment report](TCIR_IBTRACS_ALIGNMENT_REPORT.md), [Phase 2 completion report](PHASE_2_COMPLETION_REPORT.md), [historical benchmark](MODEL_BENCHMARK_REPORT.md), [failure analysis](MODEL_FAILURE_ANALYSIS.md), [Phase 1 report](PHASE_1_COMPLETION_REPORT.md).
- [README](README.md) and [decision log](DECISION_LOG.md).

**Phase 3C is authorized and optimized.** The new Colab notebook and source bundle are staged in `My Drive/CYCLOVUE/phase3c_optimized_v1`. The local CUDA pilot and regression checks verify execution. Colab browser initialization failed, so full E2/E0 training and Colab runtime measurements remain pending. See [Phase 3C optimization report](PHASE_3C_OPTIMIZATION_REPORT.md) and [optimized Colab notebook](notebooks/12_phase3c_optimized_training_colab.ipynb).
