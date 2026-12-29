# CYCLOVUE decision log

## 2026-12-21–22 — Phase 1 foundation decisions

| Decision | Rationale and consequences |
|---|---|
| Preserve original baseline inputs and outputs | Recover into `models/recovered_phase2/` with the original Drive directory structure. Keep existing local aborted logs, source and checkpoints intact. Historical index and original stats are the configuration defaults for baseline replay. |
| Canonical source channel order IR1/WV/VIS/PMW | Direct sampled distributions and the audit agree. A 20-frame CPAC/IO/SH sample showed 201 PMW sentinel pixels and zero in the other three channels. Shared operations use source channel number so reordering selected channels cannot move the filter to an unrelated plane. |
| Keep three-channel input | Architecture and historical weights require [0,1,2]. Apply z-score then zero-fill missing normalized pixels. Validate stats order, shape, finiteness and positive deviations. |
| Assign v2 splits by earliest observed TCIR storm year | Storm season IDs do not always encode first observed calendar year, so group across all HDF5s by exact cyclone ID and use the earliest valid TCIR timestamp. All storm observations follow the group, with the published historical year-window boundaries. This is storm-level chronology. A storm may extend beyond a year boundary. The observed timestamp is a dataset proxy for genesis. |
| Preserve all available source metadata | Use position in the original `info` table as matrix row, independent of pandas index labels. Keep raw longitude conventions; CPAC/SH use longitudes above 180° in some records. Preserve `data_set`, lat, lon, MSLP, R35_4qAVG. Keep missing optional fields null. |
| Quarantine records with invalid keys/targets | Missing/unparseable ID/time or Vmax outside (0,200] kt is unassigned and labeled. Keyed duplicates prefer a valid target, then source priority (large multi-year files before the repackaged 2017 file). All three sources are required to build v2. No such invalid frames or duplicates were encountered in the actual dataset. |
| Keep normalization versioned | New statistics go to a separate output and are computed only from the chosen training split. The original statistics are byte-preserved. Computing new v2 statistics at production sample size remains a subsequent experiment step. |
| Pin compatible numerical versions | NumPy 2.4.4 with pandas 2.2.2 caused a Windows native access violation. NumPy 2.2.6 and pandas 2.2.3 run the same merge successfully. A local ignored dependency overlay avoids changing global packages. |
| Use explicit config data mode/root and pass configured instance to Kaggle datasets | Existing callers use a shared loaded config. Env overrides permit host and mounted paths. The Kaggle launcher previously mutated a config object that newly constructed datasets ignored. |
| Retain archival files | Keep old code and notebook exports with archival status, prevent obsolete or shell-magic scripts from accidentally replacing artifacts, and repair legacy inspection entry points. |
| No Git history mutations | Confirmed large raw blobs remain in the initial commit. Existing uncommitted deletions and user changes stay intact. Document remediation separately and seek approval before executing it. |

## 2026-12-22 — Phase 2 evaluation decisions

| Decision | Research/engineering rationale |
|---|---|
| Preserve immutable historical evaluation membership | Use recovered original index and exact best weights, enrich only by one-to-one v2 source pointers and verify actual HDF5 metadata. Retain original train/validation leakage provenance. |
| Replay the historical normalization contract | Use original statistics and original VIS sentinel guard for baseline replay, while comparing the Phase 1 repaired result. All 4,480 test inputs were equivalent and no legacy VIS sentinel occurred. PMW remains outside model inputs. |
| Cache shared batch predictions | Read mounted source in source-row order once and forward identical tensors to all three models on GPU. Save atomic batches and require run signature compatibility before resume. Complete cohort required for scientific summary. |
| Define statistical evaluation at storm level | Retain frame-weighted metrics and report storm-balanced metrics. Use 2,000 reproducible cluster-bootstrap draws and pair identical source rows, avoiding frame independence assumptions. Exploratory paired CIs are not multiplicity-adjusted. |
| Preserve threshold category semantics | Keep continuous lower-inclusive cutoffs 17/28/34/48/64/90/120. Reject negative and nonfinite winds. Label category results provisional until TCIR 2017 wind conventions are agency-harmonized. |
| Document subgroups and confidence limits | Normalize longitude only in derived analysis; use IO plus northern geographic boundaries as a proxy, four storms in test. Use raw pre-imputation VIS missing fractions, not day/night labels. Weak <34, extreme >=90, super >=120 kt. Category severity distance >=2 defines severe under/overclassification. |
| Use bounded research API inputs | Base64 little-endian raw float32 BHWC. Limit 4 samples and 4 MB bodies, require exact channel labels and validated IDs, return version and quality flags, do not expose filesystem paths. Local only. |
| Isolate optional tracking | MLflow Skinny in a separate ignored `.phase2-deps` overlay. Preserve working Phase 1 packages and maintain CSV/JSON results independently of tracking. |
| Preserve evaluation and model selection provenance | Accuracy ranking is descriptive; keep archived per-architecture validation-best checkpoint policy. Consider smaller/faster and more accurate candidates in future independent validation. |

## 2026-12-23 — Phase 3A data integration and preparation decisions

| Decision | Rationale |
|---|---|
| Verify storm identity by unique ATCF/SID mapping and geographic anchors | Use the TCIR ID year/number/basin candidate, require at least two exact time/location anchors ≤100 km, reject competing SIDs, preserve unmatched TCIR imagery. Actual regional alignment covers 3,711 frames and 87 storms. |
| Exact timestamp priority and conservative near matches | Match exact within 100 km, only when absent allow closest ±3 h and 75 km, reject ties/conflicts. Record signed time offset and distance. All matched SIDs remain within one v2 split. |
| Keep agency-specific records as offline metadata | Wind convention differs among agencies, no arbitrary conversion. One positive time-offset match is explicitly future metadata. All IBTrACS records are excluded from contemporaneous image-model features. |
| Explicit physical input modes and observed-pixel masks | IR1/WV/VIS, IR1/WV/PMW, IR1/WV/VIS/PMW; default historical tuple and stats retained. Raw mask distinguishes valid zeros from imputation; future synthetic dropout is separate. |
| Sample training-only normalization for mounted I/O | Deterministic 768-frame sample across source and storm-first-year strata, seed 42, source-ordered blocks up to 16, exact sample and quality provenance plus resume cache. No validation/test statistics. Larger runs use new paths. |
| Preserve all-invalid samples and record quality | 14 sampled frames from storm 201401L have all modalities missing; Phase 3B must define an explicit handling policy before training. No filtering, dropout or training during this phase. |
| Candidate weights only | Inverse frequency for provisional severity classes, inverse square root frequency for fixed intensity bins, each sample-weight normalized to one. No balancing applied. |
| Colab local copy disabled by default | Mounted TCIR read dominated 505 s normalization. Notebook has explicit opt-in capacity-checked copies, CPU-compatible setup and persistent versioned Drive export. Local notebook syntax validated; live Colab runtime not executed. |

## 2026-12-23 — Phase 3B architecture and training decisions

| Decision | Rationale |
|---|---|
| Fresh shared EfficientNet-B0 initialization | Seed 42, weights=None; common backbone preserved across experiments, PMW initialized from mean of three fresh stem planes and explicit mask kernels zero-initialized. No downloads or historical checkpoint contamination. |
| Skip all-invalid selected-channel frames | Before model, BatchNorm, backward or optimizer; whole-invalid batch safely skipped. Preserve metadata, log exclusions and coverage. New inference returns insufficient_data with null wind/category. |
| Compare common eligible validation observations | Record own eligibility/MAE and common IR1/WV/VIS eligibility/MAE; E1/E2 PMW-only observations do not enter common cohort. Historical test not used for selection. |
| E2 lightweight reliability gate | Observed mean, absolute mean and valid fraction → small MLP. Unavailable channels zero contribution; finite normalized weights on available channels; gates are diagnostics. |
| Realistic training-only dropout | Complete probabilities from half observed training full-missing frequency; optional 0.10 partial-region probability/0.15 area. Keep original observed mask, restore best channel if synthetic masking would erase last observation. Validation/inference unchanged. |
| Shared local/global feature pooling | Tap 112×13×13 feature map, central 7×7 plus complete-map pooling and 64-dimensional projection joined to final 1,280 global features. No second CNN. |
| Nonnegative regression, ordered CORAL and consistency | Softplus Vmax with 40-kt training-median prior; ordered positive cutpoint gaps over seven thresholds for eight provisional labels. 10-kt scaled Huber; fixed train candidate weights; differentiable cumulative consistency, no hard thresholds in learning loss. |
| Exactly three primary configs | E0 clean v2 three-channel baseline; E1 four-channel + observed masks; E2 complete model. Equal future optimizer/epoch/split budget and validation-based selection. |
| Bounded default and guarded continuation | Real smoke one epoch each, E2 extra bounded checkpoint-resume test. Separate smoke/full provenance and checkpoint modes, explicit authorization for full Phase 3C; versioned checkpoints and local JSON/optional MLflow. |

## Phase 3C — quality-preserving runtime optimization

| Decision | Rationale |
|---|---|
| Verified ImageNet B0 initialization | Owner authorized official torchvision IMAGENET1K_V1 weights. Copy pretrained IR1/WV/VIS stem planes, initialize PMW with their mean and mask planes with zeros. All parameters train with separate backbone and new-stem/head learning rates. |
| Common measured batch | Benchmark 16/32/64 for E2 and E0, reject unstable or low-headroom candidates, minimize estimated combined epoch time. Keep effective batch across both models and resumed sessions. |
| Full random permutation and local cache | One capacity-checked authorized raw HDF5 copy on Colab; group contiguous reads within randomly selected batches and restore order. Preserve complete v2 cohorts and all quality masks. |
| Original training budget | Twenty validation-driven epochs and patience five, scheduler and clipping. E2 first, E0 second, E1 optional. Additional epochs require explicit authorization and recent validation improvement. |
| Bounded new checkpoint retention | Preserve best validation common-cohort weights, latest resumable checkpoint, one backup and all epoch metrics in a dedicated new run directory. |
| Runtime evidence and limitation | The local CUDA pilot is a representative subset timing exercise. Colab connection failed and the approved versioned notebook and source bundle are staged on Drive for direct Colab measurements and full training. |

## Phase 3C checkpoint recovery and selection

Select E2 epoch 11 for overall validation MAE, retain E0 epoch 6 as the high-intensity comparator and E1 epoch 8 for the four-channel comparison. The E2 advantage over E0 is 0.05735 kt on 10,521 shared validation frames. Keep the original downloads and their local SHA-256 inventory. Each backup represents epoch 1. E0 session records corroborate resumption after epoch 4. E2 skipped two nonfinite-gradient updates after selection. Wind averaging periods require harmonization before interpreting severity categories as operational labels. The test cohort remains reserved. [Closure evidence](PHASE_3C_TRAINING_COMPLETION_REPORT.md)
