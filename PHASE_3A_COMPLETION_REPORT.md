# CYCLOVUE — Phase 3A Completion Report

**Phase:** Data Integration and Training Preparation  
**Date:** 2026-12-23 (local time)  
**Status:** Complete, with documented regional coverage, sampled-normalization and runtime limitations.

## 1. Initial state and implementation summary

The Phase 1 and Phase 2 audit, reports, decision log, README, existing source, configurations, tests, recovered artifacts and Git working tree were reviewed. The corrected TCIR index contained exactly 75,079 frames from 1,379 storm IDs. Training/validation/test held 60,059/10,540/4,480 frames and 1,101/186/92 IDs respectively. All 24 recovered artifact checksums matched; the Phase 2 benchmark run manifest was complete with 13,440 predictions. No historical artifacts or predictions were overwritten. The existing Windows Python 3.13.7 environment with the `.phase1-deps` overlay was reused. The configured Google Drive root was accessible using authorized read-only commands. The IBTrACS CSV and three TCIR HDF5 files were found. Local disk reported approximately 11.4 GB free on C: and 30.4 GB free on D: at the final check, so a full 48.5 GB copy was unnecessary and impractical. No package stack replacement or dataset download/copy was performed.

The implementation proceeded in five steps: (1) conservative storm identity crosswalk and full frame metadata alignment, (2) three/four physical channel modes and raw validity masks, (3) streaming training-only normalization, (4) imbalance analysis, loading measurements and executable Colab preparation, and (5) real-data and synthetic verification. All work stayed within Phase 3A.

## 2. TCIR and IBTrACS integration

The actual regional CSV contained 62,848 records after the units row. The pipeline explicitly handles UTC, missing values, basin codes (including literal `NA`), agency wind/pressure and coordinate fields, and main-track selection. The identity policy derives an ATCF candidate from the TCIR storm ID, requires a unique SID and at least two exact compatible timestamp/position anchors within 100 km, then matches individual frames at exact timestamp within 100 km or, when no exact time exists, nearest within 3 hours and 75 km. Ambiguous candidates are rejected. Longitude conversion uses `[-180,180)` derived values and Haversine distance, conserving original coordinates.

| Split | TCIR frames | Matched frames | Exact | Approx. | Unmatched frames | Matched storms / total |
|---|---:|---:|---:|---:|---:|---:|
| Train | 60,059 | 3,088 | 3,086 | 2 | 56,971 | 71 / 1,101 |
| Validation | 10,540 | 434 | 434 | 0 | 10,106 | 10 / 186 |
| Test | 4,480 | 189 | 188 | 1 | 4,291 | 6 / 92 |
| All | 75,079 | 3,711 | 3,708 | 3 | 71,368 | 87 / 1,379 |

Zero ambiguous frames or ambiguous-only storms occurred in the actual dataset; ambiguous identity and observation rejection are covered in tests. There are 1292 unmatched-only storms. Indian Ocean (TCIR IO) coverage is 3,286/3,323 frames (98.89%) and 79/79 storm identities, including all 118 historical IO test frames. Western Pacific coverage is 425/21,426 frames, eight storm identities. Other TCIR basins have no accepted matches in this regional file. The complete aligned table retained every original index column and row, original Vmax, source position and v2 split. Verified zero duplicate source keys, zero TCIR storm overlap and zero matched IBTrACS SID overlap across splits.

See [TCIR–IBTrACS Alignment Report](TCIR_IBTRACS_ALIGNMENT_REPORT.md) for detailed coverage, match reasons, approximate records, agency provenance, technical sources, and input restrictions. All accepted records include match status/quality and signed temporal/geographical differences. The IBTrACS source and versioned output checksums are recorded in the [manifest](data/metadata/tcir_ibtracs_aligned_v1_manifest.json).

### Wind convention and leakage policy

IBTrACS documentation specifies one-minute USA winds, three-minute New Delhi winds and agency-dependent WMO winds. TCIR describes JTWC/HURDAT2 Vmax sources; their agency conventions are one-minute sustained winds, compared with IMD's three-minute convention. Row-level convention harmonization for the entire TCIR extended cohort remains unverified. Agency-specific original values are retained without wind conversion, and severity labels remain provisional. The alignment includes one approximate +3-hour IB observation, flagged by signed time difference. It is future metadata and is prohibited as contemporaneous or retrospective model input. Even a past/exact best-track value may have been reanalyzed with future observations. Later forecasting must audit causal availability independently. No best-track measurements, timestamps, locations, target-derived values or future records enter the current satellite intensity model. The dataset returns selected satellite pixels and TCIR Vmax target, with optional availability masks only.

## 3. Four-channel pipeline and historical compatibility

`src/data/channels.py` defines canonical IR1/WV/VIS/PMW physical channel order and three named modes. `src/config.py` accepts their explicit selection, and `TCIRDataset` validates and projects the new four-channel training statistics to the requested subset. The historical default `[0,1,2]` and historical index/statistics configuration are unchanged. New modes require a training-only stats artifact; versioned normalization includes the corrected index hash, which is checked when the dataset loads its index from disk.

| Input mode | Physical channel indices | Per-image shape |
|---|---|---|
| `ir1_wv_vis` | 0, 1, 2 | 3 × 201 × 201 |
| `ir1_wv_pmw` | 0, 1, 3 | 3 × 201 × 201 |
| `ir1_wv_vis_pmw` | 0, 1, 2, 3 | 4 × 201 × 201 |

The optional `return_quality=True` output is `(image, target, observed_mask, quality)`. Mask is uint8 with 1 for observed finite physical pixels and 0 for NaN, infinity or PMW `abs(value)>1e10`. Validity is calculated before z-score and missing-value imputation. `quality` contains channel availability and valid fractions. Invalid normalized pixels are set to zero, while true observed zero pixels keep mask 1. The default two-tensor return is preserved. Phase 2's historical model preprocessing and architecture factories were left intact; new channel modes do not modify any CNN or enable additional model inputs.

## 4. Training-only normalization — actual measurements

The normalization was fitted from a **768-frame sample of the 60,059-frame corrected training split**, representing 74 distinct training storms, all 12 storm-first-year strata (2003–2014) and all six TCIR basins. Sampling was proportional by source file and storm-first-year, using seed 42, random contiguous candidate blocks up to 16 frames, sorted by source position for HDF5 access. There were 505 samples from `atln_epac_wpac` and 263 from `cpac_io_sh`. No 2017 holdout frame, validation observation, or IBTrACS value was used to fit stats. Every source-row pointer was re-joined to the corrected index and independently verified as train. The exact deterministic sample was reproduced from the seed and index, and pixel totals and moments independently recomputed from cached block aggregates. Population variance used streamed float64 pixel sums, squared sums and valid counts. The output includes dataset index, sample and quality file SHA-256 hashes, version, fit split, timing and thresholds.

| Physical channel | Mean | Std | Valid pixels | Missing/invalid pixels | Valid fraction |
|---|---:|---:|---:|---:|---:|
| IR1 | 267.264835 | 27.155428 | 30,427,780 | 600,188 | 98.07% |
| WV | 235.890277 | 11.641256 | 30,462,157 | 565,811 | 98.18% |
| VIS | 0.460588 | 0.690016 | 20,207,784 | 10,820,184 | 65.13% |
| PMW | 0.493834 | 1.490871 | 30,461,302 | 566,666 | 98.17% |

There are 31,027,968 potential pixels per channel (768 × 201 × 201); valid + invalid counts reconcile exactly. All four means and standard deviations are finite and positive standard deviations. The new stats SHA-256 is `c84958793577a9531c618b9aa32dfd86566eddad8625d318ba1111af400bd466`. Historical stats remain byte-identical. The estimate covers roughly 1.28% of training frames and is explicitly sampled, with within-block storm dependence; it is not a full-image census. For a larger train-only sample or full scan, use an unused versioned path and local fast storage as available. The current artifact is suitable for initial Phase 3B preparation; expanding the estimate is optional and must remain train-only.

### Sampled missingness patterns

| Channel | Fully available frames | Partially missing frames | Fully missing frames |
|---|---:|---:|---:|
| IR1 | 678 | 76 | 14 |
| WV | 753 | 1 | 14 |
| VIS | 410 | 156 | 202 |
| PMW | 748 | 6 | 14 |

Fourteen sampled frames from storm `201401L` have all four physical channels missing. These records remain preserved, and their masks explicitly flag absence; a later training protocol should establish an explicit all-invalid sample handling rule before training, preserving auditability. Missing VIS is observed missingness, not a verified day/night label. No synthetic dropout or missing-modality model was implemented. All real satellite samples and normalized inputs remained finite after imputation.

### Real validation

Six actual training observations across both multi-year sources were checked for each input mode (18 mode checks). Raw validity masks matched independently computed finite/PMW validity at every pixel. Real `cpac_io_sh` source row 16093 contained 201 PMW sentinel pixels; the PMW channel valid fraction was 0.99502486 after masking. The raw PMW zero observations remained valid, with 16,396 valid raw zero pixels in that example. A historical `all_2017` sample normalized by the original default dataset was exactly equal to Phase 2's historical preprocessing engine. The existing test suite and Phase 2 artifacts remained unchanged. The full real verification results are in [phase3a_real_mask_verification_v1.json](data/metadata/phase3a_real_mask_verification_v1.json).

## 5. Full training imbalance and candidate weights

The label analysis used all 60,059 training observations and 1,101 training storms. Vmax range is 10–170 kt, mean 48.32, median 40 and 90th/95th percentiles 90/110 kt. Storm frame counts range 3–191, median 51, mean 54.55. Weak (<34 kt) observations number 23,849 across 1,089 storms; extreme (≥90 kt) 7,057 across 344 storms; and super (≥120 kt) 1,934 across 165 storms. Subgroups overlap at storm level. Class weights are candidate inverse-frequency weights and intensity-bin regression weights use inverse square-root frequency. Each is independently normalized to frame-weighted mean one; they are intended for separate future loss choices and have not been applied or combined.

| Provisional threshold category | Frames | Storms | Candidate class weight |
|---|---:|---:|---:|
| Below Depression | 1,215 | 271 | 6.179 |
| D | 12,765 | 1,016 | 0.588 |
| DD | 9,869 | 1,070 | 0.761 |
| CS | 13,490 | 999 | 0.557 |
| SCS | 8,755 | 728 | 0.857 |
| VSCS | 6,908 | 532 | 1.087 |
| ESCS | 5,123 | 344 | 1.465 |
| SuCS | 1,934 | 165 | 3.882 |

| Vmax bin (kt) | Frames | Candidate regression weight |
|---|---:|---:|
| <34 | 23,849 | 0.774 |
| 34–<64 | 22,245 | 0.802 |
| 64–<90 | 6,908 | 1.439 |
| 90–<120 | 5,123 | 1.671 |
| ≥120 | 1,934 | 2.719 |

The [summary JSON](data/metadata/training_imbalance_v1/summary.json), [class weight CSV](data/metadata/training_imbalance_v1/category_weights.csv), [intensity weight CSV](data/metadata/training_imbalance_v1/intensity_bin_weights.csv), full [storm counts](data/metadata/training_imbalance_v1/per_storm.csv), [channel missingness table](data/metadata/training_imbalance_v1/channel_missingness.csv) and [intensity distribution](data/metadata/training_imbalance_v1/vmax_distribution.csv) provide machine-readable results. Plots: [training intensity](data/metadata/training_imbalance_v1/training_intensity.png) and [storm representation and sampled channel quality](data/metadata/training_imbalance_v1/training_quality.png). Both rendered plots were visually inspected.

## 6. HDF5 loading performance and Colab preparation

The normalization read ~496 MB of selected physical image payload (768×201×201×4×4 bytes), distributed over 63 cached contiguous blocks. Actual wall time was 505.38 s, with 503.97 s in mounted-source reads and 1.07 s in statistics computation. This confirms remote reads dominate in the local environment. In comparison, repeated small reads following normalization were much faster, likely because of mount caching. The following timings used eight actual contiguous frames from each source, `num_workers=0`, and verified normalized image/observed mask BCHW shapes `(8,4,201,201)`.

| Source | Contiguous 8-frame read | Repeated individual reads | Four-channel DataLoader batch |
|---|---:|---:|---:|
| atln_epac_wpac (rows 106–113) | 17.73 ms | 14.90 ms | 60.08 ms |
| cpac_io_sh (rows 147–154) | 15.65 ms | 13.60 ms | 36.20 ms |

These are small, warm-cache-sensitive measurements. They do not establish a full-epoch throughput guarantee or show that individual reads outperform sequential uncached reads. See [loading benchmark JSON](data/metadata/phase3a_loading_benchmark_v1.json). For preparation use source-ordered blocks and resumable aggregates. For later training, if authorized and disk capacity permits, copy only the required HDF5 files once to fast Colab ephemeral storage, verify available disk and file sizes, then reuse local copies. If storage is insufficient, use mounted Drive, conservative DataLoader workers, and source-aware batches to limit random I/O. No raw dataset copy was performed during Phase 3A.

[Colab data preparation notebook](notebooks/10_phase3a_data_preparation_colab.ipynb) contains 12 cells for Drive mount, project path configuration, dependency/runtime/resource verification, explicit opt-in local copy, immutable alignment and normalization outputs, imbalance analysis, all three dataset/DataLoader mode checks, benchmark and persistent Drive export. Notebook JSON was validated with nbformat and each Python cell parsed successfully. Live Colab runtime execution was unavailable and remains **not verified**.

Exact manual setup: place the updated Phase 3A project on your Drive, open the notebook in Colab, set `PROJECT_ROOT`, `DRIVE_RAW`, `INDEX`, and unique `RUN_ID`, then run cells in order. CPU is adequate for metadata and stats. Leave `COPY_APPROVED=False` unless sufficient storage and copying are explicitly authorized. Optional installs are disabled to preserve the runtime's working CUDA stack. If compatible scientific packages need installation, enable the dedicated ephemeral environment cell, restart, and rerun with it disabled. All generated outputs are stored beneath the unique Drive run directory. See README for Windows commands and the explicit `config.local.yaml` v2 example.

## 7. Files created and modified

| Path | Scope |
|---|---|
| `src/data/ibtracs_alignment.py` | Reusable CSV normalization, identity and frame alignment, provenance/coverage export. |
| `src/data/normalization_v2.py` | Train-only stratified block sampling, streaming moments, cached ordered reads, versioned quality and sample manifests. |
| `src/data/training_imbalance.py` | All-train target/category/storm analysis, candidate weights, sampled channel quality, plots. |
| `src/data/loading_benchmark.py` | Real representative source reads and four-channel DataLoader timings. |
| `src/data/channels.py`, `src/data/tcir_dataset.py`, `src/data/normalization.py`, `src/config.py`, `config.yaml` | Extended mode support, validated stats projection, mask and quality output, historical defaults retained. |
| `tests/test_phase3a.py` | 12 regression tests for parsing, alignment, ambiguity, geography, storm integrity, mask/sentinel, all channel modes, train-only fit, legacy compatibility and weight normalization. |
| `notebooks/10_phase3a_data_preparation_colab.ipynb` | Reusable Colab preparation notebook without training. |
| `data/metadata/tcir_ibtracs_aligned_v1*` | Versioned aligned observations, crosswalk, coverage and input/output hashes. |
| `data/metadata/normalization_stats_v2_4ch*` | Fitted stats, exact sample and per-frame quality/moments; 63 cached blocks. |
| `data/metadata/training_imbalance_v1/` | Summary JSON, machine-readable class/bin/storm/quality distributions and figures. |
| `data/metadata/phase3a_loading_benchmark_v1.json`, `phase3a_real_mask_verification_v1.json` | Actual integration measurements and mask verification. |
| `README.md`, `PROJECT_STATUS.md`, `DECISION_LOG.md`, `TCIR_IBTRACS_ALIGNMENT_REPORT.md`, `PHASE_3A_COMPLETION_REPORT.md` | Updated project documentation and acceptance report. |

## 8. Verification outcomes and final integrity

The original 34 Phase 1/2 tests and 12 Phase 3A tests passed. Executed using the actual Python interpreter, `.phase1-deps`, and `$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'` with authorized read access to Drive where needed.

| Command/check | Outcome |
|---|---|
| `python -m src.data.ibtracs_alignment` | Passed, full 75,079-row alignment with actual regional CSV. |
| `python -m src.data.normalization_v2 --sample-size 768 --seed 42 --block-size 16` | Passed, all sampled train blocks completed, all four statistics finite. |
| `python -m src.data.training_imbalance` | Passed, all 60,059 training labels, 1,101 storms; sampled channel quality and two plots. |
| `python -m src.data.loading_benchmark --batch-size 8` | Passed, actual two-source HDF5/DataLoader smoke and timing. |
| `python -m pytest tests/test_phase3a.py -q` | 12 passed. |
| Final `python -m pytest tests -q` | **46 passed in 10.75 s; 0 failed and 0 skipped.** |
| Actual mask and legacy preprocessing verification | Passed, six observations × three modes and exact historical input. |
| `python -m compileall -q src tests notebooks`, nbformat/AST validation | Passed. |
| Final SHA-256, cohort, cache and statistical integrity checks | Passed. |
| Scoped Git diff whitespace check | Passed (line ending warnings only). |
| Full training-pixel missingness census / Colab live execution | Not verified; sampled quality and executable local notebook provided. |

All 24 recovered artifact hashes, the original local historical index and normalization, the corrected index, and four recorded Phase 2 output hashes (`run_manifest.json`, `predictions.csv`, `evaluation_metrics.json` and `historical_comparison.csv`) matched after Phase 3A. No full benchmark evaluation was rerun, and no architecture or model weights were modified. Git remains at `fad177b27a26f195fecd9045aa883ff7a2d3b8a1`; initial raw-file deletion entries and uncommitted changes were preserved. No files were deleted, committed, pushed or history rewritten during Phase 3A. The large historical Git blob remediation remains blocked pending explicit approval.

## 9. Phase 3B readiness and unresolved issues

**Ready for Phase 3B upon separate authorization.** The initial training-only four-channel normalization, explicit validity masks, configurable channel modes and candidate weights are prepared and verified. Next-phase development should first explicitly define handling for all-invalid image observations, then build the authorized multimodal architecture and its training/evaluation protocol using the v2 split and versioned normalization. Preserve the historical test benchmark and validate architecture choices on validation storms. The sampled normalization is adequate for initial preparation but can be expanded on fast storage using a separate version. Global IBTrACS coverage and agency wind harmonization remain limited; the current regional metadata must not be interpreted as complete global data or as operational predictor input. Colab runtime execution and full-training-pixel missingness remain unverified. No Phase 3B architecture, training, gated fusion, ordinal classifier, consistency loss, forecasting, detection, frontend or deployment was performed.
