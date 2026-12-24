# CYCLOVUE Phase 3C — quality-preserving training optimization

## Execution status

The optimized pipeline is implemented, locally tested on CUDA and staged on the owner's private Google Drive. A live Colab runtime could not be controlled because the browser automation kernel failed to initialize with a missing-path error, including after reset. Full dataset caching, the Colab pilot and full E2/E0 training therefore remain pending. No final trained Phase 3C model or scientifically comparable full-validation performance is available yet.

## Optional E1 verification and support

E1's current configuration matches the archived Phase 3B E1 smoke manifest exactly. The four physical channels and four observed-mask planes feed the original EfficientNet-B0 regression architecture (4,010,269 parameters). Its original loss, disabled synthetic modality dropout, absence of gating/local-global fusion/CORAL, 20 epochs and patience 5 are preserved. The archived Phase 3B smoke completed one epoch and two optimizer updates. Architecture code and E1 configuration were unchanged during this update.

The notebook exposes `RUN_OPTIONAL_E1` before the pilot, defaulting to `False`. When enabled, E1 uses the same verified ImageNet initialization, fine-tuning optimizer, AMP, full corrected data, batch 16/32/64 trials, worker measurements, stability and VRAM criteria, validation and resumable checkpoint retention. A common stable batch across all three is selected when feasible. If no shared batch passes, E2 and E0 retain their mandatory common plan and E1 is skipped. The full runner independently requires a passing E1 trial at the actual common batch. E1 reports coverage, common-cohort and extreme-intensity errors, regression-derived category confusion, balanced accuracy and macro F1. CORAL metrics apply to E2, which retains the ordinal head.

The notebook now defaults to `RUN_FULL_TRAINING=False`. No full run or new E1 GPU pilot was initiated during this verification. The previously measured E2/E0 timings remain unchanged. The updated pilot reports separate mandatory and total planned timing estimates when E1 is selected. All 67 regression tests passed, including the new E1 architecture and pilot-validation checks. The updated notebook and matching source bundle were synchronized to the existing versioned Drive folder and SHA-256 verified.

## Scientific controls and run configuration

| Control | Implementation |
|---|---|
| Corrected dataset | 60,059 training, 10,540 validation and 4,480 reserved test observations. Complete storm-disjoint train/val cohorts per full epoch. |
| Input resolution and channels | Original 201 × 201 images, Phase 3A training-only normalization and observed validity. E0 retains its three-channel baseline. E2 retains IR1, WV, VIS, PMW and explicit mask planes. |
| E2 model | Existing gated reliability, training-only modality dropout, local-global fusion, nonnegative regression, CORAL and consistency loss. |
| Initialization | Both E2 and E0 start fresh from verified torchvision EfficientNet-B0 IMAGENET1K_V1. Three pretrained stem planes are preserved, PMW receives their mean and additional mask weights start at zero. |
| Fine-tuning | Entire backbone and new stem/heads train with AdamW. Backbone LR 0.0001, stem/head LR 0.0003, weight decay 0.0001. All are configurable through the shared runtime YAML. |
| Budget and evaluation | Maximum 20 epochs per model, early-stopping patience 5, ReduceLROnPlateau, gradient clipping at 5 and validation after every completed epoch. |
| Selection and monitoring | Common E0-eligible validation MAE for selection, model-specific and common coverage, extreme Vmax ≥90 kt MAE/bias, regression-derived category confusion and E2 ordinal confusion, accuracy, macro F1 and balanced accuracy. |
| Compute | CUDA AMP, channels-last memory format, float32 loss arithmetic, fused AdamW and nonblocking device transfers. |
| Data order | Full reproducible random permutation across train observations per epoch. HDF5 reads may be grouped within a sampled batch, with original batch order restored. |
| Batch and worker choice | Actual pilot must pass both E2 and E0 at the common batch, with measured throughput, memory headroom and finite-gradient checks. Benchmark 16/32/64 and worker counts 0/2/4. |
| Storage | Capacity-check one approved Colab SSD cache covering required raw sources. File identity, size, copy hash and timing are recorded, and matching files are reused on the same runtime. |
| Artifact policy | New dedicated run directories retain best_weights.pt, latest.pt and backup.pt plus every epoch JSON, configuration and provenance, including measured runtime sessions. Recovery requires same scientific settings and effective batch; runtime worker counts may change after a new pilot. |

Official weight file **efficientnet_b0_rwightman-7f5810bc.pth**, 21,444,401 bytes, SHA-256 `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`. The owner approved the official download and one capacity-checked Colab SSD copy. The original TCIR normalization and spatial resolution are used with the pretrained weights. [Torchvision EfficientNet-B0 documentation](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.efficientnet_b0.html).

## Actual local CUDA pilot

Environment: NVIDIA GeForce RTX 3050 6 GB Laptop GPU (6,441,926,656 total bytes, ~4.94–5.03 GiB free before corrected trials), PyTorch 2.11.0+cu128, Windows. Real training subset of 256 corrected training observations and 128 validation observations, each at original resolution. No test observations were used. Candidate model states were discarded after each trial. The sample was staged into one disposable local HDF5 containing 384 frames, 248,225,792 bytes. It took 41.60 seconds in the first pilot and 1.60 seconds in the repeated pilot with warmer storage caches. Both temporary files were removed by their owning pilot. These subset timings do not measure the full ~48.5 GB Colab cache.

The first pilot included DataLoader worker startup in its short validation interval, selected batch 32 and extrapolated 33.44 total hours. The corrected run measures steady validation separately from the startup cost. Its timing is still specific to this laptop and compact HDF5 sample. The full Colab pilot runs a larger representative cohort directly from the full dataset or its SSD cache.

### Corrected batch-size trials

All six candidates passed finite-gradient and VRAM headroom checks. The estimated epoch includes 60,059 training plus 10,540 validation observations, extrapolated from measured throughput.

| Model | Batch | Train frames/s | Val frames/s | Peak reserved GiB | Estimated epoch min |
|---|---:|---:|---:|---:|---:|
| E2 | **16** | 33.39 | 257.77 | 0.73 | 30.66 |
| E2 | 32 | 30.12 | 260.50 | 1.43 | 33.91 |
| E2 | 64 | 28.25 | 256.12 | 2.77 | 36.12 |
| E0 | **16** | 33.20 | 192.72 | 0.71 | 31.07 |
| E0 | 32 | 30.96 | 591.87 | 1.39 | 32.63 |
| E0 | 64 | 28.27 | 458.50 | 2.70 | 35.80 |

The corrected pilot selected **batch 16 and four workers** on the measured local runtime. The estimated complete 20-epoch budget across both E2 and E0 is **20.58 hours**, excluding full cache creation, checkpoint overhead and changes in epoch timing. Early stopping may shorten actual duration based on validation. There is no measured evidence yet that a Colab GPU can complete both full budgets within 6–8 hours.

| Loader workers | First pass seconds | Warm second pass frames/s |
|---:|---:|---:|
| 0 | 0.94 | 422.10 |
| 2 | 7.76 | 673.89 |
| 4 | 15.64 | 919.36 |

Selected E2 measured training over 256 frames took 7.67 seconds (0.15 seconds loader wait, 7.52 seconds processing and transfer). Selected E0 took 7.71 seconds (0.06 seconds loader wait, 7.65 seconds processing and transfer). Initial validation startup took 22.41 and 15.96 seconds respectively. Warm validation over all 128 selected validation frames took 0.50 and 0.66 seconds. The actual full-epoch timing on Colab will also be sensitive to physical HDF5 layout, random I/O, GPU type, CPU resources and runtime availability.

### Pilot learning and coverage observations

| Model | Train eligible | Measured optimizer updates | Validation eligible | Common MAE kt | Extreme MAE kt | Extreme bias kt | Regression category accuracy | Ordinal accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E2 | 256/256 | 16 | 128/128 | 24.32 | 64.19 | -64.19 | 25.78% | 17.19% |
| E0 | 256/256 | 16 | 128/128 | 23.93 | 63.79 | -63.79 | 25.78% | N/A |

Each selected candidate also made one warm-up update, and neither recorded nonfinite gradients. Both had 26 extreme-intensity validation observations. These preliminary values reflect a few pilot updates. They establish functioning metric paths and cannot establish full-model convergence or relative scientific performance. The sample happened to have 100% eligibility and does not characterize full-cohort coverage.

Raw measurements are in [first pilot report](reports/phase3c/local_rtx3050_pilot_v1/pilot_report.json) and [corrected pilot report](reports/phase3c/local_rtx3050_pilot_v2/pilot_report.json). Each includes actual per-candidate training and validation timings, batch metrics and source-row manifests.

## Colab execution handoff

Open `My Drive/CYCLOVUE/phase3c_optimized_v1/12_phase3c_optimized_training_colab.ipynb` in Google Colab, choose a GPU runtime, and run the notebook in order. The source bundle `phase3c_source_bundle_v1.zip` was uploaded into the same directory and checksum-verified. No raw HDF5 files or historical trained weights were included. The notebook imports the bundled code and metadata, checks GPU and free space, caches the original TCIR files once, and runs a full-source pilot with 512 training and 256 validation observations. It prints the actual GPU and VRAM, selected batch/workers, throughput, epoch and cache duration estimates. Full E2 then E0 launches only when `RUN_FULL_TRAINING=True` is explicitly selected. If estimated duration exceeds the target, the notebook retains the full budget and resumable checkpoints. E1 remains optional and disabled by default.

Colab runtime type and lifetime depend on resource availability. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html).

Run outputs are saved to the versioned Drive `runs/` directory. The first finished epoch produces the latest resumable checkpoint and the best weights. Subsequent epochs rotate the backup and persist complete metric records. Reopen the notebook and run again to resume after a runtime interruption whenever the new pilot passes the original batch. The test cohort remains reserved throughout.

### Verification and preservation

- Existing 61 tests and five new focused Phase 3C tests passed. The new checks cover batched exact-order reads and masks, pretrained adaptation, optimizer grouping, complete stochastic permutation, candidate selection, cache authorization/capacity/reuse and bounded checkpoint retention.
- Bundle archive integrity, file hashes, extracted code imports, corrected split counts, and weight provenance were verified. The bundle source configuration is identical to the local configuration.
- All 24 recovered historical artifacts matched their recorded SHA-256 hashes. The four Phase 2 historical benchmark hashes and the original Phase 3A normalization and aligned metadata hashes also matched. Historical model weights, metadata and benchmark results were preserved.
- The optimized notebook is staged with the bundle in its own versioned folder. The original project and prior notebooks remain present.
