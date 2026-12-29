# CYCLOVUE Phase 3C training completion report

**Phase 3C is closed for validation-based checkpoint selection.** All three experiments reached early stopping on the reported Colab Tesla T4 runtime. Local recovery verified their original architectures, epoch histories and best weights. The remaining integrity exception affects rollback. Each downloaded backup contains epoch 1, far earlier than the previous epoch specified by the retention policy.

## Checkpoint selection

| Run | Model | Parameters | Completed / best epoch | Best common MAE (kt) | Final common MAE (kt) | High-intensity MAE (kt) | Signed bias at high intensity (kt) |
|---|---|---:|---:|---:|---:|---:|---:|
| E0 | IR1, WV and VIS regression | 4,008,829 | 11 / 6 | 8.065755393973957 | 8.0725 | **11.6598** | −6.4290 |
| E1 | Four channels and masks | 4,010,269 | 13 / 8 | 8.347510336469917 | 8.4235 | 12.7649 | −7.0401 |
| E2 | Four channels, masks, reliability gates, local/global features and ordinal head | 4,026,360 | 16 / 11 | **8.008404322307765** | 8.0975 | 12.0601 | −7.4918 |

Each selected epoch minimizes the logged common validation mean absolute error (MAE) on 10,521 frames with at least one observed IR1, WV or VIS pixel. Each run then accumulated five consecutive epochs without improvement. The selection values in all three best checkpoints match the epoch minima exactly. Five epochs of patience ended every run before the 20-epoch ceiling.

E2 improved on E0 by 0.05735 kt (0.71%) and E1 by 0.33911 kt on that cohort. E0 achieved 0.40035 kt lower MAE than E2 on the 1,586 common frames at or above 90 kt. Every model underestimated high winds on average. E2 is the overall validation candidate and E0 is the strongest high-intensity comparator. The small overall difference comes from one seed and a validation cohort used for selection. Uncertainty across storms and random seeds remains unquantified.

![Validation MAE, selected epochs and stopping points](reports/phase3c/closure/validation_mae.png)

![Model comparison at selected validation checkpoints](reports/phase3c/closure/comparison.png)

## Training provenance and observed coverage

The recovered full-run manifests and all checkpoint provenance records match the local experiment YAMLs and runtime settings. The sessions identify Tesla T4 GPUs, PyTorch 2.14.1+cu130 and a runtime batch of 64, overriding the smoke configuration of four. The loader keeps the final partial batch and each eligible training batch attempts one update. Eligibility filtering can reduce the frame count in an update. Seed 42, AMP, AdamW, gradient clipping, learning-rate reduction, a 20-epoch maximum and patience five apply to all three runs. The runner seeds its libraries before construction. The manifests record the seed and initialization, while exact reproduction of the original CUDA sessions would require their runtime environments.

The official torchvision EfficientNet-B0 ImageNet-1K V1 file matched its expected SHA-256 and the initialization recorded in each run. The training entry point loads the verified backbone before adapting inputs. The final fine-tuned tensors alone cannot establish their starting values.

| Run | Train observations / epoch | Train eligible / excluded | Validation observations / epoch | Validation eligible / excluded | Common validation coverage | Successful optimizer updates |
|---|---:|---:|---:|---:|---:|---:|
| E0 | 60,059 | 59,640 / 419 | 10,540 | 10,521 / 19 | 99.820% | 10,329 |
| E1 | 60,059 | 59,693 / 366 | 10,540 | 10,523 / 17 | 99.820% | 12,207 |
| E2 | 60,059 | 59,693 / 366 | 10,540 | 10,523 / 17 | 99.820% | 15,022 |

The corrected v2 index contains 60,059 training, 10,540 validation and 4,480 reserved test rows. Storm IDs are split-disjoint and source-row keys are unique. Each of the 40 epoch logs records 939 training batches and 165 validation batches with the exact configured observation counts. The loader uses a seeded full permutation for training. Aggregated logs establish counts and eligibility, while independent reconstruction of every sampled row would require per-epoch source keys. E1 and E2 accepted two additional validation frames. Their own-cohort best MAEs were 8.346552 and 8.008842 kt respectively. Their common-cohort scores above determine selection.

All three manifests declare test_data_used=false. The full runner constructs train and validation loaders from the corrected split column and selects using validation alone. Every validation log has zero optimizer updates. The closure inference read only validation rows. The storm-based split places some validation observations in the 2017 source file. Their split assignment defines eligibility. The held-out 4,480 frames remain reserved. The available manifests, runner and logs support test isolation. They do not provide an independent access trace of the original Colab sessions.

### Data and initialization checks

| Evidence | SHA-256 |
|---|---|
| Corrected TCIR index | `0c069c549399098794bc4d4b5b924da65ea98936ff8312809d8449de70ed85ff` |
| Training normalization | `c84958793577a9531c618b9aa32dfd86566eddad8625d318ba1111af400bd466` |
| Training imbalance summary | `141b3f63db19732589a2b3a6499c9c273fd42ea4c3a07eb913b11a73b5cf580a` |
| Aligned TCIR–IBTrACS CSV | `6931601c4dfc74f7e558dc0eae324f8c06fa5a42313e5a7c86614081b6acdf89` |
| Training quality statistics | `b31a9742449730c83c2a43d8fecf8c9020de57b21d539dc9bcad1e4f26db8a14` |
| ImageNet initialization | `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934` |

Local checks also matched the normalization sample, IBTrACS source CSV and all three alignment output hashes. The 768 normalization rows map to training observations from 74 storms. Recomputing four means and population standard deviations from the quality CSV pixel counts, sums and squared sums reproduced the stored statistics. The alignment preserves 75,079 rows, including 3,711 matches. Its best-track fields serve as offline research metadata. The model inputs come from masked TCIR images.

The supplied training manifests fingerprint derived metadata. Independent original raw HDF5 byte checksums, the exact executed Colab source snapshot and independent Google Drive digests of the downloaded runs were unavailable for comparison. The two pilot identifiers are recorded in the session histories. Their underlying pilot reports were absent from the downloads. The mounted staging folder contained the launcher and bundle. Local artifact digests provide a baseline for later comparison.

## Checkpoint recovery and inference

The verifier discovered runs recursively under the local project’s `phase3c/` directory (the supplied location differed from `models/phase3c/`) using the experiment field of each full-run manifest. The 52 downloaded files comprise 3 manifests, 40 contiguous epoch JSON records, 3 best weight files and 6 resumable checkpoints. The private artifact inventory records local SHA-256 values and sizes for all files. A second digest pass matched every entry. The inventory stays with the original research workspace.

| Run | Best weights | Latest | Backup | Expected previous epoch |
|---|---:|---:|---:|---:|
| E0 | 6 | 11 | 1 | 10 |
| E1 | 8 | 13 | 1 | 12 |
| E2 | 11 | 16 | 1 | 15 |

All nine PyTorch files passed restricted CPU loading with `weights_only=True`. The original model builder and recorded configuration reconstructed each architecture. Strict state loading, shape, dtype, finite tensor and parameter-count checks passed. Every latest and backup checkpoint carries optimizer, scheduler, AMP scaler, RNG, progress and provenance state. AdamW moment tensors match the model parameter shapes. Embedded last-epoch records agree with their matching JSON logs. The backups offer early recovery only. Their common epoch-1 contents warrant checking the original Drive versions before relying on checkpoint rotation. The downloads alone cannot establish the cause.

E0 session records switch from resume epoch 0 to resume epoch 4 at epoch 5, with workers changing from zero to two. The pilot identifier changed, batch stayed 64, and the cumulative update count progressed from 3,756 to 4,695. This corroborates resumption after epoch 4. The epoch-4 checkpoint itself was absent from the download, limiting independent verification of the restored optimizer and RNG state.

E2 logged one nonfinite-gradient batch at epoch 14 and one at 16, both after the selected epoch 11. Each affected epoch recorded 938 updates out of 939 batches. The training code skips the step for a nonfinite norm. The final progress totals reconcile with the logs, and the recovered tensors passed finite-value checks.

### Real validation inference

Each best model processed nine distinct 201 × 201 validation frames, three from each TCIR source in source-row order. The project dataset loader supplied training normalization and observed quality masks. All 27 unmodified predictions yielded finite, nonnegative wind speeds in knots. Model evaluation mode and inference-only execution were used. Every model tensor and buffer matched its pre-inference copy exactly afterward.

With IR1 or VIS masked, each model produced nine valid outputs per case. E1 and E2 also handled nine PMW-missing and nine PMW-only inputs each. For all-missing inputs every model returned an insufficient-data status with null wind and category. E2 assigned all gate weight to PMW in the PMW-only case. Its eight class probabilities were finite, bounded and summed to one within 0.00001 for every eligible case. These input checks establish functional behavior on a small convenience sample. Generalization under missingness requires a separate evaluation.

The nine observed inputs produced the following wind ranges in knots. E0 20.58 to 42.93, E1 19.34 to 44.26, E2 25.85 to 41.89. These ranges describe the sampled frames only.

## Training behavior and time

![Train and validation losses](reports/phase3c/closure/loss.png)

The total loss includes different terms across experiments. In particular, E2 combines weighted regression, ordinal and consistency terms. Cross-model wind comparisons use common validation MAE. The logged learning rates follow each scheduler step. Initial backbone and stem/head rates were 0.0001 and 0.0003. E0 reduced both rates after epoch 9, E1 after 7 and 11, and E2 after 7 and 14.

![Learning rate progression](reports/phase3c/closure/learning_rates.png)

At epoch 11 E2’s ordinal head achieved 47.45% accuracy, 48.91% balanced accuracy and 45.79% macro F1 on its 10,523 eligible validation frames. The regression-derived category accuracies at the selected epochs were 52.60% for E0, 51.23% for E1 and 51.85% for E2. E2’s ordinal head and the wind threshold categorization use different decoding rules.

![E2 ordinal validation metrics](reports/phase3c/closure/ordinal.png)

| Run | Train loop seconds | Validation loop seconds | Mean minutes per epoch | Total measured hours |
|---|---:|---:|---:|---:|
| E0 | 4,193.92 | 461.11 | 7.05 | 1.293 |
| E1 | 4,377.80 | 522.30 | 6.28 | 1.361 |
| E2 | 8,833.28 | 1,022.86 | 10.27 | 2.738 |

Across all three experiments, the 40 epochs total **19,411.28 seconds (5.392 hours)** of measured training and validation loops. Each duration equals the two logged wall times, including loader wait. End-to-end Colab session time, caching, pilots, checkpoint writes and disconnections fall outside these measurements. The original 6–8 hour end-to-end target therefore remains unverified.

![Measured epoch times and totals](reports/phase3c/closure/duration.png)

## Scientific limits and handoff

Wind-speed convention harmonization remains open. TCIR target provenance and averaging periods still require row-level confirmation, especially in the extended 2017 records. IBTrACS agency series contain one-, three- and ten-minute conventions. The analysis uses TCIR targets in knots and treats threshold labels as provisional. Comparisons against historical Phase 2 test metrics would mix cohorts. The regional alignment also has limited global coverage. [TCIR and IBTrACS alignment analysis](TCIR_IBTRACS_ALIGNMENT_REPORT.md)

The three best checkpoints are ready for a separately authorized Phase 3D evaluation. E0 remains important for high-intensity performance and E1 for the four-channel comparison. Phase 3C ends at validation and recovery. The held-out evaluation and formal convention harmonization remain open.

The focused Phase 3A–3C regression run passed 27 tests. Six tests covering optimizer updates, checkpoint writes, smoke cohorts or fresh initialization were deselected. Recovery separately checked the downloaded states in memory. The [machine-readable training summary](reports/phase3c/closure/training_summary.json) contains the epoch measurements used in the figures.
