# CYCLOVUE — Historical Model Benchmark Report

**Run:** `historical_2017_v1`. Full original 2017 test cohort, 4,480 frames / 92 storm IDs per model, 13,440 predictions. All models use recovered **best** weights, original architecture (`pretrained=False`), float32 IR1/WV/VIS z-score and post-normalization zero fill. The test keys are unchanged from the historical index. V2 supplies aligned metadata only.

## Reproduction and regression metrics

| Model | Historical MAE | Recomputed MAE | Historical RMSE | Recomputed RMSE | Δ MAE | Δ RMSE |
|---|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 7.3678 | 7.367815 | 9.8220 | 9.822040 | +0.000015 | +0.000040 |
| MobileNetV2 | 7.4021 | 7.402080 | 9.9702 | 9.970166 | -0.000020 | -0.000034 |
| ResNet50 | 7.8016 | 7.801613 | 10.5734 | 10.573417 | +0.000013 | +0.000017 |

All pass the predeclared comparison tolerance of 0.01 kt for MAE and RMSE. The recomputed values round to the reported historical values. This scale of difference is consistent with rounding of saved historical metrics and float32/hardware differences. No result was forced to match.

| Model | MSE (kt²) | R² | Bias (kt) | Median AE | Error std. | P90 AE | P95 AE |
|---|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 96.472 | 0.8625 | -0.990 | 5.601 | 9.772 | 15.913 | 20.521 |
| MobileNetV2 | 99.404 | 0.8583 | -0.513 | 5.533 | 9.957 | 16.069 | 20.705 |
| ResNet50 | 111.797 | 0.8407 | -0.739 | 5.795 | 10.548 | 17.091 | 22.001 |

Signed bias is predicted minus actual. Population error standard deviation uses denominator N. R² is undefined for constant targets. All error values except MSE and R² are in knots. See [overall metrics](reports/phase2/historical_2017_v1/overall_metrics.csv) and [per-sample predictions](reports/phase2/historical_2017_v1/predictions_enriched.csv).

## Storm-level inference and statistical uncertainty

| Model | Frame MAE 95% CI | Frame RMSE 95% CI | Storm-balanced MAE | Storm-balanced RMSE |
|---|---|---|---:|---:|
| EfficientNet-B0 | [6.800, 7.923] | [9.058, 10.526] | 7.151 | 9.441 |
| MobileNetV2 | [6.797, 7.976] | [9.170, 10.733] | 6.973 | 9.402 |
| ResNet50 | [7.161, 8.437] | [9.656, 11.419] | 7.499 | 10.137 |

Storm-balanced MAE is the mean of storm-specific MAEs; storm-balanced RMSE is the square root of the mean of storm-specific MSEs, giving each storm equal weight. The 95% percentile confidence intervals use 2,000 storm-cluster bootstrap draws (seed 42) with replacement and retain all sampled storm observations. They estimate sampling variation conditional on this cohort and these fixed weights. They neither quantify predictive uncertainty nor treat neighboring storm frames as independent. The CSV includes storm-balanced confidence intervals and individual storm results.

| Paired comparison A − B | Δ MAE | 95% CI | Δ RMSE | 95% CI |
|---|---:|---|---:|---|
| EfficientNet-B0 − MobileNetV2 | -0.034 | [-0.268, +0.197] | -0.148 | [-0.442, +0.148] |
| EfficientNet-B0 − ResNet50 | -0.434 | [-0.702, -0.177] | -0.751 | [-1.122, -0.368] |
| MobileNetV2 − ResNet50 | -0.400 | [-0.662, -0.146] | -0.603 | [-0.937, -0.267] |

The same storm resamples and identical observations are used for each pair. EfficientNet-B0 and MobileNetV2 cannot be distinguished reliably by these paired intervals; ResNet50 has higher observed errors in both comparisons. These are exploratory comparisons without multiplicity adjustment, on an already examined historical test cohort. The historical within-architecture validation-best checkpoints are preserved; no model weights were changed or selection tuned.

## Provisional intensity thresholds

The labels use lower-inclusive continuous cutoffs 17, 28, 34, 48, 64, 90 and 120 knots (no rounding), giving Below Depression, D, DD, CS, SCS, VSCS, ESCS and SuCS. Input must be a nonnegative finite wind speed. The threshold labels are derived from predicted regression output. They are not outputs of learned classifiers or structural cloud-pattern models.

The primary TCIR description identifies best-track sources HURDAT2 and JTWC and maximum sustained wind in knots. Both agencies document one-minute mean winds. IMD/RSMC New Delhi uses a three-minute sustained surface wind convention. The available local files do not provide verified row-level harmonization for all extended 2017 observations; no conversion was invented. Category results are therefore provisional. Sources: [TCIR dataset](https://www.csie.ntu.edu.tw/~htlin/program/TCIR/), [NHC HURDAT2 format](https://www.nhc.noaa.gov/data/hurdat/hurdat2-format-nencpac-1949-2021.pdf), [JTWC best-track conventions](https://www.metoc.navy.mil/jtwc/products/best-tracks/tc-bt-report.html), [IMD RSMC cyclone FAQ](https://rsmcnewdelhi.imd.gov.in/images/pdf/faq.pdf).

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | Weighted precision | Weighted recall | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EfficientNet-B0 | .5230 | .4958 | .5142 | .4958 | .5021 | .5217 | .5230 | .5196 |
| MobileNetV2 | .5246 | .4888 | .5059 | .4888 | .4946 | .5316 | .5246 | .5247 |
| ResNet50 | .5109 | .4781 | .5157 | .4781 | .4924 | .5143 | .5109 | .5101 |

| Model | Mean absolute category distance | Underclassification | Overclassification | Severe under (≥2) | Severe over (≥2) |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 | .544 | 28.57% | 19.13% | 4.26% | 2.21% |
| MobileNetV2 | .539 | 26.54% | 21.00% | 3.48% | 2.54% |
| ResNet50 | .574 | 27.54% | 21.36% | 4.29% | 3.57% |

All eight categories are represented in the fixed label space, with per-category support, precision, recall, F1, MAE, RMSE, and raw and row-normalized confusion matrices. Macro scores average all eight labels (zero precision/recall for undefined support); balanced accuracy averages supported recalls. See [category metrics](reports/phase2/historical_2017_v1/category_metrics.csv) and [classification JSON](reports/phase2/historical_2017_v1/evaluation_metrics.json).

## Basin-wise regression performance

| Basin | Frames | Storms | EfficientNet-B0 MAE / RMSE | MobileNetV2 MAE / RMSE | ResNet50 MAE / RMSE |
|---|---:|---:|---:|---:|---:|
| ATLN | 1,154 | 18 | 7.80 / 10.30 | 8.26 / 10.91 | 8.31 / 10.93 |
| EPAC | 972 | 20 | 6.26 / 8.46 | 6.05 / 8.28 | 6.24 / 8.72 |
| IO | 118 | 4 | 7.58 / 9.97 | 7.02 / 9.59 | 7.37 / 9.84 |
| SH | 869 | 17 | 7.99 / 10.86 | 8.00 / 10.97 | 8.51 / 11.78 |
| WPAC | 1,367 | 33 | 7.38 / 9.60 | 7.29 / 9.60 | 8.07 / 10.72 |

No CPAC frames are present in the historical test cohort. The geographic North Indian Ocean proxy is IO + latitude ≥0° + normalized longitude 40–100°E. All four IO storms and 118 frames meet it, so the scores are identical here. This is descriptive geographic filtering, not validated North Indian Ocean agency harmonization. The four storms offer limited independent evidence. Basin metadata and original longitude were preserved; the derived longitude is `((lon+180) % 360)-180`. No subgroup inference was rerun. Weak/extreme and missing-data profiles are in the [failure analysis](MODEL_FAILURE_ANALYSIS.md) and the complete [subgroup table](reports/phase2/historical_2017_v1/subgroup_metrics.csv).

## Category support and regression error

| Actual provisional category | Frames | EfficientNet-B0 MAE/RMSE | MobileNetV2 MAE/RMSE | ResNet50 MAE/RMSE |
|---|---:|---:|---:|---:|
| Below Depression | 77 | 8.92 / 9.60 | 10.87 / 11.63 | 11.46 / 12.10 |
| D | 797 | 4.54 / 6.46 | 5.21 / 6.95 | 5.47 / 7.64 |
| DD | 748 | 4.88 / 6.64 | 4.69 / 6.46 | 4.85 / 6.92 |
| CS | 1,140 | 6.81 / 8.49 | 5.91 / 7.49 | 6.60 / 8.23 |
| SCS | 644 | 8.53 / 10.59 | 8.24 / 10.33 | 8.57 / 10.81 |
| VSCS | 651 | 11.40 / 14.01 | 12.16 / 14.92 | 12.50 / 15.41 |
| ESCS | 318 | 11.39 / 14.57 | 11.98 / 15.49 | 11.73 / 16.10 |
| SuCS | 105 | 7.16 / 9.38 | 8.52 / 10.42 | 11.09 / 13.05 |

## Measured deployment efficiency

FP32, Windows 11, Intel Family 6 Model 151 (12 logical cores), PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, RTX 3050 Laptop GPU (6 GiB), CPU four threads, CUDA synchronization, TF32 disabled. Each model is loaded separately; identical real raw TCIR rows 0–3 are used. Timings use two warm-ups and **five** repeats for each configuration, batch sizes 1 and 4. An initial 20-repeat timing attempt was interrupted after prolonged CPU work without completed results; it is excluded. P95 based on five trials is a descriptive short-run estimate; CPU variability (particularly ResNet50) limits generalization. The warm-cache HDF5 read for the four-frame batch took 10.05 ms; the full Drive-mounted evaluation demonstrates substantially slower uncached I/O. CPU process RSS is reported before/after load in the CSV, including runtime and allocator state; CPU peak model memory is unverified. GPU memory is PyTorch peak allocated bytes for the model, resident input and forward, excluding overhead reserved by the driver.

| Model | Parameters (all trainable) | Best weights (decimal MB) | CPU load (ms) | CUDA load (ms) |
|---|---:|---:|---:|---:|
| EfficientNet-B0 | 4,008,829 | 16.34 | 1909.23 | 229.09 |
| MobileNetV2 | 2,225,153 | 9.15 | 116.73 | 92.23 |
| ResNet50 | 23,510,081 | 94.36 | 593.08 | 316.63 |

Loading includes local SHA-256, factory construction, strict read, and device transfer. First-load framework startup and filesystem cache may affect these times.

| Model | CPU single P50 / P95 (ms) | CPU batch4 throughput (frames/s) | GPU single P50 / P95 (ms) | GPU batch4 throughput (frames/s) | GPU batch4 peak (MiB) |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 | 26.36 / 30.55 | 52.32 | 8.58 / 9.37 | 514.63 | 57.88 |
| MobileNetV2 | 53.97 / 92.86 | 15.12 | 4.11 / 5.18 | 747.29 | 51.28 |
| ResNet50 | 3793.80 / 4327.16 | 0.38 | 6.12 / 6.17 | 257.28 | 134.44 |

| Model | CPU single preprocessing / end-to-end P50 (ms) | CUDA single preprocessing / end-to-end P50 (ms) |
|---|---:|---:|
| EfficientNet-B0 | 1.87 / 29.50 | 1.24 / 10.28 |
| MobileNetV2 | 2.11 / 70.55 | 0.85 / 5.97 |
| ResNet50 | 2.00 / 4097.95 | 0.91 / 8.43 |

Model-only forward timing uses resident tensors, throughput is batch size divided by arithmetic mean forward latency. End-to-end includes preprocessing, host/device transfers and structured result construction, excluding HDF5 and HTTP transport. The complete [efficiency table](reports/phase2/historical_2017_v1/efficiency_benchmarks.csv) has P50/P95, mean, standard deviation, preprocessing, end-to-end, throughput, memory and model-load data for all 12 configurations. See [hardware manifest](reports/phase2/historical_2017_v1/efficiency_manifest.json).

EfficientNet-B0 achieved the lowest observed frame MAE and fastest observed CPU forward on this machine. MobileNetV2 is the smallest model, fastest measured GPU for both batches, and lowest storm-balanced MAE. The paired MAE difference between these two is statistically unresolved on the fixed historical cohort; both are candidates for later validation and device-specific profiling. ResNet50 is largest, showed worse historical-cohort prediction errors and particularly slow local CPU measurements. A deployment recommendation remains provisional; short-run results are not service-level latency guarantees. The historical validation-based checkpoint selections were retained, with recorded best validation MAEs 7.9849, 7.9635 and 8.4497 kt respectively.

## Figures and reproducibility artifacts

- [Model comparison with confidence intervals](reports/phase2/historical_2017_v1/plots/model_comparison_ci.png)
- [Actual vs predicted](reports/phase2/historical_2017_v1/plots/scatter.png), [error distribution](reports/phase2/historical_2017_v1/plots/error_distribution.png), [residuals](reports/phase2/historical_2017_v1/plots/residual.png), [percentiles](reports/phase2/historical_2017_v1/plots/percentiles.png)
- [Category MAE and RMSE](reports/phase2/historical_2017_v1/plots/category_errors.png), [confusion matrices](reports/phase2/historical_2017_v1/plots/confusion.png)
- [Basin errors](reports/phase2/historical_2017_v1/plots/basin_errors.png), [VIS missingness](reports/phase2/historical_2017_v1/plots/vis_missingness.png), [storm performance](reports/phase2/historical_2017_v1/plots/storm_performance.png)
- [Efficiency latency](reports/phase2/historical_2017_v1/plots/efficiency_latency.png), [run manifest](reports/phase2/historical_2017_v1/run_manifest.json), [MLflow tracking IDs](reports/phase2/historical_2017_v1/tracking_status.json)
