# CYCLOVUE — Model Failure Analysis

**Run:** `historical_2017_v1` · 4,480 historical test frames, 92 cyclone IDs per model. Errors below are predicted Vmax minus actual Vmax in knots. These are empirical comparisons of the recovered baseline regressors.

## Representative failure cases

| Model | Failure type | Storm / source row | UTC | Actual | Predicted | Error |
|---|---|---|---|---:|---:|---:|
| EfficientNet-B0 | Largest absolute / extreme underestimate | 201711L / 397 | 2017-09-01 12:00 | 100 | 49.91 | -50.09 |
| MobileNetV2 | Largest absolute / extreme underestimate | 201715S / 2973 | 2017-04-08 03:00 | 110 | 54.95 | -55.05 |
| ResNet50 | Largest absolute / extreme underestimate | 201715S / 2973 | 2017-04-08 03:00 | 110 | 40.38 | -69.62 |
| EfficientNet-B0 | Weak-system overestimate | 201716L / 993 | 2017-10-08 21:00 | 22 | 54.69 | +32.69 |
| MobileNetV2 | Weak-system overestimate | 201716L / 993 | 2017-10-08 21:00 | 22 | 56.82 | +34.82 |
| ResNet50 | Weak-system overestimate | 201715W / 3861 | 2017-08-24 06:00 | 30 | 68.46 | +38.46 |

All source pointers refer to `all_2017`. The full [failure-case table](reports/phase2/historical_2017_v1/failure_cases.csv) records the top five cases per model and reason, including severity mismatches, high-error storms and fully missing VIS. Cases can occur in multiple categories. Model-wise largest absolute errors are also extreme underestimates. Storm 201716E is the highest-MAE storm for each baseline; individual errors on that storm include model predictions of ~30–48 kt for 60–80 kt observations. The [per-storm table](reports/phase2/historical_2017_v1/per_storm_metrics.csv) gives each storm's actual sample support and metrics.

## Intensity-dependent error

| Model | Weak (<34 kt) MAE / bias | Extreme (≥90 kt) MAE / bias | Super (≥120 kt) MAE / bias |
|---|---:|---:|---:|
| EfficientNet-B0 | 4.91 / +2.70 | 10.34 / -4.92 | 7.16 / -4.55 |
| MobileNetV2 | 5.24 / +4.06 | 11.12 / -3.91 | 8.52 / -7.02 |
| ResNet50 | 5.47 / +4.09 | 11.57 / -7.56 | 11.09 / -10.24 |

The weak subset contains 1,622 frames from 91 storms; the extreme subset 423 frames from 28 storms; the super subset 105 frames from ten storms (included in extreme). Positive weak-system bias and negative extreme bias are consistent with compression toward intermediate wind speeds. Potential explanations include target imbalance, limitations of single-frame imagery and label uncertainty. These mechanisms were not isolated experimentally. The model-wise category distance and severe under/overclassification metrics are reported in `evaluation_metrics.json`. Severe means an absolute ordinal category displacement of at least two levels; this is a research error analysis convention, independent of official warning terminology.

## Missing channels and failure interpretation

| Raw VIS group | Frames | Storm IDs | EfficientNet-B0 MAE | MobileNetV2 MAE | ResNet50 MAE |
|---|---:|---:|---:|---:|---:|
| Fully available | 937 | 54 | 7.37 | 7.27 | 7.96 |
| Partially missing | 1,196 | 77 | 7.72 | 7.72 | 8.13 |
| Fully missing | 2,347 | 91 | 7.19 | 7.29 | 7.57 |

The frame-level Spearman correlation of VIS missing fraction with absolute error was -0.0244, -0.0190 and -0.0273 respectively. These small descriptive correlations do not establish a causal effect or independent frame-level evidence; storm, basin and intensity composition can confound comparisons. The largest MobileNetV2 and ResNet50 failures share a case with fully available VIS (201715S). The largest EfficientNet-B0 error has partially missing VIS. Several sizeable errors also occurred with fully missing VIS. Thus a simple missing-VIS rule would fail to capture all high-error cases. Day/night labels are unavailable and were not inferred from missingness alone.

## Regional context

All 118 IO frames from four storms met the northern geographic proxy (IO, latitude ≥0°, normalized longitude 40–100°E); this proxy is not a harmonized agency or operational regional label. Four cyclones are insufficient for a stable North Indian Ocean generalization claim. The global basin-wise details are in `subgroup_metrics.csv`, and the original and normalized longitudes remain traceable in each prediction.

## Research recommendations for the next phase

- Build a documented TCIR/IBTrACS crosswalk at storm/time level, audit collisions and time offsets, establish agency-specific wind averaging and use explicit regional provenance. Preserve this historical holdout for reproduction and establish a clean training/validation/testing policy before evaluating new models.
- Generate v2 normalization from training storms only, record exact sample IDs and hashes, and retain legacy normalization for these checkpoints.
- Profile intensity and basin imbalance on training data. Study an appropriate training-only sampling/loss strategy and evaluate extreme-tail and weak-system bias on future validation storms.
- Design PMW fusion and missing-modality-aware learning with explicit masks, test natural missingness and controlled channel dropout, and use matched ablations. Missing data effects observed here are descriptive.
- Later investigate temporal context for forecasting against persistence, ensuring all predictor observations precede the target timestamp. The current model estimates contemporaneous Vmax and makes no forecast.

No new architecture, training or source fusion was performed in this phase.

## Representative satellite visualizations

Eight distinct source observations were rendered with IR1 and WV in Kelvin and VIS reflectance, preserving raw NaNs. Every filename corresponds to a source pointer in the failure-case CSV. Representative examples:

- [201711L, source row 397](reports/phase2/historical_2017_v1/failure_images/all_2017_397.png) — EfficientNet-B0 extreme underestimation.
- [201715S, source row 2973](reports/phase2/historical_2017_v1/failure_images/all_2017_2973.png) — MobileNetV2 and ResNet50 extreme underestimation with fully available VIS.
- [201716L, source row 993](reports/phase2/historical_2017_v1/failure_images/all_2017_993.png) — weak-system overestimation with missing VIS.
- [201715W, source row 3861](reports/phase2/historical_2017_v1/failure_images/all_2017_3861.png) — ResNet50 weak-system overestimation.

The visuals provide observational context only; no attribution map, causal analysis of cloud features or learned pattern classification was generated.
