# CYCLOVUE Phase 3 Model Architecture

## Scope and input contract

The Phase 3 architecture is a single shared EfficientNet-B0 CNN for contemporaneous TCIR Vmax estimation, optionally combined with provisional ordinal severity. The original EfficientNet-B0, MobileNetV2 and ResNet50 factories, weights, statistics, and inference API remain independent historical baselines. New experiments consume the storm-disjoint v2 index and Phase 3A training-only four-channel statistics, projected to their selected channel order. Input is normalized float32 BCHW physical imagery and a matching binary observed validity mask (`1` observed finite physical pixel, `0` invalid/missing). A valid raw zero retains mask 1. IBTrACS values and other target-derived/current/future records remain offline research metadata, with no path into training inputs.

## Architecture overview

```mermaid
flowchart TD
    A[Normalized IR1 / WV / VIS / optional PMW] --> Q[Observed mask and quality policy]
    Q -->|No available physical pixels| I[Insufficient data / excluded]
    Q -->|Eligible| D[Optional training-only modality dropout]
    D --> G[Optional reliability gate]
    G --> M[Physical channels + optional mask planes]
    M --> B[Shared EfficientNet-B0 feature stages]
    B --> L[Stage 5: central and global pooling]
    B --> F[Final global average pooling]
    L --> E[Optional 64-D projection]
    F --> C[Feature embedding]
    E --> C
    C --> R[Nonnegative Vmax head]
    C --> O[Optional seven-logit CORAL head]
```

| Experiment | Physical channels | Stem inputs | Gate | Local/global | Heads | Embedding | Parameters (measured) |
|---|---|---:|---|---|---|---:|---:|
| E0 | IR1/WV/VIS | 3 | Off | Off | Regression | 1,280 | 4,008,829 |
| E1 | IR1/WV/VIS/PMW | 8 (4 physical + 4 masks) | Off | Off | Regression | 1,280 | 4,010,269 |
| E2 | IR1/WV/VIS/PMW | 8 (4 physical + 4 masks) | On | On | Regression + CORAL | 1,344 | 4,026,360 |

All model parameters are trainable. E2 adds 17,531 parameters (~0.44%) compared with E0. It has one shared CNN and no heavy attention backbone. The implementation `src/models/multimodal.py` also supports the already defined IR1/WV/PMW three-channel selection when instantiated with 3 physical channels; the only primary configurations are E0/E1/E2 above.

## 1. All-invalid observation policy

Observed quality is evaluated over selected physical channels before dropout or CNN computation. Nonfinite inputs are invalidated, and missing normalized pixels remain zero with their explicit mask. The training runner filters rows with no valid selected pixel before the model, BatchNorm, loss and optimizer. A wholly invalid batch returns a skipped record with zero eligible count, no loss or optimizer update. The loss independently excludes invalid rows and returns no loss for an empty eligible cohort. Source metadata and samples remain unmodified. Each train/validation epoch logs total observations, `eligible`, `excluded_all_invalid`, empty-batch count, coverage and errors on eligible observations. For primary E0/E1/E2 comparisons it also reports common eligibility based on IR1/WV/VIS (`common_coverage`, `common_mae_kt`). A PMW-only frame may be eligible for E1/E2 while excluded from E0; it is excluded from the common metric. Validation is never augmented.

`CycloneModel.predict(normalized_bchw, observed_mask)` requires an explicit binary mask in eval mode. It filters before the backbone, and the insufficient-data result contains `status="insufficient_data"` with null Vmax, category, and gating/probabilities. `forward()` exposes batched tensor outputs including an eligibility flag for internal use, with finite zero placeholders for invalid rows. Application-facing prediction must use `predict` to prevent placeholder winds being interpreted as estimates. Historical API and model behavior remain separately preserved.

## 2. Consistent initialization and stem adaptation

All configs construct torchvision `efficientnet_b0(weights=None)` with seed 42. Shared backbone parameters and the original three stem planes are initially identical across E0/E1/E2, verified by tests. No ImageNet checkpoint is downloaded and no historical contaminated validation split weights are reused. For four physical channels, copy the first three fresh stem kernels and initialize the PMW kernel as their mean. When mask planes are enabled, initialize their kernels to zero; optimizers then learn them. The regression head has a fixed 40-knot bias, the v2 train median, with identical nonnegative softplus policy for each experiment. Both configuration-specific heads and small fusion modules are freshly initialized. The shared backbone has standard EfficientNet-B0 feature stages and BatchNorm; the train mode is limited to eligible images.

## 3. Lightweight reliability gate

`src/models/fusion.py` computes, for each physical channel, mask-derived valid fraction, observed mean and observed mean absolute magnitude. A small `Linear(3C,16) → SiLU → Linear(16,C)` produces input-dependent logits. The final layer starts at zero so available channels initially receive uniform weights. Mask unavailable channels before softmax, multiply by availability and normalize again with a clamped denominator. The resulting weights are zero for unavailable channels and sum to one for eligible observations; all-invalid gates return finite zeros. Multiply physical image channels by `weight × available_channel_count` (uniform weights initially preserve image scale). Mask planes convey spatial validity independently. This is a lightweight learned feature gate; reliability effects beyond full exclusion are learned and need independent validation. Exposed gating weights are internal diagnostics, with no claim of causal feature importance.

## 4. Modality dropout

`src/data/quality_policy.py` retains original observed masks and produces separate effective masks. For E2, per-channel complete synthetic masking probabilities equal 0.5 times the sampled train full-missing frequency, clipped to [0,1]: IR1 0.00911458, WV 0.00911458, VIS 0.13151042, PMW 0.00911458. This is a controlled regularization starting policy guided by measured training missingness, with no optimization on validation/test data. The configured optional partial-region mask probability is 0.10 per channel and area fraction 0.15. A random contiguous square masks pixels, with matching updates to effective mask and reliability fractions. If any synthetic operation would erase the last genuine observed pixel of an eligible observation, the most-observed channel is restored. All invalid rows stay invalid. Dropout is disabled for E0/E1 and ordinary validation/inference. Future artificial robustness testing must be a separately identified experiment, not enabled by standard evaluation.

## 5. Local-global embedding

E2 taps the existing EfficientNet feature stage 5 (112 channels, 13×13 spatial map with the actual 201×201 input). Average pooling over the centered 7×7 region and the full 13×13 map gives two 112-dimensional features, concatenated and projected using Linear(224,64) + SiLU. The final CNN global pooled representation has 1,280 features, concatenated with the 64-dimensional local-global vector. The resulting 1,344-dimensional pre-head embedding is exposed by `forward()["embedding"]` for later temporal work. E0/E1 expose the 1,280-dimensional global embedding. There is no second CNN pass, and temporal modelling is deferred.

## 6. Heads and loss

Regression uses a linear scalar output with softplus, nonnegative in knots. The head always supplies one Vmax prediction per eligible frame. The seven ordinal thresholds reuse the existing lower-inclusive boundaries 17, 28, 34, 48, 64, 90, 120 kt (eight provisional categories: Below Depression, D, DD, CS, SCS, VSCS, ESCS, SuCS). CORAL uses a shared linear score and learned ordered cutpoints. The initial cutpoint is a trainable scalar and subsequent cutpoints are constructed by cumulative positive softplus gaps. This guarantees logits in nonincreasing order and valid cumulative sigmoid probabilities. Eight class probabilities are `1-p1, p1-p2, ..., p6-p7, p7`. Decode the count of nonnegative logits (thresholds crossed). Ordinal severity and regression-implied severity are both returned by prediction; the ordinal labels are wind-threshold categories, not cloud-pattern classifications or officially harmonized IMD outputs.

The configurable objective in `src/models/multitask_loss.py` is:

- Regression: `SmoothL1(predicted_vmax / 10, actual_vmax / 10, beta=1)` (10-kt Huber transition, dimensionless). E2 weights sample losses using the fixed Phase 3A intensity-bin weights; E0/E1 standard mean.
- Ordinal: seven binary cross-entropy-with-logits terms against cumulative threshold labels, averaged by threshold and E2's training-only candidate category weights.
- Consistency: mean squared error between `sigmoid((predicted_vmax - cutoff) / 8 kt)` and the seven ordinal sigmoid outputs. Both sides are differentiable and computed in float32; no hard threshold or argmax is inside the learning objective.
- Combined E0/E1: 1×regression. Combined E2: 1×regression + 1×ordinal + 0.2×consistency. Weighted losses use a positive sample-weight denominator per batch. Training-only candidate intensity and category weights are provenance-validated; no sampling or focal-loss combination is introduced.

Smoke runs verified finite forward outputs, all loss components and finite gradients, with actual optimizer updates. These are architecture execution checks only. The code is prepared for subsequent Phase 3C controlled training.
