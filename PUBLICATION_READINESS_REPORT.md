# Publication readiness report

## Status

The publication workspace contains the reviewed source, configurations, notebooks, tests, documentation, selected aggregate metadata and historical evaluation summaries. Git has not been initialized. No staging, commits, remotes or pushes were performed.

## Verification

- The original inventory contained 119 candidates. The private roadmap audit, local planning and walkthrough documents, Phase 1 audit, blueprint and notebook output log were excluded.
- Three aggregate metadata files were added. Raw observations, model weights, checkpoints, deployment archives, environments, caches, private audit reports and historical Git metadata were excluded.
- All copied files were verified against SHA-256. The publication_sha256.json manifest records source and destination hashes. The copied README and training configuration guide use portable Python instructions. The copied .gitignore has additional exceptions for the three aggregate metadata files.
- Python sources compiled, notebook JSON parsed, and the configuration, dataset, model, training, pilot and inference modules imported successfully using the existing local dependency environment. E0, E1 and E2 configuration loading passed.
- The imports were checked with bytecode writing disabled. Full tests and training require external data and weights. No training was initiated.
- The largest copied file is notebooks/08_phase2b_kaggle.py at 39,940 bytes. All copied files are below 100 MiB.

## External dependencies

Install dependencies from requirements.txt and optionally requirements-tracking.txt in a separate environment with a compatible PyTorch and torchvision pair.

The TCIR HDF5 files and IBTrACS CSV must be obtained from the authorized original data source or the existing private Drive raw-data folder. Configure CYCLOVUE_DATA_ROOT and CYCLOVUE_DATA_MODE as described in README.md. Obtain the corrected v2 index, alignment CSV, normalization sample and quality CSV from the authorized Phase 3A artifacts. Place them under data/metadata with their original filenames and verify the hashes recorded in the aggregate manifests. They are intentionally omitted from publication.

Obtain the official torchvision EfficientNet-B0 IMAGENET1K_V1 weights using torchvision after approving the download. Place the verified file at models/pretrained_imagenet/efficientnet_b0_rwightman-7f5810bc.pth. Its SHA-256 is 7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934. Historical inference checkpoints must be obtained separately from the authorized project archive.

## Remaining review

Confirm dataset, pretrained-weight and derived evaluation redistribution terms before public release. The blueprint was excluded pending permission. Common token and private-key patterns were screened in the copied files. Review notebook outputs and documentation for other confidential content. No license grant is implied by this preparation.

## Synchronizing approved changes

1. Make changes in the original project using its existing workflow.
2. Compare the intended files against this workspace using relative paths and SHA-256. Review each change before copying.
3. Copy only approved source, configuration, notebook, documentation or aggregate result files. Apply the same privacy edits to documentation and keep the publication-specific ignore exceptions.
4. Recalculate the manifest entries for changed files, retaining source and publication hashes and recording any transformations. Review deletions individually.
5. Repeat size and secret checks, compile sources and verify imports. Keep datasets, weights, caches, archives and private audits outside the publication workspace.

The original project and its Git metadata were left untouched.
