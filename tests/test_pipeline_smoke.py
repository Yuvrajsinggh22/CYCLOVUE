"""
Pipeline smoke tests — run AFTER copying TCIR files to local disk and
running src/data/tcir_merge.py + src/data/normalization.py.

Confirms (without training anything):
  - merged index exists and every split is non-empty
  - normalization stats exist and are finite
  - each split's DataLoader yields correctly-shaped, fully-finite batches
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402


def _index_ready():
    cfg = load_config()
    return (cfg.metadata_dir / "tcir_merged_index.csv").exists()


def _stats_ready():
    cfg = load_config()
    return cfg.normalization_stats_file.exists()


@pytest.mark.skipif(not _index_ready(), reason="merged index not built yet — run src/data/tcir_merge.py")
def test_merged_index_splits_nonempty():
    import pandas as pd
    cfg = load_config()
    df = pd.read_csv(cfg.metadata_dir / "tcir_merged_index.csv")
    for split in ("train", "val", "test"):
        assert (df["split"] == split).sum() > 0, f"split '{split}' is empty — check config split.*_years"


@pytest.mark.skipif(not _stats_ready(), reason="normalization stats not computed yet — run src/data/normalization.py")
def test_normalization_stats_finite():
    import json
    import math
    cfg = load_config()
    with open(cfg.normalization_stats_file) as f:
        stats = json.load(f)
    assert all(math.isfinite(m) for m in stats["mean"])
    assert all(math.isfinite(s) and s > 0 for s in stats["std"])


@pytest.mark.skipif(
    not (_index_ready() and _stats_ready()),
    reason="index/stats not ready — run tcir_merge.py and normalization.py first",
)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_dataloader_batch_shape_and_finiteness(split):
    import torch
    from torch.utils.data import DataLoader

    from src.data.tcir_dataset import TCIRDataset

    cfg = load_config()
    ds = TCIRDataset(split=split)
    required = {cfg.active_tcir_paths()[label] for label in ds.index_df["source_file"].unique()}
    if not all(path.is_file() for path in required):
        pytest.skip("TCIR source files unavailable")
    batch_size = 1
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    images, targets = next(iter(loader))

    n_channels = len(cfg.selected_channels)
    assert images.shape[1:] == (n_channels, 201, 201), f"unexpected image shape: {images.shape}"
    assert images.dtype == torch.float32
    assert torch.isfinite(images).all(), f"{split} batch contains non-finite image values"
    assert torch.isfinite(targets).all(), f"{split} batch contains non-finite targets"
