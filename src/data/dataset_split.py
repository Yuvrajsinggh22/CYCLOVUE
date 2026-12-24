"""
src/data/dataset_split.py
=========================
Storm-wise train / validation / test splitting for the TCIR dataset.

Key guarantee:
  No storm ID appears in more than one split, preventing data leakage.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def create_storm_splits(
    meta: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[int]]:
    """
    Split the dataset by *storm ID* so that no storm leaks across splits.

    Parameters
    ----------
    meta : pd.DataFrame
        Cleaned metadata (output of ``validate_metadata``).  Must have
        columns ``ID`` and a 0-based integer index matching matrix rows.
    train_ratio, val_ratio, test_ratio : float
        Desired proportions.  Must sum to 1.0.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        ``{"train": [idx, ...], "val": [idx, ...], "test": [idx, ...]}``
        where each idx is a matrix row index.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, (
        f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
    )

    # Get unique storm IDs and their sample counts
    storm_ids = meta["ID"].unique()
    n_storms = len(storm_ids)
    logger.info("Total unique storm IDs: %d", n_storms)

    # Shuffle storm IDs deterministically
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(storm_ids)

    # Split by storm count
    n_train = int(np.round(n_storms * train_ratio))
    n_val = int(np.round(n_storms * val_ratio))
    # Test gets the remainder to avoid rounding issues
    n_test = n_storms - n_train - n_val

    train_storms = set(shuffled[:n_train])
    val_storms = set(shuffled[n_train : n_train + n_val])
    test_storms = set(shuffled[n_train + n_val :])

    # Map storms to sample indices
    splits = {
        "train": sorted(meta.index[meta["ID"].isin(train_storms)].tolist()),
        "val": sorted(meta.index[meta["ID"].isin(val_storms)].tolist()),
        "test": sorted(meta.index[meta["ID"].isin(test_storms)].tolist()),
    }

    logger.info(
        "Split storms: train=%d, val=%d, test=%d",
        len(train_storms), len(val_storms), len(test_storms),
    )
    logger.info(
        "Split samples: train=%d, val=%d, test=%d",
        len(splits["train"]), len(splits["val"]), len(splits["test"]),
    )

    return splits


def verify_no_leakage(
    meta: pd.DataFrame,
    splits: Dict[str, List[int]],
) -> bool:
    """
    Assert that no storm ID appears in more than one split.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata with ``ID`` column.
    splits : dict
        Output of ``create_storm_splits``.

    Returns
    -------
    bool
        True if verification passes.

    Raises
    ------
    AssertionError
        If any storm ID appears in multiple splits.
    """
    split_storm_sets = {}
    for name, indices in splits.items():
        storm_ids = set(meta.loc[indices, "ID"].unique())
        split_storm_sets[name] = storm_ids

    # Check pairwise intersections
    names = list(split_storm_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_storm_sets[names[i]] & split_storm_sets[names[j]]
            assert len(overlap) == 0, (
                f"LEAKAGE DETECTED: {len(overlap)} storm IDs shared between "
                f"'{names[i]}' and '{names[j]}': {overlap}"
            )

    # Also verify all indices are accounted for
    all_indices = set()
    for indices in splits.values():
        all_indices.update(indices)
    assert all_indices == set(meta.index), (
        f"Index mismatch: splits cover {len(all_indices)} indices "
        f"but metadata has {len(meta)} rows"
    )

    logger.info("VERIFIED: Zero storm-ID leakage across splits.")
    return True


def print_split_summary(
    meta: pd.DataFrame,
    splits: Dict[str, List[int]],
) -> None:
    """Print a detailed summary table of the train/val/test splits."""
    print("\n" + "=" * 70)
    print("  STORM-WISE SPLIT SUMMARY")
    print("=" * 70)
    print(f"{'Split':<10} {'Samples':>10} {'Storms':>10} {'Vmax mean':>12} "
          f"{'Vmax std':>10} {'Vmax min':>10} {'Vmax max':>10}")
    print("-" * 70)

    for name in ("train", "val", "test"):
        indices = splits[name]
        subset = meta.loc[indices]
        n_storms = subset["ID"].nunique()
        vmax = subset["Vmax"]
        print(f"{name:<10} {len(indices):>10d} {n_storms:>10d} "
              f"{vmax.mean():>12.2f} {vmax.std():>10.2f} "
              f"{vmax.min():>10.1f} {vmax.max():>10.1f}")

    total = sum(len(v) for v in splits.values())
    total_storms = meta.loc[
        sum((splits[k] for k in splits), []), "ID"
    ].nunique()
    print("-" * 70)
    print(f"{'TOTAL':<10} {total:>10d} {total_storms:>10d}")
    print("=" * 70 + "\n")


def save_splits(
    splits: Dict[str, List[int]],
    meta: pd.DataFrame,
    path: str,
) -> None:
    """
    Save split metadata to a JSON file.

    The JSON includes both the sample indices and the storm IDs per split,
    enabling full reproducibility and auditing.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {}
    for name, indices in splits.items():
        storm_ids = sorted(meta.loc[indices, "ID"].unique().tolist())
        payload[name] = {
            "sample_indices": indices,
            "storm_ids": storm_ids,
            "n_samples": len(indices),
            "n_storms": len(storm_ids),
        }

    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info("Saved split metadata to %s", path)


def load_splits(path: str) -> Dict[str, List[int]]:
    """Load split indices from a JSON file."""
    with open(path, "r") as f:
        raw = json.load(f)
    return {name: data["sample_indices"] for name, data in raw.items()}
