"""
src/data/preprocessing.py
=========================
TCIR metadata extraction, validation, and channel-wise normalization.

Design constraints:
  - Never loads the full 2.9 GB matrix into RAM.
  - Never modifies the raw HDF5 file.
  - Normalization statistics are computed from the training split only.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Channel name mapping for readability
from .channels import CHANNEL_NAMES as TCIR_CHANNEL_NAMES, select_clean_channels
CHANNEL_NAMES = dict(enumerate(TCIR_CHANNEL_NAMES))


# ---------------------------------------------------------------------------
# Metadata loading
# ---------------------------------------------------------------------------

def load_tcir_metadata(h5_path: str) -> pd.DataFrame:
    """
    Read the 'info' group from the TCIR HDF5 and return a DataFrame.

    The HDF5 was written by pandas HDFStore (pytables format), so we use
    ``pd.read_hdf`` to reconstruct it faithfully.  If that fails (e.g. if
    pytables is not installed), we fall back to a manual reconstruction
    from the raw block arrays.

    Returns
    -------
    pd.DataFrame
        Columns: data_set, ID, lon, lat, time, Vmax, R35_4qAVG, MSLP
        Index: 0 .. N-1 (matching matrix row indices)
    """
    h5_path = str(Path(h5_path).resolve())

    # --- Attempt 1: pd.read_hdf (requires pytables) ----------------------
    try:
        meta = pd.read_hdf(h5_path, key="info")
        logger.info("Loaded TCIR metadata via pd.read_hdf — shape %s", meta.shape)
        meta.index = range(len(meta))  # ensure 0-based integer index
        return meta
    except Exception as exc:
        logger.warning("pd.read_hdf failed (%s), falling back to manual read", exc)

    # --- Attempt 2: manual reconstruction from raw HDF5 blocks -----------
    with h5py.File(h5_path, "r") as f:

        def _decode(ds):
            arr = ds[:]
            if arr.dtype.kind in ("S", "O"):
                return [
                    x.decode("utf-8") if isinstance(x, bytes) else str(x)
                    for x in arr.flat
                ]
            return arr

        col_names = _decode(f["info/axis0"])         # column names
        block0_items = _decode(f["info/block0_items"])  # numeric col names
        block0_vals = f["info/block0_values"][:]       # (N, num_numeric)

        meta = pd.DataFrame(block0_vals, columns=block0_items)

        # block1 (string columns) may be pickled — only accessible via pytables
        # If we got here, pytables is missing, so we can't decode block1.
        # Add placeholder columns so downstream code doesn't break.
        for col in col_names:
            if col not in meta.columns:
                meta[col] = np.nan
                logger.warning("Column '%s' could not be decoded (pytables missing)", col)

    meta.index = range(len(meta))
    logger.info("Loaded TCIR metadata via manual fallback — shape %s", meta.shape)
    return meta


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_metadata(
    meta: pd.DataFrame,
    vmax_max: float = 200.0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove clearly invalid target records.

    Rejection criteria:
      - Vmax is NaN
      - Vmax <= 0
      - Vmax > vmax_max (unrealistically high, likely data error)

    Parameters
    ----------
    meta : pd.DataFrame
        Raw metadata from ``load_tcir_metadata``.
    vmax_max : float
        Upper bound for valid Vmax values (knots).

    Returns
    -------
    (clean_df, rejected_df)
        clean_df  — rows that pass validation (index = matrix row indices)
        rejected_df — rows removed, with an extra column ``rejection_reason``
    """
    reasons = []
    mask_valid = pd.Series(True, index=meta.index)

    # Check Vmax is not NaN
    is_nan = meta["Vmax"].isna()
    mask_valid &= ~is_nan
    reasons.append(("Vmax is NaN", is_nan))

    # Check Vmax > 0
    is_nonpos = meta["Vmax"] <= 0
    mask_valid &= ~is_nonpos
    reasons.append(("Vmax <= 0", is_nonpos))

    # Check Vmax within realistic range
    is_too_high = meta["Vmax"] > vmax_max
    mask_valid &= ~is_too_high
    reasons.append((f"Vmax > {vmax_max}", is_too_high))

    clean = meta.loc[mask_valid].copy()

    # Build rejected DataFrame with reasons
    rejected_indices = meta.index[~mask_valid]
    rejected = meta.loc[rejected_indices].copy()
    rejected["rejection_reason"] = ""
    for reason_text, reason_mask in reasons:
        affected = reason_mask[rejected_indices]
        rejected.loc[affected[affected].index, "rejection_reason"] += reason_text + "; "

    logger.info(
        "Validation: %d valid, %d rejected out of %d total",
        len(clean), len(rejected), len(meta),
    )
    return clean, rejected


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def compute_normalization_stats(
    h5_path: str,
    indices: List[int],
    channels: List[int],
    batch_size: int = 100,
) -> Dict[int, Dict[str, float]]:
    """
    Compute per-channel normalization statistics (mean, std, min, max,
    nan_fraction) using only the given sample indices.

    Uses Welford's online algorithm to avoid loading more than
    ``batch_size`` samples at a time.

    Parameters
    ----------
    h5_path : str
        Path to the TCIR HDF5 file.
    indices : list of int
        Matrix row indices to include (must be the training split).
    channels : list of int
        Channel indices to compute stats for (e.g. [0, 1, 2]).
    batch_size : int
        Number of samples to read per I/O operation.

    Returns
    -------
    dict
        {channel_index: {mean, std, min, max, nan_fraction}}
    """
    h5_path = str(Path(h5_path).resolve())
    sorted_indices = sorted(indices)

    # Accumulators per channel
    accum = {
        ch: {
            "sum": 0.0,
            "sum_sq": 0.0,
            "count": 0,
            "nan_count": 0,
            "total_pixels": 0,
            "global_min": float("inf"),
            "global_max": float("-inf"),
        }
        for ch in channels
    }

    with h5py.File(h5_path, "r") as f:
        matrix = f["matrix"]
        n_total = len(sorted_indices)

        for batch_start in range(0, n_total, batch_size):
            batch_idx = sorted_indices[batch_start : batch_start + batch_size]

            # Read each sample individually (indices may not be contiguous)
            for idx in batch_idx:
                img = matrix[idx, :, :, :]  # (201, 201, 4), float32

                cleaned = select_clean_channels(img, channels)
                for pos, ch in enumerate(channels):
                    patch = cleaned[:, :, pos].astype(np.float64)
                    total_px = patch.size
                    nan_mask = np.isnan(patch)
                    n_nan = int(nan_mask.sum())
                    valid = patch[~nan_mask]

                    accum[ch]["total_pixels"] += total_px
                    accum[ch]["nan_count"] += n_nan
                    accum[ch]["count"] += len(valid)

                    if len(valid) > 0:
                        accum[ch]["sum"] += valid.sum()
                        accum[ch]["sum_sq"] += (valid ** 2).sum()
                        accum[ch]["global_min"] = min(
                            accum[ch]["global_min"], float(valid.min())
                        )
                        accum[ch]["global_max"] = max(
                            accum[ch]["global_max"], float(valid.max())
                        )

            logger.debug(
                "Normalization stats: processed %d / %d samples",
                min(batch_start + batch_size, n_total),
                n_total,
            )

    # Finalize statistics
    stats = {}
    for ch in channels:
        a = accum[ch]
        n = a["count"]
        if n == 0:
            logger.warning("Channel %d has zero valid pixels in training set!", ch)
            stats[ch] = {
                "mean": 0.0, "std": 1.0, "min": 0.0, "max": 0.0,
                "nan_fraction": 1.0,
                "channel_name": CHANNEL_NAMES.get(ch, f"ch{ch}"),
            }
            continue

        mean = a["sum"] / n
        variance = (a["sum_sq"] / n) - (mean ** 2)
        # Clamp to avoid negative variance from floating-point drift
        std = float(np.sqrt(max(variance, 0.0)))
        # Avoid division by zero
        if std < 1e-8:
            std = 1.0
            logger.warning("Channel %d has near-zero std, setting to 1.0", ch)

        nan_frac = a["nan_count"] / a["total_pixels"] if a["total_pixels"] > 0 else 0.0

        stats[ch] = {
            "mean": float(mean),
            "std": float(std),
            "min": float(a["global_min"]),
            "max": float(a["global_max"]),
            "nan_fraction": float(nan_frac),
            "channel_name": CHANNEL_NAMES.get(ch, f"ch{ch}"),
        }
        logger.info(
            "Channel %d (%s): mean=%.4f std=%.4f min=%.4f max=%.4f nan%%=%.2f%%",
            ch,
            CHANNEL_NAMES.get(ch, "?"),
            stats[ch]["mean"],
            stats[ch]["std"],
            stats[ch]["min"],
            stats[ch]["max"],
            nan_frac * 100,
        )

    return stats


def save_normalization_stats(stats: Dict, path: str) -> None:
    """Save normalization statistics to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert int keys to strings for JSON compatibility
    serializable = {str(k): v for k, v in stats.items()}
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info("Saved normalization stats to %s", path)


def load_normalization_stats(path: str) -> Dict[int, Dict[str, float]]:
    """Load normalization statistics from a JSON file."""
    with open(path, "r") as f:
        raw = json.load(f)
    # Convert string keys back to ints
    return {int(k): v for k, v in raw.items()}
