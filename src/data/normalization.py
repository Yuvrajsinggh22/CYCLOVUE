"""
Compute per-channel (mean, std) normalization statistics from a SAMPLE of
the train split — not the full ~40k-frame train set. Good enough for
normalization purposes, avoids scanning everything before training even
starts.

Applies the same PMW-sentinel -> NaN handling as TCIRDataset before
computing stats, and ignores NaNs (nanmean/nanstd) so a channel's missing
values don't distort its own statistics.

Usage:
    from src.data.normalization import compute_normalization_stats
    stats = compute_normalization_stats()   # writes new v2 stats only
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..config import load_config
from .channels import select_clean_channels
from .normalization_v2 import compute_four_channel_stats  # versioned four-channel pipeline


def compute_normalization_stats(sample_size: int | None = None, seed: int = 0, verbose: bool = True, *, index_path=None, output_path=None) -> dict:
    cfg = load_config()
    sample_size = sample_size if sample_size is not None else cfg.normalization_sample_size

    index_path = Path(index_path) if index_path else cfg.metadata_dir / "tcir_merged_index_v2.csv"
    output_path = Path(output_path) if output_path else cfg.metadata_dir / "normalization_stats_v2.json"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite statistics: {output_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"{index_path} not found — run src/data/tcir_merge.py first.")
    index_df = pd.read_csv(index_path)

    train_df = index_df[index_df["split"] == "train"]
    if len(train_df) == 0:
        raise ValueError("No rows in the 'train' split — check config split.train_years vs actual data years.")

    if sample_size <= 0:
        raise ValueError("sample_size must be positive")
    n = min(sample_size, len(train_df))
    sample_df = train_df.sample(n=n, random_state=seed)
    if verbose:
        print(f"[normalization] Sampling {n} / {len(train_df)} train frames "
              f"({100*n/len(train_df):.1f}%) to estimate mean/std.")

    active_paths = cfg.active_tcir_paths()
    selected_channels = cfg.selected_channels

    # Stream per-channel totals using float64 accumulators.
    sums = np.zeros(len(selected_channels), dtype=np.float64)
    squares = np.zeros_like(sums)
    counts = np.zeros(len(selected_channels), dtype=np.int64)
    pixels = np.zeros_like(counts)

    handles: dict[str, h5py.File] = {}
    try:
        for _, row in sample_df.iterrows():
            src = row["source_file"]
            if src not in handles:
                path = active_paths[src]
                if not path.exists():
                    raise FileNotFoundError(
                        f"{path} not found (data_mode='{cfg.data_mode}'). "
                        f"Check config.yaml paths or set data_mode appropriately."
                    )
                handles[src] = h5py.File(path, "r")

            frame = select_clean_channels(handles[src]["matrix"][int(row["source_row_idx"])],
                                          selected_channels, cfg.pmw_sentinel_threshold)

            for c in range(frame.shape[-1]):
                plane = frame[..., c]
                valid = plane[np.isfinite(plane)].astype(np.float64)
                sums[c] += valid.sum()
                squares[c] += np.dot(valid, valid)
                counts[c] += valid.size
                pixels[c] += plane.size
    finally:
        for h in handles.values():
            h.close()

    means, stds = [], []
    for c in range(len(selected_channels)):
        if not counts[c]:
            raise ValueError(f"No finite training pixels for channel {selected_channels[c]}")
        mean = float(sums[c] / counts[c])
        std = float(np.sqrt(max(0, squares[c] / counts[c] - mean**2)))
        if std < 1e-6:
            std = 1.0
        means.append(mean)
        stds.append(std)
        if verbose:
            ch_name = cfg.channel_names[selected_channels[c]]
            nan_pct = 100 * (1 - counts[c] / pixels[c])
            print(f"[normalization] channel {selected_channels[c]} ({ch_name}): "
                  f"mean={mean:.4f} std={std:.4f} (NaN%={nan_pct:.2f}% in sample)")

    stats = {
        "mean": means,
        "std": stds,
        "selected_channels": selected_channels,
        "channel_names": [cfg.channel_names[c] for c in selected_channels],
        "sample_size_used": n,
        "seed": seed,
        "index_file": str(index_path),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "x") as f:
        json.dump(stats, f, indent=2)
    if verbose:
        print(f"\n[normalization] Saved stats -> {output_path}")

    return stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--sample-size", type=int)
    args = parser.parse_args()
    compute_normalization_stats(sample_size=args.sample_size, index_path=args.index, output_path=args.output)
