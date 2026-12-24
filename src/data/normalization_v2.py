"""Generate versioned four-channel normalization from the corrected training split.

Sampling uses stratified contiguous blocks, then reads in source-row order. Every
sample's source key is preserved, and each block is cached for resumable remote I/O.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from src.config import load_config
from .channels import CHANNEL_NAMES, select_clean_channels

CHANNELS = [0, 1, 2, 3]


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def train_sample(index, sample_size=768, seed=42, block_size=16):
    """Allocate proportionally by source and first-observed storm year; stratified blocks."""
    if sample_size <= 0 or block_size <= 0:
        raise ValueError("Positive sample and block sizes required")
    required = {"source_file", "source_row_idx", "ID", "split", "storm_first_year"}
    if not required.issubset(index.columns) or index[list(required)].isna().any().any():
        raise ValueError("Index lacks corrected split provenance")
    if index.duplicated(["source_file", "source_row_idx"]).any() or index.groupby("ID").split.nunique().gt(1).any():
        raise ValueError("Index must be unique and storm-disjoint")
    train = index[index.split.eq("train")].copy()
    if train.empty:
        raise ValueError("No train observations")
    strata = list(train.groupby(["source_file", "storm_first_year"], sort=True))
    count = min(sample_size, len(train))
    # Largest-remainder proportional allocation, with one row per stratum when feasible.
    sizes = np.array([len(group) for _, group in strata])
    base = np.ones(len(sizes), dtype=int) if count >= len(sizes) else np.zeros(len(sizes), dtype=int)
    remainder = count - base.sum()
    ideal = remainder * (sizes-base) / max(1, (sizes-base).sum())
    allocation = base + np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal-np.floor(ideal)), kind="stable")[:count-allocation.sum()]:
        allocation[i] += 1
    rng = np.random.default_rng(seed)
    parts = []
    for ((_, _), group), n in zip(strata, allocation):
        if not n:
            continue
        group = group.sort_values("source_row_idx").reset_index(drop=True)
        blocks = int(np.ceil(n / block_size))
        windows = np.array_split(np.arange(len(group)), blocks)
        quotas = np.array_split(np.arange(n), blocks)
        for window, quota in zip(windows, quotas):
            size = len(quota)
            start = int(rng.integers(0, len(window)-size+1))
            parts.append(group.iloc[window[start:start+size]])
    sample = pd.concat(parts, ignore_index=True).sort_values(["source_file", "source_row_idx"]).reset_index(drop=True)
    if len(sample) != count or sample.duplicated(["source_file", "source_row_idx"]).any() or not sample.split.eq("train").all():
        raise RuntimeError("Training sample integrity failure")
    return sample


def sample_runs(sample, batch_size=16):
    """Split into actual contiguous source-row reads; never read excluded indices."""
    for source, group in sample.groupby("source_file", sort=False):
        group = group.reset_index(drop=True)
        segment = group.source_row_idx.diff().ne(1).cumsum()
        for _, run in group.groupby(segment, sort=False):
            for start in range(0, len(run), batch_size):
                yield source, run.iloc[start:start+batch_size]


def frame_statistics(frame, threshold):
    clean = select_clean_channels(frame, CHANNELS, threshold)
    result = {}
    for c, name in enumerate(CHANNEL_NAMES):
        plane = clean[..., c]
        valid = plane[np.isfinite(plane)].astype(np.float64)
        prefix = name.lower()
        result[f"{prefix}_valid"] = int(valid.size)
        result[f"{prefix}_missing"] = int(plane.size-valid.size)
        result[f"{prefix}_sum"] = float(valid.sum())
        result[f"{prefix}_sumsq"] = float(np.sum(valid*valid))
    return result


def _atomic_json(path, data):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def compute_four_channel_stats(index_path=None, output_path=None, sample_size=768, seed=42, block_size=16, cfg=None):
    cfg = cfg or load_config()
    index_path = Path(index_path or cfg.metadata_dir / "tcir_merged_index_v2.csv")
    output = Path(output_path or cfg.metadata_dir / "normalization_stats_v2_4ch.json")
    sample_path = output.with_name(output.stem + "_sample.csv")
    quality_path = output.with_name(output.stem + "_quality.csv")
    cache = output.with_name(output.stem+"_blocks")
    if any(path.exists() for path in (output, sample_path, quality_path)):
        raise FileExistsError("Final versioned normalization artifacts already exist")
    index = pd.read_csv(index_path)
    sample = train_sample(index, sample_size, seed, block_size)
    keys = ["source_file", "source_row_idx", "ID", "split", "storm_first_year"]
    provenance = {"index_sha256": file_hash(index_path), "sample_size": len(sample), "seed": seed,
                  "block_size": block_size, "threshold": cfg.pmw_sentinel_threshold,
                  "sample_sha256": hashlib.sha256(sample[keys].to_csv(index=False).encode()).hexdigest()}
    cache.mkdir(parents=True, exist_ok=True)
    cache_manifest = cache/"manifest.json"
    if cache_manifest.exists():
        if json.loads(cache_manifest.read_text()) != provenance:
            raise ValueError("Normalization cache belongs to different settings")
    else:
        _atomic_json(cache_manifest, provenance)
    paths = cfg.active_tcir_paths()
    parts, handles = [], {}
    completed = 0
    started = time.perf_counter()
    read_seconds = compute_seconds = 0.0
    cached_frames = 0
    try:
        for number, (source, rows) in enumerate(sample_runs(sample, block_size)):
            path = cache/f"block_{number:04d}.csv"
            if path.exists():
                records = pd.read_csv(path)
                cached_frames += len(records)
                if not records[keys].reset_index(drop=True).equals(rows[keys].reset_index(drop=True)):
                    raise ValueError("Cached normalization block does not match selected keys")
            else:
                if source not in handles:
                    handles[source] = h5py.File(paths[source], "r")
                positions = rows.source_row_idx.to_numpy(dtype=int)
                t = time.perf_counter()
                data = handles[source]["matrix"][positions[0]:positions[-1]+1]
                read_seconds += time.perf_counter()-t
                if len(data) != len(rows):
                    raise ValueError("Source pointer outside HDF5 matrix")
                t = time.perf_counter()
                stats_rows = [frame_statistics(frame, cfg.pmw_sentinel_threshold) for frame in data]
                records = pd.concat([rows[keys].reset_index(drop=True), pd.DataFrame(stats_rows)], axis=1)
                compute_seconds += time.perf_counter()-t
                temp = path.with_suffix(".tmp")
                records.to_csv(temp, index=False)
                temp.replace(path)
            parts.append(records)
            completed += len(rows)
            print(f"[normalization v2] {completed}/{len(sample)} training frames; {time.perf_counter()-started:.1f}s", flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    quality = pd.concat(parts, ignore_index=True)
    valid = np.array([quality[f"{name.lower()}_valid"].sum() for name in CHANNEL_NAMES], dtype=np.int64)
    missing = np.array([quality[f"{name.lower()}_missing"].sum() for name in CHANNEL_NAMES], dtype=np.int64)
    sums = np.array([quality[f"{name.lower()}_sum"].sum() for name in CHANNEL_NAMES], dtype=np.float64)
    squares = np.array([quality[f"{name.lower()}_sumsq"].sum() for name in CHANNEL_NAMES], dtype=np.float64)
    if (valid == 0).any():
        raise ValueError("No valid training pixels for at least one channel")
    mean = sums/valid
    std = np.sqrt(np.maximum(0, squares/valid - mean**2))
    std = np.where(std < 1e-6, 1.0, std)
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Invalid normalization moments")
    output.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("x", encoding="utf-8", newline="") as handle:
        sample.to_csv(handle, index=False)
    with quality_path.open("x", encoding="utf-8", newline="") as handle:
        quality.to_csv(handle, index=False)
    stats = {"version": "tcir-v2-4ch-normalization-v1", "fit_split": "train", "dataset_index_sha256": provenance["index_sha256"],
             "dataset_index": index_path.name, "channel_names": list(CHANNEL_NAMES), "selected_channels": CHANNELS,
             "mean": mean.tolist(), "std": std.tolist(), "valid_pixels": valid.tolist(), "missing_pixels": missing.tolist(),
             "valid_fraction": (valid/(valid+missing)).tolist(), "training_frames": int(index.split.eq("train").sum()),
             "training_storms": int(index[index.split.eq("train")].ID.nunique()), "sample_size_used": len(sample),
             "sample_storms": int(sample.ID.nunique()), "seed": seed, "block_size": block_size,
             "sampling_strategy": "proportional stratification by source and storm_first_year, random contiguous blocks within source-row-ordered strata",
             "source_sample_counts": sample.source_file.value_counts().to_dict(),
             "sample_file": sample_path.name, "sample_file_sha256": file_hash(sample_path),
             "quality_file": quality_path.name, "quality_file_sha256": file_hash(quality_path),
             "pmw_sentinel_threshold": cfg.pmw_sentinel_threshold, "std_definition": "population, finite observed pixels only",
             "timing": {"wall_seconds_this_execution": time.perf_counter()-started, "raw_read_seconds": read_seconds,
                        "compute_seconds": compute_seconds, "cached_frames": cached_frames}}
    with output.open("x", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, allow_nan=False)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index")
    parser.add_argument("--output")
    parser.add_argument("--sample-size", type=int, default=768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(compute_four_channel_stats(args.index, args.output, args.sample_size, args.seed, args.block_size), indent=2))
