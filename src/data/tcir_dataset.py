"""
PyTorch Dataset for TCIR, backed by the virtual merged index from
src/data/tcir_merge.py. Reads exactly one frame per __getitem__ from
whichever source h5 file that row belongs to — nothing is loaded
into RAM until it's actually requested by the DataLoader.

Handles (in order, matching the earlier verified audit):
  1. Select channels (config: channels.selected, e.g. [0,1,2] = IR1,WV,VIS)
  2. PMW sentinel values (> pmw_sentinel_threshold) -> NaN
  3. Per-channel normalization: (x - mean) / std
  4. NaN -> 0.0 fill  *** AFTER *** normalization (so missing data maps to
     the statistical mean, not raw zero — matches the verified pipeline)
"""

from __future__ import annotations

import json
import hashlib
import os

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..config import load_config
from .channels import normalize_frame, normalize_with_mask, stats_for_channels, INPUT_MODES


class TCIRDataset(Dataset):
    def __init__(
        self,
        split: str,
        index_df: pd.DataFrame | None = None,
        normalization_stats: dict | None = None,
        config=None,
        input_mode: str | None = None,
        return_quality: bool = False,
    ):
        """
        split: one of "train", "val", "test"
        index_df: pass explicitly to avoid re-reading the CSV for every split;
                  otherwise loaded from config.metadata_dir/tcir_merged_index.csv
        input_mode: optional explicit mode from INPUT_MODES.
        return_quality: if true, return (image, target, observed_mask, quality).
                        Default retains the original (image, target) tuple.
        normalization_stats: {"mean": [...], "std": [...]} for the
                  SELECTED channels, in order; loaded from config's
                  normalization_stats_file if not passed explicitly.
        """
        self._h5_handles = {}
        self.cfg = config if config is not None else load_config()
        if split not in ("train", "val", "test"):
            raise ValueError(f"invalid split: {split}")
        self.split = split

        index_from_disk = index_df is None
        if index_from_disk:
            index_path = self.cfg.index_file
            if not index_path.exists():
                raise FileNotFoundError(
                    f"{index_path} not found — run src/data/tcir_merge.py first."
                )
            index_df = pd.read_csv(index_path)

        self.index_df = index_df[index_df["split"] == split].reset_index(drop=True)
        if len(self.index_df) == 0:
            raise ValueError(f"No rows found for split='{split}' in the merged index.")

        if normalization_stats is None:
            stats_path = self.cfg.normalization_stats_file
            if not stats_path.exists():
                raise FileNotFoundError(
                    f"{stats_path} not found — run src/data/normalization.py first."
                )
            with open(stats_path) as f:
                normalization_stats = json.load(f)
        if input_mode is not None and input_mode not in INPUT_MODES:
            raise ValueError(f"Unsupported channel input mode: {input_mode}")
        self.selected_channels = list(INPUT_MODES[input_mode]) if input_mode else list(self.cfg.selected_channels)
        self.return_quality = return_quality
        if tuple(self.selected_channels) not in INPUT_MODES.values():
            raise ValueError("Unsupported satellite input selection")
        if self.selected_channels != [0, 1, 2] and normalization_stats.get("fit_split") != "train":
            raise ValueError("New channel modes require training-only normalization")
        if index_from_disk and "dataset_index_sha256" in normalization_stats:
            with self.cfg.index_file.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != normalization_stats["dataset_index_sha256"]:
                raise ValueError("Normalization index provenance differs from dataset index")
        self.mean, self.std = stats_for_channels(normalization_stats, self.selected_channels)

        self._source_files = self.index_df["source_file"].tolist()
        self._row_indices = self.index_df["source_row_idx"].to_numpy(dtype=np.int64)
        self._targets = self.index_df["Vmax"].to_numpy(dtype=np.float32)
        self._active_paths = self.cfg.active_tcir_paths()
        self._owner_pid = os.getpid()
        self._h5_handles: dict[str, h5py.File] = {}  # opened lazily, kept for the worker's lifetime

    def __len__(self) -> int:
        return len(self.index_df)

    def _get_h5_handle(self, source_file: str) -> h5py.File:
        # Each DataLoader worker process gets its own handles (opened on first use in that process)
        if self._owner_pid != os.getpid():
            self.close()
            self._owner_pid = os.getpid()
        if source_file not in self._h5_handles:
            path = self._active_paths[source_file]
            if not path.exists():
                raise FileNotFoundError(
                    f"{path} not found (data_mode='{self.cfg.data_mode}'). "
                    f"Check config.yaml paths or set data_mode appropriately."
                )
            self._h5_handles[source_file] = h5py.File(path, "r")
        return self._h5_handles[source_file]

    def _prepare_frame(self, frame, idx):
        target = torch.tensor(self._targets[idx], dtype=torch.float32)
        if self.return_quality:
            image, mask, fraction, available = normalize_with_mask(frame, self.selected_channels,
                self.mean, self.std, self.cfg.pmw_sentinel_threshold)
            quality = {"valid_fraction": torch.from_numpy(fraction), "available": torch.from_numpy(available)}
            return torch.from_numpy(np.ascontiguousarray(image)), target, torch.from_numpy(np.ascontiguousarray(mask)), quality
        frame = normalize_frame(frame, self.selected_channels, self.mean, self.std, self.cfg.pmw_sentinel_threshold)
        return torch.from_numpy(np.ascontiguousarray(frame)), target

    def __getitem__(self, idx: int):
        handle = self._get_h5_handle(self._source_files[idx])
        frame = handle["matrix"][int(self._row_indices[idx])]
        return self._prepare_frame(frame, idx)

    def __getitems__(self, indices):
        """Group source reads within a randomly sampled batch; restore exactly its original order."""
        ordered = sorted(enumerate(indices), key=lambda item: (self._source_files[item[1]], self._row_indices[item[1]]))
        results = [None] * len(indices)
        start = 0
        while start < len(ordered):
            _, first = ordered[start]
            source = self._source_files[first]
            position = int(self._row_indices[first])
            end = start + 1
            while end < len(ordered):
                _, idx = ordered[end]
                if self._source_files[idx] != source or self._row_indices[idx] != position + end - start:
                    break
                end += 1
            matrix = self._get_h5_handle(source)["matrix"]
            block = matrix[position:position + end - start]
            for offset, (original, idx) in enumerate(ordered[start:end]):
                results[original] = self._prepare_frame(block[offset], idx)
            start = end
        return results

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_h5_handles"] = {}
        return state

    def close(self):
        for handle in self._h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles.clear()

    def __del__(self):
        self.close()


if __name__ == "__main__":
    ds = TCIRDataset(split="train")
    print(f"train split size: {len(ds)}")
    img, target = ds[0]
    print(f"sample image shape={tuple(img.shape)} dtype={img.dtype}")
    print(f"sample target={target.item():.2f}")
    print(f"finite check: image={torch.isfinite(img).all().item()} target={torch.isfinite(target).item()}")
