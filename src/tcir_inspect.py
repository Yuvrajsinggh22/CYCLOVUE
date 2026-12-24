"""
TCIR .h5 inspection utilities.

Design goals:
  - Never load the full matrix into RAM. h5py gives lazy access to
    datasets; we only ever slice small chunks.
  - Make NO assumptions about which keys exist — list whatever is
    actually in the file first, then try (best-effort) to recognise
    the common TCIR layout ('info' table + 'matrix' array) so we can
    give a more useful summary if it matches.

NOTE: TCIR is distributed as TCIR-ALL_2017.h5.tar.gz — you must
extract the .tar.gz first. h5py cannot open the .tar.gz directly.
    tar -xzf TCIR-ALL_2017.h5.tar.gz -C data/raw/

Usage (as a script):
    python -m src.tcir_inspect

Usage (from a notebook):
    from src.tcir_inspect import inspect_tcir
    report = inspect_tcir()
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from .config import load_config


def _walk_h5(group: h5py.Group, prefix: str = "") -> list[dict[str, Any]]:
    """Recursively list every dataset/group in the file WITHOUT reading data."""
    entries = []
    for key in group.keys():
        item = group[key]
        path = f"{prefix}/{key}" if prefix else key
        if isinstance(item, h5py.Dataset):
            entries.append(
                {
                    "path": path,
                    "type": "dataset",
                    "shape": item.shape,
                    "dtype": str(item.dtype),
                    "attrs": dict(item.attrs) if len(item.attrs) else {},
                }
            )
        elif isinstance(item, h5py.Group):
            entries.append({"path": path, "type": "group", "attrs": dict(item.attrs) if len(item.attrs) else {}})
            entries.extend(_walk_h5(item, prefix=path))
    return entries


def _nan_check_sample(dataset: h5py.Dataset, sample_size: int) -> dict[str, Any]:
    """Check for NaNs in only the first `sample_size` records along axis 0 — never the whole array."""
    n = dataset.shape[0] if len(dataset.shape) > 0 else 0
    k = min(sample_size, n)
    if k == 0:
        return {"checked_records": 0, "nan_found": None, "note": "empty dataset"}

    chunk = dataset[:k]  # lazy slice -> only this much is read into RAM
    try:
        nan_count = int(np.isnan(chunk).sum())
        has_nan = nan_count > 0
    except TypeError:
        # non-float dtype (e.g. structured array) — isnan doesn't apply
        return {"checked_records": k, "nan_found": None, "note": f"dtype {dataset.dtype} not NaN-checkable directly"}

    return {"checked_records": k, "nan_found": has_nan, "nan_value_count": nan_count}


def inspect_tcir(h5_path: Path | str | None = None, sample_size: int | None = None, verbose: bool = True) -> dict[str, Any]:
    """
    Safely inspect a TCIR .h5 file. Returns a report dict; optionally prints a summary.
    """
    cfg = load_config()
    path = Path(h5_path) if h5_path is not None else cfg.active_tcir_paths()["all_2017"]
    sample_size = sample_size if sample_size is not None else cfg.tcir_nan_check_sample_size

    report: dict[str, Any] = {"path": str(path), "exists": path.exists()}

    if not path.exists():
        report["error"] = "File not found. Did you extract TCIR-ALL_2017.h5.tar.gz into data/raw/?"
        if verbose:
            print(f"[TCIR] File not found: {path}")
            print("       Extract it first:  tar -xzf TCIR-ALL_2017.h5.tar.gz -C data/raw/")
        return report

    with h5py.File(path, "r") as f:  # read-only, lazy — does not load data
        entries = _walk_h5(f)
        report["entries"] = entries
        report["root_attrs"] = dict(f.attrs) if len(f.attrs) else {}

        datasets = {e["path"]: e for e in entries if e["type"] == "dataset"}
        report["dataset_paths"] = list(datasets.keys())

        # Best-effort recognition of the common TCIR layout, without assuming it MUST exist
        matrix_key = next((k for k in datasets if k.split("/")[-1].lower() == "matrix"), None)
        info_key = next((k for k in datasets if k.split("/")[-1].lower() == "info"), None)

        if matrix_key:
            mat_entry = datasets[matrix_key]
            report["matrix_key"] = matrix_key
            report["matrix_shape"] = mat_entry["shape"]
            report["matrix_dtype"] = mat_entry["dtype"]
            # shape is typically (N, H, W, C) — last dim = channel count, if 4D
            if len(mat_entry["shape"]) == 4:
                report["num_samples"] = mat_entry["shape"][0]
                report["image_hw"] = mat_entry["shape"][1:3]
                report["num_channels"] = mat_entry["shape"][3]
            report["nan_check"] = _nan_check_sample(f[matrix_key], sample_size)
        else:
            report["matrix_key"] = None
            report["nan_check"] = None

        if info_key:
            report["info_key"] = info_key
            info_entry = datasets[info_key]
            report["info_shape"] = info_entry["shape"]
            report["info_dtype"] = info_entry["dtype"]
        else:
            report["info_key"] = None
            if "info" in f:
                report["info_key"] = "info"
                info = pd.read_hdf(path, key="info", mode="r")
                report["info_shape"] = info.shape
                report["info_dtype"] = {c: str(t) for c, t in info.dtypes.items()}

    if verbose:
        print(f"[TCIR] File: {path}")
        print(f"[TCIR] Total entries (datasets + groups): {len(report['entries'])}")
        print("[TCIR] Datasets found:")
        for k, e in datasets.items():
            print(f"   - {k}: shape={e['shape']} dtype={e['dtype']}")
        if report.get("matrix_key"):
            print(f"[TCIR] Recognised matrix dataset: '{report['matrix_key']}'")
            print(f"        shape={report['matrix_shape']} dtype={report['matrix_dtype']}")
            if "num_channels" in report:
                print(f"        -> {report['num_samples']} samples, "
                      f"{report['image_hw']} px, {report['num_channels']} channels")
            print(f"[TCIR] NaN check on first {report['nan_check']['checked_records']} records: "
                  f"{report['nan_check']}")
        else:
            print("[TCIR] No dataset literally named 'matrix' found — see full list above; "
                  "adjust matrix_key manually if the layout differs.")
        if report.get("info_key"):
            print(f"[TCIR] Recognised info dataset: '{report['info_key']}' "
                  f"shape={report['info_shape']} dtype={report['info_dtype']}")
            print("        Note: if this is a pandas HDFStore table, "
                  "try pd.read_hdf(path, key='info') separately (pytables, not h5py).")

    return report


if __name__ == "__main__":
    inspect_tcir()
