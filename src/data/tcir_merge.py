"""Build a versioned, storm-disjoint TCIR index without copying imagery.

The historical frame-year index is immutable. The v2 cohort assigns every
observation of a storm to the split containing its first observed TCIR year.
Cross-boundary storms stay together; this is chronological at storm level.
"""
from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ..config import load_config

logger = logging.getLogger(__name__)
SOURCE_ORDER = ("atln_epac_wpac", "cpac_io_sh", "all_2017")
OPTIONAL_FIELDS = ("data_set", "lat", "lon", "MSLP", "R35_4qAVG")


def _text(column):
    return column.map(lambda value: value.decode("utf-8") if isinstance(value, bytes) else value).astype("string").str.strip().replace("", pd.NA)


def _load_one_file_index(label: str, path: Path) -> pd.DataFrame:
    info = pd.read_hdf(path, key="info", mode="r").reset_index(drop=True)
    required = {"ID", "time", "Vmax"}
    if not required.issubset(info.columns):
        raise ValueError(f"{path}: missing required TCIR fields {required - set(info.columns)}")
    with h5py.File(path, "r") as handle:
        shape = handle["matrix"].shape
    if shape != (len(info), 201, 201, 4):
        raise ValueError(f"{path}: metadata/matrix shape mismatch: {len(info)} vs {shape}")
    out = pd.DataFrame({"source_file": label, "source_row_idx": np.arange(len(info)),
                        "ID": _text(info["ID"]), "time_raw": _text(info["time"]),
                        "Vmax": pd.to_numeric(info["Vmax"], errors="coerce")})
    for field in OPTIONAL_FIELDS:
        if field not in info:
            out[field] = pd.NA
        elif field == "data_set":
            out[field] = _text(info[field])
        else:
            out[field] = pd.to_numeric(info[field], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return out


def assign_storm_splits(rows: pd.DataFrame, cfg) -> pd.DataFrame:
    """Retain missing optional metadata; quarantine invalid keys/targets.

    Source order is significant: the two multi-year files precede the 2017
    repackaging. Prefer valid-target observations during duplicate resolution.
    """
    rows = rows.reset_index(drop=True).copy()
    rows["ID"] = _text(rows["ID"])
    rows["time_parsed"] = pd.to_datetime(_text(rows["time_raw"]), format="%Y%m%d%H", errors="coerce")
    rows["year"] = rows["time_parsed"].dt.year.astype("Int64")
    rows["Vmax"] = pd.to_numeric(rows["Vmax"], errors="coerce")
    keyed = rows["ID"].notna() & rows["time_parsed"].notna()
    valid_target = rows["Vmax"].between(0, 200, inclusive="right")
    genesis = rows.loc[keyed].groupby("ID")["year"].min()
    rows["storm_first_year"] = rows["ID"].map(genesis).astype("Int64")
    rows["split"] = "unassigned"
    rows["quality_flag"] = ""
    rows.loc[~keyed, "quality_flag"] = "missing_or_invalid_id_time"
    rows.loc[keyed & ~valid_target, "quality_flag"] = "invalid_vmax"
    windows = {"train": cfg.train_years, "val": cfg.val_years, "test": cfg.test_years}
    ordered = list(windows.values())
    if any(start > end for start, end in ordered) or any(left[1] >= right[0] for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Split years must be ordered and disjoint")
    for split, (start, end) in windows.items():
        in_window = rows["storm_first_year"].between(start, end).fillna(False)
        rows.loc[keyed & valid_target & in_window, "split"] = split
    rows.loc[keyed & valid_target & rows["split"].eq("unassigned"), "quality_flag"] = "storm_outside_split_years"
    # Sort only for duplicate preference; restore source order afterwards.
    ranked = rows.loc[keyed].assign(_valid=valid_target[keyed]).sort_values("_valid", ascending=False, kind="stable")
    keep = ranked.drop_duplicates(["ID", "time_parsed"]).index
    deduped = rows.loc[rows.index.isin(keep) | ~keyed].reset_index(drop=True)
    return deduped


def validate_index(index: pd.DataFrame) -> dict:
    """Fail on leakage, duplicate valid keys, invalid targets or row pointers."""
    keyed = index.dropna(subset=["ID", "time_parsed"])
    active = index[index["split"].isin(["train", "val", "test"])]
    if keyed.duplicated(["ID", "time_parsed"]).any():
        raise ValueError("Duplicate cyclone ID and timestamp")
    if active.groupby("ID")["split"].nunique().gt(1).any():
        raise ValueError("Storm leakage between splits")
    if active[["ID", "time_parsed", "Vmax"]].isna().any().any() or not active["Vmax"].between(0, 200, inclusive="right").all():
        raise ValueError("Invalid active target or missing key")
    source_row = pd.to_numeric(index["source_row_idx"], errors="coerce")
    if source_row.isna().any() or (source_row < 0).any() or (source_row % 1 != 0).any() or index.duplicated(["source_file", "source_row_idx"]).any():
        raise ValueError("Invalid or repeated source row pointer")
    return {"rows": len(index), "splits": index["split"].value_counts().to_dict(),
            "storms": active.groupby("split")["ID"].nunique().to_dict(),
            "quality_flags": index["quality_flag"].value_counts().to_dict(),
            "optional_missing": index[list(OPTIONAL_FIELDS)].isna().sum().to_dict()}


def build_merged_index(save: bool = True, verbose: bool = True, *, cfg=None, output_path=None) -> pd.DataFrame:
    cfg = cfg or load_config()
    output = Path(output_path) if output_path else cfg.metadata_dir / "tcir_merged_index_v2.csv"
    if output.name == "tcir_merged_index.csv":
        raise ValueError("The historical index is immutable")
    if save and output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    paths = cfg.active_tcir_paths()
    missing = [str(paths.get(label, label)) for label in SOURCE_ORDER if label not in paths or not paths[label].is_file()]
    if missing:
        raise FileNotFoundError(f"All three sources are required for v2; missing {missing}")
    frames = [_load_one_file_index(label, paths[label]) for label in SOURCE_ORDER]
    rows = pd.concat(frames, ignore_index=True)
    index = assign_storm_splits(rows, cfg)
    summary = validate_index(index)
    if verbose:
        logger.info("Source counts: %s; duplicates dropped: %d; %s", [len(frame) for frame in frames], len(rows)-len(index), summary)
        print(summary)
    if save:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as stream:
            index.to_csv(stream, index=False)
        if verbose:
            print(f"Saved {output}")
    return index


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_merged_index()
