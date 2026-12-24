"""
IBTrACS CSV inspection utilities.

Design goals:
  - Make NO assumptions about exact column names. IBTrACS revisions
    differ (v04r00 vs v04r01, basin-subset files, etc.), so we search
    the ACTUAL columns for likely candidates by keyword, and report
    what we found rather than hard-coding names like 'LAT'.
  - Handle the known IBTrACS quirk: the row immediately after the
    header is often a units row (e.g. "degrees_north", "kts"), not
    data. We detect this rather than assume it's there or not.

Usage (as a script):
    python -m src.ibtracs_inspect

Usage (from a notebook):
    from src.ibtracs_inspect import inspect_ibtracs
    report = inspect_ibtracs()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .config import load_config

# Keyword groups used to *search* for likely columns — not assumed to exist.
_ID_KEYWORDS = ["sid", "storm_id", "id", "name"]
_TIME_KEYWORDS = ["iso_time", "time", "date"]
_LAT_KEYWORDS = ["lat"]
_LON_KEYWORDS = ["lon"]
_WIND_KEYWORDS = ["wind", "vmax", "wmo_wind", "usa_wind"]


def _find_candidates(columns: list[str], keywords: list[str]) -> list[str]:
    cols_lower = {c: c.lower() for c in columns}
    return [c for c, low in cols_lower.items() if any(kw in low for kw in keywords)]


def _looks_like_units_row(first_row: pd.Series, numeric_like_cols: list[str]) -> bool:
    """Heuristic: if columns that SHOULD be numeric (lat/lon/wind candidates) fail to
    parse as float in the first data row, it's probably a units row, not data."""
    if not numeric_like_cols:
        return False
    failures = 0
    checked = 0
    for col in numeric_like_cols:
        val = first_row.get(col)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            continue
        checked += 1
        try:
            float(val)
        except (ValueError, TypeError):
            failures += 1
    return checked > 0 and failures == checked  # ALL numeric-like cols failed to parse


def load_ibtracs(csv_path: Path | str | None = None) -> pd.DataFrame:
    """Load the IBTrACS CSV, auto-detecting (not assuming) whether a units row follows the header."""
    cfg = load_config()
    path = Path(csv_path) if csv_path is not None else cfg.active_ibtracs_path()

    if not path.exists():
        raise FileNotFoundError(f"IBTrACS CSV not found at {path}")

    # First pass: normal read, just to inspect the first row
    probe = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=["", " "], nrows=2)
    columns = list(probe.columns)
    lat_lon_candidates = _find_candidates(columns, _LAT_KEYWORDS + _LON_KEYWORDS)

    if len(probe) > 0 and _looks_like_units_row(probe.iloc[0], lat_lon_candidates):
        # Row 0 (the row right after the header) looks like units -> skip it
        df = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=["", " "], skiprows=[1])
    else:
        df = pd.read_csv(path, low_memory=False, keep_default_na=False, na_values=["", " "])

    return df


def inspect_ibtracs(csv_path: Path | str | None = None, preview_rows: int | None = None, verbose: bool = True) -> dict[str, Any]:
    cfg = load_config()
    path = Path(csv_path) if csv_path is not None else cfg.active_ibtracs_path()
    preview_rows = preview_rows if preview_rows is not None else cfg.preview_rows

    report: dict[str, Any] = {"path": str(path), "exists": path.exists()}

    if not path.exists():
        report["error"] = "File not found."
        if verbose:
            print(f"[IBTrACS] File not found: {path}")
        return report

    df = load_ibtracs(path)
    columns = list(df.columns)

    report["shape"] = df.shape
    report["columns"] = columns
    report["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}

    candidates = {
        "id_columns": _find_candidates(columns, _ID_KEYWORDS),
        "time_columns": _find_candidates(columns, _TIME_KEYWORDS),
        "lat_columns": _find_candidates(columns, _LAT_KEYWORDS),
        "lon_columns": _find_candidates(columns, _LON_KEYWORDS),
        "wind_columns": _find_candidates(columns, _WIND_KEYWORDS),
    }
    report["candidate_columns"] = candidates

    missing_counts = df.isna().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    report["missing_values"] = {
        c: {"count": int(missing_counts[c]), "pct": float(missing_pct[c])}
        for c in columns
        if missing_counts[c] > 0
    }

    report["sample_rows"] = df.head(preview_rows).to_dict(orient="records")

    if verbose:
        print(f"[IBTrACS] File: {path}")
        print(f"[IBTrACS] Shape: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"[IBTrACS] Columns ({len(columns)}): {columns}")
        print("[IBTrACS] Candidate columns found by keyword search:")
        for label, cols in candidates.items():
            print(f"   - {label}: {cols if cols else '(none found — inspect manually)'}")
        n_missing_cols = len(report["missing_values"])
        print(f"[IBTrACS] Columns with missing values: {n_missing_cols} / {len(columns)}")
        if n_missing_cols:
            worst = sorted(report["missing_values"].items(), key=lambda kv: -kv[1]["pct"])[:10]
            print("   Top columns by missing %:")
            for col, stats in worst:
                print(f"     - {col}: {stats['count']} missing ({stats['pct']}%)")
        print(f"[IBTrACS] Sample rows (first {preview_rows}):")
        print(df.head(preview_rows))

    return report


if __name__ == "__main__":
    inspect_ibtracs()
