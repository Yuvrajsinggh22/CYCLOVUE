# -*- coding: utf-8 -*-
"""
02b_ibtracs_verification.py
===========================
IBTrACS schema verification only.
Does NOT modify data. Read-only inspection.
"""

import os, sys
import numpy as np
import pandas as pd

# Force UTF-8 output on Windows
sys.stdout.reconfigure(encoding='utf-8')

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
cfg = load_config()

IBTRACS_PATH = str(cfg.active_ibtracs_path())

divider = lambda title: print(f"\n{'='*80}\n  {title}\n{'='*80}")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 30)

divider("PART 2: IBTrACS CSV - Initial Load")

# First, peek at raw lines to understand format
print("First 3 raw lines:")
with open(IBTRACS_PATH, "r", encoding="utf-8", errors="replace") as fh:
    for i, line in enumerate(fh):
        if i < 3:
            print(f"  line {i}: {line[:200].strip()}")
        else:
            break

# Load with proper handling
ibt_raw = pd.read_csv(IBTRACS_PATH, low_memory=False, keep_default_na=True)
print(f"\nRaw shape: {ibt_raw.shape}")
print(f"Columns (first 20): {list(ibt_raw.columns[:20])}")
print(f"\nRow 0 (first 10 cols): {ibt_raw.iloc[0, :10].tolist()}")
print(f"Row 1 (first 10 cols): {ibt_raw.iloc[1, :10].tolist()}")

# Detect and skip units/descriptor row(s)
# IBTrACS v04 typically has header row 0 = column names, row 1 = units
first_row = ibt_raw.iloc[0].astype(str).str.strip().str.lower().tolist()
skip_count = 0
for val in first_row[:20]:
    if val in ("", " ", "year", "years", "degrees_north", "degrees_east", 
               "kts", "kt", "mb", "nmile", "km", "m/s", "hpa", "yyyy-mm-dd hh:mm:ss"):
        skip_count += 1

if skip_count >= 3:
    print(f"\n--> Row 0 appears to be a units/descriptor row ({skip_count} matches). Dropping it.")
    ibt = ibt_raw.iloc[1:].reset_index(drop=True)
else:
    print(f"\n--> Row 0 does not appear to be a units row. Keeping all rows.")
    ibt = ibt_raw.copy()

print(f"Cleaned shape: {ibt.shape}")

# 2a. Key columns
divider("PART 2a: Key Column Inspection")
requested_cols = ["SID", "NAME", "ISO_TIME", "LAT", "LON", "WMO_WIND", "NEWDELHI_WIND", "USA_WIND"]
for col in requested_cols:
    if col in ibt.columns:
        dtype = ibt[col].dtype
        n_total = len(ibt)
        is_na = ibt[col].isna()
        is_blank = ibt[col].astype(str).str.strip().isin(["", " "])
        n_missing = int((is_na | is_blank).sum())
        miss_pct = 100.0 * n_missing / n_total
        valid = ibt.loc[~(is_na | is_blank), col]
        sample = valid.iloc[:3].tolist() if len(valid) >= 3 else valid.tolist()
        print(f"  {col:20s}  dtype={str(dtype):12s}  missing={n_missing:>6d}/{n_total} ({miss_pct:.1f}%)  samples={sample}")
    else:
        print(f"  {col:20s}  *** NOT FOUND ***")

# 2b. North Indian cyclone records
divider("PART 2b: 5 North Indian Cyclone Records")

if "BASIN" in ibt.columns:
    basins_unique = ibt["BASIN"].astype(str).str.strip().unique()
    print(f"Available basins: {basins_unique[:20]}")
    ni_mask = ibt["BASIN"].astype(str).str.strip().isin(["NI"])
    print(f"Records with BASIN='NI': {ni_mask.sum()}")
else:
    ni_mask = pd.Series([True] * len(ibt))
    print("BASIN column not found, using all records")

show_cols = [c for c in requested_cols if c in ibt.columns]

ni_df = ibt.loc[ni_mask, show_cols]

# Prefer named storms
if "NAME" in ni_df.columns:
    named = ni_df[
        ni_df["NAME"].astype(str).str.strip().ne("NOT_NAMED") & 
        ni_df["NAME"].astype(str).str.strip().ne("") & 
        ni_df["NAME"].notna()
    ]
    if len(named) >= 5:
        print(named.head(5).to_string(index=False))
    else:
        print(ni_df.head(5).to_string(index=False))
else:
    print(ni_df.head(5).to_string(index=False))

# 2c. Wind column comparison
divider("PART 2c: Wind Column Comparison (NI basin)")
wind_cols = ["WMO_WIND", "USA_WIND", "NEWDELHI_WIND"]
for wc in wind_cols:
    if wc in ibt.columns:
        numeric = pd.to_numeric(ibt.loc[ni_mask, wc], errors="coerce")
        valid = numeric.dropna()
        n_total_ni = int(ni_mask.sum())
        n_miss = n_total_ni - len(valid)
        miss_pct = 100.0 * n_miss / n_total_ni if n_total_ni > 0 else 0
        if len(valid) > 0:
            print(f"  {wc:20s}  valid={len(valid):>6d}  missing={n_miss:>6d} ({miss_pct:.1f}%)  "
                  f"min={valid.min():.1f}  max={valid.max():.1f}  mean={valid.mean():.1f}  median={valid.median():.1f}")
        else:
            print(f"  {wc:20s}  ALL MISSING in NI records")
    else:
        print(f"  {wc:20s}  *** NOT FOUND ***")

# 2d. Time format & spacing
divider("PART 2d: Time Format & Record Spacing")
if "ISO_TIME" in ibt.columns:
    time_samples = ibt.loc[ni_mask, "ISO_TIME"].dropna().iloc[:5].tolist()
    print(f"ISO_TIME samples: {time_samples}")

    if "SID" in ibt.columns:
        ni_sids = ibt.loc[ni_mask, "SID"].unique()
        print(f"\nTotal unique NI storm SIDs: {len(ni_sids)}")
        print(f"First 10 SIDs: {ni_sids[:10].tolist()}")
        
        # Analyze spacing for a few storms
        for sid in ni_sids[:5]:
            storm_mask = ibt["SID"] == sid
            storm_times = pd.to_datetime(ibt.loc[storm_mask, "ISO_TIME"], errors="coerce")
            diffs = storm_times.diff().dropna()
            if len(diffs) > 0:
                hours = [d.total_seconds()/3600 for d in diffs]
                unique_intervals = sorted(set(hours))
                print(f"\n  SID={sid}: {len(storm_times)} records")
                print(f"    intervals(hrs): {hours[:10]}")
                print(f"    unique intervals: {unique_intervals}")

    all_ni_times = pd.to_datetime(ibt.loc[ni_mask, "ISO_TIME"], errors="coerce")
    n_total_ni_times = int(ni_mask.sum())
    n_parsed = int(all_ni_times.notna().sum())
    n_orig_na = int(ibt.loc[ni_mask, "ISO_TIME"].isna().sum())
    n_parse_fail = n_total_ni_times - n_parsed - n_orig_na
    print(f"\nNI time parsing: {n_parsed} parsed, {n_orig_na} originally missing, {n_parse_fail} parse failures")
    print(f"NI date range: {all_ni_times.min()} to {all_ni_times.max()}")

# 2e. Missing-value percentages
divider("PART 2e: Missing-Value Percentages (NI basin)")
all_candidate_cols = requested_cols + [
    "BASIN", "SUBBASIN", "USA_SSHS", "WMO_PRES", "USA_PRES",
    "STORM_SPEED", "STORM_DIR", "DIST2LAND",
    "USA_RMW", "USA_R34_NE", "USA_R34_SE", "USA_R34_SW", "USA_R34_NW"
]
print(f"{'Column':30s} {'Total':>7s} {'Missing':>8s} {'Miss %':>8s} {'Valid':>7s}")
print("-" * 65)
for col in all_candidate_cols:
    if col in ibt.columns:
        subset = ibt.loc[ni_mask, col]
        n_total = len(subset)
        is_na = subset.isna()
        is_blank = subset.astype(str).str.strip().isin(["", " "])
        n_missing = int((is_na | is_blank).sum())
        miss_pct = 100.0 * n_missing / n_total if n_total > 0 else 0
        n_valid = n_total - n_missing
        print(f"  {col:28s} {n_total:>7d} {n_missing:>8d} {miss_pct:>7.2f}% {n_valid:>7d}")
    else:
        print(f"  {col:28s}  --- NOT FOUND ---")

print("\n" + "=" * 80)
print("  IBTrACS SCHEMA VERIFICATION COMPLETE - no data was modified")
print("=" * 80)
