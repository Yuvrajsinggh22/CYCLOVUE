"""
02_schema_verification.py  (v2)
================================
Deep schema verification of TCIR (HDF5) and IBTrACS (CSV).
Does NOT modify data, train models, or perform any preprocessing.
Only reads small slices of the 2.9 GB TCIR matrix.
"""

import os, sys
import h5py
import numpy as np
import pandas as pd

# ── Paths ────────────────────────────────────────────────────────────────
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
cfg = load_config()

TCIR_PATH = str(cfg.active_tcir_paths()["all_2017"])
IBTRACS_PATH = str(cfg.active_ibtracs_path())

divider = lambda title: print(f"\n{'='*80}\n  {title}\n{'='*80}")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 30)

# ╔══════════════════════════════════════════════════════════════════════╗
# ║                     PART 1 — TCIR HDF5 INSPECTION                  ║
# ╚══════════════════════════════════════════════════════════════════════╝

divider("PART 1a: TCIR HDF5 — Raw Info Group Contents")

with h5py.File(TCIR_PATH, "r") as f:
    print("\nTop-level HDF5 keys:", list(f.keys()))
    info_keys = sorted(f["info"].keys())
    print("Info sub-keys:", info_keys)

    def decode_arr(ds):
        raw = ds[:]
        if raw.dtype.kind in ("S", "O"):
            return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in raw.flat]
        return raw

    for key in info_keys:
        ds = f[f"info/{key}"]
        raw = ds[:]
        print(f"\n--- info/{key} ---")
        print(f"  shape: {ds.shape}   dtype: {ds.dtype}")
        decoded = decode_arr(ds)
        if isinstance(decoded, list):
            n_show = min(30, len(decoded))
            print(f"  values ({n_show}/{len(decoded)}): {decoded[:n_show]}")
        else:
            print(f"  numeric, first 10: {decoded.flat[:10].tolist() if hasattr(decoded, 'flat') else decoded[:10]}")

    # The HDF5 was written by pandas HDFStore (pytables format)
    # axis0 = column names, axis1 = row indices
    # block0 = numeric columns, block1 = string/object columns
    axis0 = decode_arr(f["info/axis0"])   # Column names
    axis1 = f["info/axis1"][:]            # Row indices (0..4579)
    block0_items = decode_arr(f["info/block0_items"])  # numeric col names
    block1_items = decode_arr(f["info/block1_items"])  # string col names
    block0_vals  = f["info/block0_values"][:]          # (4580, 5) float64
    
    # block1_values is stored as a single pickled/vlen object — try reading it
    block1_ds = f["info/block1_values"]
    print(f"\n--- block1_values detailed ---")
    print(f"  dtype: {block1_ds.dtype}")
    print(f"  shape: {block1_ds.shape}")
    print(f"  attrs: {dict(block1_ds.attrs)}")
    
    try:
        b1raw = block1_ds[()]
        print(f"  raw type: {type(b1raw)}")
        if isinstance(b1raw, np.ndarray):
            print(f"  ndarray dtype={b1raw.dtype} shape={b1raw.shape}")
            if b1raw.dtype == object:
                for i in range(min(3, len(b1raw))):
                    item = b1raw[i]
                    print(f"    [{i}] type={type(item)} len={len(item) if hasattr(item,'__len__') else 'N/A'}")
                    if isinstance(item, (bytes, np.bytes_)):
                        print(f"        first 200 bytes: {item[:200]}")
                    elif isinstance(item, np.ndarray):
                        print(f"        shape={item.shape} dtype={item.dtype}")
                        print(f"        first 20: {item[:20]}")
    except Exception as e:
        print(f"  Error reading block1_values: {e}")

divider("PART 1b: Try pd.read_hdf to reconstruct metadata")

try:
    # Try reading the info group as a pandas DataFrame via HDFStore
    meta_df = pd.read_hdf(TCIR_PATH, key="info")
    print(f"pd.read_hdf SUCCESS — shape: {meta_df.shape}")
    print(f"\nColumn names & dtypes:")
    for c in meta_df.columns:
        print(f"  {c:30s}  dtype={meta_df[c].dtype}")
    print(f"\n--- First 5 metadata records ---")
    print(meta_df.head(5).to_string())
    print(f"\n--- Last 2 metadata records ---")
    print(meta_df.tail(2).to_string())
except Exception as e:
    print(f"pd.read_hdf failed: {e}")
    print("Falling back to manual reconstruction using block0 only...")
    
    # Reconstruct from block0 (numeric columns) only
    meta_df = pd.DataFrame(block0_vals, columns=block0_items)
    meta_df.index = axis1
    print(f"Partial metadata (numeric only) — shape: {meta_df.shape}")
    print(f"\nColumn names & dtypes:")
    for c in meta_df.columns:
        print(f"  {c:30s}  dtype={meta_df[c].dtype}")
    print(f"\n--- First 5 records ---")
    print(meta_df.head(5).to_string())

# ── 1c. Field identification from actual data ───────────────────────
divider("PART 1c: Field Identification — actual values")

print("\nAll column names in reconstructed metadata:")
for i, c in enumerate(meta_df.columns):
    vals = meta_df[c].iloc[:5].tolist()
    print(f"  [{i:2d}] {c:30s}  first 5 = {vals}")

# Show unique data_set values if present
if "data_set" in meta_df.columns:
    print(f"\nUnique 'data_set' values: {meta_df['data_set'].unique()[:20]}")

# Show unique ID values if present
if "ID" in meta_df.columns:
    print(f"\nUnique 'ID' values (first 10): {meta_df['ID'].unique()[:10]}")
    print(f"Total unique IDs: {meta_df['ID'].nunique()}")

# Show time format if present
if "time" in meta_df.columns:
    print(f"\n'time' samples: {meta_df['time'].iloc[:5].tolist()}")
    print(f"'time' dtype: {meta_df['time'].dtype}")

# ── 1d. Matrix channel inspection ───────────────────────────────────
divider("PART 1d: Matrix Channel Inspection (50 evenly-spaced samples)")

with h5py.File(TCIR_PATH, "r") as f:
    matrix_ds = f["matrix"]
    total_samples = matrix_ds.shape[0]
    n_channels = matrix_ds.shape[3]
    print(f"Matrix shape: {matrix_ds.shape}  dtype: {matrix_ds.dtype}")
    print(f"Total samples: {total_samples}, Image: {matrix_ds.shape[1]}x{matrix_ds.shape[2]}, Channels: {n_channels}")

    N_INSPECT = 50
    sample_indices = np.linspace(0, total_samples - 1, N_INSPECT, dtype=int)

    channel_stats = {ch: {"mins": [], "maxs": [], "means": [], "stds": [],
                          "nan_count": 0, "inf_count": 0, "pixel_count": 0}
                     for ch in range(n_channels)}

    print(f"\nInspecting {N_INSPECT} evenly-spaced samples...")
    for idx in sample_indices:
        img = matrix_ds[int(idx), :, :, :]   # (201, 201, 4)
        for ch in range(n_channels):
            patch = img[:, :, ch].astype(np.float64)
            channel_stats[ch]["mins"].append(float(np.nanmin(patch)))
            channel_stats[ch]["maxs"].append(float(np.nanmax(patch)))
            channel_stats[ch]["means"].append(float(np.nanmean(patch)))
            channel_stats[ch]["stds"].append(float(np.nanstd(patch)))
            channel_stats[ch]["nan_count"] += int(np.isnan(patch).sum())
            channel_stats[ch]["inf_count"] += int(np.isinf(patch).sum())
            channel_stats[ch]["pixel_count"] += patch.size

    print(f"\n{'Channel':<10} {'Global Min':>12} {'Global Max':>12} {'Mean':>12} {'Std':>12} {'NaN count':>12} {'Inf count':>10} {'Total px':>12}")
    print("-" * 96)
    for ch in range(n_channels):
        s = channel_stats[ch]
        gmin = np.nanmin(s["mins"])
        gmax = np.nanmax(s["maxs"])
        gmean = np.nanmean(s["means"])
        gstd = np.nanmean(s["stds"])
        print(f"  ch {ch:<5d} {gmin:>12.4f} {gmax:>12.4f} {gmean:>12.4f} {gstd:>12.4f} {s['nan_count']:>12d} {s['inf_count']:>10d} {s['pixel_count']:>12d}")

    # ── 1e. Channel range comparison ────────────────────────────────
    divider("PART 1e: Channel Range/Scale Comparison")
    for ch in range(n_channels):
        s = channel_stats[ch]
        gmin = np.nanmin(s["mins"])
        gmax = np.nanmax(s["maxs"])
        gmean = np.nanmean(s["means"])
        span = gmax - gmin
        nan_pct = 100.0 * s["nan_count"] / s["pixel_count"] if s["pixel_count"] > 0 else 0
        print(f"  Channel {ch}: [{gmin:.4f}, {gmax:.4f}]  span={span:.4f}  mean={gmean:.4f}  NaN%={nan_pct:.4f}%")

    # ── 1f. NaN distribution by channel ─────────────────────────────
    divider("PART 1f: NaN Distribution by Channel (inspected subset)")
    total_nans = sum(channel_stats[ch]["nan_count"] for ch in range(n_channels))
    print(f"Total NaNs across all channels in subset: {total_nans}")
    for ch in range(n_channels):
        s = channel_stats[ch]
        nan_pct_channel = 100.0 * s["nan_count"] / s["pixel_count"] if s["pixel_count"] > 0 else 0
        nan_share = 100.0 * s["nan_count"] / total_nans if total_nans > 0 else 0
        print(f"  Channel {ch}: {s['nan_count']:>8d} NaNs  "
              f"({nan_pct_channel:.4f}% of channel pixels,  {nan_share:.2f}% share of all NaNs)")

    # ── 1g. Print a few actual pixel values from each channel ───────
    divider("PART 1g: Sample Pixel Values (sample 0, center 5x5)")
    img0 = matrix_ds[0, 98:103, 98:103, :]
    for ch in range(n_channels):
        print(f"\n  Channel {ch} — center 5x5 of sample 0:")
        print(f"  {img0[:,:,ch]}")


# ╔══════════════════════════════════════════════════════════════════════╗
# ║                    PART 2 — IBTrACS CSV INSPECTION                  ║
# ╚══════════════════════════════════════════════════════════════════════╝

divider("PART 2: IBTrACS CSV — Column Inspection")

ibt = pd.read_csv(IBTRACS_PATH, low_memory=False, keep_default_na=True)

print(f"IBTrACS shape (raw): {ibt.shape}")
print(f"First row values (checking for units row):")
print(f"  {ibt.iloc[0, :8].tolist()}")

# Check for units row
first_row_vals = ibt.iloc[0].astype(str).str.lower().tolist()
if any(v in ("yyyy-mm-dd hh:mm:ss", "degrees_north", "degrees_east", "kts", "kt", "mb", "nmile") 
       for v in first_row_vals):
    print("  → Detected units row at index 0, dropping it.")
    ibt = ibt.iloc[1:].reset_index(drop=True)

print(f"IBTrACS shape (cleaned): {ibt.shape}")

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
    basins = ibt["BASIN"].unique()
    print(f"Available basins: {basins[:20]}")
    ni_mask = ibt["BASIN"].astype(str).str.strip().isin(["NI"])
    print(f"Records with BASIN='NI': {ni_mask.sum()}")
else:
    ni_mask = pd.Series([True] * len(ibt))

show_cols = [c for c in requested_cols if c in ibt.columns]

ni_df = ibt.loc[ni_mask, show_cols]
# Prefer named storms
named = ni_df[
    ni_df["NAME"].astype(str).str.strip().ne("NOT_NAMED") & 
    ni_df["NAME"].astype(str).str.strip().ne("") & 
    ni_df["NAME"].notna()
]
if len(named) >= 5:
    print(named.head(5).to_string(index=False))
else:
    print(ni_df.head(5).to_string(index=False))

# 2c. Wind column comparison
divider("PART 2c: Wind Column Comparison")
wind_cols = ["WMO_WIND", "USA_WIND", "NEWDELHI_WIND"]
for wc in wind_cols:
    if wc in ibt.columns:
        numeric = pd.to_numeric(ibt.loc[ni_mask, wc], errors="coerce")
        valid = numeric.dropna()
        n_total_ni = ni_mask.sum()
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

    # Analyze spacing for a few storms
    if "SID" in ibt.columns:
        ni_sids = ibt.loc[ni_mask, "SID"].unique()[:5]
        for sid in ni_sids:
            storm_mask = ibt["SID"] == sid
            storm_times = pd.to_datetime(ibt.loc[storm_mask, "ISO_TIME"], errors="coerce")
            diffs = storm_times.diff().dropna()
            if len(diffs) > 0:
                hours = [d.total_seconds()/3600 for d in diffs]
                print(f"\n  SID={sid}: {len(storm_times)} records, intervals(hrs)={hours[:8]}")

    all_ni_times = pd.to_datetime(ibt.loc[ni_mask, "ISO_TIME"], errors="coerce")
    n_parse_fail = int(all_ni_times.isna().sum()) - int(ibt.loc[ni_mask, "ISO_TIME"].isna().sum())
    print(f"\nNI time parsing failures (beyond original NaN): {n_parse_fail}")
    print(f"NI date range: {all_ni_times.min()} → {all_ni_times.max()}")

# 2e. Missing-value percentages
divider("PART 2e: Missing-Value Percentages for Key Columns (NI basin)")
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

print("\n" + "=" * 80)
print("  SCHEMA VERIFICATION COMPLETE — no data was modified")
print("=" * 80)
