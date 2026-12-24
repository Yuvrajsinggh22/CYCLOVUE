"""Step-by-step IBTrACS check to identify crash point"""
import pandas as pd

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
cfg = load_config()

OUT = str(cfg.metadata_dir / "02c_ibtracs_remaining_output.txt")
CSV = str(cfg.active_ibtracs_path())

L = []

# Step 1: Load small subset first
L.append("Step 1: Loading first 100 rows...")
df = pd.read_csv(CSV, nrows=100, low_memory=False)
L.append("  shape: %d x %d" % df.shape)
L.append("  row 0 (units?): %s" % str(df.iloc[0, :5].tolist()))

# Write checkpoint
with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L))
print("Step 1 done")

# Step 2: Load full but only key columns
L.append("\nStep 2: Loading full with key columns only...")
cols = ['SID', 'BASIN', 'NAME', 'ISO_TIME', 'LAT', 'LON',
        'WMO_WIND', 'WMO_PRES', 'NEWDELHI_WIND', 'USA_WIND', 'USA_PRES',
        'SUBBASIN', 'USA_SSHS', 'STORM_SPEED', 'STORM_DIR', 'DIST2LAND',
        'USA_RMW', 'USA_R34_NE', 'USA_R34_SE', 'USA_R34_SW', 'USA_R34_NW']
ibt = pd.read_csv(CSV, usecols=cols, low_memory=False)
L.append("  shape: %d x %d" % ibt.shape)

# Drop units row
ibt = ibt.iloc[1:].reset_index(drop=True)
L.append("  shape after dropping units: %d x %d" % ibt.shape)

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L))
print("Step 2 done")

# Step 3: NI filter
ni = ibt['BASIN'].fillna('').str.strip() == 'NI'
L.append("\nStep 3: NI records: %d" % ni.sum())

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L))
print("Step 3 done")

# Step 4: Named storm spacing
L.append("\n=== STORM SPACING ===")
named = ibt.loc[ni].copy()
named = named[~named['NAME'].fillna('').str.strip().isin(['NOT_NAMED', 'UNNAMED', ''])]
sids = named['SID'].unique()[:3]
for sid in sids:
    sub = ibt[ibt['SID'] == sid]
    times = pd.to_datetime(sub['ISO_TIME'], errors='coerce')
    diffs = times.diff().dropna()
    hrs = [d.total_seconds()/3600 for d in diffs]
    L.append("  %s (%s): %d records, intervals=%s, unique=%s" % (
        sid, sub['NAME'].iloc[0], len(sub), str(hrs[:8]), str(sorted(set(hrs)))))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L))
print("Step 4 done")

# Step 5: Date range
ni_times = pd.to_datetime(ibt.loc[ni, 'ISO_TIME'], errors='coerce')
L.append("\nNI date range: %s to %s" % (str(ni_times.min()), str(ni_times.max())))

# Step 6: Named records with wind
L.append("\n=== 5 Named NI Records with USA_WIND ===")
sc = ['SID', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'WMO_WIND', 'NEWDELHI_WIND', 'USA_WIND']
ww = named[pd.to_numeric(named['USA_WIND'], errors='coerce').notna()]
L.append(ww[sc].head(5).to_string(index=False))

# Step 7: Missing values
L.append("\n=== Missing-Value Percentages (NI) ===")
L.append("%-30s %7s %8s %8s %7s" % ('Column', 'Total', 'Missing', 'Miss%', 'Valid'))
L.append('-' * 65)
for c in cols:
    if c in ibt.columns:
        sub = ibt.loc[ni, c]
        n = len(sub)
        nm = int(sub.isna().sum())
        # Also count blank strings
        try:
            nb = int((sub.fillna('').astype(str).str.strip() == '').sum())
        except Exception:
            nb = 0
        total_miss = max(nm, nb)  # use whichever is larger
        p = 100.0 * total_miss / n if n > 0 else 0
        L.append("  %-28s %7d %8d %7.2f%% %7d" % (c, n, total_miss, p, n - total_miss))

with open(OUT, 'w', encoding='utf-8') as f:
    f.write('\n'.join(L))
print("ALL DONE - %d lines" % len(L))
