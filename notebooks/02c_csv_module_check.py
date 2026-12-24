import csv
from collections import defaultdict
from datetime import datetime

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
cfg = load_config()

CSV_PATH = str(cfg.active_ibtracs_path())
OUT = str(cfg.metadata_dir / "02c_csv_module_check_output.txt")

cols_of_interest = [
    'SID', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'WMO_WIND', 'NEWDELHI_WIND', 'USA_WIND',
    'BASIN', 'SUBBASIN', 'USA_SSHS', 'WMO_PRES', 'USA_PRES',
    'STORM_SPEED', 'STORM_DIR', 'DIST2LAND',
    'USA_RMW', 'USA_R34_NE', 'USA_R34_SE', 'USA_R34_SW', 'USA_R34_NW'
]

stats = {c: {"missing": 0, "total": 0} for c in cols_of_interest}

ni_records = []
sids_names = {}
storm_times = defaultdict(list)

with open(CSV_PATH, 'r', encoding='utf-8', errors='replace') as f:
    reader = csv.reader(f)
    header = next(reader)
    col_idx = {name: i for i, name in enumerate(header)}
    
    # skip units row
    next(reader)
    
    for row in reader:
        # Check BASIN
        basin_idx = col_idx.get('BASIN')
        if basin_idx is None or basin_idx >= len(row):
            continue
        basin = row[basin_idx].strip()
        
        if basin != 'NI':
            continue
            
        sid = row[col_idx['SID']].strip()
        name = row[col_idx['NAME']].strip()
        time_str = row[col_idx['ISO_TIME']].strip()
        
        # update stats
        for c in cols_of_interest:
            idx = col_idx.get(c)
            stats[c]["total"] += 1
            if idx is None or idx >= len(row) or row[idx].strip() in ('', ' '):
                stats[c]["missing"] += 1
                
        # save records for later
        if name not in ('NOT_NAMED', 'UNNAMED', ''):
            if len(ni_records) < 5 and col_idx['USA_WIND'] < len(row) and row[col_idx['USA_WIND']].strip() != '':
                rec = {c: (row[col_idx[c]].strip() if col_idx.get(c) is not None and col_idx[c] < len(row) else '') for c in cols_of_interest}
                ni_records.append(rec)
            
            sids_names[sid] = name
            if len(sids_names) <= 3:
                try:
                    dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
                    storm_times[sid].append(dt)
                except:
                    pass
            
            # Keep all times for date range
            try:
                dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M:%S")
                storm_times['ALL_NI'].append(dt)
            except:
                pass

with open(OUT, 'w', encoding='utf-8') as f:
    f.write("=== STORM SPACING ===\n")
    for sid, times in storm_times.items():
        if sid == 'ALL_NI':
            continue
        times.sort()
        diffs = [(times[i] - times[i-1]).total_seconds()/3600 for i in range(1, len(times))]
        f.write(f"SID={sid} ({sids_names[sid]}): {len(times)} records\n")
        f.write(f"  intervals: {diffs[:10]}\n")
        f.write(f"  unique: {sorted(set(diffs))}\n")
        
    all_t = storm_times.get('ALL_NI', [])
    if all_t:
        all_t.sort()
        f.write(f"\nNI date range: {all_t[0]} to {all_t[-1]}\n")
        
    f.write("\n=== 5 Named NI Records with USA_WIND ===\n")
    show = ['SID', 'NAME', 'ISO_TIME', 'LAT', 'LON', 'WMO_WIND', 'NEWDELHI_WIND', 'USA_WIND']
    f.write("\t".join(show) + "\n")
    for r in ni_records:
        f.write("\t".join([r.get(c, '') for c in show]) + "\n")
        
    f.write("\n=== Missing-Value Percentages (NI basin) ===\n")
    f.write(f"{'Column':30s} {'Total':>7s} {'Missing':>8s} {'Miss%':>8s} {'Valid':>7s}\n")
    f.write('-' * 65 + "\n")
    for c in cols_of_interest:
        t = stats[c]['total']
        m = stats[c]['missing']
        p = 100.0 * m / t if t > 0 else 0
        f.write(f"  {c:28s} {t:>7d} {m:>8d} {p:>7.2f}% {t-m:>7d}\n")

print("Done generating output")
