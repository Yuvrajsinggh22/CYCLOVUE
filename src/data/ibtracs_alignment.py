"""Conservative IBTrACS v04r01 normalization and TCIR identity alignment.

Aligned best-track fields are research metadata/targets only, never image-model inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config

ATCF_PREFIX = {"L": "AL", "E": "EP", "C": "CP", "W": "WP", "I": "IO", "S": "SH"}
BASINS = {"ATLN": {"NA"}, "EPAC": {"EP"}, "CPAC": {"EP", "CP"},
          "WPAC": {"WP"}, "IO": {"NI"}, "SH": {"SI", "SP", "SA"}}
EXACT_KM = 100.0
APPROX_KM = 75.0
APPROX_HOURS = 3.0
MIN_ANCHORS = 2
REQUIRED = ("SID", "ISO_TIME", "LAT", "LON", "BASIN", "USA_ATCF_ID", "TRACK_TYPE")


def normalize_longitude(values):
    return (values + 180) % 360 - 180


def distance_km(lat1, lon1, lat2, lon2):
    a, b = np.radians(lat1), np.radians(lat2)
    dlat = b - a
    dlon = np.radians(normalize_longitude(lon2 - lon1))
    h = np.sin(dlat / 2)**2 + np.cos(a) * np.cos(b) * np.sin(dlon / 2)**2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def tcir_atcf_id(storm_id):
    match = re.fullmatch(r"(\d{4})(\d{2})([LECWIS])", str(storm_id).strip())
    if not match or match[3] not in ATCF_PREFIX:
        return None
    return f"{ATCF_PREFIX[match[3]]}{match[2]}{match[1]}"


def read_ibtracs(path):
    """Read original fields with explicit blank handling; preserve NA basin code."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing IBTrACS columns: {sorted(missing)}")
    raw = raw.apply(lambda series: series.str.strip())
    units_row = bool(len(raw) and not raw.iloc[0].SID and not raw.iloc[0].ISO_TIME
                     and "degree" in raw.iloc[0].LAT.lower())
    if units_row:
        raw = raw.iloc[1:].copy()
    raw = raw.reset_index(drop=True)
    # Original positional CSV record after header; units row is counted if present.
    raw["csv_record"] = np.arange(len(raw)) + int(units_row)
    raw["timestamp_utc"] = pd.to_datetime(raw.ISO_TIME, format="%Y-%m-%d %H:%M:%S", utc=True, errors="coerce")
    numeric = [name for name in raw.columns if name.endswith(("_WIND", "_PRES", "_LAT", "_LON"))] + ["LAT", "LON"]
    for col in numeric:
        values = pd.to_numeric(raw[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if col.endswith("_WIND"):
            values = values.where(values.ge(0))
        elif col.endswith("_PRES"):
            values = values.where(values.gt(0))
        elif col.endswith("LAT"):
            values = values.where(values.between(-90, 90))
        else:
            values = values.where(values.between(-180, 360))
        raw[col] = values
    raw["longitude_normalized"] = normalize_longitude(raw.LON)
    raw["USA_ATCF_ID"] = raw.USA_ATCF_ID.str.upper()
    raw["BASIN"] = raw.BASIN.str.upper()
    raw["TRACK_TYPE"] = raw.TRACK_TYPE.str.lower()
    valid = raw.SID.ne("") & raw.timestamp_utc.notna() & raw.LAT.notna() & raw.LON.notna() & raw.BASIN.ne("")
    summary = {"units_row_removed": units_row, "source_records": len(raw),
               "invalid_key_or_position_records": int((~valid).sum()),
               "non_main_records_excluded": int((valid & raw.TRACK_TYPE.ne("main")).sum())}
    data = raw[valid & raw.TRACK_TYPE.eq("main")].copy()
    summary.update(eligible_records=len(data), eligible_storms=int(data.SID.nunique()),
                   eligible_basin_counts=data.BASIN.value_counts().to_dict())
    return data, summary


def _validate_tcir(tcir):
    required = {"ID", "source_file", "source_row_idx", "time_parsed", "data_set", "lat", "lon", "split", "Vmax"}
    if not required.issubset(tcir.columns) or tcir[list(required)].isna().any().any():
        raise ValueError("TCIR keys, coordinates or split missing")
    if tcir.duplicated(["source_file", "source_row_idx"]).any() or tcir.duplicated(["ID", "time_parsed"]).any():
        raise ValueError("Duplicate TCIR source or storm/time key")
    if tcir.groupby("ID").split.nunique().gt(1).any():
        raise ValueError("Storm-disjoint TCIR index required")
    if not tcir.split.isin(["train", "val", "test"]).all():
        raise ValueError("Unassigned TCIR split")
    if not tcir.lat.between(-90, 90).all() or not tcir.lon.between(-180, 360).all():
        raise ValueError("Invalid TCIR coordinates")


def _compatible(track, basin):
    return track[track.BASIN.isin(BASINS.get(basin, set()))]


def build_crosswalk(tcir, ib):
    """Require an unambiguous explicit ATCF ID plus two exact collocated anchors."""
    alias_rows = ib.loc[ib.USA_ATCF_ID.ne(""), ["USA_ATCF_ID", "SID"]].copy()
    alias_rows["USA_ATCF_ID"] = alias_rows.USA_ATCF_ID.str.split(":")
    alias_rows = alias_rows.explode("USA_ATCF_ID")
    alias_rows["USA_ATCF_ID"] = alias_rows.USA_ATCF_ID.str.strip()
    aliases = alias_rows.groupby("USA_ATCF_ID").SID.agg(lambda x: sorted(set(x))).to_dict()
    tracks = {sid: group for sid, group in ib.groupby("SID", sort=False)}
    rows = []
    for storm, group in tcir.groupby("ID", sort=True):
        atcf = tcir_atcf_id(storm)
        candidates = aliases.get(atcf, [])
        entry = dict(ID=storm, atcf_id=atcf, split=group.split.iloc[0], tcir_frames=len(group),
                     candidate_sids="|".join(candidates), candidate_count=len(candidates),
                     exact_anchor_count=0, verified_sid=None, identity_status="unmatched", identity_reason="no_atcf_id_in_subset")
        if len(candidates) > 1:
            entry.update(identity_status="ambiguous", identity_reason="multiple_sid_aliases")
        elif len(candidates) == 1 and group.data_set.nunique() == 1:
            track = _compatible(tracks[candidates[0]], group.data_set.iloc[0])
            unique = track[~track.duplicated("timestamp_utc", keep=False)]
            anchors = group.merge(unique[["timestamp_utc", "LAT", "longitude_normalized"]],
                                  left_on="tcir_timestamp_utc", right_on="timestamp_utc", how="inner")
            km = distance_km(anchors.lat, anchors.tcir_longitude_normalized, anchors.LAT, anchors.longitude_normalized)
            n = int((km <= EXACT_KM).sum())
            entry.update(exact_anchor_count=n, identity_reason="insufficient_exact_geographic_anchors")
            if n >= MIN_ANCHORS:
                entry.update(verified_sid=candidates[0], identity_status="verified", identity_reason="unique_atcf_and_exact_anchors")
        rows.append(entry)
    crosswalk = pd.DataFrame(rows)
    verified = crosswalk.verified_sid.notna()
    shared = crosswalk.loc[verified, "verified_sid"].duplicated(keep=False)
    conflict = shared[shared].index
    crosswalk.loc[conflict, ["identity_status", "identity_reason", "verified_sid"]] = ["ambiguous", "sid_maps_to_multiple_tcir_storms", None]
    return crosswalk


def align_observations(tcir, ib):
    _validate_tcir(tcir)
    tcir = tcir.copy().reset_index(drop=True)
    tcir["tcir_timestamp_utc"] = pd.to_datetime(tcir.time_parsed, utc=True, errors="raise")
    tcir["tcir_longitude_normalized"] = normalize_longitude(tcir.lon)
    crosswalk = build_crosswalk(tcir, ib)
    identities = crosswalk.set_index("ID")
    tracks = {sid: group.sort_values("timestamp_utc") for sid, group in ib.groupby("SID", sort=False)}
    payload_fields = ["SID", "SEASON", "NUMBER", "BASIN", "SUBBASIN", "NAME", "NATURE", "TRACK_TYPE", "USA_ATCF_ID", "USA_AGENCY", "WMO_AGENCY", "IFLAG", "LAT", "LON", "longitude_normalized", "timestamp_utc", "csv_record"]
    payload_fields += [field for field in ib.columns if field.endswith(("_WIND", "_PRES", "_LAT", "_LON"))]
    payload_fields = list(dict.fromkeys(field for field in payload_fields if field in ib.columns))
    matches = []
    for row in tcir.itertuples(index=False):
        identity = identities.loc[row.ID]
        record = {"match_status": "unmatched", "match_quality": None, "match_reason": identity.identity_reason,
                  "ib_time_delta_hours": None, "ib_distance_km": None}
        if identity.identity_status == "ambiguous":
            record["match_status"] = "ambiguous"
        elif identity.identity_status == "verified":
            track = _compatible(tracks[identity.verified_sid], row.data_set)
            delta = (track.timestamp_utc - row.tcir_timestamp_utc).dt.total_seconds() / 3600.0
            km = distance_km(row.lat, row.tcir_longitude_normalized, track.LAT, track.longitude_normalized)
            exact = delta.eq(0)
            if exact.any():
                eligible = track[exact & km.le(EXACT_KM)]
                reason = "exact_timestamp_outside_distance" if eligible.empty else "multiple_exact_observations"
                quality = "exact"
            else:
                eligible = track[delta.abs().le(APPROX_HOURS) & km.le(APPROX_KM)]
                if not eligible.empty:
                    nearest = delta.loc[eligible.index].abs().min()
                    eligible = eligible[delta.loc[eligible.index].abs().eq(nearest)]
                reason = "no_eligible_time_location" if eligible.empty else "equally_near_observations"
                quality = "approximate"
            if len(eligible) == 1:
                matched = eligible.iloc[0]
                record.update(match_status="matched", match_quality=quality, match_reason="verified_identity",
                              ib_time_delta_hours=float(delta.loc[matched.name]), ib_distance_km=float(km.loc[matched.name]))
                record.update({f"ib_{field.lower()}": matched[field] for field in payload_fields})
            else:
                record.update(match_status="ambiguous" if len(eligible) > 1 else "unmatched", match_reason=reason)
        matches.append(record)
    result = pd.concat([tcir, pd.DataFrame(matches)], axis=1)
    for field in payload_fields:
        if f"ib_{field.lower()}" not in result:
            result[f"ib_{field.lower()}"] = None
    if len(result) != len(tcir) or result.duplicated(["source_file", "source_row_idx"]).any():
        raise RuntimeError("Alignment altered TCIR cohort")
    if result[result.match_status.eq("matched")].groupby("ib_sid").split.nunique().gt(1).any():
        raise RuntimeError("IBTrACS SID spans corrected splits")
    return result, crosswalk


def coverage(aligned):
    rows = []
    groups = [("all", "all", aligned)]
    groups += [("split", key, value) for key, value in aligned.groupby("split")]
    groups += [("basin", key, value) for key, value in aligned.groupby("data_set")]
    groups += [("split_basin", f"{a}/{b}", value) for (a, b), value in aligned.groupby(["split", "data_set"])]
    for kind, label, group in groups:
        matched = group[group.match_status.eq("matched")]
        ambiguous = group[group.match_status.eq("ambiguous")]
        observed = set(matched.ID)
        uncertain = set(ambiguous.ID) - observed
        rows.append(dict(group_type=kind, group=label, frames=len(group), storms=group.ID.nunique(),
                         matched_frames=len(matched), exact_frames=int(matched.match_quality.eq("exact").sum()),
                         approximate_frames=int(matched.match_quality.eq("approximate").sum()),
                         ambiguous_frames=len(ambiguous), unmatched_frames=int(group.match_status.eq("unmatched").sum()),
                         matched_storms=len(observed), ambiguous_only_storms=len(uncertain),
                         unmatched_only_storms=group.ID.nunique()-len(observed)-len(uncertain)))
    return pd.DataFrame(rows)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(output=None, index=None, ibtracs_path=None):
    cfg = load_config()
    index = Path(index or cfg.metadata_dir / "tcir_merged_index_v2.csv")
    source = Path(ibtracs_path or cfg.active_ibtracs_path())
    output = Path(output or cfg.metadata_dir / "tcir_ibtracs_aligned_v1.csv")
    stem = output.with_suffix("")
    paths = [output, Path(str(stem)+"_crosswalk.csv"), Path(str(stem)+"_coverage.csv"), Path(str(stem)+"_manifest.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Alignment output version already exists")
    ib, source_summary = read_ibtracs(source)
    tcir = pd.read_csv(index)
    aligned, crosswalk = align_observations(tcir, ib)
    counts = coverage(aligned)
    output.parent.mkdir(parents=True, exist_ok=True)
    for table, path in zip((aligned, crosswalk, counts), paths[:3]):
        with path.open("x", encoding="utf-8", newline="") as handle:
            table.to_csv(handle, index=False)
    manifest = {"version": "tcir-ibtracs-alignment-v1", "tcir_index_sha256": file_hash(index), "ibtracs_csv_sha256": file_hash(source),
                "ibtracs_source": source.name, "ibtracs_preprocessing": source_summary,
                "tolerances": {"minimum_exact_anchors": MIN_ANCHORS, "exact_distance_km": EXACT_KM,
                               "approximate_distance_km": APPROX_KM, "approximate_time_hours": APPROX_HOURS},
                "identity_status": crosswalk.identity_status.value_counts().to_dict(),
                "observation_status": aligned.match_status.value_counts().to_dict(),
                "outputs": {p.name: file_hash(p) for p in paths[:3]},
                "input_policy": "Best-track fields are reserved metadata/targets and must not enter contemporaneous image-model inputs."}
    with paths[3].open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(counts[counts.group_type.isin(["all", "split", "basin"])].to_string(index=False), flush=True)
    return aligned, crosswalk, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output")
    parser.add_argument("--index")
    parser.add_argument("--ibtracs")
    args = parser.parse_args()
    run(args.output, args.index, args.ibtracs)

