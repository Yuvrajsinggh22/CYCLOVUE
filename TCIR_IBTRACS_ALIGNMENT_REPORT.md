# TCIR–IBTrACS alignment report · Phase 3A

**Version:** `tcir-ibtracs-alignment-v1`  
**Inputs:** corrected TCIR metadata (`tcir_merged_index_v2.csv`), existing Google Drive regional `ibtracs.NI.list.v04r01.csv`.  
**Result:** 75,079 original TCIR observations preserved, 3,711 matched frames in 87 verified storm identities.

## Source inspection and preprocessing

The actual IBTrACS CSV is 27,877,743 bytes, with 174 columns and 62,848 observation records after removing the recognized units row. The parser reads strings first, preserves the literal `NA` North Atlantic basin code, treats blanks and nonfinite numbers as missing, and normalizes valid latitude and longitude. Negative wind values and nonpositive central pressure values are invalid; genuine zero wind values remain observable. UTC timestamps are timezone-aware. The positional `ib_csv_record` field is zero-based after the header and counts the units row, enabling source traceability. Only `main` track records are eligible to avoid alternate and provisional track ambiguity. There were 393 non-main records excluded and zero invalid required identity/time/position records. Eligible data contain 62,455 records, 1,849 SID values, and basin counts NI 57,587, WP 4,386 and NA 482. The file is a regional subset with tracks entering its region; it does not provide full global coverage.

The corrected TCIR index hash is `0c069c549399098794bc4d4b5b924da65ea98936ff8312809d8449de70ed85ff`; the locally mounted IBTrACS CSV hash is `1e892624f97f5481cddf6b8e9e65be2925fa0a3336f399f5b9fd87fbb463fb78`. Raw files were read without modification. NOAA describes the regional subset semantics, blank missing values in CSV, and field definitions in its [IBTrACS project documentation](https://www.ncei.noaa.gov/products/international-best-track-archive) and [V04r01 column documentation](https://www.ncei.noaa.gov/sites/default/files/2025-09/IBTrACS_v04r01_column_documentation.pdf).

## Conservative matching rules

1. Validate unique TCIR `(source_file, source_row_idx)` and `(ID, timestamp)` keys and ensure each ID belongs to exactly one v2 split. Preserve TCIR values and source pointer order. Normalize longitude into `[-180,180)` only in derived columns.
2. Derive an ATCF candidate from the observed TCIR year-number-basin ID format. For example `201701I` becomes `IO012017`, and `201715W` becomes `WP152017`. Suffixes L/E/C/W/I/S map to AL/EP/CP/WP/IO/SH. NOAA documents the ATCF basin/number/year scheme and colon-separated aliases. No colon aliases are present in the local CSV. The implementation also handles such aliases. A corresponding unique IBTrACS SID is required. Geometry alone cannot establish an identity.
3. Verify at least two distinct, exact UTC timestamp anchors within 100 km on the same compatible basin. TCIR IO maps to IBTrACS NI; WPAC to WP; ATLN to NA; EPAC to EP; CPAC to EP/CP; SH to SI/SP/SA. Reject multiple candidate SIDs, or one SID mapped to multiple TCIR storms, as ambiguous. The distance is great-circle Haversine distance with Earth radius 6,371.0088 km, including dateline wrap.
4. For a verified identity, prioritize an exact timestamp within 100 km. If an exact same-basin observation exists but fails the geographic threshold, leave it unmatched. Where no exact compatible timestamp exists, allow nearest within ±3 hours and 75 km. Equal nearest times or multiple eligible exact observations are ambiguous; no wind, pressure or severity is used to select a match. These tolerances are explicit conservative engineering choices, not calibrated physical error bounds.
5. Preserve every TCIR row and split. Only accepted matches carry IBTrACS measurements. Store rejected reason, match quality, signed time difference (IB time minus TCIR time), distance, and a separate storm crosswalk. A post-alignment check rejects SID overlap between splits. Ambiguous match paths were exercised in synthetic unit tests; this actual regional subset had zero ambiguous accepted-candidate cases.

## Actual matching coverage

| Cohort | TCIR frames | TCIR storms | Matched frames | Exact | Approx. | Unmatched | Matched storms |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 75,079 | 1,379 | 3,711 (4.94%) | 3,708 | 3 | 71,368 | 87 |
| Train | 60,059 | 1,101 | 3,088 (5.14%) | 3,086 | 2 | 56,971 | 71 |
| Validation | 10,540 | 186 | 434 (4.12%) | 434 | 0 | 10,106 | 10 |
| Historical test | 4,480 | 92 | 189 (4.22%) | 188 | 1 | 4,291 | 6 |

All split counts, source keys and original labels are retained. The storm-level matched count means at least one accepted observation. There are 1,292 storms without accepted matches and zero ambiguous-only storms. The global coverage is intentionally limited by the existing regional dataset.

| TCIR basin | Total frames | Total storms | Matched frames | Matched storms | Frame coverage |
|---|---:|---:|---:|---:|---:|
| ATLN | 14,861 | 253 | 0 | 0 | 0% |
| CPAC | 1,479 | 19 | 0 | 0 | 0% |
| EPAC | 14,587 | 267 | 0 | 0 | 0% |
| IO | 3,323 | 79 | 3,286 | 79 | 98.89% |
| SH | 19,403 | 349 | 0 | 0 | 0% |
| WPAC | 21,426 | 412 | 425 | 8 | 1.98% |

All 79 TCIR IO storm IDs obtained verified SID crosswalks, including 118/118 historical IO test observations. TCIR IO identification is supported here by NI basin and matching track evidence, while the entire global cohort remains outside the scope of the regional IBTrACS file. Unmatched reasons: 71,162 rows had no ATCF ID in the regional subset, 189 had no eligible matching time/location and 17 had an exact timestamp outside the distance threshold. The matched distance median is 11.12 km, mean 18.76 km, maximum 99.86 km.

### Approximate records (explicitly flagged)

| TCIR ID | Source label | Source row | TCIR UTC | IBTrACS UTC | Offset (h) | Distance (km) |
|---|---|---:|---|---|---:|---:|
| 200323W | atln_epac_wpac | 28699 | 2003-10-24 15:00 | 2003-10-24 12:00 | -3 | 48.83 |
| 201305I | cpac_io_sh | 3874 | 2013-11-21 15:00 | 2013-11-21 18:00 | +3 | 33.13 |
| 201729W | all_2017 | 4376 | 2017-11-07 21:00 | 2017-11-07 18:00 | -3 | 24.49 |

The +3 h record is retained solely as alignment metadata for later study. It is future information relative to the TCIR frame and must be explicitly excluded from any contemporaneous or retrospective model features. Future forecasting preparation must construct a separate causal history with `observation_time <= forecast_origin`, audited availability and storm-safe splits. Even negative or exact offset best-track records may be reanalyzed or interpolated using later data; this is not an operationally available forecast input stream.

## Agency measurements and wind convention

| Field | Matched rows with value | Provenance |
|---|---:|---|
| `ib_usa_wind` | 3,711 | USA representative agency, one-minute sustained wind (kt) |
| `ib_usa_pres` | 3,711 | USA representative central pressure (mb/hPa numerical equivalence) |
| `ib_wmo_wind` | 2,030 | WMO agency-specific averaging period; no harmonizing factor |
| `ib_wmo_pres` | 2,049 | WMO central pressure (mb) |
| `ib_newdelhi_wind` | 2,172 | RSMC New Delhi, three-minute sustained wind (kt) |
| `ib_newdelhi_pres` | 2,162 | New Delhi central pressure (mb) |

USA agency is explicitly JTWC IO in 1,693 matched rows, JTWC WP in 218 and blank in 1,800. WMO agency is New Delhi in 1,911, Tokyo in 151 and blank in 1,649. Blank agency fields are preserved, along with `IFLAG` and available agency-specific wind, pressure and track coordinates. Values supplied by IBTrACS may have been interpolated; no local filling or wind conversion was performed. NOAA's column documentation defines `USA_WIND` as one-minute winds and `NEWDELHI_WIND` as three-minute winds. `WMO_WIND` retains the agency convention (including one-minute NHC, ten-minute Tokyo and three-minute New Delhi). See [NOAA field definitions](https://www.ncei.noaa.gov/sites/default/files/2025-09/IBTrACS_v04r01_column_documentation.pdf).

The original TCIR publication identifies best-track intensity sources JTWC and HURDAT2 and target Vmax in knots. JTWC and HURDAT2 report one-minute sustained wind, while IMD uses three-minute surface wind. The row-level source/averaging provenance of every TCIR extended 2017 record remains unverified; therefore existing threshold categories remain provisional and no arbitrary scaling factor is applied. See [TCIR paper](https://www.csie.ntu.edu.tw/~htlin/paper/doc/kdd18tcir.pdf), [JTWC track conventions](https://www.metoc.navy.mil/jtwc/products/best-tracks/tc-bt-report.html), [NHC HURDAT2 documentation](https://www.nhc.noaa.gov/data/hurdat/hurdat2-format-nencpac-1949-2021.pdf), and [IMD/RSMC FAQ](https://rsmcnewdelhi.imd.gov.in/images/pdf/faq.pdf).

## Files and reproducibility

- `src/data/ibtracs_alignment.py` — reusable parsing, crosswalk and alignment.
- [Aligned metadata](data/metadata/tcir_ibtracs_aligned_v1.csv) — all TCIR source rows and available joined fields with `ib_` prefix.
- [Storm crosswalk](data/metadata/tcir_ibtracs_aligned_v1_crosswalk.csv) — candidate aliases, identity evidence, verified SID, status and original split.
- [Coverage](data/metadata/tcir_ibtracs_aligned_v1_coverage.csv) — all, basin, split and basin-by-split coverage, including matched/ambiguous/unmatched frames and storms.
- [Manifest](data/metadata/tcir_ibtracs_aligned_v1_manifest.json) — exact input/output SHA-256 hashes and tolerances.

Re-run using `python -m src.data.ibtracs_alignment --output data/metadata/tcir_ibtracs_aligned_v2.csv` (or another unused versioned output name). The module refuses to overwrite existing results. Image-only training must continue to use the original v2 index and TCIR imagery/target, including unmatched observations; aligned historical winds and pressure are research metadata only. No model training or forecasting was performed.
