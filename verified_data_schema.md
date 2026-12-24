# VERIFIED DATA SCHEMA

Based on our deep inspection of the raw dataset files, here are the verified schemas for both TCIR and IBTrACS.

## TABLE A — TCIR

| Field (Axis 0) | Actual Meaning | Example Value | Use in CYCLOVUE |
| :--- | :--- | :--- | :--- |
| `data_set` | Ocean basin / origin dataset | `ATLN`, `EPAC`, `IO`, `WPAC` | Context / Filtering (e.g., extracting North Indian / `IO` records) |
| `ID` | Unique storm identifier | `201701L` | Primary key to join with IBTrACS (needs formatting matching) |
| `lon` | Longitude of storm center | `-50.3` | Spatial tracking and context |
| `lat` | Latitude of storm center | `35.8` | Spatial tracking and context |
| `time` | Timestamp (YYYYMMDDHH) | `2017041606` (String) | Temporal matching with IBTrACS |
| `Vmax` | Maximum sustained wind speed | `55.0` | Target variable (intensity) / Internal validation |
| `R35_4qAVG` | Average 35-kt wind radius (size) | `270.0` | Potential secondary target (storm size) |
| `MSLP` | Minimum sea-level pressure | `992.0` | Secondary target / Intensity proxy |

### TCIR Image Channels (Matrix: 201x201x4)

The 2.9GB matrix contains 4 channels per sample. By cross-referencing our value distributions with standard satellite meteorology and the TCIR dataset documentation, the order is confirmed as:
- **Channel 0 (`IR`)**: Infrared (177K - 313K). No NaNs. Primary channel for cloud top temperatures and convection.
- **Channel 1 (`WV`)**: Water Vapor (171K - 262K). Very few NaNs (0.08%). Captures atmospheric moisture surrounding the storm.
- **Channel 2 (`VIS`)**: Visible reflectance (approximately 0–2.2). Nighttime and low-sun observations are frequently missing.
- **Channel 3 (`PMW`)**: CMORPH precipitation proxy (mm/h). Large fill sentinels above 1e10 are invalid.

---

## TABLE B — IBTrACS

| Field | Meaning | Example | Candidate Role |
| :--- | :--- | :--- | :--- |
| `SID` | Unique Storm Identifier | `1951272N20274` | Primary key to join with TCIR |
| `NAME` | Cyclone Name | `HOW`, `UNNAMED` | Display / Context / Filtering |
| `ISO_TIME` | UTC Timestamp | `1951-10-11 06:00:00` | Temporal matching with TCIR |
| `LAT` | Latitude (Degrees North) | `10.9` | Spatial tracking / Metadata |
| `LON` | Longitude (Degrees East) | `80.3` | Spatial tracking / Metadata |
| `USA_WIND` | Wind Speed from JTWC (USA) | `50` | **Primary ground-truth label** for intensity |
| `NEWDELHI_WIND`| Wind Speed from IMD (New Delhi)| `30` | Secondary / Fallback label |
| `WMO_WIND` | Wind Speed from WMO agencies | `30` | Secondary / Fallback label |
| `BASIN` | Ocean Basin | `NI` | Filtering (North Indian cyclones only) |

### Wind Column Comparison & Primary Ground-Truth

For the North Indian (`NI`) basin (57,841 total records), the missing value rates for the wind columns are:
- `USA_WIND`: **78.3% missing** (12,561 valid records)
- `NEWDELHI_WIND`: **83.7% missing** (9,453 valid records)
- `WMO_WIND`: **87.8% missing** (7,041 valid records)

**Recommendation:** `USA_WIND` (provided by the Joint Typhoon Warning Center) should be considered the primary ground-truth source for CYCLOVUE. It provides the highest data availability (~30% more valid records than New Delhi). `NEWDELHI_WIND` can be used as a fallback or for cross-validation where `USA_WIND` is missing.

### Time Format and Consistency
IBTrACS records are reported in a standard `YYYY-MM-DD HH:MM:SS` format. For named storms, records are consistently spaced at **3-hour intervals** (e.g., `[3.0, 3.0, 3.0, ...]`), which is optimal for time-series models like LSTMs/GRUs, though some historical gaps exist.

---

## DECISIONS REQUIRED BEFORE PREPROCESSING

1. **TCIR VIS missingness and PMW handling:**
   The historical CNNs use IR1/WV/VIS; missing VIS pixels map to the channel mean after normalization. PMW remains excluded during Phase 1.
   
2. **IBTrACS Wind Missing Values:**
   Even our best column (`USA_WIND`) is missing for ~78% of the raw IBTrACS records (many of which are weak depressions or very old historical records). When we join IBTrACS with TCIR, we need to decide whether to strictly drop any TCIR samples that lack a corresponding valid `USA_WIND` ground truth, or if we will use `Vmax` from the TCIR metadata itself as a fallback label.

3. **Storm ID Matching Logic:**
   TCIR uses a short ID format (e.g., `201701L`), whereas IBTrACS uses a long SID format (e.g., `1951272N20274`). We need to confirm whether to map these IDs through a lookup table, or if we will join primarily based on `time`, `lat`, and `lon` proximity.
