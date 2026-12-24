"""Run historical-cohort inference once, caching complete batches atomically."""
import argparse
import hashlib
import json
import logging
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.inference.engine import InferenceEngine
from src.inference.registry import Registry, DATASET_VERSION, PREPROCESSING_VERSION, sha256
from src.models.classifier import vmax_to_category

KEY = ["source_file", "source_row_idx"]
logger = logging.getLogger(__name__)


def longitude_normalize(value):
    return (value + 180) % 360 - 180


def cohort(registry, v2_path):
    old = pd.read_csv(registry.index_path, dtype={"ID": str, "time_raw": str})
    new = pd.read_csv(v2_path, dtype={"ID": str, "time_raw": str})
    test = old.loc[old.split.eq("test")].copy()
    enriched = new.loc[new.split.eq("test")].copy()
    if len(test) != 4480 or test.ID.nunique() != 92 or len(enriched) != len(test):
        raise ValueError("Historical test cohort size/storm count changed")
    for data in (test, enriched):
        if data.duplicated(KEY).any() or data.duplicated(["ID", "time_raw"]).any():
            raise ValueError("Duplicate test sample keys")
    joined = test.merge(enriched[KEY + ["ID", "time_raw", "Vmax", "data_set", "lat", "lon"]], on=KEY, validate="one_to_one", suffixes=("", "_v2"), how="outer", indicator=True)
    if not joined._merge.eq("both").all() or any(not joined[field].eq(joined[f"{field}_v2"]).all() for field in ("ID", "time_raw", "Vmax")):
        raise ValueError("Metadata and original benchmark disagree")
    if joined[["data_set", "lat", "lon", "Vmax"]].isna().any().any():
        raise ValueError("Missing test metadata")
    joined["longitude_normalized"] = longitude_normalize(joined.lon)
    return joined.sort_values(KEY).reset_index(drop=True)


def verify_source_metadata(rows, paths):
    """Reconcile raw HDF5 metadata positions against the immutable cohort."""
    verified = []
    for source, group in rows.groupby("source_file", sort=False):
        path = paths[source]
        info = pd.read_hdf(path, "info", mode="r").reset_index(drop=True)
        positions = group.source_row_idx.to_numpy(dtype=int)
        if positions.min() < 0 or positions.max() >= len(info):
            raise ValueError("Source row out of bounds")
        raw = info.iloc[positions].reset_index(drop=True)
        expected = group.reset_index(drop=True)
        for field in ("ID", "Vmax", "data_set", "lat", "lon"):
            if not np.array_equal(raw[field].to_numpy(), expected[field].to_numpy()):
                raise ValueError(f"Source metadata disagrees with cohort field {field}")
        if not np.array_equal(raw.time.astype(str).to_numpy(), expected.time_raw.astype(str).to_numpy()):
            raise ValueError("Source timestamps disagree with cohort")
        with h5py.File(path, "r") as handle:
            shape = handle["matrix"].shape
            if shape != (len(info), 201, 201, 4):
                raise ValueError("Source image dimensions disagree with metadata")
        verified.append({"source": source, "matrix_shape": list(shape), "aligned_test_rows": len(group)})
    return verified


def hardware():
    import torchvision
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
            "logical_cores": os.cpu_count(), "torch": torch.__version__, "torchvision": torchvision.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "h5py": h5py.__version__,
            "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}


def atomic_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def atomic_csv(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temp, index=False)
    temp.replace(path)


def validate_predictions(data, expected, model_ids):
    specific = KEY + ["model_id"]
    if data.empty or data.duplicated(specific).any():
        raise ValueError("Duplicate or empty prediction cache")
    target = set(tuple(x) for x in expected[KEY].itertuples(index=False, name=None))
    for model_id in model_ids:
        rows = data[data.model_id.eq(model_id)]
        got = set(tuple(x) for x in rows[KEY].itertuples(index=False, name=None))
        if target != got or not np.isfinite(rows.predicted_vmax).all():
            raise ValueError(f"Missing, extra or nonfinite predictions for {model_id}")
        if {"ID", "Vmax", "time_parsed"}.issubset(expected.columns):
            aligned = rows.merge(expected[KEY + ["ID", "Vmax", "time_parsed"]], on=KEY, validate="one_to_one")
            if not (aligned.storm_id.eq(aligned.ID).all() and aligned.actual_vmax.eq(aligned.Vmax).all() and aligned.timestamp_utc.eq(aligned.time_parsed).all()):
                raise ValueError(f"Cached metadata disagrees with source cohort for {model_id}")
    if set(data.model_id) != set(model_ids):
        raise ValueError("Unexpected model identifiers")


def evaluate(output, batch_size=32, device="auto", limit=None, smoke=False):
    cfg = load_config()
    registry = Registry()
    full = cohort(registry, cfg.metadata_dir / "tcir_merged_index_v2.csv")
    engine = InferenceEngine(registry, device)
    if batch_size <= 0:
        raise ValueError("Positive batch size required")
    if limit is not None and limit <= 0:
        raise ValueError("Limit must be positive")
    if smoke:
        limit = min(limit or 8, 32)
    selected = full if limit is None else full.iloc[:limit]
    if selected.empty:
        raise ValueError("Empty selection")
    paths = cfg.active_tcir_paths()
    ids = list(registry.models)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = {"dataset_version": DATASET_VERSION, "historical_index_sha256": registry.index_sha256,
                  "v2_metadata_sha256": sha256(cfg.metadata_dir / "tcir_merged_index_v2.csv"),
                  "preprocessing_version": PREPROCESSING_VERSION, "normalization_sha256": registry.stats_sha256,
                  "models": [registry.get(mid).public() for mid in ids], "batch_size": batch_size,
                  "device": str(engine.device), "target_frames": len(selected), "full_frames": len(full),
                  "torch_version": torch.__version__, "source_files": {key: paths[key].name for key in selected.source_file.unique()}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["signature"] != signature:
            raise ValueError("Run directory already belongs to different evaluation settings")
    else:
        manifest = {**provenance, "signature": signature, "run_id": output.name,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "hardware": hardware(),
                    "status": "in_progress", "bootstrap_seed": 42}
        atomic_json(manifest_path, manifest)
    source_verification = verify_source_metadata(selected, paths)
    atomic_json(output / "source_verification.json", {"status": "passed", "sources": source_verification})
    chunks = output / "chunks"
    chunks.mkdir(exist_ok=True)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if engine.device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    start = time.perf_counter()
    load_sec = prep_sec = forward_sec = 0.0
    for source, group in selected.groupby("source_file", sort=False):
        with h5py.File(paths[source], "r") as handle:
            matrix = handle["matrix"]
            for offset in range(0, len(group), batch_size):
                batch = group.iloc[offset:offset+batch_size]
                file = chunks / f"{source}_{offset:06d}.csv"
                if file.exists():
                    validate_predictions(pd.read_csv(file), batch, ids)
                    continue
                positions = batch.source_row_idx.to_numpy(dtype=int)
                timer = time.perf_counter()
                raw = matrix[positions[0]:positions[-1]+1][positions-positions[0]]
                load_sec += time.perf_counter()-timer
                timer = time.perf_counter()
                prepared = [engine.preprocessor.prepare(frame, compare_repaired=True) for frame in raw]
                tensor = torch.stack([x[0] for x in prepared])
                prep_sec += time.perf_counter()-timer
                predictions = []
                for mid in ids:
                    timer = time.perf_counter()
                    values = engine.forward_normalized(mid, tensor)
                    forward_sec += time.perf_counter()-timer
                    for row, value, (_, quality) in zip(batch.itertuples(), values, prepared):
                        actual, predicted = float(row.Vmax), float(value)
                        predictions.append(dict(run_id=output.name, model_id=mid, model_version=registry.get(mid).version,
                            dataset_version=DATASET_VERSION, source_file=source, source_row_idx=row.source_row_idx,
                            storm_id=row.ID, timestamp_utc=row.time_parsed, basin=row.data_set, latitude=row.lat,
                            longitude_original=row.lon, longitude_normalized=row.longitude_normalized,
                            actual_vmax=actual, predicted_vmax=predicted, signed_error=predicted-actual,
                            absolute_error=abs(predicted-actual), actual_category=vmax_to_category(actual),
                            predicted_category=vmax_to_category(predicted),
                            **{k:v for k,v in quality.items() if k != "raw_channel_availability"}))
                results = pd.DataFrame(predictions)
                validate_predictions(results, batch, ids)
                atomic_csv(file, results)
                logger.info("%s: %d/%d frames; wall %.1fs, read %.1fs, preprocess %.1fs, model %.1fs", source,
                            offset+len(batch), len(group), time.perf_counter()-start, load_sec, prep_sec, forward_sec)
    predictions = pd.concat([pd.read_csv(p) for p in sorted(chunks.glob("*.csv"))], ignore_index=True)
    validate_predictions(predictions, selected, ids)
    atomic_csv(output / "predictions.csv", predictions)
    manifest.update(status="complete" if len(selected)==len(full) else "partial_smoke", prediction_rows=len(predictions),
                    frames_evaluated=len(selected), storms_evaluated=selected.ID.nunique(),
                    latest_execution_seconds=time.perf_counter()-start, latest_read_seconds=load_sec,
                    latest_preprocessing_seconds=prep_sec, latest_model_seconds=forward_sec)
    atomic_json(manifest_path, manifest)
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    evaluate(args.output, args.batch_size, args.device, args.limit, args.smoke)


if __name__ == "__main__":
    main()
