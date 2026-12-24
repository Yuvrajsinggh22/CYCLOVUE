"""Phase 1 read-only reconciliation and checkpoint inference smoke test."""
import hashlib
import json

import h5py
import numpy as np
import pandas as pd
import torch

from .config import load_config
from .data.tcir_dataset import TCIRDataset
from .data.tcir_merge import _load_one_file_index, OPTIONAL_FIELDS, validate_index
from .models.classifier import (create_efficientnet_b0_regressor,
                                create_mobilenet_v2_regressor, create_resnet50_regressor)


def verify():
    cfg = load_config()
    recovered = cfg.models_dir / "recovered_phase2"
    old_path = cfg.metadata_dir / "tcir_merged_index.csv"
    stats_path = cfg.metadata_dir / "normalization_stats.json"
    for path in (old_path, stats_path):
        backup = recovered / "data" / "metadata" / path.name
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == hashlib.sha256(backup.read_bytes()).hexdigest()
        print(f"Historical artifact SHA256 {path.name}: {digest}", flush=True)
    old = pd.read_csv(old_path, dtype={"ID": "string", "time_raw": "string"})
    new = pd.read_csv(cfg.metadata_dir / "tcir_merged_index_v2.csv", dtype={"ID": "string", "time_raw": "string"}, keep_default_na=False, na_values=[""])
    print("v2 validation:", validate_index(new), flush=True)
    for frame, label in ((old, "historical"), (new, "v2")):
        print(label, "counts:", frame.split.value_counts().to_dict(), "overlap IDs:",
              frame.groupby("ID").split.nunique().loc[lambda s: s > 1].index.tolist(), flush=True)
        print(label, "target min/max:", frame.Vmax.min(), frame.Vmax.max(), flush=True)
    comparison = old.merge(new, on=["source_file", "source_row_idx"], suffixes=("_old", "_new"), how="outer", indicator=True)
    assert comparison["_merge"].eq("both").all(), comparison["_merge"].value_counts()
    for field in ("ID", "time_raw", "Vmax"):
        assert comparison[f"{field}_old"].eq(comparison[f"{field}_new"]).all(), field
    print("Historical/v2 transition:\n", pd.crosstab(comparison.split_old, comparison.split_new), flush=True)
    print("Changed storms:", comparison.loc[comparison.split_old != comparison.split_new, "ID_old"].unique().tolist(), flush=True)
    for label, path in cfg.active_tcir_paths().items():
        rows = new[new.source_file == label].sort_values("source_row_idx")
        raw = _load_one_file_index(label, path).iloc[rows.source_row_idx.to_numpy()].reset_index(drop=True)
        for field in ("ID", "time_raw", "Vmax", *OPTIONAL_FIELDS):
            left = rows[field].reset_index(drop=True)
            right = raw[field]
            if field in ("Vmax", "lat", "lon", "MSLP", "R35_4qAVG"):
                np.testing.assert_allclose(left.astype(float), right.astype(float), equal_nan=True)
            else:
                assert left.astype("string").equals(right.astype("string")), (label, field)
        print(f"Aligned {label}: {len(rows)} rows", flush=True)
    print("Optional metadata ranges:", new[["lat", "lon", "MSLP", "R35_4qAVG"]].agg(["min", "max"]).to_dict(), flush=True)
    # One historical observation from each split, using the exact original stats.
    stats = json.loads(stats_path.read_text())
    samples = []
    for split in ("train", "val", "test"):
        ds = TCIRDataset(split, old, stats, config=cfg)
        try:
            image, target = ds[0]
            row = ds.index_df.iloc[0]
            with h5py.File(cfg.active_tcir_paths()[row.source_file], "r") as h:
                legacy = h["matrix"][int(row.source_row_idx)][..., [0, 1, 2]].astype(np.float32).transpose(2, 0, 1)
            legacy[2][np.abs(legacy[2]) > 1e10] = np.nan
            legacy = (legacy - np.array(stats["mean"], np.float32)[:, None, None]) / np.array(stats["std"], np.float32)[:, None, None]
            legacy = np.nan_to_num(legacy, nan=0, posinf=0, neginf=0)
            np.testing.assert_array_equal(image.numpy(), legacy)
            assert image.shape == (3, 201, 201) and torch.isfinite(image).all()
            samples.append(image)
            print(f"Sample {split} {row.ID} {row.time_raw}: input {tuple(image.shape)}, target {target.item()} kt; identical to original preprocessing", flush=True)
        finally:
            ds.close()
    batch = torch.stack(samples)
    torch.set_num_threads(2)
    families = [("phase2_baseline", "efficientnet_b0", create_efficientnet_b0_regressor),
                ("phase2_comparison/mobilenetv2", "mobilenetv2", create_mobilenet_v2_regressor),
                ("phase2_comparison/resnet50", "resnet50", create_resnet50_regressor)]
    for folder, name, factory in families:
        root = recovered / "models" / folder
        model = factory(pretrained=False).eval()
        for kind, file in (("best", root / f"{name}_best.pth"), ("checkpoint", root / "checkpoint.pth")):
            contents = torch.load(file, map_location="cpu", weights_only=True)
            state = contents if kind == "best" else contents["model_state_dict"]
            model.load_state_dict(state, strict=True)
            with torch.inference_mode():
                predictions = model(batch)
            assert predictions.shape == (3, 1) and torch.isfinite(predictions).all()
            print(f"{name} {kind}: strict load PASS, output {tuple(predictions.shape)}, predictions {predictions.flatten().tolist()}", flush=True)
            if kind == "checkpoint":
                assert {"epoch", "optimizer_state_dict", "scheduler_state_dict"}.issubset(contents)
                print(f"Checkpoint epoch {contents['epoch']}, fields {list(contents)}", flush=True)


if __name__ == "__main__":
    verify()
