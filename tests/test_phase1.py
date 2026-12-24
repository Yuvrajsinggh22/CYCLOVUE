import numpy as np
import pandas as pd
import pytest
import h5py

from src.config import load_config
from src.data.channels import CHANNEL_NAMES, select_clean_channels, validate_stats, normalize_frame
from src.data.tcir_merge import assign_storm_splits, validate_index, OPTIONAL_FIELDS, _load_one_file_index
from src.data.tcir_dataset import TCIRDataset


def test_channel_order_and_selection():
    assert CHANNEL_NAMES == ("IR1", "WV", "VIS", "PMW")
    assert load_config().selected_channels == [0, 1, 2]
    frame = np.array([[[250, 230, .4, 1e20], [np.inf, np.nan, .8, 4]]], dtype=np.float32)
    result = select_clean_channels(frame, [3, 0, 2])
    np.testing.assert_allclose(result[0, 0], [np.nan, 250, .4], equal_nan=True)
    np.testing.assert_allclose(result[0, 1], [4, np.nan, .8], equal_nan=True)
    assert np.isnan(select_clean_channels(frame, [0, 1, 2])[0, 1, :2]).all()


def test_pmw_sentinel_only_and_normalization():
    frame = np.array([[[250, 230, 1e11, -1e20], [np.nan, 234, .9, 2]]], dtype=np.float32)
    cleaned = select_clean_channels(frame, [2, 3])
    assert cleaned[0, 0, 0] == np.float32(1e11)
    assert np.isnan(cleaned[0, 0, 1])
    stats = {"mean": [250, 230, .5], "std": [2, 2, .2], "selected_channels": [0, 1, 2]}
    mean, std = validate_stats(stats, [0, 1, 2])
    img = normalize_frame(frame, [0, 1, 2], mean, std)
    assert img.shape == (3, 1, 2) and img.dtype == np.float32
    assert np.isfinite(img).all()
    np.testing.assert_allclose(img[:, 0, 1], [0, 2, 2], rtol=1e-6)
    with pytest.raises(ValueError):
        validate_stats(stats, [2, 0, 1])
    with pytest.raises(ValueError):
        validate_stats({"mean": [0], "std": [0]}, [0])


def test_storm_disjoint_and_missing_fields():
    index = pd.DataFrame({"source_file": ["a"] * 7, "source_row_idx": range(7),
        "ID": ["A", "A", "A", "B", "C", None, "D"],
        "time_raw": ["2014123100", "2015010100", "2015010100", "2016010100", "2017010100", "2017010100", "2017010200"],
        "Vmax": [30, 40, 40, 35, 50, 40, -1]})
    for field in OPTIONAL_FIELDS:
        index[field] = pd.NA
    result = assign_storm_splits(index, load_config())
    assert len(result) == 6
    assert result.loc[result.ID.eq("A"), "split"].tolist() == ["train", "train"]
    assert result.loc[result.ID.eq("B"), "split"].item() == "val"
    assert result.loc[result.ID.eq("C"), "split"].item() == "test"
    assert (result.split == "unassigned").sum() == 2
    assert validate_index(result)["optional_missing"]["lat"] == 6


def test_source_alignment_and_dataset(tmp_path):
    path = tmp_path / "tcir.h5"
    raw = pd.DataFrame({"ID": ["A", "B"], "time": ["2017010100", "2017010200"],
                        "Vmax": [30, 50], "lat": [15., 25.]}, index=[100, 300])
    raw.to_hdf(path, key="info")
    with h5py.File(path, "a") as f:
        data = np.zeros((2, 201, 201, 4), dtype=np.float32)
        data[1, :, :, :3] = [250, 230, .5]
        data[1, 0, 0, 2] = np.nan
        f.create_dataset("matrix", data=data)
    rows = _load_one_file_index("all_2017", path)
    assert rows.source_row_idx.tolist() == [0, 1]
    assert rows.lat.tolist() == [15., 25.]
    assert rows.MSLP.isna().all()
    cfg = load_config()
    cfg.data_mode = "local"
    cfg.local_root = tmp_path
    cfg.tcir_files = {"all_2017": path.name}
    index = assign_storm_splits(rows, cfg)
    dataset = TCIRDataset("test", index, {"mean": [0, 0, 0], "std": [1, 1, 1]}, config=cfg)
    image, target = dataset[1]
    assert image.shape == (3, 201, 201)
    assert target.item() == 50
    assert image[2, 0, 0].item() == 0
    assert image[0, 1, 1].item() == 250
    dataset.close()


def test_streaming_normalization_and_no_overwrite(tmp_path, monkeypatch):
    from src.data import normalization
    cfg = load_config()
    cfg.data_mode = "local"
    cfg.local_root = tmp_path
    cfg.tcir_files = {"all_2017": "sample.h5"}
    with h5py.File(tmp_path / "sample.h5", "w") as f:
        f["matrix"] = np.array([[[[2, 3, 4, 0], [4, 3, np.nan, 1e20]]]], dtype=np.float32)
    index = tmp_path / "index.csv"
    pd.DataFrame({"source_file": ["all_2017"], "source_row_idx": [0], "split": ["train"]}).to_csv(index, index=False)
    output = tmp_path / "stats.json"
    monkeypatch.setattr(normalization, "load_config", lambda: cfg)
    stats = normalization.compute_normalization_stats(index_path=index, output_path=output)
    assert stats["mean"] == [3, 3, 4]
    assert stats["std"] == [1, 1, 1]
    with pytest.raises(FileExistsError):
        normalization.compute_normalization_stats(index_path=index, output_path=output)
