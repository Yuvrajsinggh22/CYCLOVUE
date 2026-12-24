"""
Smoke tests for CYCLOVUE data access.

These are deliberately lightweight: they confirm the configured
dataset paths exist and can be OPENED, not that the full science
pipeline works. Run with:

    pytest tests/test_smoke.py -v

If a dataset isn't in place yet, its test is SKIPPED (not failed) —
that's expected until you've copied the files into data/raw/.
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.config import load_config  # noqa: E402


def test_config_loads():
    cfg = load_config()
    assert cfg.active_tcir_paths()["all_2017"] is not None
    assert cfg.active_ibtracs_path() is not None


def test_tcir_file_accessible():
    import h5py

    cfg = load_config()
    if not cfg.active_tcir_paths()["all_2017"].exists():
        pytest.skip(f"TCIR file not found at {cfg.active_tcir_paths()['all_2017']} — extract TCIR-ALL_2017.h5.tar.gz into data/raw/")

    with h5py.File(cfg.active_tcir_paths()["all_2017"], "r") as f:
        keys = list(f.keys())
        assert len(keys) > 0, "TCIR file opened but contains no top-level keys"


def test_ibtracs_file_accessible():
    from src.ibtracs_inspect import load_ibtracs

    cfg = load_config()
    if not cfg.active_ibtracs_path().exists():
        pytest.skip(f"IBTrACS CSV not found at {cfg.active_ibtracs_path()} — place IBTrACS.NI.v04r01.csv into data/raw/")

    df = load_ibtracs(cfg.active_ibtracs_path())
    assert df.shape[0] > 0, "IBTrACS CSV loaded but has zero rows"
    assert df.shape[1] > 0, "IBTrACS CSV loaded but has zero columns"
