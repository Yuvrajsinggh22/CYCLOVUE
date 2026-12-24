"""Legacy data access checks using the current configuration."""
import pytest
from src.config import load_config

@pytest.mark.parametrize("label", ["all_2017", "atln_epac_wpac", "cpac_io_sh"])
def test_tcir_exists(label):
    path = load_config().active_tcir_paths()[label]
    if not path.is_file():
        pytest.skip(f"Source unavailable: {path}")
    assert path.stat().st_size > 0

def test_ibtracs_exists():
    path = load_config().active_ibtracs_path()
    if not path.is_file():
        pytest.skip(f"Source unavailable: {path}")
    assert path.stat().st_size > 0
