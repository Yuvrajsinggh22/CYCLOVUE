"""Compatibility entry point for the original inspection script."""
if __package__:
    from .tcir_inspect import inspect_tcir
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.tcir_inspect import inspect_tcir

if __name__ == "__main__":
    inspect_tcir()
