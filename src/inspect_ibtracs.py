"""Compatibility entry point for the original inspection script."""
if __package__:
    from .ibtracs_inspect import inspect_ibtracs
else:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.ibtracs_inspect import inspect_ibtracs

if __name__ == "__main__":
    inspect_ibtracs()
