"""
Copy the 3 TCIR files + IBTrACS CSV from wherever Drive is mounted/synced
locally (config: paths.drive_root) to a fast local disk location
(config: paths.local_root) — same logic as the Colab notebook's copy
step, but as a standalone script for local machines (e.g. Google Drive
for Desktop on Windows/Mac, rclone mount on Linux).

Why this matters even on a local machine: if your Drive folder is in
"Stream" mode (Google Drive for Desktop), files are fetched on-demand
over the network on first access, and h5py's random-access reads
during training would repeatedly hit that network path — slow, and can
throttle/error out. Copying to a true local folder once avoids that.
If your Drive folder is already in "Mirror" mode (fully local), this
copy step is still harmless (skips files that already match) but not
strictly necessary — you can point local_root at the same path as
drive_root in config.local.yaml if you prefer.

Usage:
    python -m src.data.copy_from_drive
"""

from __future__ import annotations

import shutil
import time

from ..config import load_config


def copy_from_drive(verbose: bool = True) -> None:
    cfg = load_config()
    cfg.local_root.mkdir(parents=True, exist_ok=True)

    to_copy = list(cfg.drive_tcir_paths().items()) + [("ibtracs", cfg.drive_ibtracs_path())]

    missing = []
    for label, drive_path in to_copy:
        if not drive_path.exists():
            missing.append((label, drive_path))
            if verbose:
                print(f"[copy] MISSING at drive_root: {label} -> {drive_path}")
            continue

        dest = cfg.local_root / drive_path.name
        if dest.exists() and dest.stat().st_size == drive_path.stat().st_size:
            if verbose:
                print(f"[copy] {label}: already copied ({dest}, {dest.stat().st_size/1e9:.2f} GB) — skipping")
            continue

        size_gb = drive_path.stat().st_size / 1e9
        if verbose:
            print(f"[copy] {label}: {drive_path.name} ({size_gb:.2f} GB) -> {dest} ...")
        t0 = time.time()
        shutil.copy2(drive_path, dest)
        if verbose:
            print(f"        done in {time.time()-t0:.1f}s")

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} file(s) not found at drive_root — check config.yaml / "
            f"config.local.yaml 'paths.drive_root' points at the right synced folder. "
            f"Missing: {[str(p) for _, p in missing]}"
        )

    if verbose:
        print("\nLocal disk contents:")
        for p in sorted(cfg.local_root.iterdir()):
            print(f"  {p.name}: {p.stat().st_size/1e9:.2f} GB")

        total, used, free = shutil.disk_usage(str(cfg.local_root))
        print(f"\nLocal disk — total: {total/1e9:.1f} GB, used: {used/1e9:.1f} GB, free: {free/1e9:.1f} GB")
        if free < 10e9:
            print("WARNING: less than 10 GB free on local disk.")


if __name__ == "__main__":
    copy_from_drive()
