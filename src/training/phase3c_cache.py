"""Capacity-checked, single local cache of the TCIR sources used by Phase 3C."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from .experiment import read_artifacts


def cache_sources(sources, destination, *, approved=False, reserve_bytes=2 * 1024**3):
    if not approved:
        raise PermissionError('Explicit cache authorization is required')
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / 'phase3c_cache_manifest.json'
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {'files': {}}
    entries = old['files'].copy()
    plans = []
    for label, source in sources.items():
        source = Path(source)
        stat = source.stat()
        target = destination / source.name
        if source.resolve() == target.resolve():
            raise ValueError('Cache must reside outside the source directory')
        identity = {'source': str(source), 'bytes': stat.st_size, 'source_mtime_ns': stat.st_mtime_ns}
        prior = entries.get(label, {})
        if target.exists():
            if any(prior.get(k) != v for k, v in identity.items()) or target.stat().st_size != stat.st_size:
                raise FileExistsError(f'Unverified cache target: {target}')
            if prior.get('target_mtime_ns') != target.stat().st_mtime_ns:
                raise ValueError(f'Cache target changed: {target}')
            plans.append((label, source, target, identity, True))
        else:
            plans.append((label, source, target, identity, False))
    needed = sum(identity['bytes'] for _, _, _, identity, reuse in plans if not reuse)
    free = shutil.disk_usage(destination).free
    if free < needed + reserve_bytes:
        raise OSError(f'Insufficient local disk: need {needed + reserve_bytes:,} bytes, have {free:,}')

    def publish():
        report = {'status': 'complete' if all(label in entries for label in sources) else 'partial',
                  'destination': str(destination), 'free_before_bytes': free, 'new_bytes_required': needed,
                  'files': entries, 'copy_seconds': sum(e['copy_seconds'] for e in entries.values()),
                  'copy_seconds_this_run': elapsed}
        temp = manifest_path.with_suffix('.tmp')
        temp.write_text(json.dumps(report, indent=2))
        temp.replace(manifest_path)
        return report

    elapsed = 0.
    for label, source, target, identity, reuse in plans:
        if reuse:
            continue
        start = time.perf_counter()
        temp = target.with_suffix(target.suffix + '.phase3c_partial')
        digest = hashlib.sha256()
        # A partial file is owned exclusively by this cache; restart its copy.
        with source.open('rb') as inp, temp.open('wb') as out:
            while block := inp.read(16 * 1024**2):
                out.write(block)
                digest.update(block)
        if temp.stat().st_size != identity['bytes'] or source.stat().st_mtime_ns != identity['source_mtime_ns']:
            raise OSError(f'Source changed during copy: {source}')
        temp.replace(target)
        seconds = time.perf_counter() - start
        elapsed += seconds
        entries[label] = {**identity, 'target': str(target), 'sha256': digest.hexdigest(),
                          'target_mtime_ns': target.stat().st_mtime_ns, 'copy_seconds': seconds}
        publish()
        print(f'Cached {label}: {identity["bytes"]:,} bytes in {seconds:.1f}s', flush=True)
    return publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', required=True)
    parser.add_argument('--approved', action='store_true')
    args = parser.parse_args()
    cfg, index, *_ = read_artifacts()
    labels = set(index.loc[index.split.isin(['train', 'val']), 'source_file'])
    sources = {label: path for label, path in cfg.drive_tcir_paths().items() if label in labels}
    if set(sources) != labels:
        raise ValueError('A corrected-cohort source is missing from configuration')
    report = cache_sources(sources, args.destination, approved=args.approved)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
