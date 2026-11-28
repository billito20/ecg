"""Phase 6.1 protection snapshot (read-only with respect to all earlier research).

snapshot: SHA-256 of every earlier-phase artefact that may be read (phase4 except external, phase6, development
          data, splits, code, configs) + the official MIT-BIH checksums of the 23 development records.
          Paths that must NOT be read (INCART files and INCART-derived results, the frozen MIT-BIH test partition and
          test-record raw files) are recorded by os.stat metadata only (size, mtime): their contents are never opened.
verify:   recompute and report every changed, added or removed path against the saved snapshot.

    python scripts/phase6_1_protect.py snapshot  -> phase6_1/protection/manifest_before.json
    python scripts/phase6_1_protect.py verify    -> phase6_1/protection/verification_after.json
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'phase6_1' / 'protection'
HASH_DIRS = ['phase4', 'phase6', 'src', 'scripts', 'tests', 'configs', 'data/splits']
HASH_FILES = ['data/beats/train.npz', 'data/beats/validation.npz', 'data/provenance.json', 'README.md', 'PROGRESS.md',
              'reports/RESULTS.md']
# never opened: metadata only
NEVER_READ_DIRS = ['phase5', 'phase4/external', 'data/external', 'configs/external', 'reports/incart', 'reports/test']
NEVER_READ_FILES = ['data/beats/test.npz', 'data/processed/test.npz']
SKIP_PARTS = {'__pycache__', '.pytest_cache'}
# scripts created by Phase 6.1 / Phase 7 themselves are not earlier research
OWN_PREFIXES = ('scripts/phase6_1_', 'scripts/phase7', 'scripts/phase8', 'scripts/fbrr_', 'src/ecgml/p8', 'tests/test_phase8', 'src/ecgml/p7', 'tests/test_phase7', 'tests/test_phase6_1')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rel(p):
    return p.relative_to(ROOT).as_posix()


def never_read(r):
    low = r.lower()
    return (any(r == d or r.startswith(d + '/') for d in NEVER_READ_DIRS) or r in NEVER_READ_FILES
            or 'incart' in low or '/external' in low)


def split_records():
    m = json.loads((ROOT / 'data/splits/split_manifest.json').read_text(encoding='utf-8'))['partitions']
    dev = sorted(set(m['train']['records']) | set(m['validation']['records']))
    test = sorted(m['test']['records'])
    return dev, test


def walk(d):
    base = ROOT / d
    if not base.exists():
        return []
    out = []
    try:
        for p in base.rglob('*'):
            if any(part in SKIP_PARTS for part in p.parts):
                continue
            try:
                if p.is_file():
                    out.append(p)
            except OSError:
                pass
    except OSError:
        pass
    return out


def metadata(p):
    try:
        st = os.stat(p)
        return {'size': st.st_size, 'mtime_ns': st.st_mtime_ns}
    except OSError as e:
        return {'inaccessible': type(e).__name__}


def snapshot():
    dev, test = split_records()
    hashed, meta = {}, {}
    for d in HASH_DIRS:
        for p in walk(d):
            r = rel(p)
            if r.startswith(OWN_PREFIXES):
                continue
            if never_read(r):
                meta[r] = metadata(p)
            else:
                hashed[r] = sha256(p)
    for f in HASH_FILES:
        if (ROOT / f).exists():
            hashed[f] = sha256(ROOT / f)
    for d in NEVER_READ_DIRS:
        base = ROOT / d
        meta[d + '/'] = metadata(base)
        for p in walk(d):
            meta[rel(p)] = metadata(p)
    for f in NEVER_READ_FILES:
        meta[f] = metadata(ROOT / f)
    for rec in test:  # test-record raw files: metadata only
        for ext in ('hea', 'dat', 'atr'):
            meta[f'data/raw/{rec}.{ext}'] = metadata(ROOT / 'data/raw' / f'{rec}.{ext}')
    # development raw records against the official PhysioNet SHA256SUMS
    official = {}
    for line in (ROOT / 'data/raw/SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) == 2:
            official[parts[1].lstrip('*')] = parts[0]
    raw = {}
    for rec in dev:
        for ext in ('hea', 'dat', 'atr'):
            name = f'{rec}.{ext}'
            h = sha256(ROOT / 'data/raw' / name)
            raw[name] = {'sha256': h, 'official': official.get(name), 'match': h == official.get(name)}
    # frozen E602 checksums (Phase 4); the INCART configuration entry is not read (never-read path)
    frozen = json.loads((ROOT / 'phase4/FROZEN_CANDIDATE.json').read_text(encoding='utf-8'))['checksums']
    frozen_check = {}
    for f, h in frozen.items():
        if never_read(f):
            frozen_check[f] = {'expected': h, 'status': 'not read (never-read path)'}
        else:
            frozen_check[f] = {'expected': h, 'actual': sha256(ROOT / f), 'match': sha256(ROOT / f) == h}
    # Phase-6 data caches against the sha256 stored in each spec
    caches = {}
    for spec in sorted((ROOT / 'phase6/data').glob('*/spec.json')):
        s = json.loads(spec.read_text(encoding='utf-8'))
        npz = spec.parent / 'development.npz'
        caches[spec.parent.name] = {'expected': s['npz_sha256'], 'match': sha256(npz) == s['npz_sha256']}
    return {'hashed': hashed, 'metadata_only': meta, 'dev_raw_vs_official': raw, 'frozen_E602': frozen_check,
            'phase6_data_caches': caches,
            'summary': {'hashed_files': len(hashed), 'metadata_only_paths': len(meta),
                        'dev_raw_all_match_official': all(v['match'] for v in raw.values()),
                        'frozen_E602_all_match': all(v.get('match', True) for v in frozen_check.values()),
                        'frozen_E602_checked': sum('match' in v for v in frozen_check.values()),
                        'phase6_caches_all_match': all(v['match'] for v in caches.values())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['snapshot', 'verify'])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    now = snapshot()
    if a.mode == 'snapshot':
        path = OUT / 'manifest_before.json'
        if path.exists():
            sys.exit(f'{path} exists; refusing to overwrite the baseline snapshot')
        path.write_text(json.dumps(now, indent=1), encoding='utf-8')
        print(json.dumps(now['summary'], indent=1))
        return
    before = json.loads((OUT / 'manifest_before.json').read_text(encoding='utf-8'))
    diff = {}
    for key in ('hashed', 'metadata_only'):
        b, c = before[key], now[key]
        diff[key] = {'changed': sorted(k for k in b if k in c and b[k] != c[k]),
                     'removed': sorted(k for k in b if k not in c), 'added': sorted(k for k in c if k not in b)}
    res = {'unchanged': all(not v for d in diff.values() for v in d.values()), 'diff': diff, 'summary_now': now['summary']}
    (OUT / 'verification_after.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps(res, indent=1)[:4000])


if __name__ == '__main__':
    main()
