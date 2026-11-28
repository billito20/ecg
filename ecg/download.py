"""Official byte-range resumable downloads, checksum verification and WFDB audit."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import argparse
import urllib.request
import urllib.error
import numpy as np
from .core import ROOT, save_json

BASE = 'https://physionet.org/files/mitdb/1.0.0/'
RAW = ROOT / 'data/raw'

def fetch(name, expected=None):
    dest = RAW / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected is None or hashlib.sha256(dest.read_bytes()).hexdigest() == expected):
        return dest
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(3):
        try:
            offset = part.stat().st_size if part.exists() else 0
            request = urllib.request.Request(BASE + name, headers={'Range': f'bytes={offset}-'} if offset else {})
            with urllib.request.urlopen(request, timeout=90) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Invalid Content-Range')
                with part.open('ab' if append else 'wb') as handle:
                    while block := response.read(1024 * 256):
                        handle.write(block)
            if expected and hashlib.sha256(part.read_bytes()).hexdigest() != expected:
                part.unlink()
                raise RuntimeError(f'{name}: SHA256 mismatch; corrupt partial removed')
            part.replace(dest)
            print(f'downloaded {name}', flush=True)
            return dest
        except Exception as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416:
                part.unlink(missing_ok=True)
            print(f'{name} attempt {attempt + 1}/3: {type(exc).__name__}: {exc}', flush=True)
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--download-only',action='store_true')
    args = parser.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    checksums = fetch('SHA256SUMS.txt').read_text()
    checksum_map = {line.split()[1].lstrip('*'): line.split()[0] for line in checksums.splitlines() if len(line.split()) == 2}
    records = fetch('RECORDS', checksum_map.get('RECORDS')).read_text().split()
    assert len(records) == 48, f'Expected 48 records, got {len(records)}'
    jobs = [(f'{record}.{ext}', checksum_map[f'{record}.{ext}']) for record in records for ext in ('hea', 'dat', 'atr')]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: fetch(*item), jobs))
    if args.download_only:
        print('All original files downloaded and checksum verified; WFDB audit still required.',flush=True)
        return
    import wfdb
    audit = []
    for record in records:
        path = str(RAW / record)
        waveform = wfdb.rdrecord(path)
        annotations = wfdb.rdann(path, 'atr')
        assert waveform.fs == 360 and waveform.sig_len == 650000
        assert len(annotations.sample) > 1000
        assert min(annotations.sample) >= 0 and max(annotations.sample) < waveform.sig_len
        assert waveform.p_signal.shape == (650000, 2)
        assert np.isfinite(waveform.p_signal).all()
        audit.append({'record': record, 'fs': waveform.fs, 'samples': waveform.sig_len,
                      'leads': waveform.sig_name, 'units': waveform.units,
                      'annotation_count': len(annotations.sample), 'symbols': dict(Counter(annotations.symbol)),
                      'sha256': {ext: hashlib.sha256((RAW/f'{record}.{ext}').read_bytes()).hexdigest() for ext in ('hea','dat','atr')}})
    save_json(ROOT/'artifacts/data_audit.json', audit)
    save_json(ROOT/'artifacts/provenance.json', {
        'dataset': 'MIT-BIH Arrhythmia Database', 'version': '1.0.0', 'url': BASE,
        'doi': '10.13026/C2F305', 'license': 'Open Data Commons Attribution License v1.0',
        'citation': 'Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol Mag 20(3):45-50 (2001).',
        'physionet_citation': 'Goldberger AL et al. PhysioBank, PhysioToolkit, and PhysioNet. Circulation 101(23):e215-e220 (2000).',
        'download_validation': 'Original .hea/.dat/.atr parsed with WFDB; SHA256 compared to official SHA256SUMS.txt',
    })
    print(f'Validated {len(audit)} original records; audit saved.', flush=True)

if __name__ == '__main__':
    main()
