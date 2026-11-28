"""Download (via WFDB), checksum and validate the original MIT-BIH Arrhythmia Database."""
import urllib.request
from collections import Counter

import numpy as np
import wfdb

from .common import ROOT, load_config, save_json, sha256, subject_id
from .labels import LabelMap

EXTENSIONS = ('hea', 'dat', 'atr')


def raw_dir(cfg=None):
    cfg = cfg or load_config('data')
    return ROOT / cfg['raw_dir']


def _fetch_small(url, dest):
    with urllib.request.urlopen(url, timeout=60) as response:
        dest.write_bytes(response.read())


def official_checksums(cfg):
    """Official SHA256SUMS.txt (cached) -> {filename: sha256}."""
    path = raw_dir(cfg) / 'SHA256SUMS.txt'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _fetch_small(cfg['base_url'] + 'SHA256SUMS.txt', path)
    sums = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            sums[parts[1].lstrip('*')] = parts[0]
    return sums


def record_list(cfg, sums):
    path = raw_dir(cfg) / 'RECORDS'
    if not path.exists() or sha256(path) != sums['RECORDS']:
        _fetch_small(cfg['base_url'] + 'RECORDS', path)
    if sha256(path) != sums['RECORDS']:
        raise RuntimeError('RECORDS file does not match the official checksum')
    records = path.read_text().split()
    if len(records) != cfg['expected_record_count']:
        raise RuntimeError(f"Expected {cfg['expected_record_count']} records, found {len(records)}")
    return records


def invalid_files(cfg, records, sums):
    """Return {record: [problems]} for missing or checksum-mismatched files."""
    problems = {}
    for record in records:
        for ext in EXTENSIONS:
            name = f'{record}.{ext}'
            path = raw_dir(cfg) / name
            if not path.exists():
                problems.setdefault(record, []).append(f'{name} missing')
            elif sha256(path) != sums[name]:
                problems.setdefault(record, []).append(f'{name} checksum mismatch')
    return problems


def wfdb_download(cfg, dest, records):
    """wfdb.dl_database always fetches PhysioNet's latest version; refuse if that is not the pinned one."""
    from wfdb.io import download as wfdb_dl
    latest = wfdb_dl.get_version(cfg['database'])
    if latest != cfg['version']:
        raise RuntimeError(f"PhysioNet now serves {cfg['database']} {latest}, not pinned {cfg['version']}; "
                           'download the pinned files manually from base_url or update configs/data.json deliberately.')
    wfdb.dl_database(cfg['database'], str(dest), records=list(records), annotators=['atr'], overwrite=True)


def fetch_parallel(cfg, names, sums, workers=8, attempts=4):
    """Resumable HTTP range downloads of official files with SHA-256 verification (for slow per-connection links)."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    def one(name):
        dest = raw_dir(cfg) / name
        if dest.exists() and sha256(dest) == sums[name]:
            return name, 'cached'
        part = dest.with_suffix(dest.suffix + '.part')
        for attempt in range(attempts):
            try:
                offset = part.stat().st_size if part.exists() else 0
                req = urllib.request.Request(cfg['base_url'] + name, headers={'Range': f'bytes={offset}-'} if offset else {})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    append = offset > 0 and resp.status == 206
                    with part.open('ab' if append else 'wb') as handle:
                        while block := resp.read(1 << 18):
                            handle.write(block)
                if sha256(part) != sums[name]:
                    part.unlink()
                    raise RuntimeError('checksum mismatch; partial file removed')
                part.replace(dest)
                return name, 'downloaded'
            except Exception as exc:  # retried, then reported
                if attempt == attempts - 1:
                    return name, f'FAILED: {type(exc).__name__}: {exc}'
                time.sleep(3 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(one, names))


def download(cfg=None):
    """Download only records whose files are missing or invalid, using wfdb.dl_database."""
    cfg = cfg or load_config('data')
    sums = official_checksums(cfg)
    records = record_list(cfg, sums)
    bad = invalid_files(cfg, records, sums)
    log = {'records': len(records), 'already_valid': len(records) - len(bad), 'downloaded': sorted(bad)}
    if bad:
        for record in bad:
            for ext in EXTENSIONS:
                (raw_dir(cfg) / f'{record}.{ext}').unlink(missing_ok=True)
        wfdb_download(cfg, raw_dir(cfg), sorted(bad))
        still_bad = invalid_files(cfg, records, sums)
        if still_bad:
            raise RuntimeError(f'Files still invalid after download: {still_bad}')
    return records, log


def validate(records, cfg=None):
    """Parse every record with WFDB and check metadata, leads, annotations and sample validity."""
    cfg = cfg or load_config('data')
    labels = LabelMap()
    audit, failures = [], []
    for record in records:
        path = str(raw_dir(cfg) / record)
        header = wfdb.rdheader(path)
        digital = wfdb.rdrecord(path, physical=False)
        physical = wfdb.rdrecord(path)
        ann = wfdb.rdann(path, 'atr')
        checks = {
            'fs': header.fs == cfg['expected_fs'],
            'samples': header.sig_len == cfg['expected_samples'],
            'channels': header.n_sig == cfg['expected_channels'],
            'units_mV': all(u == 'mV' for u in header.units),
            'annotations_in_range': bool(ann.sample.min() >= 0 and ann.sample.max() < header.sig_len),
            'annotations_sorted': bool(np.all(np.diff(ann.sample) >= 0)),
            'signal_finite': bool(np.isfinite(physical.p_signal).all()),
        }
        saturation = {}
        for ch, name in enumerate(header.sig_name):
            lo = digital.adc_zero[ch] - 2 ** (digital.adc_res[ch] - 1)
            hi = digital.adc_zero[ch] + 2 ** (digital.adc_res[ch] - 1) - 1
            column = digital.d_signal[:, ch]
            saturation[name] = int(np.count_nonzero((column <= lo) | (column >= hi)))
        if not all(checks.values()):
            failures.append({'record': record, 'failed': [k for k, v in checks.items() if not v]})
        audit.append({
            'record': record,
            'subject': subject_id(record, cfg),
            'fs': header.fs,
            'samples': header.sig_len,
            'duration_s': header.sig_len / header.fs,
            'leads': header.sig_name,
            'units': header.units,
            'adc_gain': header.adc_gain,
            'header_comments': header.comments,
            'adc_limit_samples': saturation,
            'checks': checks,
            'annotation_count': len(ann.sample),
            'symbol_counts': dict(Counter(ann.symbol)),
            'aami': labels.summarize(ann.symbol),
            'paced': record in cfg['paced_records'],
            'has_lead': cfg['lead'] in header.sig_name,
            'sha256': {ext: sha256(raw_dir(cfg) / f'{record}.{ext}') for ext in EXTENSIONS},
        })
    return audit, failures


def provenance(cfg):
    return {
        'dataset': 'MIT-BIH Arrhythmia Database',
        'version': cfg['version'],
        'source': cfg['landing_page'],
        'files_url': cfg['base_url'],
        'doi': cfg['doi'],
        'license': cfg['license'],
        'download_tool': f'wfdb {wfdb.__version__} (wfdb.dl_database), integrity checked against the official SHA256SUMS.txt',
        'citations': [
            'Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. IEEE Eng Med Biol 20(3):45-50 (May-June 2001). (PMID: 11446209)',
            'Goldberger AL, Amaral LAN, Glass L, Hausdorff JM, Ivanov PCh, Mark RG, Mietus JE, Moody GB, Peng C-K, Stanley HE. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation 101(23):e215-e220 (2000).',
            'Moody GB, Mark RG. MIT-BIH Arrhythmia Database (version 1.0.0). PhysioNet (2005). https://doi.org/10.13026/C2F305',
        ],
        'label_mapping_citation': "de Chazal P, O'Dwyer M, Reilly RB. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE Trans Biomed Eng 51(7):1196-1206 (2004). doi:10.1109/TBME.2004.827359",
    }
