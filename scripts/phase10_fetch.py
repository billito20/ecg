"""Fetch the pinned LTAFDB prefixes used by Phase 10."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import _bootstrap  # noqa: F401
import requests
import wfdb

from ecgml.common import save_json
from ecgml.phase10.reference import LTAF_ROOT, LTAF_SECONDS, LTAF_SPLIT

BASE = 'https://physionet.org/files/ltafdb/1.0.0'
S3_BASE = 'https://physionet-open.s3.amazonaws.com/ltafdb/1.0.0'


def download(name, count=None):
    path = LTAF_ROOT / name
    if path.is_file() and (count is None or path.stat().st_size == count):
        return path
    headers = {} if count is None else {'Range': f'bytes=0-{count - 1}'}
    for base in (BASE, S3_BASE):
        try:
            with requests.get(f'{base}/{name}', headers=headers, timeout=(12, 40), stream=True) as response:
                response.raise_for_status()
                if count is not None and (response.status_code != 206 or
                   not response.headers.get('Content-Range', '').startswith(f'bytes 0-{count - 1}/')):
                    raise ValueError(f'Server did not return the requested range for {name}')
                content = response.content
            if not content or (count is not None and len(content) != count):
                raise ValueError(f'Incomplete download: {name}')
            temporary = path.with_suffix(path.suffix + '.partial')
            temporary.write_bytes(content)
            temporary.replace(path)
            return path
        except (requests.RequestException, ValueError) as exc:
            if base == S3_BASE:
                raise RuntimeError(f'Could not fetch {name}') from exc
    raise RuntimeError(f'Could not fetch {name}')


def fetch(record):
    header_path = download(f'{record}.hea')
    header = wfdb.rdheader(str(header_path.with_suffix('')))
    if header.fs != 128 or header.n_sig != 2 or header.fmt != ['16', '16'] or set(header.byte_offset) - {0, None}:
        raise ValueError(f'Unsupported header for LTAFDB {record}')
    samples = min(header.sig_len, header.fs * LTAF_SECONDS)
    data_path = download(f'{record}.dat', samples * 4)
    annotation_path = download(f'{record}.atr')
    paths = (header_path, data_path, annotation_path)
    return record, {'samples': samples, 'fs': header.fs,
                    'sha256': {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('development', 'test'))
    args = parser.parse_args()
    records = LTAF_SPLIT['test'] if args.part == 'test' else LTAF_SPLIT['train'] + LTAF_SPLIT['validation']
    LTAF_ROOT.mkdir(parents=True, exist_ok=True)
    checksums = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for record, info in pool.map(fetch, records):
            checksums[record] = info
            print(f'LTAFDB {record}: {info["samples"] / info["fs"] / 60:.1f} minutes cached', flush=True)
    save_json(Path(LTAF_ROOT, f'{args.part}.json'), checksums)


if __name__ == '__main__':
    main()
