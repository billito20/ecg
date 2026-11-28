"""Download the St Petersburg INCART 12-lead Arrhythmia Database from the official PhysioNet file server.

EXTERNAL EVALUATION DATA ONLY: never used for training, feature selection, tuning or model selection.
Files are fetched with parallel resumable HTTP range requests (one connection to PhysioNet was ~150 kB/s here;
wfdb.dl_database downloads one file at a time) and every file is verified against the official SHA256SUMS.txt.
Re-running keeps verified files and resumes partial ones.
"""
import json
import sys

import _bootstrap  # noqa: F401

from ecgml.common import CONFIGS
from ecgml.data import fetch_parallel, invalid_files, official_checksums, raw_dir, record_list


def main():
    cfg = json.loads((CONFIGS / 'external' / 'incart.json').read_text(encoding='utf-8'))
    sums = official_checksums(cfg)
    records = record_list(cfg, sums)
    names = [n for n in sums if n not in ('SHA256SUMS.txt',)]
    results = fetch_parallel(cfg, sorted(names), sums, workers=8)
    failed = {n: s for n, s in results.items() if s.startswith('FAILED')}
    print(f"{sum(s == 'cached' for s in results.values())} cached, {sum(s == 'downloaded' for s in results.values())} downloaded, "
          f'{len(failed)} failed of {len(results)} files listed in SHA256SUMS.txt')
    for n, s in failed.items():
        print(f'  {n}: {s}')
    bad = invalid_files(cfg, records, sums)
    if bad or failed:
        sys.exit(f'Incomplete; re-run this script to resume. Invalid records: {sorted(bad)}')
    print(f'All {len(records)} records (.hea/.dat/.atr) verified against the official checksums in {raw_dir(cfg)}')


if __name__ == '__main__':
    main()
