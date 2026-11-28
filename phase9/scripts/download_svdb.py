"""Phase 9: download the MIT-BIH Supraventricular Arrhythmia Database (svdb 1.0.0) from the official PhysioNet file
server into phase9/data/svdb, verifying every file against the official SHA256SUMS.txt. Re-running resumes.

EXTERNAL EVALUATION DATA ONLY (phase9/PREREGISTRATION.md). Original files are never modified.
"""
import json
import sys
from pathlib import Path

PHASE9 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE9.parent / 'src'))

from ecgml.common import sha256  # noqa: E402
from ecgml.data import fetch_parallel, invalid_files, official_checksums, raw_dir, record_list  # noqa: E402


def main():
    cfg = json.loads((PHASE9 / 'configs' / 'svdb.json').read_text(encoding='utf-8'))
    sums = official_checksums(cfg)
    records = record_list(cfg, sums)
    names = sorted(n for n in sums if n != 'SHA256SUMS.txt')
    results = fetch_parallel(cfg, names, sums, workers=8)
    failed = {n: s for n, s in results.items() if s.startswith('FAILED')}
    bad = invalid_files(cfg, records, sums)
    log = {'files_listed': len(names), 'cached': sum(s == 'cached' for s in results.values()),
           'downloaded': sum(s == 'downloaded' for s in results.values()), 'failed': failed, 'invalid_records': bad,
           'records': len(records), 'checksums': {n: sums[n] for n in names}}
    (PHASE9 / 'results' / 'DOWNLOAD_CHECKSUMS.json').write_text(json.dumps(log, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in log.items() if k != 'checksums'}, indent=1))
    if failed or bad:
        sys.exit('incomplete; re-run to resume')
    print(f'all {len(records)} records verified against the official SHA256SUMS.txt in {raw_dir(cfg)}')


if __name__ == '__main__':
    main()
