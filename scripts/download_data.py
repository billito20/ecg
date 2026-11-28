"""Stage 1: download (cached) and validate the original MIT-BIH Arrhythmia Database."""
import _bootstrap  # noqa: F401
from ecgml.common import REPORTS, ROOT, load_config, save_json
from ecgml.data import download, provenance, validate


def main():
    cfg = load_config('data')
    records, log = download(cfg)
    print(f"{log['records']} records listed; {log['already_valid']} already valid in cache; downloaded: {log['downloaded'] or 'none'}")
    audit, failures = validate(records, cfg)
    save_json(REPORTS / 'data' / 'data_audit.json', {'download': log, 'validation_failures': failures, 'records': audit})
    save_json(ROOT / 'data' / 'provenance.json', provenance(cfg))
    if failures:
        raise SystemExit(f'Validation failed: {failures}')
    without_lead = [a['record'] for a in audit if not a['has_lead']]
    saturated = {a['record']: a['adc_limit_samples'] for a in audit if any(a['adc_limit_samples'].values())}
    print(f'All {len(audit)} records parsed with WFDB: fs=360 Hz, 650000 samples, 2 channels, mV units, finite, annotations in range.')
    print(f"Records without {cfg['lead']}: {without_lead}")
    print(f'Records with samples at ADC limits (reported, not removed): {saturated}')


if __name__ == '__main__':
    main()
