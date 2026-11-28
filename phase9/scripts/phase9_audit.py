"""Phase 9 step 1: SVDB audit, duplicate / same-subject screening and the pre-registered selection of 20 records.
First Phase-9 code allowed to read SVDB annotations (phase9/PREREGISTRATION.md). No model is run here.

    E:\\ecg\\.venv-ml\\Scripts\\python.exe E:\\ecg\\phase9\\scripts\\phase9_audit.py
"""
import csv
import hashlib
import json
from collections import Counter

import numpy as np

from p9common import CLASSES, PHASE9, ROOT, SVDB, load, records, save_json
from ecgml import p8qrs as Q
from ecgml.labels import LabelMap
from ecgml.preprocess import load_lead

RES = PHASE9 / 'results'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quality_share(x):
    f = Q.bandpass_causal(x, 0.5, 40.0)
    n = Q.FS
    bad = 0
    wins = len(f) // n
    for k in range(1, wins):                       # skip the first second (filter settling)
        seg, raw = f[k * n:(k + 1) * n], x[k * n:(k + 1) * n]
        flat = seg.std() < 0.02
        sat = (np.max(np.convolve(np.r_[0, np.diff(raw)] == 0, np.ones(20), 'valid')) >= 20) and (raw.max() >= x.max() - 1e-9 or raw.min() <= x.min() + 1e-9)
        bad += bool(flat or sat)
    return bad / max(wins - 1, 1)


def rr_ms(beats):
    return np.diff(beats) * 1000.0 / Q.FS


def shared_run(a, b, tol=8.0, run=20):
    """True if RR sequences a and b share >= run consecutive intervals agreeing within tol ms (any alignment)."""
    if len(a) < run or len(b) < run:
        return False
    key = lambda s, i: tuple(np.round(s[i:i + 4] / 20.0).astype(int))  # noqa: E731
    index = {}
    for i in range(len(b) - 3):
        index.setdefault(key(b, i), []).append(i)
    for i in range(len(a) - run + 1):
        for j in index.get(key(a, i), []):
            if j + run <= len(b) and np.all(np.abs(a[i:i + run] - b[j:j + run]) <= tol):
                return True
    return False


def median_beat(x, beats):
    w = np.stack([x[b - 90:b + 126] for b in beats if b - 90 >= 0 and b + 126 <= len(x)])
    w = (w - w.mean(1, keepdims=True)) / np.maximum(w.std(1, keepdims=True), 1e-3)
    return np.median(w, 0)


def main():
    recs = records()
    lm = LabelMap()
    dist, info, det_rr, mb = [], {}, {}, {}
    sums = json.loads((RES / 'DOWNLOAD_CHECKSUMS.json').read_text(encoding='utf-8'))['checksums']
    for r in recs:
        files_ok = all(sha(SVDB / f'{r}.{e}') == sums[f'{r}.{e}'] for e in ('hea', 'dat', 'atr'))
        x1, beats, sym, cls, extra = load(r, 0)
        x2 = load(r, 1)[0]
        all_sym = Counter(extra['symbols_all'].tolist())
        mapped = Counter(CLASSES[c] for c in cls if c >= 0)
        unmapped = {s: n for s, n in all_sym.items() if not lm.is_beat(s) and s not in lm.excluded}
        d1, _ = Q.detect_qrs(x1)
        det_rr[r] = rr_ms(d1)
        mb[r] = (median_beat(x1, d1[d1 > 2 * Q.FS]), median_beat(x2, d1[d1 > 2 * Q.FS]), float(np.median(det_rr[r])))
        q1, q2 = quality_share(x1), quality_share(x2)
        info[r] = {'record': r, 'files_checksum_ok': files_ok, 'duration_min': len(x1) / Q.FS / 60, 'fs_original': 128, 'leads': 'ECG1, ECG2',
                   'annotated_beats': int(len(beats)), **{f'n_{c}': int(mapped.get(c, 0)) for c in CLASSES},
                   'n_S_plus_V': int(mapped.get('S', 0) + mapped.get('V', 0)),
                   'non_beat_annotations': int(sum(n for s, n in all_sym.items() if not lm.is_beat(s))),
                   'unmapped_symbols': json.dumps(unmapped), 'symbols': json.dumps(dict(sorted(all_sym.items()))),
                   'bad_1s_windows_ECG1': round(q1, 4), 'bad_1s_windows_ECG2': round(q2, 4), 'dat_sha256': sums[f'{r}.dat']}
        dist.append({'record': r, **{f'n_{c}': info[r][f'n_{c}'] for c in CLASSES}, 'symbols': info[r]['symbols']})
        print(r, info[r]['annotated_beats'], dict(mapped), f'bad {q1:.3f}', flush=True)
    # ---- duplicate / same-subject screening (label-free)
    flags = []
    by_hash = {}
    for r in recs:
        by_hash.setdefault(info[r]['dat_sha256'], []).append(r)
    for h, rs in by_hash.items():
        if len(rs) > 1:
            flags += [('identical .dat', a, b) for a in rs for b in rs if a < b]
    for i, a in enumerate(recs):
        for b in recs[i + 1:]:
            if shared_run(det_rr[a], det_rr[b]):
                flags.append(('overlapping RR excerpt', a, b))
            ma, mb_ = mb[a], mb[b]
            c1, c2 = float(np.corrcoef(ma[0], mb_[0])[0, 1]), float(np.corrcoef(ma[1], mb_[1])[0, 1])
            if c1 >= 0.995 and c2 >= 0.995 and abs(ma[2] - mb_[2]) / ma[2] <= 0.05:
                flags.append((f'possible same subject (corr {c1:.4f}/{c2:.4f})', a, b))
    # against the 22 MIT-BIH development patients (MLII, detector, RR excerpts); test records are NOT opened
    man = json.loads((ROOT / 'data' / 'splits' / 'split_manifest.json').read_text(encoding='utf-8'))['partitions']
    dev = sorted(man['train']['records'] + man['validation']['records'])
    mit_flags = []
    for d in dev:
        x, _, _ = load_lead(d)
        rr_d = rr_ms(Q.detect_qrs(x)[0])
        for r in recs:
            if shared_run(det_rr[r], rr_d):
                mit_flags.append((d, r))
    excluded_by_dup = {b for _, a, b in flags} | {r for _, r in mit_flags}
    # ---- eligibility and selection
    excl, elig = [], []
    for r in recs:
        why = []
        if not info[r]['files_checksum_ok']:
            why.append('checksum mismatch')
        if abs(info[r]['duration_min'] - 30) > 0.01:
            why.append('duration != 30 min')
        if info[r]['annotated_beats'] < 500:
            why.append('< 500 mapped beats')
        if info[r]['bad_1s_windows_ECG1'] >= 0.10:
            why.append('>= 10 % flat/saturated 1-s windows on ECG1')
        if r in excluded_by_dup:
            why.append('duplicate / overlap / same-subject flag')
        (excl if why else elig).append((r, why))
    ranked = sorted([r for r, _ in elig], key=lambda r: (-info[r]['n_S_plus_V'], int(r)))
    selected = ranked[:20]
    with open(RES / 'PATIENT_SELECTION.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['rank', 'record', 'subject_id', 'selected', 'n_S_plus_V'] + [f'n_{c}' for c in CLASSES] + ['annotated_beats', 'bad_1s_windows_ECG1'])
        for k, r in enumerate(ranked, 1):
            w.writerow([k, r, f'svdb_{r} (identity unverified)', r in selected, info[r]['n_S_plus_V']] + [info[r][f'n_{c}'] for c in CLASSES] +
                       [info[r]['annotated_beats'], info[r]['bad_1s_windows_ECG1']])
    with open(RES / 'EXCLUDED_RECORDS.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['record', 'reasons'])
        for r, why in excl:
            w.writerow([r, '; '.join(why)])
    keys = list(dist[0].keys())
    with open(RES / 'ANNOTATION_DISTRIBUTION.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(dist)
    with open(RES / 'SVDB_RECORD_AUDIT.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=list(info[recs[0]].keys()))
        w.writeheader()
        w.writerows([info[r] for r in recs])
    tot = Counter()
    for r in recs:
        tot.update({c: info[r][f'n_{c}'] for c in CLASSES})
    sel_tot = Counter()
    for r in selected:
        sel_tot.update({c: info[r][f'n_{c}'] for c in CLASSES})
    manifest = {'rule': 'eligible records ranked by mapped S+V reference beats (desc), ties by record number; top 20 (PREREGISTRATION.md)',
                'random_seed': 'none (deterministic); bootstrap seed 20261118', 'records_total': len(recs), 'eligible': len(elig),
                'selected': selected, 'ranked_eligible': ranked, 'excluded': {r: why for r, why in excl},
                'duplicate_flags_svdb': flags, 'overlap_flags_vs_mitbih_development': mit_flags,
                'mitbih_test_records_screened': False, 'class_totals_all_records': dict(tot), 'class_totals_selected': dict(sel_tot),
                'subject_identity': 'not documented by PhysioNet (no header comments, no demographics): independence NOT verified'}
    save_json(RES / 'SELECTION_MANIFEST.json', manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k not in ('ranked_eligible', 'excluded')}, indent=1))


if __name__ == '__main__':
    main()
